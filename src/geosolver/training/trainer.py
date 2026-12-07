"""Fine-tuning loop with mixed precision, cosine warmup, and geolocalization evaluation."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from geosolver.evaluation.metrics import compute_geoloc_metrics
from geosolver.models.baseline import decode_cell_predictions

logger = logging.getLogger(__name__)


def build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
) -> LambdaLR:
    """Linear warmup followed by cosine annealing down to 0."""

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def _resolve_amp_dtype(mixed_precision: str, device: torch.device) -> torch.dtype | None:
    if device.type != "cuda":
        return None
    mp = mixed_precision.lower()
    if mp == "bf16":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if mp == "fp16":
        return torch.float16
    return None


@torch.inference_mode()
def evaluate_geocell_model(
    model: nn.Module,
    loader: DataLoader[dict[str, Any]],
    cell_lats: np.ndarray,
    cell_lons: np.ndarray,
    device: torch.device,
    top_k: int = 5,
    amp_dtype: torch.dtype | None = None,
    label_smoothing: float = 0.0,
) -> dict[str, float]:
    """Evaluate model on val/test loader, reporting both argmax and top-k weighted metrics."""
    model.eval()
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    all_logits: list[torch.Tensor] = []
    all_lats: list[np.ndarray] = []
    all_lons: list[np.ndarray] = []
    total_loss = 0.0
    total_samples = 0

    for batch in tqdm(loader, desc="Evaluating", leave=False):
        imgs = batch["image"].to(device, non_blocking=True)
        labels = batch["cell_id"].to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
            logits = model(imgs)
            loss = criterion(logits, labels)

        bs = len(labels)
        total_loss += float(loss.item()) * bs
        total_samples += bs

        all_logits.append(logits.float().cpu())
        all_lats.append(batch["latitude"].numpy())
        all_lons.append(batch["longitude"].numpy())

    logits_cat = torch.cat(all_logits, dim=0)
    true_lats = np.concatenate(all_lats, axis=0)
    true_lons = np.concatenate(all_lons, axis=0)

    argmax_lats, argmax_lons = decode_cell_predictions(logits_cat, cell_lats, cell_lons, top_k=1)
    argmax_metrics = compute_geoloc_metrics(true_lats, true_lons, argmax_lats, argmax_lons)

    topk_lats, topk_lons = decode_cell_predictions(logits_cat, cell_lats, cell_lons, top_k=top_k)
    topk_metrics = compute_geoloc_metrics(true_lats, true_lons, topk_lats, topk_lons)

    results: dict[str, float] = {"loss": total_loss / max(1, total_samples)}
    for k, v in topk_metrics.items():
        results[k] = v
    results["argmax_median_error_km"] = argmax_metrics["median_error_km"]
    results["argmax_geoguessr_score_mean"] = argmax_metrics["geoguessr_score_mean"]
    return results


def train_geocell_model(
    model: nn.Module,
    train_loader: DataLoader[dict[str, Any]],
    val_loader: DataLoader[dict[str, Any]],
    cell_lats: np.ndarray,
    cell_lons: np.ndarray,
    output_dir: Path,
    epochs: int = 10,
    lr: float = 3e-5,
    weight_decay: float = 1e-2,
    warmup_ratio: float = 0.05,
    label_smoothing: float = 0.1,
    mixed_precision: str = "bf16",
    top_k: int = 5,
    gradient_accumulation_steps: int = 1,
    device: str | torch.device = "cuda",
    wandb_run: Any | None = None,
    resume_path: Path | None = None,
) -> dict[str, float]:
    """Train ViTGeocellModel and save best/last checkpoints by validation GeoGuessr score."""
    dev = torch.device(device)
    model = model.to(dev)
    output_dir.mkdir(parents=True, exist_ok=True)

    grad_accum = max(1, gradient_accumulation_steps)
    amp_dtype = _resolve_amp_dtype(mixed_precision, dev)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = build_cosine_warmup_scheduler(optimizer, total_steps, warmup_steps)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    start_epoch = 1
    best_score = -1.0
    best_metrics: dict[str, float] = {}
    history: list[dict[str, float]] = []

    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(resume_path, map_location=dev, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_score = float(ckpt.get("best_score", -1.0))
        best_metrics = dict(ckpt.get("best_metrics", {}))
        history = list(ckpt.get("history", []))
        logger.info("Resumed training from %s at epoch %d.", resume_path, start_epoch)

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{epochs:02d}")
        for step_idx, batch in enumerate(pbar, start=1):
            imgs = batch["image"].to(dev, non_blocking=True)
            labels = batch["cell_id"].to(dev, non_blocking=True)

            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                logits = model(imgs)
                raw_loss = criterion(logits, labels)
                loss = raw_loss / grad_accum

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            bs = len(labels)
            running_loss += float(raw_loss.item()) * bs
            seen += bs
            pbar.set_postfix(loss=f"{running_loss / seen:.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

        train_loss = running_loss / max(1, seen)
        val_metrics = evaluate_geocell_model(
            model=model,
            loader=val_loader,
            cell_lats=cell_lats,
            cell_lons=cell_lons,
            device=dev,
            top_k=top_k,
            amp_dtype=amp_dtype,
            label_smoothing=label_smoothing,
        )
        epoch_record = {"epoch": float(epoch), "train_loss": train_loss, **val_metrics}
        history.append(epoch_record)

        logger.info(
            "Epoch %02d/%02d | train_loss=%.4f | val_loss=%.4f | median_km=%.1f | score=%.1f | acc@25km=%.3f",
            epoch,
            epochs,
            train_loss,
            val_metrics["loss"],
            val_metrics["median_error_km"],
            val_metrics["geoguessr_score_mean"],
            val_metrics["acc_25km"],
        )

        if wandb_run is not None:
            wandb_run.log(
                {
                    "epoch": epoch,
                    "train/loss": train_loss,
                    "train/lr": scheduler.get_last_lr()[0],
                    **{f"val/{k}": v for k, v in val_metrics.items()},
                }
            )

        if val_metrics["geoguessr_score_mean"] > best_score:
            best_score = val_metrics["geoguessr_score_mean"]
            best_metrics = dict(val_metrics)
            torch.save(
                {"epoch": epoch, "model_state_dict": model.state_dict(), "val_metrics": best_metrics},
                output_dir / "best_model.pt",
            )

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_score": best_score,
                "best_metrics": best_metrics,
                "history": history,
            },
            output_dir / "last_checkpoint.pt",
        )

    (output_dir / "metrics_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return best_metrics
