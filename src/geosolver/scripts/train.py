"""CLI entrypoint for fine-tuning ViTGeocellModel on OSV-5M H3 geocells."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import polars as pl
import torch
import yaml
from torch.utils.data import DataLoader

from geosolver.config import load_data_config
from geosolver.data.dataset import GeoDataset, build_transforms
from geosolver.models.vit_geocell import ViTGeocellModel
from geosolver.training.trainer import (
    _resolve_amp_dtype,
    evaluate_geocell_model,
    train_geocell_model,
)

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune ViT + H3 geocell classifier.")
    parser.add_argument("--data-config", type=Path, default=Path("configs/data/europe.yaml"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model/vit_h3.yaml"))
    parser.add_argument("--images-dir", type=Path, default=Path("data/images"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/vit_h3"))
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--resume", type=Path, default=None, help="Path to last_checkpoint.pt to resume.")
    parser.add_argument("--no-wandb", action="store_true")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    data_cfg = load_data_config(args.data_config)
    with args.model_config.open("r", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)

    seed = int(model_cfg.get("training", {}).get("seed", 42))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_cfg = model_cfg["model"]
    t_cfg = model_cfg["training"]
    loss_cfg = model_cfg.get("loss", {})
    inf_cfg = model_cfg.get("inference", {})

    model_name = m_cfg["name"]
    model_slug = model_name.replace("/", "_")
    norm_preset = "clip" if "clip" in model_name.lower() else "imagenet"
    image_size = 336 if "336" in model_name else 224

    proc_dir = Path(data_cfg.dataset.processed_dir)
    cells_df = pl.read_parquet(proc_dir / "cells.parquet").sort("cell_id")
    cell_lats = cells_df["centroid_lat"].to_numpy()
    cell_lons = cells_df["centroid_lon"].to_numpy()
    num_cells = len(cells_df)

    train_ds = GeoDataset(
        parquet_path=proc_dir / "train.parquet",
        images_dir=args.images_dir,
        transform=build_transforms(image_size=image_size, is_train=True, norm_preset=norm_preset),
    )
    val_ds = GeoDataset(
        parquet_path=proc_dir / "val.parquet",
        images_dir=args.images_dir,
        transform=build_transforms(image_size=image_size, is_train=False, norm_preset=norm_preset),
    )
    test_ds = GeoDataset(
        parquet_path=proc_dir / "test.parquet",
        images_dir=args.images_dir,
        transform=build_transforms(image_size=image_size, is_train=False, norm_preset=norm_preset),
    )

    batch_size = int(args.batch_size if args.batch_size is not None else t_cfg.get("batch_size", 16))
    grad_accum = int(
        args.grad_accum
        if args.grad_accum is not None
        else t_cfg.get("gradient_accumulation_steps", 1)
    )
    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin_mem
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin_mem
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin_mem
    )

    model = ViTGeocellModel(
        model_name=model_name,
        num_cells=num_cells,
        dropout=float(m_cfg.get("dropout", 0.1)),
        freeze_backbone=bool(m_cfg.get("freeze_backbone", False)),
        use_lora=bool(m_cfg.get("use_lora", True)),
        lora_r=int(m_cfg.get("lora_r", 16)),
        lora_alpha=int(m_cfg.get("lora_alpha", 32)),
    )
    trainable_p, total_p = model.count_parameters()
    logger.info(
        "Model %s | trainable params: %d / %d (%.2f%%)",
        model_name,
        trainable_p,
        total_p,
        100.0 * trainable_p / max(1, total_p),
    )

    run_dir = args.output_dir / data_cfg.run_name / model_slug
    use_wandb = model_cfg.get("logging", {}).get("use_wandb", False) and not args.no_wandb
    wandb_run = None
    if use_wandb:
        import wandb

        wandb_run = wandb.init(
            project=model_cfg["logging"].get("project", "geoguessr-solver"),
            name=f"train_{data_cfg.run_name}_{model_slug}",
            config={"data": data_cfg.run_name, "model": model_cfg},
        )

    top_k = int(inf_cfg.get("top_k", 5))
    mixed_precision = str(t_cfg.get("mixed_precision", "bf16"))
    label_smoothing = float(loss_cfg.get("label_smoothing", 0.1))

    best_val_metrics = train_geocell_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        cell_lats=cell_lats,
        cell_lons=cell_lons,
        output_dir=run_dir,
        epochs=int(t_cfg.get("epochs", 10)),
        lr=float(t_cfg.get("learning_rate", 3e-5)),
        weight_decay=float(t_cfg.get("weight_decay", 1e-2)),
        warmup_ratio=float(t_cfg.get("warmup_ratio", 0.05)),
        label_smoothing=label_smoothing,
        mixed_precision=mixed_precision,
        top_k=top_k,
        gradient_accumulation_steps=grad_accum,
        device=device,
        wandb_run=wandb_run,
        resume_path=args.resume,
    )

    # Load best checkpoint and evaluate on official OSV-5M test split
    ckpt = torch.load(run_dir / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    amp_dtype = _resolve_amp_dtype(mixed_precision, device)
    test_metrics = evaluate_geocell_model(
        model=model,
        loader=test_loader,
        cell_lats=cell_lats,
        cell_lons=cell_lons,
        device=device,
        top_k=top_k,
        amp_dtype=amp_dtype,
        label_smoothing=label_smoothing,
    )

    final_results = {
        "model": model_name,
        "run_name": data_cfg.run_name,
        "best_val": best_val_metrics,
        "test": test_metrics,
    }
    (run_dir / "final_results.json").write_text(json.dumps(final_results, indent=2), encoding="utf-8")
    print(json.dumps(final_results, indent=2))

    if wandb_run is not None:
        wandb_run.log({f"test/{k}": v for k, v in test_metrics.items()})
        wandb_run.finish()


if __name__ == "__main__":
    main()
