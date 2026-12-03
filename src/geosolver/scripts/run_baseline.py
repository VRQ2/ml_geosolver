"""CLI entrypoint to extract frozen embeddings and evaluate Linear Probe & k-NN baselines."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import polars as pl
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from geosolver.config import load_data_config
from geosolver.data.dataset import GeoDataset, build_transforms
from geosolver.evaluation.metrics import compute_geoloc_metrics
from geosolver.models.backbones import FrozenVisionBackbone
from geosolver.models.baseline import (
    decode_cell_predictions,
    evaluate_knn_retrieval,
    train_linear_probe,
)

logger = logging.getLogger(__name__)


def _extract_or_load_embeddings(
    split_name: str,
    parquet_path: Path,
    images_dir: Path,
    cache_dir: Path,
    backbone: FrozenVisionBackbone,
    norm_preset: str,
    image_size: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> dict[str, Any]:
    cache_file = cache_dir / f"{split_name}_embeddings.pt"
    if cache_file.exists():
        logger.info("Loading cached %s embeddings from %s", split_name, cache_file)
        return torch.load(cache_file, weights_only=False)

    transform = build_transforms(image_size=image_size, is_train=False, norm_preset=norm_preset)
    dataset = GeoDataset(parquet_path=parquet_path, images_dir=images_dir, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    embs: list[torch.Tensor] = []
    cell_ids: list[torch.Tensor] = []
    lats: list[torch.Tensor] = []
    lons: list[torch.Tensor] = []

    use_amp = device.type == "cuda"
    for batch in tqdm(loader, desc=f"Extracting {split_name} embeddings"):
        imgs = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            feats = backbone(imgs, normalize=True)
        embs.append(feats.float().cpu())
        cell_ids.append(batch["cell_id"])
        lats.append(batch["latitude"])
        lons.append(batch["longitude"])

    payload = {
        "embeddings": torch.cat(embs, dim=0),
        "cell_ids": torch.cat(cell_ids, dim=0),
        "lats": torch.cat(lats, dim=0).numpy(),
        "lons": torch.cat(lons, dim=0).numpy(),
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_file)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run frozen-backbone baseline (Linear Probe + Cosine k-NN)."
    )
    parser.add_argument("--data-config", type=Path, default=Path("configs/data/europe.yaml"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model/baseline_clip.yaml"))
    parser.add_argument("--images-dir", type=Path, default=Path("data/images"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/baseline"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = model_cfg["model"]["name"]
    model_slug = model_name.replace("/", "_")
    norm_preset = "clip" if "clip" in model_name.lower() else "imagenet"
    image_size = 336 if "336" in model_name else 224

    proc_dir = Path(data_cfg.dataset.processed_dir)
    cache_dir = args.output_dir / data_cfg.run_name / model_slug

    # Only instantiate backbone if any split cache is missing
    needed = [cache_dir / f"{s}_embeddings.pt" for s in ("train", "val", "test")]
    backbone = FrozenVisionBackbone(model_name).to(device) if not all(p.exists() for p in needed) else None

    splits: dict[str, dict[str, Any]] = {}
    for split_name in ("train", "val", "test"):
        assert backbone is not None or (cache_dir / f"{split_name}_embeddings.pt").exists()
        splits[split_name] = _extract_or_load_embeddings(
            split_name=split_name,
            parquet_path=proc_dir / f"{split_name}.parquet",
            images_dir=args.images_dir,
            cache_dir=cache_dir,
            backbone=backbone,  # type: ignore[arg-type]
            norm_preset=norm_preset,
            image_size=image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
        )

    cells_df = pl.read_parquet(proc_dir / "cells.parquet").sort("cell_id")
    cell_lats = cells_df["centroid_lat"].to_numpy()
    cell_lons = cells_df["centroid_lon"].to_numpy()

    train_cfg = model_cfg.get("training", {})
    probe_model, val_probe_metrics = train_linear_probe(
        train_emb=splits["train"]["embeddings"],
        train_labels=splits["train"]["cell_ids"],
        val_emb=splits["val"]["embeddings"],
        val_lats=splits["val"]["lats"],
        val_lons=splits["val"]["lons"],
        cell_lats=cell_lats,
        cell_lons=cell_lons,
        epochs=int(train_cfg.get("epochs", 15)),
        batch_size=int(train_cfg.get("batch_size", 512)),
        lr=float(train_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
        top_k=5,
        device=device,
        checkpoint_path=cache_dir / "best_linear_probe.pt",
    )

    probe_model.eval()
    with torch.inference_mode():
        test_logits = probe_model(splits["test"]["embeddings"].float().to(device))
        test_pred_lats, test_pred_lons = decode_cell_predictions(
            test_logits, cell_lats, cell_lons, top_k=5
        )
    test_probe_metrics = compute_geoloc_metrics(
        splits["test"]["lats"], splits["test"]["lons"], test_pred_lats, test_pred_lons
    )

    top_k_knn = int(model_cfg["model"].get("top_k_knn", 10))
    val_knn_metrics = evaluate_knn_retrieval(
        train_emb=splits["train"]["embeddings"],
        train_lats=splits["train"]["lats"],
        train_lons=splits["train"]["lons"],
        query_emb=splits["val"]["embeddings"],
        query_lats=splits["val"]["lats"],
        query_lons=splits["val"]["lons"],
        top_k=top_k_knn,
        device=device,
    )
    test_knn_metrics = evaluate_knn_retrieval(
        train_emb=splits["train"]["embeddings"],
        train_lats=splits["train"]["lats"],
        train_lons=splits["train"]["lons"],
        query_emb=splits["test"]["embeddings"],
        query_lats=splits["test"]["lats"],
        query_lons=splits["test"]["lons"],
        top_k=top_k_knn,
        device=device,
    )

    results = {
        "model": model_name,
        "run_name": data_cfg.run_name,
        "linear_probe": {"val": val_probe_metrics, "test": test_probe_metrics},
        "cosine_knn": {"val": val_knn_metrics, "test": test_knn_metrics},
    }

    (cache_dir / "baseline_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))

    use_wandb = model_cfg.get("logging", {}).get("use_wandb", False) and not args.no_wandb
    if use_wandb:
        import wandb

        wandb.init(
            project=model_cfg["logging"].get("project", "geoguessr-solver"),
            name=f"baseline_{data_cfg.run_name}_{model_slug}",
            config={"data": data_cfg.run_name, "model": model_cfg},
        )
        wandb.log(
            {
                **{f"probe_val/{k}": v for k, v in val_probe_metrics.items()},
                **{f"probe_test/{k}": v for k, v in test_probe_metrics.items()},
                **{f"knn_val/{k}": v for k, v in val_knn_metrics.items()},
                **{f"knn_test/{k}": v for k, v in test_knn_metrics.items()},
            }
        )
        wandb.finish()


if __name__ == "__main__":
    main()
