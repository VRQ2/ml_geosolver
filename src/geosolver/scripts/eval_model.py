"""Standalone evaluation & per-country error analysis script for trained checkpoints."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import polars as pl
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from geosolver.config import load_data_config
from geosolver.data.dataset import GeoDataset, build_transforms
from geosolver.evaluation.metrics import (
    compute_geoloc_metrics,
    geoguessr_score,
    haversine_distance_km,
)
from geosolver.models.baseline import decode_cell_predictions
from geosolver.models.vit_geocell import ViTGeocellModel

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained ViTGeocellModel checkpoint.")
    parser.add_argument("--data-config", type=Path, default=Path("configs/data/europe.yaml"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model/vit_base_h3.yaml"))
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to best_model.pt")
    parser.add_argument("--images-dir", type=Path, default=Path("data/images"))
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


@torch.inference_mode()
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
    m_cfg = model_cfg["model"]
    inf_cfg = model_cfg.get("inference", {})
    model_name = m_cfg["name"]
    norm_preset = "clip" if "clip" in model_name.lower() else "imagenet"
    image_size = 336 if "336" in model_name else 224
    top_k = int(inf_cfg.get("top_k", 5))

    proc_dir = Path(data_cfg.dataset.processed_dir)
    cells_df = pl.read_parquet(proc_dir / "cells.parquet").sort("cell_id")
    cell_lats = cells_df["centroid_lat"].to_numpy()
    cell_lons = cells_df["centroid_lon"].to_numpy()

    split_parquet = proc_dir / f"{args.split}.parquet"
    dataset = GeoDataset(
        parquet_path=split_parquet,
        images_dir=args.images_dir,
        transform=build_transforms(image_size=image_size, is_train=False, norm_preset=norm_preset),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = ViTGeocellModel(
        model_name=model_name,
        num_cells=len(cells_df),
        dropout=float(m_cfg.get("dropout", 0.1)),
        freeze_backbone=bool(m_cfg.get("freeze_backbone", False)),
        use_lora=bool(m_cfg.get("use_lora", True)),
        lora_r=int(m_cfg.get("lora_r", 16)),
        lora_alpha=int(m_cfg.get("lora_alpha", 32)),
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    all_logits: list[torch.Tensor] = []
    all_ids: list[str] = []
    all_lats: list[np.ndarray] = []
    all_lons: list[np.ndarray] = []

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    for batch in tqdm(loader, desc=f"Evaluating {args.split}"):
        imgs = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(imgs)
        all_logits.append(logits.float().cpu())
        all_ids.extend(batch["id"])
        all_lats.append(batch["latitude"].numpy())
        all_lons.append(batch["longitude"].numpy())

    logits_cat = torch.cat(all_logits, dim=0)
    true_lats = np.concatenate(all_lats, axis=0)
    true_lons = np.concatenate(all_lons, axis=0)

    argmax_lats, argmax_lons = decode_cell_predictions(logits_cat, cell_lats, cell_lons, top_k=1)
    topk_lats, topk_lons = decode_cell_predictions(logits_cat, cell_lats, cell_lons, top_k=top_k)

    argmax_metrics = compute_geoloc_metrics(true_lats, true_lons, argmax_lats, argmax_lons)
    topk_metrics = compute_geoloc_metrics(true_lats, true_lons, topk_lats, topk_lons)

    errors_km = haversine_distance_km(true_lats, true_lons, topk_lats, topk_lons)
    scores = geoguessr_score(errors_km)

    meta_df = pl.read_parquet(split_parquet, columns=["id", "country"]).with_columns(
        pl.col("id").cast(pl.Utf8)
    )
    preds_df = pl.DataFrame(
        {
            "id": all_ids,
            "true_lat": true_lats,
            "true_lon": true_lons,
            "pred_lat": topk_lats,
            "pred_lon": topk_lons,
            "error_km": errors_km,
            "geoguessr_score": scores,
        }
    ).join(meta_df, on="id", how="left")

    country_stats = (
        preds_df.group_by("country")
        .agg(
            [
                pl.len().alias("count"),
                pl.col("error_km").median().alias("median_error_km"),
                pl.col("geoguessr_score").mean().alias("geoguessr_score_mean"),
                (pl.col("error_km") <= 25.0).mean().alias("acc_25km"),
                (pl.col("error_km") <= 200.0).mean().alias("acc_200km"),
            ]
        )
        .sort("median_error_km")
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    preds_df.write_parquet(args.output_dir / f"{args.split}_predictions.parquet")
    country_stats.write_csv(args.output_dir / f"{args.split}_country_breakdown.csv")

    summary = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "num_samples": len(preds_df),
        "argmax": argmax_metrics,
        f"top_{top_k}_weighted": topk_metrics,
    }
    (args.output_dir / f"{args.split}_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
