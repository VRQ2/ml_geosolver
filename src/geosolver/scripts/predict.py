"""Single-image inference CLI for predicting geographic coordinates with a trained model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from geosolver.config import load_data_config
from geosolver.data.dataset import build_transforms
from geosolver.evaluation.explainability import (
    compute_vit_attention_rollout,
    overlay_attention_heatmap,
)
from geosolver.models.baseline import decode_cell_predictions
from geosolver.models.vit_geocell import ViTGeocellModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict (lat, lon) for an external street image.")
    parser.add_argument("--image", type=Path, required=True, help="Path to input image (.jpg/.png).")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to best_model.pt.")
    parser.add_argument("--data-config", type=Path, default=Path("configs/data/europe.yaml"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model/vit_base_h3.yaml"))
    parser.add_argument(
        "--cells-parquet",
        type=Path,
        default=None,
        help="Optional direct path to cells.parquet (overrides data-config).",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--save-attention",
        type=Path,
        default=None,
        help="Optional output PNG path to save ViT Attention Rollout heatmap overlay.",
    )
    return parser.parse_args()


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    with args.model_config.open("r", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)

    if args.cells_parquet is not None:
        cells_path = args.cells_parquet
    else:
        data_cfg = load_data_config(args.data_config)
        cells_path = Path(data_cfg.dataset.processed_dir) / "cells.parquet"

    cells_df = pl.read_parquet(cells_path).sort("cell_id")
    cell_lats = cells_df["centroid_lat"].to_numpy()
    cell_lons = cells_df["centroid_lon"].to_numpy()
    h3_indices = cells_df["h3_index"].to_list()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_cfg = model_cfg["model"]
    model_name = m_cfg["name"]
    norm_preset = "clip" if "clip" in model_name.lower() else "imagenet"
    image_size = 336 if "336" in model_name else 224

    model = ViTGeocellModel(
        model_name=model_name,
        num_cells=len(cells_df),
        dropout=float(m_cfg.get("dropout", 0.1)),
        freeze_backbone=bool(m_cfg.get("freeze_backbone", False)),
        use_lora=bool(m_cfg.get("use_lora", True)),
        lora_r=int(m_cfg.get("lora_r", 16)),
        lora_alpha=int(m_cfg.get("lora_alpha", 32)),
        attn_implementation="eager" if args.save_attention is not None else None,
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    transform = build_transforms(image_size=image_size, is_train=False, norm_preset=norm_preset)
    with Image.open(args.image) as img:
        image_np = np.asarray(img.convert("RGB"))
    tensor = transform(image=image_np)["image"].unsqueeze(0).to(device)

    if args.save_attention is not None:
        logits, attentions = model(tensor, return_attentions=True)
        heatmap = compute_vit_attention_rollout(attentions)
        vis_rgb = overlay_attention_heatmap(image_np, heatmap, alpha=0.45, side_by_side=True)
        args.save_attention.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(vis_rgb).save(args.save_attention)
    else:
        logits = model(tensor)

    logits = logits.cpu()
    probs = F.softmax(logits, dim=-1).squeeze(0)

    argmax_lat, argmax_lon = decode_cell_predictions(logits, cell_lats, cell_lons, top_k=1)
    topk_lat, topk_lon = decode_cell_predictions(logits, cell_lats, cell_lons, top_k=args.top_k)

    k = min(args.top_k, len(probs))
    top_probs, top_ids = torch.topk(probs, k=k)

    top_cells = [
        {
            "rank": rank + 1,
            "cell_id": int(cid),
            "h3_index": h3_indices[int(cid)],
            "probability": round(float(p), 4),
            "lat": round(float(cell_lats[int(cid)]), 5),
            "lon": round(float(cell_lons[int(cid)]), 5),
        }
        for rank, (p, cid) in enumerate(zip(top_probs.tolist(), top_ids.tolist(), strict=True))
    ]

    result = {
        "image": str(args.image),
        "argmax_prediction": {
            "lat": round(float(argmax_lat[0]), 5),
            "lon": round(float(argmax_lon[0]), 5),
            "google_maps": f"https://www.google.com/maps?q={argmax_lat[0]:.5f},{argmax_lon[0]:.5f}",
        },
        f"top_{k}_weighted_prediction": {
            "lat": round(float(topk_lat[0]), 5),
            "lon": round(float(topk_lon[0]), 5),
            "google_maps": f"https://www.google.com/maps?q={topk_lat[0]:.5f},{topk_lon[0]:.5f}",
        },
        "top_cells": top_cells,
    }
    if args.save_attention is not None:
        result["attention_map"] = str(args.save_attention)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
