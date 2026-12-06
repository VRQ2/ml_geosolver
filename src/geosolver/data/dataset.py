"""PyTorch Dataset and Albumentations transforms for street-view geolocalization."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import albumentations as A
import numpy as np
import polars as pl
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image, ImageFile
from torch.utils.data import Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True

logger = logging.getLogger(__name__)

NORM_PRESETS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "clip": (
        (0.48145466, 0.4578275, 0.40821073),
        (0.26862954, 0.26130258, 0.27577711),
    ),
    "imagenet": (
        (0.485, 0.456, 0.406),
        (0.229, 0.224, 0.225),
    ),
}


def resolve_image_path(images_dir: Path, image_id: str) -> Path:
    """Resolve sharded image path (`<dir>/<id[:2]>/<id>.jpg`) with flat fallback."""
    prefix = image_id[:2] if len(image_id) >= 2 else "00"
    sharded = images_dir / prefix / f"{image_id}.jpg"
    if sharded.exists():
        return sharded
    return images_dir / f"{image_id}.jpg"


def build_transforms(
    image_size: int = 224,
    is_train: bool = True,
    norm_preset: str = "clip",
) -> A.Compose:
    """Create Albumentations transform pipeline tailored for visual geolocalization.

    Avoids vertical flips and horizontal flips (to preserve driving-side and text cues).
    """
    if norm_preset not in NORM_PRESETS:
        raise ValueError(f"Unknown norm_preset '{norm_preset}'. Choose from {list(NORM_PRESETS)}.")

    mean, std = NORM_PRESETS[norm_preset]

    if is_train:
        return A.Compose(
            [
                A.RandomResizedCrop(
                    size=(image_size, image_size),
                    scale=(0.75, 1.0),
                    ratio=(0.9, 1.1),
                ),
                A.ColorJitter(
                    brightness=0.15,
                    contrast=0.15,
                    saturation=0.15,
                    hue=0.03,
                    p=0.5,
                ),
                A.Normalize(mean=mean, std=std),
                ToTensorV2(),
            ]
        )

    return A.Compose(
        [
            A.Resize(height=image_size, width=image_size),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ]
    )


class GeoDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset reading OSV-5M images and H3 cell labels from Parquet."""

    def __init__(
        self,
        parquet_path: str | Path,
        images_dir: str | Path,
        transform: A.Compose | None = None,
        filter_missing: bool = True,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.transform = transform

        df = pl.read_parquet(
            parquet_path,
            columns=["id", "cell_id", "latitude", "longitude"],
        )

        ids = [str(x) for x in df["id"].to_list()]
        cell_ids = df["cell_id"].to_numpy()
        lats = df["latitude"].to_numpy()
        lons = df["longitude"].to_numpy()

        paths = [resolve_image_path(self.images_dir, img_id) for img_id in ids]

        if filter_missing:
            keep = [i for i, p in enumerate(paths) if p.exists()]
            dropped = len(ids) - len(keep)
            if dropped > 0:
                logger.warning(
                    "Filtered out %d missing images out of %d from %s.",
                    dropped,
                    len(ids),
                    parquet_path,
                )
            self.ids = [ids[i] for i in keep]
            self.paths = [paths[i] for i in keep]
            self.cell_ids = cell_ids[keep].astype(np.int64)
            self.lats = lats[keep].astype(np.float64)
            self.lons = lons[keep].astype(np.float64)
        else:
            self.ids = ids
            self.paths = paths
            self.cell_ids = cell_ids.astype(np.int64)
            self.lats = lats.astype(np.float64)
            self.lons = lons.astype(np.float64)

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        n = len(self.ids)
        for offset in range(min(10, n)):
            cur_idx = (idx + offset) % n
            try:
                with Image.open(self.paths[cur_idx]) as img:
                    image_np = np.asarray(img.convert("RGB"))
                break
            except (OSError, ValueError) as exc:
                logger.warning("Skipping corrupted image %s: %s", self.paths[cur_idx], exc)
        else:
            raise RuntimeError(f"Failed to load a valid image starting at index {idx}.")

        if self.transform is not None:
            image_tensor = self.transform(image=image_np)["image"]
        else:
            image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).float() / 255.0

        return {
            "image": image_tensor,
            "cell_id": torch.tensor(self.cell_ids[cur_idx], dtype=torch.long),
            "latitude": torch.tensor(self.lats[cur_idx], dtype=torch.float64),
            "longitude": torch.tensor(self.lons[cur_idx], dtype=torch.float64),
            "id": self.ids[cur_idx],
        }
