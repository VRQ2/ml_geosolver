"""Unit tests for GeoDataset and Albumentations transforms."""

from pathlib import Path

import numpy as np
import polars as pl
import torch
from PIL import Image

from geosolver.data.dataset import GeoDataset, build_transforms


def test_geodataset_reads_sharded_images_and_filters_missing(tmp_path: Path) -> None:
    images_dir = tmp_path / "images"
    (images_dir / "ab").mkdir(parents=True)
    img_path = images_dir / "ab" / "ab001.jpg"
    Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8)).save(img_path)

    parquet_path = tmp_path / "train.parquet"
    pl.DataFrame(
        {
            "id": ["ab001", "zz999"],
            "cell_id": [3, 7],
            "latitude": [52.23, 50.06],
            "longitude": [21.01, 19.94],
        }
    ).write_parquet(parquet_path)

    transform = build_transforms(image_size=224, is_train=False, norm_preset="clip")
    ds = GeoDataset(
        parquet_path=parquet_path,
        images_dir=images_dir,
        transform=transform,
        filter_missing=True,
    )

    assert len(ds) == 1
    sample = ds[0]
    assert sample["image"].shape == (3, 224, 224)
    assert sample["image"].dtype == torch.float32
    assert sample["cell_id"].item() == 3
    assert sample["id"] == "ab001"
