"""Typed configuration dataclasses and YAML loaders."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DatasetPathsConfig:
    repo_id: str = "osv5m/osv5m"
    raw_dir: Path = Path("data/raw/osv5m")
    processed_dir: Path = Path("data/processed/europe_200k")
    train_filename: str = "train.csv"
    test_filename: str = "test.csv"


@dataclass(frozen=True)
class BoundingBox:
    min_lat: float
    max_lat: float
    min_lon: float
    max_lon: float


@dataclass(frozen=True)
class RegionFilterConfig:
    countries: list[str] = field(default_factory=list)
    bbox: BoundingBox | None = None


@dataclass(frozen=True)
class SplitConfig:
    max_train_samples: int | None = 200_000
    max_test_samples: int | None = 25_000
    val_ratio: float = 0.1
    group_column: str = "sequence"
    seed: int = 42


@dataclass(frozen=True)
class H3Config:
    min_resolution: int = 2
    max_resolution: int = 6
    min_samples_per_cell: int = 30
    max_samples_per_cell: int = 500
    drop_underpopulated_train: bool = True


@dataclass(frozen=True)
class DataConfig:
    run_name: str
    dataset: DatasetPathsConfig
    region_filter: RegionFilterConfig
    split: SplitConfig
    h3: H3Config


def load_data_config(path: str | Path) -> DataConfig:
    """Load and validate a data pipeline YAML configuration file."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)

    ds_raw = raw.get("dataset", {})
    dataset = DatasetPathsConfig(
        repo_id=ds_raw.get("repo_id", "osv5m/osv5m"),
        raw_dir=Path(ds_raw.get("raw_dir", "data/raw/osv5m")),
        processed_dir=Path(ds_raw.get("processed_dir", "data/processed/default")),
        train_filename=ds_raw.get("train_filename", "train.csv"),
        test_filename=ds_raw.get("test_filename", "test.csv"),
    )

    rf_raw = raw.get("region_filter", {})
    bbox_raw = rf_raw.get("bbox")
    bbox = BoundingBox(**bbox_raw) if bbox_raw else None
    region_filter = RegionFilterConfig(
        countries=[c.upper() for c in rf_raw.get("countries", [])],
        bbox=bbox,
    )

    sp_raw = raw.get("split", {})
    split = SplitConfig(
        max_train_samples=sp_raw.get("max_train_samples"),
        max_test_samples=sp_raw.get("max_test_samples"),
        val_ratio=float(sp_raw.get("val_ratio", 0.1)),
        group_column=sp_raw.get("group_column", "sequence"),
        seed=int(sp_raw.get("seed", 42)),
    )

    h3_raw = raw.get("h3", {})
    h3_cfg = H3Config(
        min_resolution=int(h3_raw.get("min_resolution", 2)),
        max_resolution=int(h3_raw.get("max_resolution", 6)),
        min_samples_per_cell=int(h3_raw.get("min_samples_per_cell", 30)),
        max_samples_per_cell=int(h3_raw.get("max_samples_per_cell", 500)),
        drop_underpopulated_train=bool(h3_raw.get("drop_underpopulated_train", True)),
    )

    if h3_cfg.min_resolution > h3_cfg.max_resolution:
        raise ValueError("h3.min_resolution must be <= h3.max_resolution")
    if h3_cfg.min_samples_per_cell > h3_cfg.max_samples_per_cell:
        raise ValueError("h3.min_samples_per_cell must be <= h3.max_samples_per_cell")
    if not 0.0 < split.val_ratio < 1.0:
        raise ValueError("split.val_ratio must be in (0, 1)")

    return DataConfig(
        run_name=raw.get("run_name", "default"),
        dataset=dataset,
        region_filter=region_filter,
        split=split,
        h3=h3_cfg,
    )
