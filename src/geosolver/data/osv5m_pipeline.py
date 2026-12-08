"""OSV-5M metadata download, regional filtering, leakage-free splitting, and H3 assignment."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from huggingface_hub import hf_hub_download
from sklearn.model_selection import GroupShuffleSplit

from geosolver.config import DataConfig, RegionFilterConfig
from geosolver.data.h3_cells import AdaptiveH3Partitioner

logger = logging.getLogger(__name__)


def download_osv5m_metadata(
    repo_id: str,
    raw_dir: str | Path,
    filenames: tuple[str, ...] = ("train.csv", "test.csv"),
) -> dict[str, Path]:
    """Download OSV-5M CSV metadata files from Hugging Face Hub without fetching images."""
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)

    downloaded: dict[str, Path] = {}
    for fname in filenames:
        logger.info("Fetching %s from %s...", fname, repo_id)
        local_file = hf_hub_download(
            repo_id=repo_id,
            filename=fname,
            repo_type="dataset",
            local_dir=str(raw_path),
        )
        downloaded[fname] = Path(local_file)
    return downloaded


def filter_region_lazy(lf: pl.LazyFrame, region: RegionFilterConfig) -> pl.LazyFrame:
    """Filter OSV-5M LazyFrame by country ISO codes, bounding box, and valid coordinates."""
    lf = lf.filter(
        pl.col("latitude").is_not_null()
        & pl.col("longitude").is_not_null()
        & pl.col("latitude").is_between(-90.0, 90.0)
        & pl.col("longitude").is_between(-180.0, 180.0)
    )

    if region.countries:
        lf = lf.filter(
            pl.col("country").cast(pl.Utf8).str.to_uppercase().is_in(region.countries)
        )

    if region.bbox is not None:
        lf = lf.filter(
            pl.col("latitude").is_between(region.bbox.min_lat, region.bbox.max_lat)
            & pl.col("longitude").is_between(region.bbox.min_lon, region.bbox.max_lon)
        )

    return lf


def subsample_by_group(
    df: pl.DataFrame,
    max_samples: int | None,
    group_col: str,
    seed: int,
) -> pl.DataFrame:
    """Subsample rows while keeping entire sequence groups intact to avoid fragmentation."""
    if max_samples is None or len(df) <= max_samples:
        return df

    if group_col not in df.columns:
        return df.sample(n=max_samples, seed=seed, shuffle=True)

    # Sort groups before shuffling so Polars' parallel group_by order is 100% deterministic
    group_counts = (
        df.group_by(group_col)
        .len()
        .sort(group_col)
        .sample(fraction=1.0, shuffle=True, seed=seed)
        .with_columns(pl.col("len").cum_sum().alias("cum_len"))
    )
    selected_groups = group_counts.filter(
        (pl.col("cum_len") <= max_samples) | (pl.col("cum_len") == pl.col("len"))
    ).select(group_col)

    return df.join(selected_groups, on=group_col, how="inner")


def split_train_val_grouped(
    df: pl.DataFrame,
    val_ratio: float,
    group_col: str,
    seed: int,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split DataFrame into train and val with zero group (sequence) overlap."""
    if len(df) < 2:
        raise ValueError("Need at least 2 samples to split into train and val.")

    if group_col in df.columns:
        groups = df[group_col].fill_null("__missing__").to_numpy()
    else:
        logger.warning("Group column '%s' not found; falling back to row-level split.", group_col)
        groups = np.arange(len(df))

    unique_groups = np.unique(groups)
    if len(unique_groups) < 2:
        raise ValueError(f"Need at least 2 unique '{group_col}' groups for grouped split.")

    splitter = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    train_idx, val_idx = next(splitter.split(np.zeros(len(df)), groups=groups))

    return df[train_idx.tolist()], df[val_idx.tolist()]


def _attach_cell_assignments(
    df: pl.DataFrame,
    partitioner: AdaptiveH3Partitioner,
    fallback_nearest: bool,
) -> pl.DataFrame:
    lats = df["latitude"].to_numpy()
    lons = df["longitude"].to_numpy()
    cell_ids, exact_match = partitioner.transform(lats, lons, fallback_nearest=fallback_nearest)

    out = df.with_columns(
        [
            pl.Series("cell_id", cell_ids),
            pl.Series("h3_exact_match", exact_match),
        ]
    )
    if not fallback_nearest:
        out = out.filter(pl.col("cell_id") >= 0)

    c_lats, c_lons = partitioner.get_coordinates(out["cell_id"].to_numpy())
    return out.with_columns(
        [
            pl.Series("cell_lat", c_lats),
            pl.Series("cell_lon", c_lons),
        ]
    )


def run_data_pipeline(
    cfg: DataConfig,
    train_csv_override: Path | None = None,
    test_csv_override: Path | None = None,
) -> dict[str, Any]:
    """Execute the full metadata preparation pipeline and return summary statistics."""
    if train_csv_override and test_csv_override:
        train_csv = train_csv_override
        test_csv = test_csv_override
    else:
        paths = download_osv5m_metadata(
            repo_id=cfg.dataset.repo_id,
            raw_dir=cfg.dataset.raw_dir,
            filenames=(cfg.dataset.train_filename, cfg.dataset.test_filename),
        )
        train_csv = paths[cfg.dataset.train_filename]
        test_csv = paths[cfg.dataset.test_filename]

    logger.info("Scanning and filtering OSV-5M train metadata: %s", train_csv)
    train_full_df = filter_region_lazy(
        pl.scan_csv(train_csv, ignore_errors=True), cfg.region_filter
    ).collect()

    logger.info("Scanning and filtering OSV-5M test metadata: %s", test_csv)
    test_df = filter_region_lazy(
        pl.scan_csv(test_csv, ignore_errors=True), cfg.region_filter
    ).collect()

    train_full_df = subsample_by_group(
        train_full_df,
        max_samples=cfg.split.max_train_samples,
        group_col=cfg.split.group_column,
        seed=cfg.split.seed,
    )
    test_df = subsample_by_group(
        test_df,
        max_samples=cfg.split.max_test_samples,
        group_col=cfg.split.group_column,
        seed=cfg.split.seed,
    )

    train_df, val_df = split_train_val_grouped(
        train_full_df,
        val_ratio=cfg.split.val_ratio,
        group_col=cfg.split.group_column,
        seed=cfg.split.seed,
    )

    # Fit adaptive H3 cells strictly on train split to prevent data leakage
    partitioner = AdaptiveH3Partitioner(
        min_resolution=cfg.h3.min_resolution,
        max_resolution=cfg.h3.max_resolution,
        min_samples_per_cell=cfg.h3.min_samples_per_cell,
        max_samples_per_cell=cfg.h3.max_samples_per_cell,
        drop_underpopulated_train=cfg.h3.drop_underpopulated_train,
    )
    partitioner.fit(train_df["latitude"].to_numpy(), train_df["longitude"].to_numpy())

    train_out = _attach_cell_assignments(
        train_df, partitioner, fallback_nearest=not cfg.h3.drop_underpopulated_train
    )
    val_out = _attach_cell_assignments(val_df, partitioner, fallback_nearest=True)
    test_out = _attach_cell_assignments(test_df, partitioner, fallback_nearest=True)

    out_dir = Path(cfg.dataset.processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_out.write_parquet(out_dir / "train.parquet")
    val_out.write_parquet(out_dir / "val.parquet")
    test_out.write_parquet(out_dir / "test.parquet")
    partitioner.save(out_dir)

    cell_counts = partitioner.to_dataframe()["train_count"].to_numpy()
    stats: dict[str, Any] = {
        "run_name": cfg.run_name,
        "num_train": len(train_out),
        "num_val": len(val_out),
        "num_test": len(test_out),
        "num_cells": partitioner.num_cells,
        "cell_count_min": int(cell_counts.min()),
        "cell_count_median": float(np.median(cell_counts)),
        "cell_count_max": int(cell_counts.max()),
        "val_exact_h3_coverage": float(val_out["h3_exact_match"].mean()),
        "test_exact_h3_coverage": float(test_out["h3_exact_match"].mean()),
    }
    with (out_dir / "stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    logger.info("Pipeline complete. Output saved to %s", out_dir)
    return stats
