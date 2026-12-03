"""Integration test for OSV-5M metadata filtering, sequence-grouped split, and H3 output."""

from pathlib import Path

import numpy as np
import polars as pl

from geosolver.config import (
    BoundingBox,
    DataConfig,
    DatasetPathsConfig,
    H3Config,
    RegionFilterConfig,
    SplitConfig,
)
from geosolver.data.osv5m_pipeline import run_data_pipeline


def _make_synthetic_csv(path: Path, n_sequences: int, per_seq: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    rows = []
    idx = 0
    for seq_id in range(n_sequences):
        base_lat = 52.0 if seq_id % 2 == 0 else 50.0
        base_lon = 21.0 if seq_id % 2 == 0 else 19.9
        for _ in range(per_seq):
            rows.append(
                {
                    "id": f"img_{seed}_{idx}",
                    "latitude": float(base_lat + rng.normal(0.0, 0.01)),
                    "longitude": float(base_lon + rng.normal(0.0, 0.01)),
                    "country": "PL",
                    "sequence": f"seq_{seq_id}",
                }
            )
            idx += 1

    # Add non-European row that should be filtered out
    rows.append(
        {
            "id": f"img_{seed}_us",
            "latitude": 40.7128,
            "longitude": -74.0060,
            "country": "US",
            "sequence": "seq_us",
        }
    )
    pl.DataFrame(rows).write_csv(path)


def test_pipeline_no_sequence_leakage(tmp_path: Path) -> None:
    train_csv = tmp_path / "train.csv"
    test_csv = tmp_path / "test.csv"
    processed_dir = tmp_path / "processed"

    _make_synthetic_csv(train_csv, n_sequences=12, per_seq=10, seed=1)
    _make_synthetic_csv(test_csv, n_sequences=4, per_seq=5, seed=2)

    cfg = DataConfig(
        run_name="test_pl",
        dataset=DatasetPathsConfig(raw_dir=tmp_path, processed_dir=processed_dir),
        region_filter=RegionFilterConfig(
            countries=["PL", "DE"],
            bbox=BoundingBox(min_lat=48.0, max_lat=56.0, min_lon=14.0, max_lon=25.0),
        ),
        split=SplitConfig(max_train_samples=None, max_test_samples=None, val_ratio=0.25, seed=42),
        h3=H3Config(
            min_resolution=3,
            max_resolution=5,
            min_samples_per_cell=5,
            max_samples_per_cell=40,
            drop_underpopulated_train=True,
        ),
    )

    stats = run_data_pipeline(cfg, train_csv_override=train_csv, test_csv_override=test_csv)

    train_out = pl.read_parquet(processed_dir / "train.parquet")
    val_out = pl.read_parquet(processed_dir / "val.parquet")
    test_out = pl.read_parquet(processed_dir / "test.parquet")

    # Non-PL rows must be filtered out
    assert all(c == "PL" for c in train_out["country"].to_list())
    assert all(c == "PL" for c in test_out["country"].to_list())

    # Zero sequence leakage between train and val
    train_seqs = set(train_out["sequence"].to_list())
    val_seqs = set(val_out["sequence"].to_list())
    assert train_seqs.isdisjoint(val_seqs)

    assert stats["num_cells"] >= 1
    assert (processed_dir / "cell_mapping.json").exists()
    assert (processed_dir / "stats.json").exists()
