"""Unit tests for AdaptiveH3Partitioner."""

from pathlib import Path

import numpy as np
import pytest

from geosolver.data.h3_cells import AdaptiveH3Partitioner


def test_adaptive_h3_subdivision_and_persistence(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)

    # Dense urban cluster (Warsaw) -> should subdivide to finer H3 resolution
    warsaw_lats = 52.2297 + rng.normal(0.0, 0.02, size=120)
    warsaw_lons = 21.0122 + rng.normal(0.0, 0.02, size=120)

    # Moderate cluster (Krakow) -> should stay at coarser resolution
    krakow_lats = 50.0647 + rng.normal(0.0, 0.01, size=25)
    krakow_lons = 19.9450 + rng.normal(0.0, 0.01, size=25)

    # Sparse outliers (3 points) -> should be dropped when drop_underpopulated_train=True
    outlier_lats = np.array([54.35, 54.36, 54.37])
    outlier_lons = np.array([18.64, 18.65, 18.66])

    lats = np.concatenate([warsaw_lats, krakow_lats, outlier_lats])
    lons = np.concatenate([warsaw_lons, krakow_lons, outlier_lons])

    partitioner = AdaptiveH3Partitioner(
        min_resolution=3,
        max_resolution=6,
        min_samples_per_cell=10,
        max_samples_per_cell=40,
        drop_underpopulated_train=True,
    )
    partitioner.fit(lats, lons)

    assert partitioner.num_cells >= 2
    assert all(c.train_count >= 10 for c in partitioner.cells)
    assert any(c.resolution > 3 for c in partitioner.cells)

    # Test save/load roundtrip
    partitioner.save(tmp_path)
    assert (tmp_path / "cells.parquet").exists()
    assert (tmp_path / "cell_mapping.json").exists()

    loaded = AdaptiveH3Partitioner.load(tmp_path)
    assert loaded.num_cells == partitioner.num_cells

    # Test transform with fallback_nearest=True on unseen outlier
    cids, exact = loaded.transform(np.array([52.23, 54.35]), np.array([21.01, 18.64]))
    assert cids.shape == (2,)
    assert exact[0] is np.True_
    assert exact[1] is np.False_
    assert cids[1] >= 0

    pred_lats, pred_lons = loaded.get_coordinates(cids)
    assert pred_lats.shape == (2,)
    assert pred_lons.shape == (2,)


def test_invalid_h3_config_raises() -> None:
    with pytest.raises(ValueError):
        AdaptiveH3Partitioner(min_resolution=5, max_resolution=3)
    with pytest.raises(ValueError):
        AdaptiveH3Partitioner(min_samples_per_cell=100, max_samples_per_cell=50)
