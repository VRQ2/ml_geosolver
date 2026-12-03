"""Adaptive H3 geocell partitioning and cell_id <-> (lat, lon) mapping."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import h3
import numpy as np
import polars as pl

from geosolver.evaluation.metrics import haversine_distance_km


@dataclass(frozen=True)
class CellRecord:
    """Metadata for a single H3 geocell."""

    cell_id: int
    h3_index: str
    resolution: int
    centroid_lat: float
    centroid_lon: float
    mean_lat: float
    mean_lon: float
    train_count: int


class AdaptiveH3Partitioner:
    """Builds balanced H3 geocells via top-down coarse-to-fine subdivision.

    Starts at `min_resolution` and recursively subdivides any cell containing
    more than `max_samples_per_cell` training points up to `max_resolution`.
    """

    def __init__(
        self,
        min_resolution: int = 2,
        max_resolution: int = 6,
        min_samples_per_cell: int = 30,
        max_samples_per_cell: int = 500,
        drop_underpopulated_train: bool = True,
    ) -> None:
        if min_resolution > max_resolution:
            raise ValueError("min_resolution must be <= max_resolution")
        if min_samples_per_cell > max_samples_per_cell:
            raise ValueError("min_samples_per_cell must be <= max_samples_per_cell")

        self.min_resolution = min_resolution
        self.max_resolution = max_resolution
        self.min_samples_per_cell = min_samples_per_cell
        self.max_samples_per_cell = max_samples_per_cell
        self.drop_underpopulated_train = drop_underpopulated_train

        self.cells: list[CellRecord] = []
        self.h3_to_id: dict[str, int] = {}
        self._centroid_lats: np.ndarray = np.empty(0, dtype=np.float64)
        self._centroid_lons: np.ndarray = np.empty(0, dtype=np.float64)
        self._mean_lats: np.ndarray = np.empty(0, dtype=np.float64)
        self._mean_lons: np.ndarray = np.empty(0, dtype=np.float64)

    @property
    def num_cells(self) -> int:
        return len(self.cells)

    def fit(self, latitudes: np.ndarray, longitudes: np.ndarray) -> AdaptiveH3Partitioner:
        """Fit adaptive H3 geocells on training coordinates."""
        lats = np.asarray(latitudes, dtype=np.float64)
        lons = np.asarray(longitudes, dtype=np.float64)
        if lats.shape != lons.shape or lats.ndim != 1 or len(lats) == 0:
            raise ValueError("latitudes and longitudes must be non-empty 1D arrays of equal length")

        max_cells = [
            h3.latlng_to_cell(float(lat), float(lon), self.max_resolution)
            for lat, lon in zip(lats, lons, strict=True)
        ]

        if self.min_resolution == self.max_resolution:
            assigned = list(max_cells)
        else:
            assigned = [h3.cell_to_parent(c, self.min_resolution) for c in max_cells]

        for res in range(self.min_resolution, self.max_resolution):
            counts = Counter(assigned)
            overpopulated = {
                cell for cell, cnt in counts.items()
                if cnt > self.max_samples_per_cell and h3.get_resolution(cell) == res
            }
            if not overpopulated:
                break

            next_res = res + 1
            for idx, cell in enumerate(assigned):
                if cell in overpopulated:
                    assigned[idx] = (
                        max_cells[idx]
                        if next_res == self.max_resolution
                        else h3.cell_to_parent(max_cells[idx], next_res)
                    )

        final_counts = Counter(assigned)
        if self.drop_underpopulated_train:
            valid_h3 = sorted(
                cell for cell, cnt in final_counts.items() if cnt >= self.min_samples_per_cell
            )
        else:
            valid_h3 = sorted(final_counts.keys())

        if not valid_h3:
            raise ValueError(
                "No H3 cells survived filtering. Lower `min_samples_per_cell` or adjust resolution."
            )

        self.h3_to_id = {cell: idx for idx, cell in enumerate(valid_h3)}

        # Compute empirical means per cell
        sum_lat = np.zeros(len(valid_h3), dtype=np.float64)
        sum_lon = np.zeros(len(valid_h3), dtype=np.float64)
        counts_arr = np.zeros(len(valid_h3), dtype=np.int64)

        for idx, cell in enumerate(assigned):
            cid = self.h3_to_id.get(cell)
            if cid is not None:
                sum_lat[cid] += lats[idx]
                sum_lon[cid] += lons[idx]
                counts_arr[cid] += 1

        self.cells = []
        for cid, h3_idx in enumerate(valid_h3):
            c_lat, c_lon = h3.cell_to_latlng(h3_idx)
            cnt = int(counts_arr[cid])
            m_lat = float(sum_lat[cid] / cnt)
            m_lon = float(sum_lon[cid] / cnt)
            self.cells.append(
                CellRecord(
                    cell_id=cid,
                    h3_index=h3_idx,
                    resolution=int(h3.get_resolution(h3_idx)),
                    centroid_lat=float(c_lat),
                    centroid_lon=float(c_lon),
                    mean_lat=m_lat,
                    mean_lon=m_lon,
                    train_count=cnt,
                )
            )

        self._sync_coord_arrays()
        return self

    def _sync_coord_arrays(self) -> None:
        self._centroid_lats = np.array([c.centroid_lat for c in self.cells], dtype=np.float64)
        self._centroid_lons = np.array([c.centroid_lon for c in self.cells], dtype=np.float64)
        self._mean_lats = np.array([c.mean_lat for c in self.cells], dtype=np.float64)
        self._mean_lons = np.array([c.mean_lon for c in self.cells], dtype=np.float64)

    def transform(
        self,
        latitudes: np.ndarray,
        longitudes: np.ndarray,
        fallback_nearest: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Map (lat, lon) coordinates to fitted `cell_id`s.

        Returns:
            cell_ids: int64 array of shape (N,), -1 where unmatched and fallback_nearest=False.
            exact_match: bool array of shape (N,) indicating direct H3 hierarchy match.
        """
        if not self.cells:
            raise RuntimeError("Partitioner must be fitted before calling transform().")

        lats = np.asarray(latitudes, dtype=np.float64)
        lons = np.asarray(longitudes, dtype=np.float64)
        n = len(lats)
        cell_ids = np.full(n, -1, dtype=np.int64)
        exact_match = np.zeros(n, dtype=bool)

        unmatched_indices: list[int] = []
        for idx, (lat, lon) in enumerate(zip(lats, lons, strict=True)):
            c_max = h3.latlng_to_cell(float(lat), float(lon), self.max_resolution)
            matched_id: int | None = None
            for res in range(self.max_resolution, self.min_resolution - 1, -1):
                candidate = c_max if res == self.max_resolution else h3.cell_to_parent(c_max, res)
                matched_id = self.h3_to_id.get(candidate)
                if matched_id is not None:
                    break

            if matched_id is not None:
                cell_ids[idx] = matched_id
                exact_match[idx] = True
            else:
                unmatched_indices.append(idx)

        if fallback_nearest and unmatched_indices:
            u_idx = np.array(unmatched_indices, dtype=np.int64)
            u_lats = lats[u_idx][:, None]
            u_lons = lons[u_idx][:, None]
            dists = haversine_distance_km(
                u_lats,
                u_lons,
                self._centroid_lats[None, :],
                self._centroid_lons[None, :],
            )
            cell_ids[u_idx] = np.argmin(dists, axis=1)

        return cell_ids, exact_match

    def get_coordinates(
        self, cell_ids: np.ndarray, use_empirical_mean: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        """Map `cell_id` array back to (lat, lon) coordinates."""
        ids = np.asarray(cell_ids, dtype=np.int64)
        if use_empirical_mean:
            return self._mean_lats[ids], self._mean_lons[ids]
        return self._centroid_lats[ids], self._centroid_lons[ids]

    def to_dataframe(self) -> pl.DataFrame:
        """Export cell metadata as a Polars DataFrame."""
        return pl.DataFrame(
            {
                "cell_id": [c.cell_id for c in self.cells],
                "h3_index": [c.h3_index for c in self.cells],
                "resolution": [c.resolution for c in self.cells],
                "centroid_lat": [c.centroid_lat for c in self.cells],
                "centroid_lon": [c.centroid_lon for c in self.cells],
                "mean_lat": [c.mean_lat for c in self.cells],
                "mean_lon": [c.mean_lon for c in self.cells],
                "train_count": [c.train_count for c in self.cells],
            }
        )

    def save(self, output_dir: str | Path) -> None:
        """Persist cell table (Parquet) and `cell_id -> (lat, lon)` mapping (JSON)."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        self.to_dataframe().write_parquet(out / "cells.parquet")

        mapping = {
            str(c.cell_id): {
                "h3_index": c.h3_index,
                "resolution": c.resolution,
                "lat": c.centroid_lat,
                "lon": c.centroid_lon,
                "mean_lat": c.mean_lat,
                "mean_lon": c.mean_lon,
                "train_count": c.train_count,
            }
            for c in self.cells
        }
        with (out / "cell_mapping.json").open("w", encoding="utf-8") as f:
            json.dump(mapping, f, indent=2)

    @classmethod
    def load(cls, output_dir: str | Path) -> AdaptiveH3Partitioner:
        """Load a previously saved partitioner from `cells.parquet`."""
        df = pl.read_parquet(Path(output_dir) / "cells.parquet")
        resolutions = df["resolution"].to_list()
        partitioner = cls(
            min_resolution=min(resolutions),
            max_resolution=max(resolutions),
        )
        partitioner.cells = [
            CellRecord(
                cell_id=int(row["cell_id"]),
                h3_index=str(row["h3_index"]),
                resolution=int(row["resolution"]),
                centroid_lat=float(row["centroid_lat"]),
                centroid_lon=float(row["centroid_lon"]),
                mean_lat=float(row["mean_lat"]),
                mean_lon=float(row["mean_lon"]),
                train_count=int(row["train_count"]),
            )
            for row in df.iter_rows(named=True)
        ]
        partitioner.h3_to_id = {c.h3_index: c.cell_id for c in partitioner.cells}
        partitioner._sync_coord_arrays()
        return partitioner
