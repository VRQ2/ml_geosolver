"""Standard geolocalization metrics: Haversine, Threshold Accuracy, GeoGuessr Score."""

from __future__ import annotations

import numpy as np

EARTH_RADIUS_KM = 6371.0088
DEFAULT_THRESHOLDS_KM = (1.0, 25.0, 200.0, 750.0)


def haversine_distance_km(
    lat_true: np.ndarray,
    lon_true: np.ndarray,
    lat_pred: np.ndarray,
    lon_pred: np.ndarray,
) -> np.ndarray:
    """Compute vectorized great-circle Haversine distance in kilometers."""
    lat1 = np.radians(np.asarray(lat_true, dtype=np.float64))
    lon1 = np.radians(np.asarray(lon_true, dtype=np.float64))
    lat2 = np.radians(np.asarray(lat_pred, dtype=np.float64))
    lon2 = np.radians(np.asarray(lon_pred, dtype=np.float64))

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return EARTH_RADIUS_KM * c


def geoguessr_score(distances_km: np.ndarray) -> np.ndarray:
    """Compute GeoGuessr score: 5000 * exp(-d / 2000)."""
    d = np.asarray(distances_km, dtype=np.float64)
    return 5000.0 * np.exp(-d / 2000.0)


def compute_geoloc_metrics(
    lat_true: np.ndarray,
    lon_true: np.ndarray,
    lat_pred: np.ndarray,
    lon_pred: np.ndarray,
    thresholds_km: tuple[float, ...] = DEFAULT_THRESHOLDS_KM,
) -> dict[str, float]:
    """Compute full suite of geolocalization evaluation metrics."""
    distances = haversine_distance_km(lat_true, lon_true, lat_pred, lon_pred)
    scores = geoguessr_score(distances)

    metrics: dict[str, float] = {
        "median_error_km": float(np.median(distances)),
        "mean_error_km": float(np.mean(distances)),
        "geoguessr_score_mean": float(np.mean(scores)),
        "geoguessr_score_median": float(np.median(scores)),
    }
    for thr in thresholds_km:
        key = f"acc_{int(thr) if thr.is_integer() else thr}km"
        metrics[key] = float(np.mean(distances <= thr))
    return metrics
