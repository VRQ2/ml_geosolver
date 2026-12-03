"""Unit tests for geolocalization evaluation metrics."""

import numpy as np
import pytest

from geosolver.evaluation.metrics import (
    compute_geoloc_metrics,
    geoguessr_score,
    haversine_distance_km,
)


def test_haversine_identical_and_known_distance() -> None:
    d_zero = haversine_distance_km(
        np.array([52.2297]), np.array([21.0122]), np.array([52.2297]), np.array([21.0122])
    )
    assert d_zero[0] == pytest.approx(0.0, abs=1e-9)

    # Warsaw to Krakow ~ 252 km
    d_wk = haversine_distance_km(
        np.array([52.2297]), np.array([21.0122]), np.array([50.0647]), np.array([19.9450])
    )
    assert 245.0 < d_wk[0] < 260.0


def test_geoguessr_score_and_suite() -> None:
    scores = geoguessr_score(np.array([0.0, 2000.0]))
    assert scores[0] == pytest.approx(5000.0)
    assert scores[1] == pytest.approx(5000.0 * np.exp(-1.0))

    metrics = compute_geoloc_metrics(
        np.array([52.2297, 50.0647]),
        np.array([21.0122, 19.9450]),
        np.array([52.2297, 50.0647]),
        np.array([21.0122, 19.9450]),
    )
    assert metrics["median_error_km"] == pytest.approx(0.0)
    assert metrics["acc_1km"] == pytest.approx(1.0)
    assert metrics["geoguessr_score_mean"] == pytest.approx(5000.0)
