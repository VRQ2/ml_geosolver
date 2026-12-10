"""Geolocalization evaluation metrics and explainability helpers."""

from geosolver.evaluation.explainability import (
    compute_vit_attention_rollout,
    overlay_attention_heatmap,
)
from geosolver.evaluation.metrics import (
    compute_geoloc_metrics,
    geoguessr_score,
    haversine_distance_km,
)

__all__ = [
    "compute_geoloc_metrics",
    "compute_vit_attention_rollout",
    "geoguessr_score",
    "haversine_distance_km",
    "overlay_attention_heatmap",
]
