"""Unit tests for ViT Attention Rollout explainability."""

import numpy as np
import torch

from geosolver.evaluation.explainability import (
    compute_vit_attention_rollout,
    overlay_attention_heatmap,
)


def test_attention_rollout_and_overlay() -> None:
    # 2 layers, 4 heads, 1 CLS + 16 patches (4x4 grid)
    attns = tuple(torch.softmax(torch.randn(1, 4, 17, 17), dim=-1) for _ in range(2))
    heatmap = compute_vit_attention_rollout(attns)

    assert heatmap.shape == (4, 4)
    assert float(heatmap.min()) >= 0.0
    assert float(heatmap.max()) <= 1.0

    img = np.full((64, 64, 3), 120, dtype=np.uint8)
    vis = overlay_attention_heatmap(img, heatmap, alpha=0.45, side_by_side=True)
    assert vis.shape == (64, 128, 3)
    assert vis.dtype == np.uint8
