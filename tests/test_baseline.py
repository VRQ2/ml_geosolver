"""Unit tests for Linear Probe and Cosine k-NN baselines."""

from pathlib import Path

import numpy as np
import torch

from geosolver.models.baseline import (
    decode_cell_predictions,
    evaluate_knn_retrieval,
    train_linear_probe,
)


def test_linear_probe_and_knn_on_synthetic_clusters(tmp_path: Path) -> None:
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    # 2 well-separated clusters in embedding space -> 2 cells
    n_per_cell = 40
    dim = 16
    c0 = torch.randn(n_per_cell, dim) * 0.1 + torch.tensor([3.0] + [0.0] * (dim - 1))
    c1 = torch.randn(n_per_cell, dim) * 0.1 + torch.tensor([0.0, 3.0] + [0.0] * (dim - 2))
    train_emb = torch.cat([c0, c1], dim=0)
    train_labels = torch.cat(
        [torch.zeros(n_per_cell, dtype=torch.long), torch.ones(n_per_cell, dtype=torch.long)]
    )

    cell_lats = np.array([52.23, 50.06], dtype=np.float64)
    cell_lons = np.array([21.01, 19.94], dtype=np.float64)
    train_lats = np.where(train_labels.numpy() == 0, 52.23, 50.06) + rng.normal(0, 0.005, 80)
    train_lons = np.where(train_labels.numpy() == 0, 21.01, 19.94) + rng.normal(0, 0.005, 80)

    val_emb = torch.cat(
        [
            torch.randn(10, dim) * 0.1 + torch.tensor([3.0] + [0.0] * (dim - 1)),
            torch.randn(10, dim) * 0.1 + torch.tensor([0.0, 3.0] + [0.0] * (dim - 2)),
        ],
        dim=0,
    )
    val_lats = np.array([52.23] * 10 + [50.06] * 10, dtype=np.float64)
    val_lons = np.array([21.01] * 10 + [19.94] * 10, dtype=np.float64)

    ckpt_path = tmp_path / "probe.pt"
    model, probe_metrics = train_linear_probe(
        train_emb=train_emb,
        train_labels=train_labels,
        val_emb=val_emb,
        val_lats=val_lats,
        val_lons=val_lons,
        cell_lats=cell_lats,
        cell_lons=cell_lons,
        epochs=20,
        batch_size=16,
        lr=1e-2,
        top_k=1,
        checkpoint_path=ckpt_path,
    )
    assert ckpt_path.exists()
    assert probe_metrics["acc_1km"] == 1.0

    with torch.inference_mode():
        logits = model(val_emb)
        pred_lats, pred_lons = decode_cell_predictions(logits, cell_lats, cell_lons, top_k=2)
    assert pred_lats.shape == (20,)
    assert pred_lons.shape == (20,)

    knn_metrics = evaluate_knn_retrieval(
        train_emb=train_emb,
        train_lats=train_lats,
        train_lons=train_lons,
        query_emb=val_emb,
        query_lats=val_lats,
        query_lons=val_lons,
        top_k=5,
    )
    assert knn_metrics["acc_25km"] == 1.0
