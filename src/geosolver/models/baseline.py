"""Baseline models: Linear Probe and Cosine/FAISS k-NN retrieval on frozen embeddings."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from geosolver.evaluation.metrics import compute_geoloc_metrics

logger = logging.getLogger(__name__)


class LinearProbeClassifier(nn.Module):
    """Linear classification head over frozen vision embeddings."""

    def __init__(self, embed_dim: int, num_cells: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(embed_dim, num_cells)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.dropout(embeddings))


def decode_cell_predictions(
    logits: torch.Tensor,
    cell_lats: np.ndarray,
    cell_lons: np.ndarray,
    top_k: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode H3 cell logits into (lat, lon) via argmax (top_k=1) or top-k weighted mean."""
    probs = F.softmax(logits, dim=-1)
    if top_k <= 1:
        best_ids = torch.argmax(probs, dim=-1).cpu().numpy()
        return cell_lats[best_ids], cell_lons[best_ids]

    k = min(top_k, probs.shape[-1])
    top_probs, top_ids = torch.topk(probs, k=k, dim=-1)
    top_probs = top_probs / top_probs.sum(dim=-1, keepdim=True)

    weights = top_probs.cpu().numpy()
    ids_np = top_ids.cpu().numpy()

    pred_lats = np.sum(weights * cell_lats[ids_np], axis=1)
    pred_lons = np.sum(weights * cell_lons[ids_np], axis=1)
    return pred_lats, pred_lons


def train_linear_probe(
    train_emb: torch.Tensor,
    train_labels: torch.Tensor,
    val_emb: torch.Tensor,
    val_lats: np.ndarray,
    val_lons: np.ndarray,
    cell_lats: np.ndarray,
    cell_lons: np.ndarray,
    epochs: int = 15,
    batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    top_k: int = 1,
    device: str | torch.device = "cpu",
    checkpoint_path: Path | None = None,
) -> tuple[LinearProbeClassifier, dict[str, float]]:
    """Train a Linear Probe on cached embeddings and return best validation metrics."""
    dev = torch.device(device)
    num_cells = len(cell_lats)
    model = LinearProbeClassifier(embed_dim=train_emb.shape[1], num_cells=num_cells).to(dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(
        TensorDataset(train_emb.float(), train_labels.long()),
        batch_size=batch_size,
        shuffle=True,
    )

    best_score = -1.0
    best_metrics: dict[str, float] = {}
    best_state: dict[str, Any] | None = None
    val_emb_dev = val_emb.float().to(dev)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(dev)
            y_batch = y_batch.to(dev)
            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(y_batch)

        model.eval()
        with torch.inference_mode():
            val_logits = model(val_emb_dev)
            pred_lats, pred_lons = decode_cell_predictions(
                val_logits, cell_lats, cell_lons, top_k=top_k
            )
        metrics = compute_geoloc_metrics(val_lats, val_lons, pred_lats, pred_lons)
        metrics["train_loss"] = total_loss / len(train_emb)

        if metrics["geoguessr_score_mean"] > best_score:
            best_score = metrics["geoguessr_score_mean"]
            best_metrics = dict(metrics)
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        logger.info(
            "Epoch %02d/%02d | loss=%.4f | median_km=%.1f | score=%.1f | acc@25km=%.3f",
            epoch,
            epochs,
            metrics["train_loss"],
            metrics["median_error_km"],
            metrics["geoguessr_score_mean"],
            metrics["acc_25km"],
        )

    if best_state is not None:
        model.load_state_dict(best_state)
        if checkpoint_path is not None:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(best_state, checkpoint_path)

    return model, best_metrics


def evaluate_knn_retrieval(
    train_emb: torch.Tensor,
    train_lats: np.ndarray,
    train_lons: np.ndarray,
    query_emb: torch.Tensor,
    query_lats: np.ndarray,
    query_lons: np.ndarray,
    top_k: int = 10,
    chunk_size: int = 1024,
    temperature: float = 0.05,
    device: str | torch.device = "cpu",
) -> dict[str, float]:
    """Evaluate cosine-similarity k-NN geolocalization over L2-normalized embeddings."""
    dev = torch.device(device)
    gallery = F.normalize(train_emb.float(), p=2, dim=-1).to(dev)
    queries = F.normalize(query_emb.float(), p=2, dim=-1)

    k = min(top_k, len(gallery))
    pred_lats_list: list[np.ndarray] = []
    pred_lons_list: list[np.ndarray] = []

    with torch.inference_mode():
        for start in range(0, len(queries), chunk_size):
            q_chunk = queries[start : start + chunk_size].to(dev)
            sims = q_chunk @ gallery.T
            top_sims, top_idx = torch.topk(sims, k=k, dim=-1)
            weights = F.softmax(top_sims / temperature, dim=-1).cpu().numpy()
            idx_np = top_idx.cpu().numpy()

            pred_lats_list.append(np.sum(weights * train_lats[idx_np], axis=1))
            pred_lons_list.append(np.sum(weights * train_lons[idx_np], axis=1))

    pred_lats = np.concatenate(pred_lats_list, axis=0)
    pred_lons = np.concatenate(pred_lons_list, axis=0)
    return compute_geoloc_metrics(query_lats, query_lons, pred_lats, pred_lons)
