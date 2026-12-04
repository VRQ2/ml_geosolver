"""Unit tests for ViTGeocellModel (with LoRA) and training utilities."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPVisionConfig, CLIPVisionModel

from geosolver.models.vit_geocell import ViTGeocellModel
from geosolver.training.trainer import build_cosine_warmup_scheduler, train_geocell_model


class _DummyGeoDataset(Dataset):
    def __init__(self, n: int = 8, num_cells: int = 4) -> None:
        self.images = torch.randn(n, 3, 32, 32)
        self.cell_ids = torch.arange(n) % num_cells
        self.lats = np.full(n, 52.0, dtype=np.float64)
        self.lons = np.full(n, 21.0, dtype=np.float64)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> dict:
        return {
            "image": self.images[idx],
            "cell_id": self.cell_ids[idx],
            "latitude": torch.tensor(self.lats[idx], dtype=torch.float64),
            "longitude": torch.tensor(self.lons[idx], dtype=torch.float64),
        }


def test_vit_geocell_lora_and_training_step(tmp_path: Path) -> None:
    tiny_cfg = CLIPVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        image_size=32,
        patch_size=16,
    )
    backbone = CLIPVisionModel(tiny_cfg)
    model = ViTGeocellModel(
        model_name="openai/clip-vit-tiny-test",
        num_cells=4,
        use_lora=True,
        lora_r=4,
        lora_alpha=8,
        backbone_override=backbone,
    )

    trainable, total = model.count_parameters()
    assert 0 < trainable < total

    train_loader = DataLoader(_DummyGeoDataset(n=8, num_cells=4), batch_size=4, shuffle=True)
    val_loader = DataLoader(_DummyGeoDataset(n=4, num_cells=4), batch_size=4, shuffle=False)
    cell_lats = np.array([52.0, 52.1, 50.0, 50.1], dtype=np.float64)
    cell_lons = np.array([21.0, 21.1, 19.9, 20.0], dtype=np.float64)

    best_metrics = train_geocell_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        cell_lats=cell_lats,
        cell_lons=cell_lons,
        output_dir=tmp_path,
        epochs=1,
        lr=1e-3,
        mixed_precision="fp32",
        top_k=2,
        device="cpu",
    )

    assert (tmp_path / "best_model.pt").exists()
    assert (tmp_path / "metrics_history.json").exists()
    assert "geoguessr_score_mean" in best_metrics


def test_cosine_warmup_scheduler() -> None:
    param = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([param], lr=1.0)
    sched = build_cosine_warmup_scheduler(opt, total_steps=10, warmup_steps=2)
    lrs = []
    for _ in range(10):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] < lrs[1]
    assert lrs[-1] < lrs[2]
