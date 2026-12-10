"""Fine-tunable Vision Transformer with H3 geocell classification head and optional LoRA."""

from __future__ import annotations

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers import AutoModel, CLIPVisionModel


def _infer_lora_target_modules(module: nn.Module) -> list[str]:
    """Detect attention projection layer names across CLIP and DINOv2/ViT architectures."""
    linear_names = {
        name.rsplit(".", 1)[-1]
        for name, mod in module.named_modules()
        if isinstance(mod, nn.Linear)
    }
    if {"q_proj", "v_proj"}.issubset(linear_names):
        return ["q_proj", "v_proj"]
    if {"query", "value"}.issubset(linear_names):
        return ["query", "value"]
    raise ValueError(
        f"Could not infer LoRA target modules from linear layers: {sorted(linear_names)}"
    )


class ViTGeocellModel(nn.Module):
    """Vision Transformer backbone + LayerNorm/Dropout/Linear H3 geocell head."""

    def __init__(
        self,
        model_name: str,
        num_cells: int,
        dropout: float = 0.1,
        freeze_backbone: bool = False,
        use_lora: bool = True,
        lora_r: int = 16,
        lora_alpha: int = 32,
        backbone_override: nn.Module | None = None,
        attn_implementation: str | None = None,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.num_cells = num_cells
        self.is_clip = "clip" in model_name.lower()

        load_kwargs = {"attn_implementation": attn_implementation} if attn_implementation else {}
        if backbone_override is not None:
            self.backbone = backbone_override
        elif self.is_clip:
            self.backbone = CLIPVisionModel.from_pretrained(model_name, **load_kwargs)
        else:
            self.backbone = AutoModel.from_pretrained(model_name, **load_kwargs)

        hidden_dim = int(self.backbone.config.hidden_size)

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        elif use_lora:
            target_modules = _infer_lora_target_modules(self.backbone)
            lora_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=target_modules,
                lora_dropout=dropout,
                bias="none",
            )
            self.backbone = get_peft_model(self.backbone, lora_cfg)

        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_cells),
        )

    def forward(
        self, pixel_values: torch.Tensor, return_attentions: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        outputs = self.backbone(pixel_values=pixel_values, output_attentions=return_attentions)
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            feats = outputs.pooler_output
        else:
            feats = outputs.last_hidden_state[:, 0]
        logits = self.head(feats)
        if return_attentions:
            return logits, outputs.attentions
        return logits

    def count_parameters(self) -> tuple[int, int]:
        """Return (trainable_params, total_params)."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return trainable, total
