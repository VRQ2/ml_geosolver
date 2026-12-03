"""Frozen vision backbones (CLIP / DINOv2 / ViT) for feature extraction."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, CLIPModel


class FrozenVisionBackbone(nn.Module):
    """Wraps a pretrained Hugging Face vision encoder for frozen embedding extraction."""

    def __init__(self, model_name: str = "openai/clip-vit-base-patch16") -> None:
        super().__init__()
        self.model_name = model_name
        self.is_clip = "clip" in model_name.lower()

        if self.is_clip:
            clip_model = CLIPModel.from_pretrained(model_name)
            self.vision_model = clip_model.vision_model
            self.visual_projection = clip_model.visual_projection
            self.embed_dim = int(clip_model.config.projection_dim)
        else:
            self.encoder = AutoModel.from_pretrained(model_name)
            self.embed_dim = int(self.encoder.config.hidden_size)

        for param in self.parameters():
            param.requires_grad = False
        self.eval()

    @torch.inference_mode()
    def forward(self, pixel_values: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        if self.is_clip:
            outputs = self.vision_model(pixel_values=pixel_values)
            feats = self.visual_projection(outputs.pooler_output)
        else:
            outputs = self.encoder(pixel_values=pixel_values)
            if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                feats = outputs.pooler_output
            else:
                feats = outputs.last_hidden_state[:, 0]

        if normalize:
            feats = F.normalize(feats, p=2, dim=-1)
        return feats
