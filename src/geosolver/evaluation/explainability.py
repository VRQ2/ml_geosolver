"""Explainability utilities: Vision Transformer Attention Rollout & heatmap overlays."""

from __future__ import annotations

import math

import cv2
import numpy as np
import torch


def compute_vit_attention_rollout(
    attentions: tuple[torch.Tensor, ...],
    discard_ratio: float = 0.0,
) -> np.ndarray:
    """Compute 2D Attention Rollout map from ViT layer attentions.

    Args:
        attentions: Tuple of attention tensors of shape (1, num_heads, seq_len, seq_len).
        discard_ratio: Optional fraction of lowest attention weights to zero out per layer.

    Returns:
        Normalized 2D numpy array in [0, 1] of shape (grid_size, grid_size).
    """
    if not attentions:
        raise ValueError("attentions tuple must not be empty.")

    seq_len = attentions[0].shape[-1]
    rollout = torch.eye(seq_len, dtype=torch.float32)

    for attn in attentions:
        # Average across attention heads -> (seq_len, seq_len)
        attn_heads_mean = attn.squeeze(0).detach().float().cpu().mean(dim=0)

        if discard_ratio > 0.0:
            flat = attn_heads_mean.view(-1)
            k = int(flat.numel() * discard_ratio)
            if k > 0:
                _, idx = flat.topk(k, largest=False)
                flat[idx] = 0.0

        # Account for residual connection: 0.5 * A + 0.5 * I
        eye = torch.eye(seq_len, dtype=torch.float32)
        aug_attn = 0.5 * attn_heads_mean + 0.5 * eye
        aug_attn = aug_attn / aug_attn.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        rollout = aug_attn @ rollout

    # [CLS] token (index 0) attention to all spatial patch tokens (1..)
    cls_attn = rollout[0, 1:]
    num_patches = cls_attn.numel()
    grid_size = int(math.isqrt(num_patches))
    if grid_size * grid_size != num_patches:
        raise ValueError(f"Expected square patch grid, got {num_patches} patches.")

    heatmap = cls_attn.reshape(grid_size, grid_size).numpy()
    h_min, h_max = float(heatmap.min()), float(heatmap.max())
    if h_max > h_min:
        heatmap = (heatmap - h_min) / (h_max - h_min)
    else:
        heatmap = np.zeros_like(heatmap)
    return heatmap


def overlay_attention_heatmap(
    image_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    side_by_side: bool = True,
) -> np.ndarray:
    """Upsample 2D attention heatmap and blend it onto an RGB image."""
    h, w = image_rgb.shape[:2]
    resized = cv2.resize(heatmap.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    resized = np.clip(resized, 0.0, 1.0)

    heatmap_u8 = np.uint8(255 * resized)
    colored_bgr = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

    blended = np.uint8(
        np.clip((1.0 - alpha) * image_rgb.astype(np.float32) + alpha * colored_rgb.astype(np.float32), 0, 255)
    )
    if side_by_side:
        return np.concatenate([image_rgb, blended], axis=1)
    return blended
