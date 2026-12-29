"""Patch-evidence classifier: every road patch gets its own pothole logit."""

from __future__ import annotations

import math

import torch
import torchvision as tv
from torch import nn

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

BACKBONES = {
    "mobilenet_v3_large": (tv.models.mobilenet_v3_large, 960),
    "efficientnet_v2_s": (tv.models.efficientnet_v2_s, 1280),
    "convnext_tiny": (tv.models.convnext_tiny, 768),
}


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class PotholeNet(nn.Module):
    """Backbone, then a 1x1 convolution giving one logit per patch, then pooling.

    pool="mean" is ordinary global average pooling with a linear head.
    pool="lse" is a smooth maximum (log-mean-exp): one convincing patch is enough
    to flag the frame, which suits potholes that fill under 1% of it.

    The frame score is computed from the patch logits alone, so the heatmap shows
    exactly which patches decided. It is coarse: each patch also sees its
    surroundings, so the peak can sit beside a pothole instead of on it.
    """

    def __init__(self, backbone: str, pool: str = "lse", dropout: float = 0.3, pretrained: bool = True):
        super().__init__()
        if pool not in ("mean", "lse"):
            raise ValueError(f"unknown pool {pool!r}")
        build, channels = BACKBONES[backbone]
        self.features = build(weights="DEFAULT" if pretrained else None).features
        self.norm = nn.BatchNorm2d(channels)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Conv2d(channels, 1, 1)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)
        self.pool = pool
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: RGB in [0, 1], (N, 3, H, W). Returns frame logits (N,), patch logits (N, h, w)."""
        patches = self.head(self.dropout(self.norm(self.features((x - self.mean) / self.std)))).squeeze(1)
        flat = patches.flatten(1)
        if self.pool == "mean":
            return flat.mean(1), patches
        return torch.logsumexp(flat, 1) - math.log(flat.shape[1]), patches
