"""Training-only intermediate feature targets from Depth Anything V2 Small (Apache-2.0).

Projectors are discarded after training so exported student checkpoints remain
pure depth networks.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

TEACHER_ID = "depth-anything/Depth-Anything-V2-Small-hf"
PATCH = 14


class FrozenViTFeatures(nn.Module):
    """Spatial tokens from the frozen ViT-S/14 teacher backbone."""

    def __init__(self) -> None:
        super().__init__()
        from transformers import AutoModelForDepthEstimation

        backbone = AutoModelForDepthEstimation.from_pretrained(TEACHER_ID).backbone
        self.backbone = backbone
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.eval()

    def train(self, mode: bool = True):
        return super().train(False)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        normalized = (images - self.mean) / self.std
        maps = self.backbone(normalized).feature_maps
        return self._spatial(maps[-2], images), self._spatial(maps[-1], images)

    def _spatial(self, tokens: torch.Tensor, images: torch.Tensor) -> torch.Tensor:
        patches = tokens[:, 1:, :]
        batch, count, channels = patches.shape
        height = (images.shape[-2] - PATCH) // PATCH + 1
        width = (images.shape[-1] - PATCH) // PATCH + 1
        if height * width != count:
            raise RuntimeError(f"teacher grid {height}x{width} does not match {count} tokens")
        return patches.transpose(1, 2).reshape(batch, channels, height, width)


class SkipAlign(nn.Module):
    """1x1 projections aligning student skip maps to the teacher feature dimension."""

    def __init__(self, student_channels: tuple[int, int], teacher_channels: int = 384) -> None:
        super().__init__()
        self.proj = nn.ModuleList(nn.Conv2d(channels, teacher_channels, 1, bias=False) for channels in student_channels)

    def forward(self, skips: tuple[torch.Tensor, torch.Tensor], teacher: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        losses = []
        for projection, student, target in zip(self.proj, skips, teacher):
            target = F.interpolate(target, size=student.shape[-2:], mode="bilinear", align_corners=False)
            predicted = F.normalize(projection(student), dim=1)
            reference = F.normalize(target, dim=1)
            cosine = 1.0 - (predicted * reference).sum(dim=1).mean()
            distance = (predicted - reference).pow(2).mean()
            losses.append(cosine + distance)
        return torch.stack(losses).mean()
