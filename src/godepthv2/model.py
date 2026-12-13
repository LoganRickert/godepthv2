"""Baseline depthwise student architecture and parameter/MAC counters.

Input is 1x3x256x176. Output is 1x1x128x88, clipped to [0, 1], where a larger
value indicates a closer surface. Bilinear upsampling to 176x256 stays outside
the exported graph.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from godepthv2.geometry import HEAD_H, HEAD_W, INPUT_H, INPUT_W


class DwBlock(nn.Module):
    """Depthwise 3x3 convolution followed by a pointwise 1x1 projection."""

    def __init__(self, in_ch: int, out_ch: int, stride: int) -> None:
        super().__init__()
        self.depth = nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=True)
        self.point = nn.Conv2d(in_ch, out_ch, 1, bias=True)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.point(self.act(self.depth(x))))


class UpBlock(nn.Module):
    """2x2 transposed convolution, skip concatenation, and 1x1 projection."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2, bias=True)
        self.proj = nn.Conv2d(out_ch + skip_ch, out_ch, 1, bias=True)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.act(self.up(x))
        return self.act(self.proj(torch.cat((x, skip), dim=1)))


class GoDepth(nn.Module):
    """Four stride-2 stages and a half-resolution depth head."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=True)
        self.act = nn.ReLU()
        self.down1 = DwBlock(32, 32, stride=1)
        self.down2 = DwBlock(32, 64, stride=2)
        self.down2b = DwBlock(64, 64, stride=1)
        self.down3 = DwBlock(64, 96, stride=2)
        self.down3b = DwBlock(96, 96, stride=1)
        self.down4 = DwBlock(96, 128, stride=2)
        self.down4b = DwBlock(128, 128, stride=1)
        self.up3 = UpBlock(128, 96, 64)
        self.up2 = UpBlock(64, 64, 48)
        self.up1 = UpBlock(48, 32, 32)
        self.head = nn.Conv2d(32, 1, 1, bias=True)

    def body(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.down1(self.act(self.stem(x)))
        s2 = self.down2b(self.down2(s1))
        s3 = self.down3b(self.down3(s2))
        s4 = self.down4b(self.down4(s3))
        d3 = self.up3(s4, s3)
        d2 = self.up2(d3, s2)
        return self.up1(d2, s1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x)).clamp(0.0, 1.0)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def mac_count(model: nn.Module, device: torch.device | None = None) -> int:
    """Count multiply-accumulates for one 1x3x256x176 forward pass."""

    total = 0

    def hook(module: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
        nonlocal total
        if isinstance(module, nn.Conv2d):
            _n, channels, height, width = output.shape
            k_h, k_w = module.kernel_size
            total += channels * height * width * (module.in_channels // module.groups) * k_h * k_w
        elif isinstance(module, nn.ConvTranspose2d):
            incoming = inputs[0]
            k_h, k_w = module.kernel_size
            total += incoming.numel() // incoming.shape[0] * (module.out_channels // module.groups) * k_h * k_w

    handles = [
        module.register_forward_hook(hook)
        for module in model.modules()
        if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d))
    ]
    was_training = model.training
    model.eval()
    with torch.no_grad():
        image = torch.zeros(1, 3, INPUT_H, INPUT_W, device=device or next(model.parameters()).device)
        if getattr(model, "contextual", False):
            thumb = torch.zeros(1, 3, 64, 64, device=image.device)
            loc = torch.zeros(1, 4, device=image.device)
            output = model(image, thumb, loc)
        else:
            output = model(image)
    for handle in handles:
        handle.remove()
    if was_training:
        model.train()
    allowed = {(1, 1, HEAD_H, HEAD_W), (1, 1, HEAD_H // 2, HEAD_W // 2), (1, 1, INPUT_H, INPUT_W)}
    if tuple(output.shape) not in allowed:
        raise RuntimeError(f"head shape {tuple(output.shape)} is not {allowed}")
    return int(total)
