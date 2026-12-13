"""Student architectures: GoDepthV1, GoDepthV2, GoDepthV2M, GoDepthV2S, and ablations.

All released checkpoints use from-scratch ESP-DL-compatible architectures
(`v2`, `v2m`, `v2s`, and `spatial_global`). Evaluation-only ImageNet baselines
(`mv3s`, `mv2`) are kept for comparison scripts and are never exported or flashed.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from godepthv2.geometry import HEAD_H, HEAD_W, INPUT_H, INPUT_W
from godepthv2.model import GoDepth


class SpatialUp(nn.Module):
    """Nearest 2x upsample via grouped ConvTranspose, skip join, depthwise 3x3, and 1x1."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        joined = in_ch + skip_ch
        self.mix = nn.Conv2d(joined, joined, 3, padding=1, groups=joined, bias=True)
        self.proj = nn.Conv2d(joined, out_ch, 1, bias=True)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        channels = x.shape[1]
        weight = torch.ones(channels, 1, 2, 2, dtype=x.dtype, device=x.device)
        x = F.conv_transpose2d(x, weight, stride=2, groups=channels)
        x = torch.cat((x, skip), dim=1)
        return self.act(self.proj(self.act(self.mix(x))))


class BottleneckResidual(nn.Module):
    """Pointwise expand, depthwise 3x3, pointwise project, and residual sum."""

    def __init__(self, channels: int = 128, hidden: int = 192) -> None:
        super().__init__()
        self.expand = nn.Conv2d(channels, hidden, 1, bias=True)
        self.depth = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=True)
        self.project = nn.Conv2d(hidden, channels, 1, bias=True)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.depth(self.act(self.expand(x))))
        return self.act(x + self.project(y))


class GoDepthSpatial(GoDepth):
    """V1 channel widths with a resize-and-mix decoder and 88x128 head."""

    def __init__(self) -> None:
        super().__init__()
        self.up3 = SpatialUp(128, 96, 64)
        self.up2 = SpatialUp(64, 64, 48)
        self.up1 = SpatialUp(48, 32, 32)


class GoDepthContext(GoDepth):
    """V1 decoder with six bottleneck residual blocks at the coarsest scale."""

    def __init__(self, blocks: int = 6) -> None:
        super().__init__()
        self.context = nn.Sequential(*(BottleneckResidual() for _ in range(blocks)))

    def body(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.down1(self.act(self.stem(x)))
        s2 = self.down2b(self.down2(s1))
        s3 = self.down3b(self.down3(s2))
        s4 = self.context(self.down4b(self.down4(s3)))
        d3 = self.up3(s4, s3)
        d2 = self.up2(d3, s2)
        return self.up1(d2, s1)


class GoDepthDetail(nn.Module):
    """Full-resolution residual over upsampled features, coarse depth, and RGB."""

    def __init__(self, kind: str) -> None:
        super().__init__()
        self.backbone = build(kind)
        self.rgb = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1, bias=True),
            nn.ReLU(),
            nn.Conv2d(8, 8, 3, padding=1, groups=8, bias=True),
            nn.ReLU(),
        )
        joined = 32 + 1 + 8
        self.mix = nn.Conv2d(joined, joined, 3, padding=1, groups=joined, bias=True)
        self.proj = nn.Conv2d(joined, 1, 1, bias=True)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone.body(x)
        coarse = self.backbone.head(features).clamp(0.0, 1.0)
        size = (INPUT_H, INPUT_W)
        lifted_features = F.interpolate(features, size=size, mode="nearest")
        lifted_depth = F.interpolate(coarse, size=size, mode="bilinear", align_corners=False)
        fused = torch.cat((lifted_features, lifted_depth, self.rgb(x)), dim=1)
        residual = self.proj(self.act(self.mix(fused)))
        return (lifted_depth + residual).clamp(0.0, 1.0)


class ConvBNReLU(nn.Module):
    """Convolution, batch normalization, and ReLU (folded before export)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        kernel: int = 3,
        padding: int | None = None,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = dilation if kernel == 3 else kernel // 2
        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class PointBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class DwBN(nn.Module):
    """Depthwise 3x3 followed by a pointwise projection, both with batch norm."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dilation: int = 1) -> None:
        super().__init__()
        self.depth = ConvBNReLU(in_ch, in_ch, stride=stride, dilation=dilation, groups=in_ch)
        self.point = PointBNReLU(in_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.point(self.depth(x))


class SqueezeExcite(nn.Module):
    """Global average pool followed by a two-layer channel gate."""

    def __init__(self, channels: int, hidden: int) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.down = nn.Conv2d(channels, hidden, 1)
        self.act = nn.ReLU()
        self.up = nn.Conv2d(hidden, channels, 1)
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.gate(self.up(self.act(self.down(self.pool(x)))))
        return x * weight


class UpBN(nn.Module):
    """Nearest resize onto the skip connection, then depthwise mix and 1x1."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        joined = in_ch + skip_ch
        self.mix = ConvBNReLU(joined, joined, groups=joined)
        self.proj = PointBNReLU(joined, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
        return self.proj(self.mix(torch.cat((x, skip), dim=1)))


class GoDepthGlobal(nn.Module):
    """Stride-32 student (GoDepthV1, 170k parameters) with dilated context and SE gate."""

    bottleneck_channels = 128

    def __init__(self) -> None:
        super().__init__()
        self.stem = ConvBNReLU(3, 24, stride=2)
        self.s1 = DwBN(24, 32)
        self.s2 = DwBN(32, 48, stride=2)
        self.s2b = DwBN(48, 48)
        self.s3 = DwBN(48, 64, stride=2)
        self.s3b = DwBN(64, 64)
        self.s4 = DwBN(64, 96, stride=2)
        self.s4b = DwBN(96, 96)
        self.s5 = DwBN(96, 128, stride=2)
        self.d1 = DwBN(128, 128, dilation=1)
        self.d2 = DwBN(128, 128, dilation=2)
        self.merge = PointBNReLU(256, 128)
        self.se = SqueezeExcite(128, 32)
        self.up4 = UpBN(128, 96, 96)
        self.up3 = UpBN(96, 64, 64)
        self.up2 = UpBN(64, 48, 48)
        self.up1 = UpBN(48, 32, 32)
        self.head = nn.Conv2d(32, 1, 1)

    def encode(self, x: torch.Tensor):
        s1 = self.s1(self.stem(x))
        s2 = self.s2b(self.s2(s1))
        s3 = self.s3b(self.s3(s2))
        s4 = self.s4b(self.s4(s3))
        bottleneck = self.s5(s4)
        mixed = self.merge(torch.cat((self.d1(bottleneck), self.d2(bottleneck)), dim=1))
        return self.se(mixed), (s1, s2, s3, s4)

    def decode(self, bottleneck: torch.Tensor, skips: tuple, film: torch.Tensor | None = None) -> torch.Tensor:
        if film is not None:
            scale, shift = film.chunk(2, dim=1)
            bottleneck = bottleneck * (1.0 + scale) + shift
        s1, s2, s3, s4 = skips
        x = self.up4(bottleneck, s4)
        x = self.up3(x, s3)
        x = self.up2(x, s2)
        x = self.up1(x, s1)
        return torch.sigmoid(self.head(x))

    def forward(self, x: torch.Tensor, film: torch.Tensor | None = None) -> torch.Tensor:
        bottleneck, skips = self.encode(x)
        return self.decode(bottleneck, skips, film)


class GoDepthGlobalResidual(GoDepthGlobal):
    """Dual-head ablation of GoDepthGlobal with separate curve and residual heads."""

    def __init__(self) -> None:
        super().__init__()
        self.curve_head = nn.Conv2d(32, 1, 1)
        self.residual_head = nn.Conv2d(32, 1, 1)
        del self.head

    def forward_parts(
        self, x: torch.Tensor, film: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bottleneck, skips = self.encode(x)
        if film is not None:
            scale, shift = film.chunk(2, dim=1)
            bottleneck = bottleneck * (1.0 + scale) + shift
        s1, s2, s3, s4 = skips
        features = self.up1(self.up2(self.up3(self.up4(bottleneck, s4), s3), s2), s1)
        curve = torch.sigmoid(self.curve_head(features))
        residual = torch.sigmoid(self.residual_head(features))
        return curve, residual, (curve + residual).clamp(0.0, 1.0)

    def decode(self, bottleneck: torch.Tensor, skips: tuple, film: torch.Tensor | None = None) -> torch.Tensor:
        raise RuntimeError("GoDepthGlobalResidual returns both heads through forward_parts")

    def forward(self, x: torch.Tensor, film: torch.Tensor | None = None) -> torch.Tensor:
        _curve, _residual, combined = self.forward_parts(x, film)
        return combined


class _SkipEncoder(nn.Module):
    def __init__(self, features: nn.Sequential, cuts: list[int]) -> None:
        super().__init__()
        edges = [0, *cuts]
        self.stages = nn.ModuleList(features[edges[i] : edges[i + 1]] for i in range(len(edges) - 1))

    def forward(self, x: torch.Tensor):
        skips = []
        for index, stage in enumerate(self.stages):
            x = stage(x)
            if index < len(self.stages) - 1:
                skips.append(x)
        return x, tuple(skips)


class PretrainedDepth(nn.Module):
    """Research comparison wrapper for ImageNet-pretrained encoders (not for release)."""

    def __init__(self, encoder: nn.Module, skip_channels: list[int], bottleneck: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.bottleneck_channels = bottleneck
        channels = list(reversed(skip_channels))
        width = bottleneck
        ups = []
        for skip_ch in channels:
            out = max(skip_ch, 16)
            ups.append(UpBN(width, skip_ch, out))
            width = out
        self.ups = nn.ModuleList(ups)
        self.down = None
        self.se = None
        self.head = nn.Conv2d(width, 1, 1)

    def add_stride32(self, in_ch: int, out_ch: int, first_skip: int) -> None:
        self.down = DwBN(in_ch, out_ch, stride=2)
        self.se = SqueezeExcite(out_ch, max(out_ch // 4, 8))
        self.bottleneck_channels = out_ch
        first_out = self.ups[0].proj.conv.out_channels
        self.ups[0] = UpBN(out_ch, first_skip, first_out)

    def encode(self, x: torch.Tensor):
        bottleneck, skips = self.encoder(x)
        if self.down is not None:
            pre = bottleneck
            bottleneck = self.se(self.down(bottleneck))
            skips = tuple(skips) + (pre,)
        return bottleneck, skips

    def decode(self, bottleneck: torch.Tensor, skips: tuple, film: torch.Tensor | None = None) -> torch.Tensor:
        if film is not None:
            scale, shift = film.chunk(2, dim=1)
            bottleneck = bottleneck * (1.0 + scale) + shift
        x = bottleneck
        for up, skip in zip(self.ups, reversed(skips)):
            x = up(x, skip)
        return torch.sigmoid(self.head(x))

    def forward(self, x: torch.Tensor, film: torch.Tensor | None = None) -> torch.Tensor:
        bottleneck, skips = self.encode(x)
        return self.decode(bottleneck, skips, film)


def _mv3s() -> PretrainedDepth:
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    features = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT).features
    encoder = _SkipEncoder(features, [1, 2, 4, 7, 12])
    return PretrainedDepth(encoder, [16, 16, 24, 40], 96)


def _mv2() -> PretrainedDepth:
    from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

    features = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT).features
    encoder = _SkipEncoder(features, [2, 4, 7, 14])
    model = PretrainedDepth(encoder, [16, 24, 32, 96], 96)
    model.add_stride32(96, 128, 96)
    return model


class ThumbContext(nn.Module):
    """Pool a 64x64 full-frame thumbnail into FiLM scale and shift parameters."""

    def __init__(self, film_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            ConvBNReLU(3, 16, stride=2),
            ConvBNReLU(16, 32, stride=2),
            ConvBNReLU(32, 48, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Conv2d(48, film_channels, 1)
        self.loc = nn.Linear(4, film_channels)

    def forward(self, thumb: torch.Tensor, loc: torch.Tensor) -> torch.Tensor:
        pooled = self.proj(self.pool(self.net(thumb)))
        return pooled + self.loc(loc).view(loc.shape[0], -1, 1, 1)


class DualContext(nn.Module):
    """Portrait crop conditioned on a full-frame thumbnail."""

    contextual = True

    def __init__(self, kind: str) -> None:
        super().__init__()
        self.inner = {"spatial_global": GoDepthGlobal, "mv3s": _mv3s, "mv2": _mv2}[kind]()
        self.thumb = ThumbContext(self.inner.bottleneck_channels * 2)

    def forward(self, crop: torch.Tensor, thumb: torch.Tensor, loc: torch.Tensor) -> torch.Tensor:
        return self.inner(crop, self.thumb(thumb, loc))


class ConvBN(nn.Module):
    """Convolution plus batch normalization without activation (folded at export)."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int = 1, stride: int = 1, groups: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel,
            stride=stride,
            padding=kernel // 2,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.conv(x))


class MBConv(nn.Module):
    """Inverted residual block using ReLU and linear pointwise projection."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, expand: int = 4) -> None:
        super().__init__()
        hidden = in_ch * expand
        self.expand = PointBNReLU(in_ch, hidden) if hidden != in_ch else None
        self.depth = ConvBNReLU(hidden, hidden, stride=stride, groups=hidden)
        self.project = ConvBN(hidden, out_ch, kernel=1)
        self.skip = stride == 1 and in_ch == out_ch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x if self.expand is None else self.expand(x)
        y = self.project(self.depth(y))
        if self.skip:
            return x + y
        return y


class SepRefine(nn.Module):
    """Two depthwise-separable convolutions with a residual addition."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.first = DwBN(channels, channels)
        self.depth = ConvBNReLU(channels, channels, groups=channels)
        self.project = ConvBN(channels, channels, kernel=1)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.project(self.depth(self.first(x)))
        return self.act(x + y)


class FPNUp(nn.Module):
    """Nearest upsampling, additive skip fusion, and depthwise-separable refinement."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, refine: str = "full") -> None:
        super().__init__()
        self.reduce = ConvBN(in_ch, out_ch, kernel=1)
        self.lateral = ConvBN(skip_ch, out_ch, kernel=1)
        self.act = nn.ReLU()
        self.refine = SepRefine(out_ch) if refine == "full" else DwBN(out_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
        return self.refine(self.act(self.reduce(x) + self.lateral(skip)))


class PyramidPool(nn.Module):
    """Three-scale average pooling context over the 8x6 stride-32 feature map."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        reduced = max(channels // 4, 32)
        self.global_pool = nn.AvgPool2d(kernel_size=(8, 6))
        self.mid_pool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.fine_pool = nn.AvgPool2d(kernel_size=(4, 3), stride=(4, 3))
        self.global_proj = nn.Sequential(nn.Conv2d(channels, reduced, 1, bias=True), nn.ReLU())
        self.mid_proj = PointBNReLU(channels, reduced)
        self.fine_proj = PointBNReLU(channels, reduced)
        self.fuse = PointBNReLU(channels + 3 * reduced, channels)

    def _up(self, pooled: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        return F.interpolate(pooled, size=size, mode="nearest")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = (8, 6)
        parts = [
            x,
            self._up(self.global_proj(self.global_pool(x)), size),
            self._up(self.mid_proj(self.mid_pool(x)), size),
            self._up(self.fine_proj(self.fine_pool(x)), size),
        ]
        return self.fuse(torch.cat(parts, dim=1))


class GoDepthV2(nn.Module):
    """1.57M-parameter from-scratch depth student for the ESP32-S3 operator set."""

    skip_channels = (32, 48, 96, 160)
    distill_skips = (2, 3)

    def __init__(self) -> None:
        super().__init__()
        self.stem = ConvBNReLU(3, 24, stride=2)
        self.s1 = MBConv(24, 32, stride=1, expand=1)
        self.s1b = MBConv(32, 32, stride=1, expand=1)
        self.s2 = MBConv(32, 48, stride=2, expand=2)
        self.s2b = MBConv(48, 48, stride=1, expand=2)
        self.s3 = MBConv(48, 96, stride=2, expand=4)
        self.s3b = MBConv(96, 96, stride=1, expand=4)
        self.s4 = MBConv(96, 160, stride=2, expand=4)
        self.s4b = MBConv(160, 160, stride=1, expand=4)
        self.s5 = MBConv(160, 256, stride=2, expand=4)
        self.s5b = MBConv(256, 256, stride=1, expand=4)
        self.pool = PyramidPool(256)
        self.up4 = FPNUp(256, 160, 128)
        self.up3 = FPNUp(128, 96, 96)
        self.up2 = FPNUp(96, 48, 48, refine="light")
        self.up1 = FPNUp(48, 32, 32, refine="light")
        self.head = nn.Conv2d(32, 1, 1)

    def encode(self, x: torch.Tensor):
        s1 = self.s1b(self.s1(self.stem(x)))
        s2 = self.s2b(self.s2(s1))
        s3 = self.s3b(self.s3(s2))
        s4 = self.s4b(self.s4(s3))
        bottleneck = self.pool(self.s5b(self.s5(s4)))
        return bottleneck, (s1, s2, s3, s4)

    def decode(self, bottleneck: torch.Tensor, skips: tuple) -> torch.Tensor:
        s1, s2, s3, s4 = skips
        x = self.up4(bottleneck, s4)
        x = self.up3(x, s3)
        x = self.up2(x, s2)
        x = self.up1(x, s1)
        return torch.sigmoid(self.head(x))

    def forward_with_skips(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple]:
        bottleneck, skips = self.encode(x)
        return self.decode(bottleneck, skips), skips

    def forward(self, x: torch.Tensor, film: torch.Tensor | None = None) -> torch.Tensor:
        if film is not None:
            raise RuntimeError("GoDepthV2 does not take a FiLM context")
        depth, _skips = self.forward_with_skips(x)
        return depth


class GoDepthV2S(nn.Module):
    """568k-parameter variant with a stride-4 stem and a 64x44 output head."""

    skip_channels = (32, 48, 96)
    distill_skips = (1, 2)

    def __init__(self) -> None:
        super().__init__()
        self.stem = ConvBNReLU(3, 32, stride=4)
        self.s2 = MBConv(32, 48, stride=2, expand=2)
        self.s2b = MBConv(48, 48, stride=1, expand=2)
        self.s3 = MBConv(48, 96, stride=2, expand=4)
        self.s3b = MBConv(96, 96, stride=1, expand=4)
        self.s4 = MBConv(96, 160, stride=2, expand=4)
        self.s4b = MBConv(160, 160, stride=1, expand=4)
        self.pool = PyramidPool(160)
        self.up3 = FPNUp(160, 96, 96)
        self.up2 = FPNUp(96, 48, 48, refine="light")
        self.up1 = FPNUp(48, 32, 32, refine="light")
        self.head = nn.Conv2d(32, 1, 1)

    def encode(self, x: torch.Tensor):
        fine = self.stem(x)
        s2 = self.s2b(self.s2(fine))
        s3 = self.s3b(self.s3(s2))
        bottleneck = self.pool(self.s4b(self.s4(s3)))
        return bottleneck, (fine, s2, s3)

    def decode(self, bottleneck: torch.Tensor, skips: tuple) -> torch.Tensor:
        fine, s2, s3 = skips
        x = self.up3(bottleneck, s3)
        x = self.up2(x, s2)
        x = self.up1(x, fine)
        return torch.sigmoid(self.head(x))

    def forward_with_skips(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple]:
        bottleneck, skips = self.encode(x)
        return self.decode(bottleneck, skips), skips

    def forward(self, x: torch.Tensor, film: torch.Tensor | None = None) -> torch.Tensor:
        if film is not None:
            raise RuntimeError("GoDepthV2S does not take a FiLM context")
        depth, _skips = self.forward_with_skips(x)
        return depth


class GoDepthV2M(nn.Module):
    """1.19M-parameter variant with a 4x4 stride-4 stem and a slim 128x88 head."""

    skip_channels = (48, 96, 160)
    distill_skips = (1, 2)

    def __init__(self) -> None:
        super().__init__()
        self.stem = ConvBNReLU(3, 32, stride=4, kernel=4, padding=0)
        self.s2 = MBConv(32, 48, stride=1, expand=2)
        self.s3 = MBConv(48, 96, stride=2, expand=2)
        self.s3b = MBConv(96, 96, stride=1, expand=2)
        self.s4 = MBConv(96, 160, stride=2, expand=3)
        self.s4b = MBConv(160, 160, stride=1, expand=3)
        self.s5 = MBConv(160, 256, stride=2, expand=3)
        self.s5b = MBConv(256, 256, stride=1, expand=3)
        self.pool = PyramidPool(256)
        self.up4 = FPNUp(256, 160, 128)
        self.up3 = FPNUp(128, 96, 64)
        self.up2 = FPNUp(64, 48, 32, refine="light")
        self.lift = PointBNReLU(32, 16)
        self.refine = DwBN(16, 16)
        self.head = nn.Conv2d(16, 1, 1)

    def encode(self, x: torch.Tensor):
        fine = self.s2(self.stem(x))
        s3 = self.s3b(self.s3(fine))
        s4 = self.s4b(self.s4(s3))
        bottleneck = self.pool(self.s5b(self.s5(s4)))
        return bottleneck, (fine, s3, s4)

    def decode(self, bottleneck: torch.Tensor, skips: tuple) -> torch.Tensor:
        fine, s3, s4 = skips
        x = self.up4(bottleneck, s4)
        x = self.up3(x, s3)
        x = self.up2(x, fine)
        x = self.lift(x)
        x = F.interpolate(x, size=(HEAD_H, HEAD_W), mode="nearest")
        return torch.sigmoid(self.head(self.refine(x)))

    def forward_with_skips(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple]:
        bottleneck, skips = self.encode(x)
        return self.decode(bottleneck, skips), skips

    def forward(self, x: torch.Tensor, film: torch.Tensor | None = None) -> torch.Tensor:
        if film is not None:
            raise RuntimeError("GoDepthV2M does not take a FiLM context")
        depth, _skips = self.forward_with_skips(x)
        return depth


def magnitude_groups(peak: torch.Tensor, ratio: float = 4.0) -> list[list[int]]:
    """Partition channels into groups whose max filter weights span at most `ratio`."""

    order = torch.argsort(peak).tolist()
    groups: list[list[int]] = []
    current: list[int] = []
    floor = 0.0
    for index in order:
        value = float(peak[index])
        if current and value > floor * ratio:
            groups.append(current)
            current = []
        if not current:
            floor = max(value, 1e-8)
        current.append(index)
    if current:
        groups.append(current)
    return groups


class SplitExpandDepth(nn.Module):
    """Export-only replacement splitting a wide depthwise block into magnitude groups."""

    def __init__(self, expand: nn.Conv2d, depth: nn.Conv2d, ratio: float = 4.0) -> None:
        super().__init__()
        if depth.groups != depth.in_channels or expand.out_channels != depth.in_channels:
            raise ValueError("expand and depthwise widths do not match")
        peak = depth.weight.detach().abs().amax(dim=(1, 2, 3))
        groups = magnitude_groups(peak, ratio)
        order: list[int] = []
        expands = []
        depths = []
        widths = []
        for indexes in groups:
            width = len(indexes)
            chosen = torch.tensor(indexes, dtype=torch.long)
            point = nn.Conv2d(expand.in_channels, width, 1, bias=expand.bias is not None)
            point.weight.data.copy_(expand.weight.detach()[chosen])
            if expand.bias is not None:
                point.bias.data.copy_(expand.bias.detach()[chosen])
            spatial = nn.Conv2d(
                width,
                width,
                depth.kernel_size,
                stride=depth.stride,
                padding=depth.padding,
                dilation=depth.dilation,
                groups=width,
                bias=depth.bias is not None,
            )
            spatial.weight.data.copy_(depth.weight.detach()[chosen])
            if depth.bias is not None:
                spatial.bias.data.copy_(depth.bias.detach()[chosen])
            expands.append(point)
            depths.append(spatial)
            widths.append(width)
            order.extend(indexes)
        self.expands = nn.ModuleList(expands)
        self.depths = nn.ModuleList(depths)
        self.widths = widths
        flat = torch.tensor(order, dtype=torch.int64)
        inverse = torch.empty_like(flat)
        inverse[flat] = torch.arange(flat.numel(), dtype=torch.int64)
        self.register_buffer("inverse", inverse)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = []
        for expand, depth in zip(self.expands, self.depths):
            hidden = torch.relu(expand(x))
            parts.append(torch.relu(depth(hidden)))
        return torch.index_select(torch.cat(parts, dim=1), 1, self.inverse)


class _SplitMBConv(nn.Module):
    def __init__(self, split_ed: SplitExpandDepth, project: nn.Module, skip: bool) -> None:
        super().__init__()
        self.split_ed = split_ed
        self.project = project
        self.skip = skip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.project(self.split_ed(x))
        return x + y if self.skip else y


def split_v2m_depthwise(model: GoDepthV2M, ratio: float = 4.0) -> tuple[GoDepthV2M, list[int]]:
    """Fold batch norms and split GoDepthV2M's s5b depthwise layer for per-tensor INT8."""

    folded = fold_batchnorm(model)
    split_ed = SplitExpandDepth(folded.s5b.expand.conv, folded.s5b.depth.conv, ratio=ratio)
    folded.s5b = _SplitMBConv(split_ed, folded.s5b.project, folded.s5b.skip)
    return folded, list(split_ed.widths)


def fold_batchnorm(module: nn.Module) -> nn.Module:
    """Fold every Conv2d + BatchNorm2d pair into Conv2d for static export."""

    from torch.nn.utils.fusion import fuse_conv_bn_eval

    module.eval()
    for child in list(module.modules()):
        if not (hasattr(child, "conv") and hasattr(child, "bn")):
            continue
        if isinstance(child.conv, nn.Conv2d) and isinstance(child.bn, nn.BatchNorm2d):
            child.conv = fuse_conv_bn_eval(child.conv, child.bn)
            child.bn = nn.Identity()
    return module


ARCH_CHOICES = [
    "v1",
    "spatial",
    "context",
    "detail-v1",
    "detail-spatial",
    "detail-context",
    "spatial_global",
    "spatial_global_residual",
    "v2",
    "v2s",
    "v2m",
    "mv3s",
    "mv2",
    "dual-spatial_global",
    "dual-mv3s",
    "dual-mv2",
]


def build(kind: str) -> nn.Module:
    if kind == "v1":
        return GoDepth()
    if kind == "spatial":
        return GoDepthSpatial()
    if kind == "context":
        return GoDepthContext()
    if kind.startswith("detail-"):
        base = kind.removeprefix("detail-")
        if base not in {"v1", "spatial", "context"}:
            raise ValueError(kind)
        return GoDepthDetail(base)
    if kind == "spatial_global":
        return GoDepthGlobal()
    if kind == "spatial_global_residual":
        return GoDepthGlobalResidual()
    if kind == "v2":
        return GoDepthV2()
    if kind == "v2s":
        return GoDepthV2S()
    if kind == "v2m":
        return GoDepthV2M()
    if kind == "mv3s":
        return _mv3s()
    if kind == "mv2":
        return _mv2()
    if kind.startswith("dual-"):
        return DualContext(kind.removeprefix("dual-"))
    raise ValueError(kind)


def output_is_full(kind: str) -> bool:
    return kind.startswith("detail-")


def load_checkpoint(
    path: str | Path,
    arch: str | None = None,
    map_location: str | torch.device = "cpu",
) -> tuple[nn.Module, str, dict]:
    """Load an inference-only or training checkpoint into an eval-mode model."""

    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    if isinstance(payload, dict) and "model" in payload:
        kind = str(payload.get("arch") or arch or "")
        if not kind:
            raise ValueError("checkpoint does not specify 'arch'; pass arch explicitly")
        state_dict = payload["model"]
        meta = {k: v for k, v in payload.items() if k != "model"}
    else:
        if not arch:
            raise ValueError("raw state_dict checkpoint requires explicit arch")
        kind = arch
        state_dict = payload
        meta = {}
    model = build(kind).eval()
    model.load_state_dict(state_dict)
    return model, kind, meta
