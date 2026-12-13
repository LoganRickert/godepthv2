"""GoDepthV2: Boundary-Preserving Monocular Depth Distillation on a Microcontroller."""

__version__ = "2.0.0"

from godepthv2.geometry import HEAD_H, HEAD_W, INPUT_H, INPUT_W, MARGIN, TILE_W, QuiltLayout
from godepthv2.model import GoDepth, mac_count, parameter_count
from godepthv2.variants import (
    ARCH_CHOICES,
    GoDepthV2,
    GoDepthV2M,
    GoDepthV2S,
    build,
    fold_batchnorm,
    load_checkpoint,
    split_v2m_depthwise,
)

__all__ = [
    "__version__",
    "ARCH_CHOICES",
    "GoDepth",
    "GoDepthV2",
    "GoDepthV2M",
    "GoDepthV2S",
    "HEAD_H",
    "HEAD_W",
    "INPUT_H",
    "INPUT_W",
    "MARGIN",
    "QuiltLayout",
    "TILE_W",
    "build",
    "fold_batchnorm",
    "load_checkpoint",
    "mac_count",
    "parameter_count",
    "split_v2m_depthwise",
]
