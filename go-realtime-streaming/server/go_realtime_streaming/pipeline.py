"""GoDepthV2 F path: crop, depth, CPU splat, texture-array weave."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from godepthv2.closer import FastDepth
from godepthv2.cy_fast import crop_holes, crop_plain
from godepthv2.fast_views import BETAS, HAS_NUMBA, _workspace
from godepthv2.geometry import INPUT_H, INPUT_W, MARGIN, TILE_W, VIEW_COUNT
from godepthv2.preview import _splat_view
from godepthv2.variants import load_checkpoint
from go_realtime_streaming.depth import DEFAULT_DEPTH, DEFAULT_EASE, shape_stream_disparity
from go_realtime_streaming.video import extract_window
from go_realtime_streaming.weave import ArrayWeaver, small_layers

if HAS_NUMBA:
    from godepthv2.fast_views import _render_wide

_TILES = None


def inference_device() -> torch.device:
    """Prefer CUDA, then Apple MPS, then the CPU."""

    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _tiles(height: int) -> np.ndarray:
    """Reuse one tile buffer for the 66 central crops."""

    global _TILES
    if _TILES is None or _TILES.shape[1] != height:
        _TILES = np.zeros((VIEW_COUNT, height, TILE_W, 3), np.uint8)
    return _TILES


def render_views_from_disparity(color: np.ndarray, disparity: np.ndarray) -> list[np.ndarray]:
    """Splat 66 views from an already shaped disparity map."""

    if not HAS_NUMBA:
        order = np.argsort(disparity, axis=1)
        views = []
        x0 = MARGIN
        x1 = MARGIN + TILE_W
        for beta in BETAS:
            wide = _splat_view(color, disparity, order, float(beta))
            views.append(wide[:, x0:x1])
        return views
    order = np.argsort(disparity, axis=1)
    height, width = disparity.shape
    canvases, holes, hole_flags, _tiles_unused = _workspace(height, width)
    _render_wide(color, disparity, order, BETAS, canvases, holes, hole_flags)
    tiles = _tiles(height)
    x0 = MARGIN
    views = []
    for index in range(VIEW_COUNT):
        wide = canvases[index]
        tile = tiles[index]
        if hole_flags[index]:
            softened = cv2.GaussianBlur(wide, (5, 1), 0)
            crop_holes(wide, softened, holes[index], tile, x0)
        else:
            crop_plain(wide, tile, x0)
        views.append(tile)
    return views


class StreamPipeline:
    """Render one display-oriented frame into a 1440×2560 weave."""

    def __init__(
        self,
        checkpoint: Path,
        uniforms: dict,
        offset_x: int | None = None,
        focus: float | None = None,
        depth: float = DEFAULT_DEPTH,
        ease: float = DEFAULT_EASE,
        zoom: float | None = None,
    ) -> None:
        self.offset_x = offset_x
        self.focus = focus
        self.depth = depth
        self.ease = ease
        self.zoom = zoom
        cv2.setNumThreads(1)
        self.device = inference_device()
        model, _kind, _meta = load_checkpoint(checkpoint, arch="v2", map_location="cpu")
        model.to(self.device)
        self.depth_fn = FastDepth(model, self.device)
        self.weaver = ArrayWeaver(uniforms)
        blank = np.zeros((INPUT_H, INPUT_W, 3), np.uint8)
        self.depth_fn(blank)
        render_views_from_disparity(blank, np.zeros((INPUT_H, INPUT_W), np.float32))

    def set_controls(
        self,
        offset_x: int | None = None,
        focus: float | None = None,
        depth: float | None = None,
        ease: float | None = None,
        zoom: float | None = None,
    ) -> None:
        """Update crop and disparity controls for later frames."""

        self.offset_x = offset_x
        self.focus = focus
        if depth is not None:
            self.depth = depth
        if ease is not None:
            self.ease = ease
        if zoom is not None:
            self.zoom = zoom

    def render(self, frame: np.ndarray) -> np.ndarray:
        """Crop, estimate depth, splat, and weave one frame."""

        window = extract_window(frame, self.offset_x, self.zoom)
        nearer = self.depth_fn(window)
        disparity = shape_stream_disparity(nearer, focus=self.focus, depth=self.depth, ease=self.ease)
        views = render_views_from_disparity(window, disparity)
        layers = small_layers(views)
        return self.weaver.weave_layers(layers)

    def close(self) -> None:
        """Release the weave context."""

        self.weaver.close()
