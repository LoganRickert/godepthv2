"""GoDepthV2 F path: crop, depth, CPU splat, texture-array weave."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from godepthv2.closer import FastDepth
from godepthv2.cy_fast import crop_plain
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
_BLEND = None
_RESIZED = None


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


def _blend(height: int, width: int) -> np.ndarray:
    """Reuse one hole-blend buffer for the wide splat canvases."""

    global _BLEND
    if _BLEND is None or _BLEND.shape != (height, width, 3):
        _BLEND = np.empty((height, width, 3), np.uint8)
    return _BLEND


def render_views_from_disparity(color: np.ndarray, disparity: np.ndarray) -> np.ndarray:
    """Splat 66 views from an already shaped disparity map."""

    height, width = disparity.shape
    tiles = _tiles(height)
    x0 = MARGIN
    if not HAS_NUMBA:
        order = np.argsort(disparity, axis=1)
        x1 = MARGIN + TILE_W
        for index, beta in enumerate(BETAS):
            wide = _splat_view(color, disparity, order, float(beta))
            tiles[index] = wide[:, x0:x1]
        return tiles
    order = np.argsort(disparity, axis=1)
    canvases, holes, hole_flags, _tiles_unused, depth_maps, known_maps = _workspace(height, width)
    _render_wide(color, disparity, order, BETAS, canvases, holes, hole_flags, depth_maps, known_maps)
    blend = _blend(height, width)
    for index in range(VIEW_COUNT):
        wide = canvases[index]
        tile = tiles[index]
        if hole_flags[index]:
            softened = cv2.GaussianBlur(wide, (5, 1), 0)
            np.copyto(blend, wide)
            cv2.copyTo(softened, holes[index], blend)
            crop_plain(blend, tile, x0)
        else:
            crop_plain(wide, tile, x0)
    return tiles


def resize_views(views: np.ndarray, percent: int) -> np.ndarray:
    """Keep layers separate so area filtering cannot bleed between views."""
    if percent == 100:
        return views
    count, height, width, channels = views.shape
    size = (round(width * percent / 100), round(height * percent / 100))
    global _RESIZED
    shape = (count, size[1], size[0], channels)
    if _RESIZED is None or _RESIZED.shape != shape:
        _RESIZED = np.empty(shape, dtype=views.dtype)
    for view, dst in zip(views, _RESIZED):
        cv2.resize(view, size, dst=dst, interpolation=cv2.INTER_AREA)
    return _RESIZED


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
        async_readback: bool = False,
    ) -> None:
        self.offset_x = offset_x
        self.focus = focus
        self.depth = depth
        self.ease = ease
        self.zoom = zoom
        cv2.setNumThreads(1)
        self.device = inference_device()
        if self.device.type == "cuda" and torch.get_num_threads() > 2:
            torch.set_num_threads(2)
        model, _kind, _meta = load_checkpoint(checkpoint, arch="v2", map_location="cpu")
        model.to(self.device)
        self.depth_fn = FastDepth(model, self.device)
        self.weaver = ArrayWeaver(uniforms, async_readback)
        self.timings = {}
        self.source_percent = 100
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
        source_percent: int = 100,
    ) -> None:
        """Update crop and disparity controls for later frames."""

        self.offset_x = offset_x
        self.focus = focus
        self.source_percent = source_percent
        if depth is not None:
            self.depth = depth
        if ease is not None:
            self.ease = ease
        if zoom is not None:
            self.zoom = zoom

    def render(self, frame: np.ndarray) -> np.ndarray | None:
        """Crop, estimate depth, splat, and weave one frame."""

        start = perf_counter()
        window = extract_window(frame, self.offset_x, self.zoom)
        cropped = perf_counter()
        nearer = self.depth_fn(window)
        disparity = shape_stream_disparity(nearer, focus=self.focus, depth=self.depth, ease=self.ease)
        shaped = perf_counter()
        views = render_views_from_disparity(window, disparity)
        layers = small_layers(resize_views(views, self.source_percent))
        packed = perf_counter()
        woven = self.weaver.weave_layers(layers)
        self.timings = {
            "crop_ms": (cropped - start) * 1000,
            "depth_ms": (shaped - cropped) * 1000,
            "views_ms": (packed - shaped) * 1000,
            "weave_ms": (perf_counter() - packed) * 1000,
        }
        return woven

    def release_woven(self, woven: np.ndarray | None) -> None:
        """Return a weave buffer after the encoder is done with it."""

        self.weaver.release(woven)

    def close(self) -> None:
        """Release the weave context."""

        self.weaver.close()
