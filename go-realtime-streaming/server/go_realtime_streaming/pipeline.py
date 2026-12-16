"""GoDepthV2 F path: crop, depth, unsorted CPU splat, texture-array weave."""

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
    from numba import njit, prange

    from godepthv2.fast_views import _render_wide

    @njit(parallel=True, cache=True)
    def _fused_unsorted(color, disparity, betas, out):
        """Project each row left to right and write the unflipped 140-wide tiles.

        A destination keeps the new source when it is empty or the new disparity
        is greater or equal, so the greater source index wins a tie. Hole pixels
        use the integer (1, 4, 6, 4, 1) / 16 blend.
        """

        height = disparity.shape[0]
        width = disparity.shape[1]
        views = betas.shape[0]
        tile_w = out.shape[2]
        margin = (width - tile_w) // 2
        for y in prange(height):
            src = np.empty(width, np.int32)
            hole = np.empty(width, np.uint8)
            for view in range(views):
                beta = betas[view]
                for x in range(width):
                    src[x] = -1
                    hole[x] = 0
                for j in range(width):
                    dest = int(np.rint(np.float32(j) - disparity[y, j] * beta))
                    if dest < 0 or dest >= width:
                        continue
                    if src[dest] < 0 or disparity[y, j] >= disparity[y, src[dest]]:
                        src[dest] = j
                x = 0
                while x < width:
                    if src[x] >= 0:
                        x += 1
                        continue
                    left = x - 1
                    while x < width and src[x] < 0:
                        x += 1
                    if left < 0:
                        fill = src[x] if x < width else -1
                    elif x == width or disparity[y, src[left]] <= disparity[y, src[x]]:
                        fill = src[left]
                    else:
                        fill = src[x]
                    for j in range(left + 1, x):
                        src[j] = fill
                        hole[j] = 1
                for j in range(tile_w):
                    column = j + margin
                    base0 = src[column - 2]
                    base1 = src[column - 1]
                    base2 = src[column]
                    base3 = src[column + 1]
                    base4 = src[column + 2]
                    for channel in range(3):
                        if base2 < 0:
                            value = 0
                        elif hole[column] != 0:
                            sample0 = np.int32(0) if base0 < 0 else np.int32(color[y, base0, channel])
                            sample1 = np.int32(0) if base1 < 0 else np.int32(color[y, base1, channel])
                            sample2 = np.int32(color[y, base2, channel])
                            sample3 = np.int32(0) if base3 < 0 else np.int32(color[y, base3, channel])
                            sample4 = np.int32(0) if base4 < 0 else np.int32(color[y, base4, channel])
                            value = (8 + sample0 + 4 * sample1 + 6 * sample2 + 4 * sample3 + sample4) // 16
                        else:
                            value = color[y, base2, channel]
                        out[view, y, j, channel] = value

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


def default_async_readback() -> bool:
    """Use buffered OpenGL transfers for GPU-backed realtime streams."""
    return inference_device().type in {"cuda", "mps"}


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


def _render_views_sorted(color: np.ndarray, disparity: np.ndarray) -> np.ndarray:
    """Far-to-near splat. This is the picture the unsorted kernel has to match."""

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


def render_views_from_disparity(color: np.ndarray, disparity: np.ndarray) -> np.ndarray:
    """Splat 66 views from an already shaped disparity map.

    The Numba path scans each source row left to right and skips the row sort.
    The tiles stay unflipped; ``small_layers`` still flips them for the weave.
    """

    if not HAS_NUMBA:
        return _render_views_sorted(color, disparity)
    tiles = _tiles(disparity.shape[0])
    _fused_unsorted(
        np.ascontiguousarray(color),
        np.ascontiguousarray(disparity, dtype=np.float32),
        BETAS,
        tiles,
    )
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
    """Render one display-oriented frame into a woven panel image.

    ``output_size`` changes the weave framebuffer. The calibration uniforms
    stay in the panel's UV space, so a 1440×2304 video still lines up when
    the Go player scales it onto the 1440×2560 panel.
    """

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
        output_size: tuple[int, int] | None = None,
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
        self.weaver = ArrayWeaver(uniforms, async_readback, output_size)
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
