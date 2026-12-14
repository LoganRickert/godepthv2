"""Low-overhead host depth and view-synthesis helpers with pure-Python fallback."""

from __future__ import annotations

import queue
import threading

import cv2
import numpy as np
import torch

from godepthv2.cy_fast import CythonPacker, crop_plain, flip_woven, place_flipped
from godepthv2.fast_views import BETAS, HAS_NUMBA, _workspace
from godepthv2.geometry import INPUT_H, INPUT_W, MARGIN, TILE_W, VIEW_COUNT
from godepthv2.preview import render_views as _py_render_views
from godepthv2.preview import shape_disparity, upsample_depth

if HAS_NUMBA:
    from godepthv2.fast_views import _render_wide

_TILES = None
_BLEND = None


def _tiles(height: int) -> np.ndarray:
    global _TILES
    if _TILES is None or _TILES.shape[1] != height:
        _TILES = np.zeros((VIEW_COUNT, height, TILE_W, 3), np.uint8)
    return _TILES


def _blend(height: int, width: int) -> np.ndarray:
    global _BLEND
    if _BLEND is None or _BLEND.shape != (height, width, 3):
        _BLEND = np.empty((height, width, 3), np.uint8)
    return _BLEND


def render_views(color: np.ndarray, nearer: np.ndarray) -> list[np.ndarray]:
    """Render 66 view tiles using `cv2.copyTo` hole masking when Numba is available."""

    if not HAS_NUMBA:
        return _py_render_views(color, nearer)
    disparity = shape_disparity(nearer)
    order = np.argsort(disparity, axis=1)
    height, width = disparity.shape
    canvases, holes, hole_flags, _tiles_unused, depth_maps, known_maps = _workspace(height, width)
    _render_wide(color, disparity, order, BETAS, canvases, holes, hole_flags, depth_maps, known_maps)
    tiles = _tiles(height)
    blend = _blend(height, width)
    x0 = MARGIN
    views = []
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
        views.append(tile)
    return views


class FastDepth:
    """Reused host buffers for repeated single-frame student inference."""

    def __init__(self, model: torch.nn.Module, device: torch.device) -> None:
        self.model = model
        self.device = device
        pin = device.type == "cuda"
        self.host = torch.empty((INPUT_H, INPUT_W, 3), dtype=torch.float32, pin_memory=pin)
        self.out = torch.empty((INPUT_H, INPUT_W), dtype=torch.float32, pin_memory=pin)

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        host = self.host.numpy()
        np.copyto(host, rgb, casting="unsafe")
        host /= np.float32(255.0)
        tensor = self.host.to(self.device, non_blocking=self.device.type == "cuda").permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            pred = upsample_depth(self.model(tensor))
        self.out.copy_(pred[0, 0], non_blocking=False)
        return self.out.numpy()


class PrefetchStream:
    """Read the next video frame on a background thread while the current frame runs."""

    def __init__(self, stream) -> None:
        self.stream = stream
        self.frames: queue.Queue = queue.Queue(maxsize=2)
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._run, name="decode-prefetch", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        try:
            while True:
                frame = self.stream.read()
                self.frames.put(frame)
                if frame is None:
                    break
        except BaseException as exc:  # noqa: BLE001 - propagate reader error to consumer
            self.error = exc
            self.frames.put(None)

    def read(self):
        frame = self.frames.get()
        if self.error is not None:
            raise self.error
        return frame

    def close(self) -> None:
        self.stream.close()
        self.thread.join(timeout=30)


class FastPacker(CythonPacker):
    """Skip redundant contiguous copies when resized tiles are already C-contiguous."""

    def pack(self, views: list[np.ndarray], flipped: bool = False) -> np.ndarray:
        layout = self.layout
        canvas = self.canvas

        def place(index: int) -> None:
            view = views[index]
            if (view.shape[1], view.shape[0]) != (layout.tile_width, layout.tile_height):
                shrinking = view.shape[1] >= layout.tile_width and view.shape[0] >= layout.tile_height
                tile = cv2.resize(
                    view,
                    (layout.tile_width, layout.tile_height),
                    interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR,
                )
            else:
                tile = view
            column = index % layout.columns
            row_from_bottom = index // layout.columns
            x = column * layout.tile_width
            if flipped:
                y = row_from_bottom * layout.tile_height
                if not tile.flags["C_CONTIGUOUS"]:
                    tile = np.ascontiguousarray(tile)
                place_flipped(canvas, tile, x, y)
            else:
                y = layout.canvas_height - (row_from_bottom + 1) * layout.tile_height
                canvas[y : y + layout.tile_height, x : x + layout.tile_width] = tile

        list(self.pool.map(place, range(len(views))))
        return canvas


def weave_uploaded(weaver, flipped: np.ndarray) -> np.ndarray:
    """Upload a flipped quilt texture, render the lenticular shader, and flip readback."""

    height, width = flipped.shape[:2]
    if weaver.texture is None or weaver.texture.size != (width, height):
        if weaver.texture is not None:
            weaver.texture.release()
        weaver.texture = weaver.context.texture((width, height), 3, flipped)
        weaver.texture.filter = (weaver.moderngl.LINEAR, weaver.moderngl.LINEAR)
        weaver.texture.repeat_x = False
        weaver.texture.repeat_y = False
    else:
        weaver.texture.write(flipped)
    weaver.framebuffer.use()
    weaver.context.viewport = (0, 0, weaver.screen_w, weaver.screen_h)
    weaver.texture.use(0)
    weaver.quad.render(weaver.moderngl.TRIANGLES)
    raw = weaver.framebuffer.read(components=3, alignment=1)
    return flip_woven(raw, weaver.screen_h, weaver.screen_w)
