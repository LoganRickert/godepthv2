"""Accelerated view crop, quilt pack, and readback flip with NumPy fallback."""

from __future__ import annotations

import cv2
import numpy as np

from godepthv2.fast_views import BETAS, HAS_NUMBA, QuiltPacker, _workspace
from godepthv2.geometry import MARGIN, TILE_W, VIEW_COUNT
from godepthv2.preview import render_views as _py_render_views
from godepthv2.preview import shape_disparity

if HAS_NUMBA:
    from godepthv2.fast_views import _render_wide

try:
    from godepthv2.cy_views import crop_holes, crop_plain, flip_readback, place_flipped

    HAS_CYTHON = True
except ImportError:  # pragma: no cover - pure NumPy fallback
    HAS_CYTHON = False

    def crop_plain(wide: np.ndarray, tile: np.ndarray, x0: int) -> None:
        tile[:] = wide[:, x0 : x0 + tile.shape[1]]

    def crop_holes(wide: np.ndarray, softened: np.ndarray, holes: np.ndarray, tile: np.ndarray, x0: int) -> None:
        w = tile.shape[1]
        mask = holes[:, x0 : x0 + w].astype(bool)
        tile[:] = np.where(mask[:, :, None], softened[:, x0 : x0 + w], wide[:, x0 : x0 + w])

    def place_flipped(canvas: np.ndarray, tile: np.ndarray, x: int, y: int) -> None:
        h, w = tile.shape[:2]
        canvas[y : y + h, x : x + w] = tile[::-1]

    def flip_readback(src: np.ndarray, dst: np.ndarray) -> None:
        dst[:] = src[::-1]


_TILES = None
_FLIPPED = None


def _tiles(height: int) -> np.ndarray:
    global _TILES
    if _TILES is None or _TILES.shape[1] != height:
        _TILES = np.zeros((VIEW_COUNT, height, TILE_W, 3), np.uint8)
    return _TILES


def render_views(color: np.ndarray, nearer: np.ndarray) -> list[np.ndarray]:
    """Render 66 view tiles using Numba + Cython when compiled, else NumPy."""

    if not HAS_NUMBA:
        return _py_render_views(color, nearer)
    disparity = shape_disparity(nearer)
    order = np.argsort(disparity, axis=1)
    height, width = disparity.shape
    canvases, holes, hole_flags, _tiles_unused, depth_maps, known_maps = _workspace(height, width)
    _render_wide(color, disparity, order, BETAS, canvases, holes, hole_flags, depth_maps, known_maps)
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


class CythonPacker(QuiltPacker):
    """Threaded tile packer with Cython vertical flip when compiled."""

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
                place_flipped(canvas, np.ascontiguousarray(tile), x, y)
            else:
                y = layout.canvas_height - (row_from_bottom + 1) * layout.tile_height
                canvas[y : y + layout.tile_height, x : x + layout.tile_width] = tile

        list(self.pool.map(place, range(len(views))))
        return canvas


def flip_woven(raw: np.ndarray | bytes, height: int, width: int) -> np.ndarray:
    """Flip an OpenGL RGB readback into a reused top-origin buffer."""

    global _FLIPPED
    if _FLIPPED is None or _FLIPPED.shape != (height, width, 3):
        _FLIPPED = np.empty((height, width, 3), np.uint8)
    src = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
    flip_readback(src, _FLIPPED)
    return _FLIPPED
