"""Compiled 66-view splatting and threaded quilt packing with pure-Python fallback."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from godepthv2.geometry import MARGIN, TILE_W, VIEW_COUNT, QuiltLayout
from godepthv2.preview import render_views as _py_render_views
from godepthv2.preview import shape_disparity

try:
    from numba import njit, prange

    HAS_NUMBA = True
except ImportError:  # pragma: no cover - optional accelerator
    HAS_NUMBA = False

BETAS = np.linspace(-1.0, 1.0, VIEW_COUNT, dtype=np.float32)
_PACK_WORKERS = 16
_WORK = None


if HAS_NUMBA:

    @njit(cache=True)
    def _splat_one(color, disparity, order, beta, canvas, depth_at, known):
        height, width = disparity.shape
        canvas[:, :, :] = 0
        known[:, :] = 0
        for y in range(height):
            for x in range(width):
                depth_at[y, x] = np.float32(1.0e9)
            for i in range(width):
                src = order[y, i]
                dest = int(np.rint(np.float32(src) - disparity[y, src] * beta))
                if dest < 0 or dest >= width:
                    continue
                canvas[y, dest, 0] = color[y, src, 0]
                canvas[y, dest, 1] = color[y, src, 1]
                canvas[y, dest, 2] = color[y, src, 2]
                depth_at[y, dest] = disparity[y, src]
                known[y, dest] = 1

    @njit(cache=True)
    def _fill_nearest(canvas, depth_at, known, holes):
        height, width = known.shape
        any_hole = 0
        for y in range(height):
            present = 0
            for x in range(width):
                if known[y, x] == 0:
                    holes[y, x] = 1
                    any_hole = 1
                else:
                    holes[y, x] = 0
                    present += 1
            if present == 0 or present == width:
                continue
            left_of = np.empty(width, np.int32)
            right_of = np.empty(width, np.int32)
            last = -1
            for x in range(width):
                if known[y, x]:
                    last = x
                left_of[x] = last
            last = -1
            x = width - 1
            while x >= 0:
                if known[y, x]:
                    last = x
                right_of[x] = last
                x -= 1
            for x in range(width):
                if known[y, x]:
                    continue
                left = left_of[x]
                right = right_of[x]
                if left < 0:
                    choose = right
                elif right < 0:
                    choose = left
                elif depth_at[y, left] <= depth_at[y, right]:
                    choose = left
                else:
                    choose = right
                canvas[y, x, 0] = canvas[y, choose, 0]
                canvas[y, x, 1] = canvas[y, choose, 1]
                canvas[y, x, 2] = canvas[y, choose, 2]
        return any_hole

    @njit(cache=True, parallel=True)
    def _render_wide(color, disparity, order, betas, canvases, holes, hole_flags, depth_maps, known_maps):
        for view in prange(betas.shape[0]):
            canvas = canvases[view]
            depth_at = depth_maps[view]
            known = known_maps[view]
            _splat_one(color, disparity, order, betas[view], canvas, depth_at, known)
            hole_flags[view] = _fill_nearest(canvas, depth_at, known, holes[view])


def _workspace(
    height: int, width: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    global _WORK
    if _WORK is None or _WORK[0].shape[1:] != (height, width, 3):
        canvases = np.zeros((VIEW_COUNT, height, width, 3), np.uint8)
        holes = np.zeros((VIEW_COUNT, height, width), np.uint8)
        hole_flags = np.zeros(VIEW_COUNT, np.uint8)
        tiles = np.zeros((VIEW_COUNT, height, TILE_W, 3), np.uint8)
        depth_maps = np.empty((VIEW_COUNT, height, width), np.float32)
        known_maps = np.zeros((VIEW_COUNT, height, width), np.uint8)
        _WORK = (canvases, holes, hole_flags, tiles, depth_maps, known_maps)
    return _WORK


def compile_views(color: np.ndarray, nearer: np.ndarray) -> None:
    """Warm up the compiled splat kernels before timing."""

    render_views(color, nearer)


def render_views(color: np.ndarray, nearer: np.ndarray) -> list[np.ndarray]:
    """Render 66 view tiles matching `preview.render_views`."""

    if not HAS_NUMBA:
        return _py_render_views(color, nearer)
    disparity = shape_disparity(nearer)
    order = np.argsort(disparity, axis=1)
    height, width = disparity.shape
    canvases, holes, hole_flags, tiles, depth_maps, known_maps = _workspace(height, width)
    _render_wide(color, disparity, order, BETAS, canvases, holes, hole_flags, depth_maps, known_maps)
    views = []
    x0 = MARGIN
    x1 = MARGIN + TILE_W
    for index in range(VIEW_COUNT):
        wide = canvases[index]
        tile = tiles[index]
        if hole_flags[index]:
            softened = cv2.GaussianBlur(wide, (5, 1), 0)
            mask = holes[index].astype(bool)
            wide = wide.copy()
            wide[mask] = softened[mask]
        tile[:] = wide[:, x0:x1]
        views.append(tile.copy())
    return views


class QuiltPacker:
    """Resize and pack 66 tiles into a quilt buffer using a thread pool."""

    def __init__(self, layout: QuiltLayout, workers: int = _PACK_WORKERS) -> None:
        self.layout = layout
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="quilt-pack")
        self.canvas = np.zeros((layout.canvas_height, layout.canvas_width, 3), np.uint8)

    def close(self) -> None:
        self.pool.shutdown(wait=True)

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
                tile = np.flipud(tile)
                y = row_from_bottom * layout.tile_height
            else:
                y = layout.canvas_height - (row_from_bottom + 1) * layout.tile_height
            canvas[y : y + layout.tile_height, x : x + layout.tile_width] = tile

        list(self.pool.map(place, range(len(views))))
        return canvas
