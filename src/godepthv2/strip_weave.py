"""Row-wise lenticular weaving without allocating a full 66-view quilt."""

from __future__ import annotations

import time

import numpy as np

from godepthv2.geometry import MARGIN, TILE_W, VIEW_COUNT
from godepthv2.preview import _fill_holes, shape_disparity

BETAS = np.linspace(-1.0, 1.0, VIEW_COUNT, dtype=np.float32)


def splat_row(
    color_row: np.ndarray,
    disparity_row: np.ndarray,
    beta: float,
    order: np.ndarray | None = None,
) -> np.ndarray:
    """Splat one source row back-to-front and fill disocclusion holes."""

    width = disparity_row.shape[0]
    if order is None:
        order = np.argsort(disparity_row)
    columns = np.arange(width, dtype=np.float32)
    dest = np.rint(columns[order] - disparity_row[order] * beta).astype(np.int32)
    valid = (dest >= 0) & (dest < width)
    dest = dest[valid]
    src = order[valid]
    canvas = np.zeros((width, 3), np.uint8)
    depth_at = np.full(width, np.float32(1e9), np.float32)
    known = np.zeros(width, dtype=bool)
    canvas[dest] = color_row[src]
    depth_at[dest] = disparity_row[src]
    known[dest] = True
    filled = _fill_holes(canvas[None], depth_at[None], known[None])
    return filled[0]


def view_row(color: np.ndarray, disparity: np.ndarray, beta: float, row: int, order: np.ndarray | None = None) -> np.ndarray:
    wide = splat_row(color[row], disparity[row], beta, order)
    return wide[MARGIN : MARGIN + TILE_W]


def pack_rows(rows: list[np.ndarray]) -> np.ndarray:
    tile_w = rows[0].shape[0]
    packed = np.zeros((len(rows), tile_w, 3), np.uint8)
    for index, row in enumerate(rows):
        packed[index] = row
    return packed


def sample_packed(packed: np.ndarray, uv_x: np.ndarray, view_index: np.ndarray) -> np.ndarray:
    tile_w = packed.shape[1]
    x = np.clip(np.rint(uv_x * (tile_w - 1)).astype(np.int32), 0, tile_w - 1)
    return packed[view_index, x]


def sample_direct(
    color: np.ndarray,
    disparity: np.ndarray,
    uv_x: np.ndarray,
    uv_y: np.ndarray,
    view_index: np.ndarray,
) -> np.ndarray:
    height = color.shape[0]
    row = np.clip(np.rint(uv_y * (height - 1)).astype(np.int32), 0, height - 1)
    local_x = np.clip(np.rint(uv_x * (TILE_W - 1)).astype(np.int32), 0, TILE_W - 1)
    output = np.zeros(uv_x.shape + (3,), np.uint8)
    for view in np.unique(view_index):
        mask = view_index == view
        beta = float(BETAS[int(view)])
        for source_row in np.unique(row[mask]):
            both = mask & (row == source_row)
            rendered = view_row(color, disparity, beta, int(source_row))
            output[both] = rendered[local_x[both]]
    return output


def quilt_rows(color: np.ndarray, disparity: np.ndarray, row: int) -> np.ndarray:
    rows = [view_row(color, disparity, float(beta), row) for beta in BETAS]
    return pack_rows(rows)


def _fract_view(view: np.ndarray) -> np.ndarray:
    shifted = view + np.ceil(np.abs(view))
    return shifted - np.floor(shifted)


def screen_channels(j_from_bottom: int, uniforms: dict, layout) -> list[tuple[np.ndarray, np.ndarray]]:
    """Continuous quilt-texel coordinates for one screen row per RGB subpixel."""

    screen_w, screen_h = uniforms["screenSize"]
    columns, rows, view_count = uniforms["tile"]
    portion_x, portion_y = uniforms["viewPortion"]
    canvas_w = layout.canvas_width
    canvas_h = layout.canvas_height
    uv_x = (np.arange(int(screen_w), dtype=np.float32) + np.float32(0.5)) / np.float32(screen_w)
    uv_y = np.float32((j_from_bottom + 0.5) / screen_h)
    if uniforms["flipImageX"]:
        uv_x = np.float32(1.0) - uv_x
    if uniforms["flipImageY"]:
        uv_y = np.float32(1.0) - uv_y
    coordinates = []
    for channel in range(3):
        offset_x = np.float32(channel) * np.float32(uniforms["subp"])
        view = (uv_x + offset_x + uv_y * np.float32(uniforms["tilt"])) * np.float32(uniforms["pitch"]) - np.float32(
            uniforms["center"]
        )
        view = _fract_view(view.astype(np.float32))
        if uniforms["invView"]:
            view = np.float32(1.0) - view
        view_index = view * np.float32(view_count)
        z = np.clip(np.floor(view_index), 0.0, np.float32(view_count) - np.float32(1.0))
        tile_x = np.mod(z, np.float32(columns))
        tile_y = np.floor(z / np.float32(columns))
        quilt_u = (tile_x + uv_x) / np.float32(columns) * np.float32(portion_x)
        quilt_v = (tile_y + uv_y) / np.float32(rows) * np.float32(portion_y)
        texel_x = quilt_u * np.float32(canvas_w) - np.float32(0.5)
        texel_y = np.float32(canvas_h) - np.float32(0.5) - quilt_v * np.float32(canvas_h)
        coordinates.append((texel_x, np.broadcast_to(texel_y, texel_x.shape).copy()))
    return coordinates


def _round_unorm(values: np.ndarray) -> np.ndarray:
    return np.clip(np.floor(values + 0.5), 0, 255).astype(np.uint8)


def _rows_used(y: np.ndarray, height: int) -> set[int]:
    clipped = np.clip(y, 0.0, height - 1)
    y0 = np.floor(clipped).astype(np.int32)
    y1 = np.minimum(y0 + 1, height - 1)
    return {int(value) for value in y0} | {int(value) for value in y1}


def _upsample_native_row(native: np.ndarray, tile_w: int) -> np.ndarray:
    src_w = native.shape[0]
    dx = np.arange(tile_w, dtype=np.float32)
    sx = (dx + np.float32(0.5)) * np.float32(src_w) / np.float32(tile_w) - np.float32(0.5)
    sx = np.clip(sx, 0.0, np.float32(src_w - 1))
    x0 = np.floor(sx).astype(np.int32)
    x1 = np.minimum(x0 + 1, src_w - 1)
    wx = (sx - x0).astype(np.float32)[:, None]
    blended = native[x0].astype(np.float32) * (1.0 - wx) + native[x1].astype(np.float32) * wx
    return _round_unorm(blended)


def _source_blend(local: int, src_h: int, tile_h: int) -> tuple[int, int, float]:
    sy = (local + 0.5) * src_h / tile_h - 0.5
    sy = min(max(sy, 0.0), float(src_h - 1))
    y0 = int(np.floor(sy))
    y1 = y0 + 1 if y0 + 1 < src_h else src_h - 1
    return y0, y1, float(sy - y0)


class RowStripWeaver:
    """Scanline lenticular weaver that never materializes the full 66-view quilt."""

    def __init__(self, uniforms: dict, layout) -> None:
        self.uniforms = uniforms
        self.layout = layout
        self.screen_w, self.screen_h = (int(value) for value in uniforms["screenSize"])
        self.rows: list[dict] = []
        for j_from_bottom in range(self.screen_h):
            channels = screen_channels(j_from_bottom, uniforms, layout)
            used: set[int] = set()
            clipped = []
            for x, y in channels:
                used |= _rows_used(y, layout.canvas_height)
                clipped.append((x, y))
            plan = []
            needed: set[tuple[int, int]] = set()
            for cy in sorted(used):
                row_from_bottom = (layout.canvas_height - 1 - cy) // layout.tile_height
                local = cy - (layout.canvas_height - (row_from_bottom + 1) * layout.tile_height)
                y0, y1, fy = _source_blend(int(local), 256, layout.tile_height)
                views = []
                for column in range(layout.columns):
                    view = row_from_bottom * layout.columns + column
                    views.append(view)
                    needed.add((view, y0))
                    needed.add((view, y1))
                plan.append((cy, y0, y1, fy, views))
            ordered = sorted(used)
            index = {cy: position for position, cy in enumerate(ordered)}
            taps = []
            height = layout.canvas_height
            width = layout.canvas_width
            for x, y in clipped:
                yy = np.clip(y, 0.0, height - 1)
                xx = np.clip(x, 0.0, width - 1)
                y0 = np.floor(yy).astype(np.int32)
                y1 = np.minimum(y0 + 1, height - 1)
                x0 = np.floor(xx).astype(np.int32)
                x1 = np.minimum(x0 + 1, width - 1)
                taps.append(
                    {
                        "x0": x0,
                        "x1": x1,
                        "iy0": np.fromiter((index[int(value)] for value in y0), dtype=np.int32, count=y0.shape[0]),
                        "iy1": np.fromiter((index[int(value)] for value in y1), dtype=np.int32, count=y1.shape[0]),
                        "wx": (xx - x0).astype(np.float32)[:, None],
                        "wy": (yy - y0).astype(np.float32)[:, None],
                    }
                )
            self.rows.append({"used": ordered, "plan": plan, "needed": needed, "taps": taps})

    def weave(self, color: np.ndarray, nearer: np.ndarray) -> tuple[np.ndarray, dict]:
        shape_start = time.perf_counter()
        disparity = shape_disparity(nearer)
        orders = [np.argsort(disparity[row]) for row in range(disparity.shape[0])]
        shape_ms = (time.perf_counter() - shape_start) * 1000.0
        native: dict[tuple[int, int], np.ndarray] = {}
        wide: dict[tuple[int, int], np.ndarray] = {}
        splat_count = 0
        splat_start = time.perf_counter()
        for spec in self.rows:
            for key in spec["needed"]:
                if key in native:
                    continue
                view, source_row = key
                native[key] = view_row(color, disparity, float(BETAS[view]), source_row, orders[source_row])
                wide[key] = _upsample_native_row(native[key], self.layout.tile_width)
                splat_count += 1
        splat_ms = (time.perf_counter() - splat_start) * 1000.0
        image = np.zeros((self.screen_h, self.screen_w, 3), np.uint8)
        sample_start = time.perf_counter()
        peak = sum(item.nbytes for item in native.values()) + sum(item.nbytes for item in wide.values())
        for j_from_bottom, spec in enumerate(self.rows):
            canvas = np.zeros((len(spec["used"]), self.layout.canvas_width, 3), np.uint8)
            slot = {cy: position for position, cy in enumerate(spec["used"])}
            for cy, y0, y1, fy, views in spec["plan"]:
                row = canvas[slot[cy]]
                for column, view in enumerate(views):
                    top = wide[(view, y0)].astype(np.float32)
                    bottom = wide[(view, y1)].astype(np.float32)
                    blended = top * (1.0 - fy) + bottom * fy
                    x0 = column * self.layout.tile_width
                    row[x0 : x0 + self.layout.tile_width] = _round_unorm(blended)
            samples = []
            for tap in spec["taps"]:
                top = (
                    canvas[tap["iy0"], tap["x0"]].astype(np.float32) * (1.0 - tap["wx"])
                    + canvas[tap["iy0"], tap["x1"]].astype(np.float32) * tap["wx"]
                )
                bottom = (
                    canvas[tap["iy1"], tap["x0"]].astype(np.float32) * (1.0 - tap["wx"])
                    + canvas[tap["iy1"], tap["x1"]].astype(np.float32) * tap["wx"]
                )
                samples.append(top * (1.0 - tap["wy"]) + bottom * tap["wy"])
            mixed = np.stack(
                [samples[int(self.uniforms["ri"])][:, 0], samples[1][:, 1], samples[int(self.uniforms["bi"])][:, 2]],
                axis=1,
            )
            image[self.screen_h - 1 - j_from_bottom] = _round_unorm(mixed)
        sample_ms = (time.perf_counter() - sample_start) * 1000.0
        peak = max(peak, peak + int(image.nbytes))
        return image, {
            "splat_rows": splat_count,
            "peak_working_bytes": int(peak),
            "output_frame_bytes": int(image.nbytes),
            "view_images": 0,
            "quilt_bytes": 0,
            "shape_ms": shape_ms,
            "splat_ms": splat_ms,
            "sample_ms": sample_ms,
        }
