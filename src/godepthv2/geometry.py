"""Window, normalization, and lenticular quilt geometry constants.

The network reads a 176 by 256 portrait window. The central 140 columns cover
the display tile and 18 columns on each side provide disocclusion margin for
extreme views.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

INPUT_W = 176
INPUT_H = 256
TILE_W = 140
MARGIN = (INPUT_W - TILE_W) // 2
HEAD_W = INPUT_W // 2
HEAD_H = INPUT_H // 2
COLUMNS = 11
ROWS = 6
VIEW_COUNT = COLUMNS * ROWS
TILE_H_PX = 682
TARGET_ADJACENT_PX = 1.2 * (INPUT_H / TILE_H_PX)
BLUR_SIGMA = 6.0 * (INPUT_H / TILE_H_PX)
CACHE_HEIGHT = 768


@dataclass(frozen=True)
class QuiltLayout:
    """Tile packing dimensions for an 11x6 lenticular quilt."""

    columns: int = COLUMNS
    rows: int = ROWS
    tile_width: int = 372
    tile_height: int = TILE_H_PX

    @property
    def view_count(self) -> int:
        return self.columns * self.rows

    @property
    def canvas_width(self) -> int:
        return self.columns * self.tile_width

    @property
    def canvas_height(self) -> int:
        return self.rows * self.tile_height


DEFAULT_QUILT_LAYOUT = QuiltLayout()


def window_shape(image_w: int, image_h: int) -> tuple[int, int]:
    """Width and height of the 176:256 portrait window inside an image."""

    aspect = INPUT_W / INPUT_H
    if image_w / image_h >= aspect:
        height = image_h
        width = min(image_w, max(1, int(round(image_h * aspect))))
        return width, height
    width = image_w
    height = min(image_h, max(1, int(round(image_w / aspect))))
    return width, height


def window_at_scale(image_w: int, image_h: int, scale: float, rng: np.random.Generator) -> tuple[int, int, int, int]:
    """One 176:256 window at a fixed scale with a random position."""

    full_w, full_h = window_shape(image_w, image_h)
    win_h = max(64, int(round(full_h * scale)))
    win_w = max(64, int(round(win_h * INPUT_W / INPUT_H)))
    if win_w > image_w:
        win_w = image_w
        win_h = max(64, int(round(win_w * INPUT_H / INPUT_W)))
    win_h = min(win_h, image_h)
    win_w = min(win_w, image_w)
    x = int(rng.integers(0, max(image_w - win_w, 0) + 1))
    y = int(rng.integers(0, max(image_h - win_h, 0) + 1))
    return x, y, win_w, win_h


def train_window(image_w: int, image_h: int, scale_min: float = 0.4) -> tuple[int, int, int, int]:
    """Draw a random-scale 176:256 crop inside an image."""

    full_w, full_h = window_shape(image_w, image_h)
    scale = float(np.random.uniform(scale_min, 1.0))
    win_h = max(64, int(round(full_h * scale)))
    win_w = max(64, int(round(win_h * INPUT_W / INPUT_H)))
    if win_w > image_w:
        win_w = image_w
        win_h = max(64, int(round(win_w * INPUT_H / INPUT_W)))
    win_h = min(win_h, image_h)
    win_w = min(win_w, image_w)
    x = int(np.random.randint(0, max(image_w - win_w, 0) + 1))
    y = int(np.random.randint(0, max(image_h - win_h, 0) + 1))
    return x, y, win_w, win_h


def window_origin(
    image_w: int,
    image_h: int,
    win_w: int,
    win_h: int,
    x: int | None = None,
    y: int | None = None,
) -> tuple[int, int]:
    """Top-left corner of the window, centering any omitted axis."""

    max_x = max(image_w - win_w, 0)
    max_y = max(image_h - win_h, 0)
    if x is None:
        x = max_x // 2
    if y is None:
        y = max_y // 2
    return int(np.clip(x, 0, max_x)), int(np.clip(y, 0, max_y))


def scale_to_unit(depth: np.ndarray) -> np.ndarray:
    """Scale a relative depth map to [0, 1] using the 1st and 99th percentiles."""

    low = float(np.percentile(depth, 1))
    high = float(np.percentile(depth, 99))
    if high - low < 1e-6:
        return np.zeros_like(depth, dtype=np.float32)
    scaled = (depth.astype(np.float32) - low) / (high - low)
    return np.clip(scaled, 0.0, 1.0).astype(np.float32)


def resize_rgb(rgb: np.ndarray, width: int, height: int) -> np.ndarray:
    return cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)


def cover_rgb(rgb: np.ndarray, width: int = INPUT_W, height: int = INPUT_H) -> np.ndarray:
    """Scale an image so it covers ``width`` by ``height``, then center-crop.

    Area filtering does the scale. A wide image loses the sides. A tall image
    loses the top and bottom. The crop is not stretched.
    """

    src_h, src_w = rgb.shape[:2]
    if src_w < 1 or src_h < 1:
        raise ValueError("image has no pixels")
    scale = max(width / src_w, height / src_h)
    resized_w = max(width, int(round(src_w * scale)))
    resized_h = max(height, int(round(src_h * scale)))
    resized = resize_rgb(rgb, resized_w, resized_h)
    x = max(0, (resized.shape[1] - width) // 2)
    y = max(0, (resized.shape[0] - height) // 2)
    crop = np.ascontiguousarray(resized[y : y + height, x : x + width])
    if crop.shape[0] != height or crop.shape[1] != width:
        crop = np.ascontiguousarray(resize_rgb(crop, width, height))
    return crop


def resize_depth(depth: np.ndarray, width: int, height: int) -> np.ndarray:
    return cv2.resize(depth, (width, height), interpolation=cv2.INTER_LINEAR)


def cache_size(image_w: int, image_h: int) -> tuple[int, int]:
    """Target teacher-cache size capped at CACHE_HEIGHT."""

    if image_h <= CACHE_HEIGHT:
        return image_w, image_h
    width = max(1, int(round(image_w * CACHE_HEIGHT / image_h)))
    return width, CACHE_HEIGHT


def map_box(
    x: int,
    y: int,
    win_w: int,
    win_h: int,
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> tuple[int, int, int, int]:
    """Map a rectangle from source image coordinates into cached depth coordinates."""

    x0 = int(np.clip(round(x * dst_w / src_w), 0, dst_w - 1))
    y0 = int(np.clip(round(y * dst_h / src_h), 0, dst_h - 1))
    x1 = int(np.clip(round((x + win_w) * dst_w / src_w), x0 + 1, dst_w))
    y1 = int(np.clip(round((y + win_h) * dst_h / src_h), y0 + 1, dst_h))
    return x0, y0, x1, y1
