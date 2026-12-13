"""Disparity shaping, multi-view splatting, colorization, and inference helpers."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from godepthv2.geometry import (
    BLUR_SIGMA,
    COLUMNS,
    INPUT_H,
    INPUT_W,
    MARGIN,
    ROWS,
    TARGET_ADJACENT_PX,
    TILE_W,
    VIEW_COUNT,
    scale_to_unit,
)


def to_unit_depth(nearer: np.ndarray) -> np.ndarray:
    return scale_to_unit(nearer)


def shape_disparity(nearer: np.ndarray, blur: bool = True) -> np.ndarray:
    """Center disparity on the upper-middle focal band and scale across the view fan."""

    raw = scale_to_unit(nearer)
    height, width = raw.shape
    y0, y1 = int(height * 0.18), int(height * 0.50)
    x0, x1 = int(width * 0.20), int(width * 0.80)
    focus = float(np.median(raw[y0:y1, x0:x1]))
    spread = float(np.percentile(raw, 95) - np.percentile(raw, 5))
    steps = VIEW_COUNT - 1
    scale = 1.0 if spread < 1e-4 else (TARGET_ADJACENT_PX * steps) / (2.0 * spread)
    shaped = (raw - np.float32(focus)) * np.float32(scale)
    if not blur:
        return shaped.astype(np.float32)
    return cv2.GaussianBlur(shaped.astype(np.float32), (0, 0), BLUR_SIGMA)


def _fill_holes(canvas: np.ndarray, depth_at: np.ndarray, known: np.ndarray) -> np.ndarray:
    holes = ~known
    if not np.any(holes):
        return canvas
    height, _width = holes.shape
    for y in range(height):
        if not holes[y].any():
            continue
        present = np.flatnonzero(known[y])
        if present.size == 0:
            continue
        missing = np.flatnonzero(holes[y])
        left = np.clip(np.searchsorted(present, missing, side="left") - 1, 0, present.size - 1)
        right = np.clip(np.searchsorted(present, missing, side="right"), 0, present.size - 1)
        left_x = present[left]
        right_x = present[right]
        choose = np.where(depth_at[y, left_x] <= depth_at[y, right_x], left_x, right_x)
        canvas[y, missing] = canvas[y, choose]
    softened = cv2.GaussianBlur(canvas, (5, 1), 0)
    canvas[holes] = softened[holes]
    return canvas


def _splat_view(color: np.ndarray, disparity: np.ndarray, order: np.ndarray, beta: float) -> np.ndarray:
    height, width = disparity.shape
    canvas = np.zeros_like(color)
    depth_at = np.full((height, width), np.float32(1e9), np.float32)
    known = np.zeros((height, width), dtype=bool)
    columns = np.arange(width, dtype=np.float32)
    for y in range(height):
        src = order[y]
        dest = np.rint(columns[src] - disparity[y, src] * beta).astype(np.int32)
        valid = (dest >= 0) & (dest < width)
        dest = dest[valid]
        src = src[valid]
        canvas[y, dest] = color[y, src]
        depth_at[y, dest] = disparity[y, src]
        known[y, dest] = True
    return _fill_holes(canvas, depth_at, known)


def extreme_tiles(color: np.ndarray, nearer: np.ndarray, blur: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Left and right extreme-view central tile crops."""

    disparity = shape_disparity(nearer, blur=blur)
    order = np.argsort(disparity, axis=1)
    x0 = MARGIN
    x1 = MARGIN + TILE_W
    left = _splat_view(color, disparity, order, -1.0)[:, x0:x1]
    right = _splat_view(color, disparity, order, 1.0)[:, x0:x1]
    return left, right


def render_views(color: np.ndarray, nearer: np.ndarray) -> list[np.ndarray]:
    """Splat 66 views of the wide window and crop the central tile of each."""

    disparity = shape_disparity(nearer)
    order = np.argsort(disparity, axis=1)
    betas = np.linspace(-1.0, 1.0, VIEW_COUNT, dtype=np.float32)
    views = []
    x0 = MARGIN
    x1 = MARGIN + TILE_W
    for beta in betas:
        wide = _splat_view(color, disparity, order, float(beta))
        views.append(wide[:, x0:x1])
    return views


def pack_quilt(views: list[np.ndarray]) -> np.ndarray:
    """Pack 66 views with view 0 at the bottom-left into an 11x6 quilt."""

    tile_h, tile_w = views[0].shape[:2]
    canvas = np.zeros((ROWS * tile_h, COLUMNS * tile_w, 3), dtype=np.uint8)
    for index, view in enumerate(views):
        column = index % COLUMNS
        row_from_bottom = index // COLUMNS
        x = column * tile_w
        y = canvas.shape[0] - (row_from_bottom + 1) * tile_h
        canvas[y : y + tile_h, x : x + tile_w] = view
    return canvas


def colorize(depth: np.ndarray) -> np.ndarray:
    span = float(depth.max() - depth.min())
    if span < 1e-8:
        norm = np.zeros_like(depth, np.uint8)
    else:
        norm = np.clip((depth - depth.min()) / span * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)


def upsample_depth(pred: torch.Tensor) -> torch.Tensor:
    """Bilinear lift from the exported head to the 176x256 portrait window."""

    lifted = F.interpolate(pred, size=(INPUT_H, INPUT_W), mode="bilinear", align_corners=False)
    return lifted.clamp(0.0, 1.0)


def predict_depth(model: torch.nn.Module, rgb: np.ndarray, device: torch.device) -> np.ndarray:
    array = rgb.astype(np.float32)
    if array.max() > 1.5:
        array = array / 255.0
    tensor = torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        pred = upsample_depth(model(tensor))
    return pred[0, 0].detach().float().cpu().numpy()


def depth_panel(rgb: np.ndarray, student: np.ndarray, teacher: np.ndarray) -> np.ndarray:
    height = 640
    width = int(round(rgb.shape[1] * height / rgb.shape[0]))
    photo = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    gap = np.full((height, 8, 3), 255, np.uint8)
    parts = [
        photo,
        gap,
        cv2.resize(colorize(student), (width, height), interpolation=cv2.INTER_NEAREST),
        gap,
        cv2.resize(colorize(teacher), (width, height), interpolation=cv2.INTER_AREA),
    ]
    return np.concatenate(parts, axis=1)


def quilt_pair(color: np.ndarray, student: np.ndarray, teacher: np.ndarray) -> np.ndarray:
    left = pack_quilt(render_views(color, student))
    right = pack_quilt(render_views(color, teacher))
    preview_w = 900

    def shrink(quilt: np.ndarray) -> np.ndarray:
        height = int(round(quilt.shape[0] * preview_w / quilt.shape[1]))
        return cv2.resize(quilt, (preview_w, height), interpolation=cv2.INTER_AREA)

    return np.concatenate([shrink(left), shrink(right)], axis=1)


def write_rgb(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
