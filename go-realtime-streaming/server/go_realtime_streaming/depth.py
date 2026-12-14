"""Focus, depth gain, and depth-ease shaping for the live GoDepthV2 path."""

from __future__ import annotations

import cv2
import numpy as np

from godepthv2.geometry import BLUR_SIGMA, TARGET_ADJACENT_PX, VIEW_COUNT, scale_to_unit

DEFAULT_DEPTH = 150.0
DEFAULT_EASE = 80.0
MAX_DEPTH = 200.0
MAX_EASE = 100.0


def default_focus(raw: np.ndarray) -> float:
    """Return the upper-middle median of a unit-scaled depth map."""

    height, width = raw.shape
    y0, y1 = int(height * 0.18), int(height * 0.50)
    x0, x1 = int(width * 0.20), int(width * 0.80)
    band = raw[y0:y1, x0:x1]
    if band.size == 0:
        return float(np.median(raw))
    return float(np.median(band))


def depth_gain(depth: float) -> float:
    """Map a 0–200 depth control onto a 0–1 shift gain. Depth 200 is the full Go shift."""

    return float(np.clip(depth, 0.0, MAX_DEPTH)) / MAX_DEPTH


def ease_weight(delta: np.ndarray, ease: float) -> np.ndarray:
    """Keep the shift at the focus and reduce it farther away as ease rises.

    Ease 0 leaves a straight line. Ease 100 drives the farthest sample to zero
    shift while the focus plane stays unchanged.
    """

    amount = float(np.clip(ease, 0.0, MAX_EASE)) / MAX_EASE
    if amount <= 0.0:
        return np.ones_like(delta, dtype=np.float32)
    span = float(np.max(np.abs(delta)))
    if span < 1e-6:
        return np.ones_like(delta, dtype=np.float32)
    falloff = np.abs(delta) / np.float32(span)
    return (1.0 - amount * falloff).astype(np.float32)


def shape_stream_disparity(
    nearer: np.ndarray,
    focus: float | None = None,
    depth: float = DEFAULT_DEPTH,
    ease: float = DEFAULT_EASE,
    blur: bool = True,
) -> np.ndarray:
    """Center disparity on the focus plane, apply depth gain, and optionally ease the shift."""

    raw = scale_to_unit(nearer)
    plane = default_focus(raw) if focus is None else float(np.clip(focus, 0.0, 1.0))
    spread = float(np.percentile(raw, 95) - np.percentile(raw, 5))
    steps = VIEW_COUNT - 1
    scale = 1.0 if spread < 1e-4 else (TARGET_ADJACENT_PX * steps) / (2.0 * spread)
    delta = raw - np.float32(plane)
    shaped = delta * ease_weight(delta, ease) * np.float32(scale) * np.float32(depth_gain(depth))
    if not blur:
        return shaped.astype(np.float32)
    return cv2.GaussianBlur(shaped.astype(np.float32), (0, 0), BLUR_SIGMA)
