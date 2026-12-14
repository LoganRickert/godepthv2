"""Load a Go `visual.json` or the built-in placeholder weave calibration."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from godepthv2.geometry import DEFAULT_QUILT_LAYOUT, QuiltLayout

SCREEN_W = 1440
SCREEN_H = 2560
MAX_CELLS = 16
SAFE_SLOPE = 1e-6
SAFE_DPI = 1.0


def _node(value: float) -> dict[str, float]:
    """Wrap one calibration number in the Looking Glass `{value: ...}` form."""

    return {"value": float(value)}


DEFAULT_CALIBRATION: dict[str, Any] = {
    "calibration": {
        "screenW": _node(SCREEN_W),
        "screenH": _node(SCREEN_H),
        "DPI": _node(SAFE_DPI),
        "pitch": _node(0.0),
        "slope": _node(0.0),
        "center": _node(0.0),
        "invView": _node(0.0),
        "flipImageX": _node(0.0),
        "flipImageY": _node(0.0),
        "flipSubp": _node(0.0),
    }
}


def _value(node: Any, default: float = 0.0) -> float:
    """Read a calibration number from a raw value or a `{value: ...}` object."""

    if isinstance(node, dict):
        return float(node.get("value", default))
    if node is None:
        return default
    return float(node)


def load_calibration(path: str | Path | None) -> dict[str, Any]:
    """Load a calibration file, or return the placeholder default when no path is given."""

    if path is None or str(path).strip() == "":
        return json.loads(json.dumps(DEFAULT_CALIBRATION))
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("calibration file must contain a JSON object")
    return payload


def calibration_blob(payload: dict[str, Any]) -> dict[str, Any]:
    """Return the inner calibration object from a `visual.json` blob or a bare object."""

    inner = payload.get("calibration")
    if isinstance(inner, dict):
        return inner
    return payload


def weave_uniforms(calibration: dict[str, Any], layout: QuiltLayout | None = None) -> dict[str, Any]:
    """Turn a calibration blob into the uniforms the array weave shader samples with.

    A missing screen size falls back to 1440×2560. A zero DPI falls back to 1.
    A zero slope uses a tiny fallback so tilt does not divide by zero. The
    placeholder default is not a substitute for a real `visual.json`.
    """

    layout = layout or DEFAULT_QUILT_LAYOUT
    blob = calibration_blob(calibration)
    screen_w = _value(blob.get("screenW"), SCREEN_W)
    screen_h = _value(blob.get("screenH"), SCREEN_H)
    if screen_w <= 0:
        screen_w = float(SCREEN_W)
    if screen_h <= 0:
        screen_h = float(SCREEN_H)
    slope = _value(blob.get("slope"))
    if slope == 0:
        slope = SAFE_SLOPE if slope >= 0 else -SAFE_SLOPE
    dpi = _value(blob.get("DPI"), SAFE_DPI)
    if dpi == 0:
        dpi = SAFE_DPI
    flip_x = 1 if _value(blob.get("flipImageX")) else 0
    flip_y = 1 if _value(blob.get("flipImageY")) else 0
    flip_sub = 1 if _value(blob.get("flipSubp")) else 0
    sign = -1.0 if flip_x else 1.0
    tilt = (screen_h / (screen_w * slope)) * sign
    subp = (1.0 / (screen_w * 3.0)) * sign
    pitch = ((_value(blob.get("pitch")) * screen_w) / dpi) * math.cos(math.atan(1.0 / slope))
    cells = blob.get("subpixelCells") or []
    packed = [0.0] * (MAX_CELLS * 6)
    for index, cell in enumerate(cells[:MAX_CELLS]):
        if not isinstance(cell, dict):
            continue
        base = index * 6
        packed[base + 0] = float(cell.get("ROffsetX", 0.0)) / screen_w
        packed[base + 1] = float(cell.get("ROffsetY", 0.0)) / screen_h
        packed[base + 2] = float(cell.get("GOffsetX", 0.0)) / screen_w
        packed[base + 3] = float(cell.get("GOffsetY", 0.0)) / screen_h
        packed[base + 4] = float(cell.get("BOffsetX", 0.0)) / screen_w
        packed[base + 5] = float(cell.get("BOffsetY", 0.0)) / screen_h
    return {
        "tile": (float(layout.columns), float(layout.rows), float(layout.view_count)),
        "viewPortion": (1.0, 1.0),
        "pitch": float(pitch),
        "tilt": float(tilt),
        "center": _value(blob.get("center")),
        "subp": float(subp),
        "invView": 1 if _value(blob.get("invView")) else 0,
        "ri": 2 if flip_sub else 0,
        "bi": 0 if flip_sub else 2,
        "flipImageX": flip_x,
        "flipImageY": flip_y,
        "cellCount": min(len(cells), MAX_CELLS),
        "screenSize": (screen_w, screen_h),
        "subpixelCells": packed,
    }
