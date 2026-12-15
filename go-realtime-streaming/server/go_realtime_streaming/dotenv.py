"""Read quilt export settings from a .env file without printing them."""

from __future__ import annotations

import os
from pathlib import Path

from go_realtime_streaming.paths import STREAM_ROOT

EXPORT_ENV_KEYS = (
    "GO_CALIBRATION",
    "GO_ZOOM",
    "GO_OFFSET_X",
    "GO_FOCUS",
    "GO_DEPTH",
    "GO_DEPTH_EASE",
    "GO_CHECKPOINT",
)


def parse_env_text(text: str) -> dict[str, str]:
    """Return key/value pairs from one .env document."""

    found: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        found[key] = value
    return found


def merged_export_env(path: Path | None = None) -> dict[str, str]:
    """Load export keys from ``path``, then let the process environment replace them.

    A blank process value does not erase a value from the file. Missing files
    contribute nothing.
    """

    env_path = STREAM_ROOT / ".env" if path is None else path
    file_values = parse_env_text(env_path.read_text(encoding="utf-8")) if env_path.is_file() else {}
    merged: dict[str, str] = {}
    for key in EXPORT_ENV_KEYS:
        if key in file_values:
            merged[key] = file_values[key]
        process = os.environ.get(key)
        if process is not None and process.strip():
            merged[key] = process
    return merged
