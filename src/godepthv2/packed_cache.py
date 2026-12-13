"""Optional zlib-packed cache of resized RGB frames and teacher depth maps.

Set the `GODEPTHV2_PACK_DIR` environment variable to a directory containing
`index.npz` and `data.bin` to enable fast packed reads during training.
"""

from __future__ import annotations

import os
import threading
import zlib
from pathlib import Path

import numpy as np

_index: dict[str, tuple] | None = None
_index_lock = threading.Lock()
_local = threading.local()


def pack_dir() -> Path | None:
    raw = os.environ.get("GODEPTHV2_PACK_DIR", "").strip()
    return Path(raw) if raw else None


def pack_paths() -> tuple[Path, Path] | None:
    root = pack_dir()
    if root is None:
        return None
    return root / "index.npz", root / "data.bin"


def pack_ready() -> bool:
    paths = pack_paths()
    if paths is None:
        return False
    index, data = paths
    return index.exists() and data.exists() and data.stat().st_size > 0


def _load_index() -> dict[str, tuple]:
    global _index
    if _index is None:
        with _index_lock:
            if _index is None:
                paths = pack_paths()
                if paths is None:
                    return {}
                index_path, _data = paths
                blob = np.load(index_path)
                stems = blob["stems"].tolist()
                columns = [
                    blob[name].tolist()
                    for name in ("rgb_off", "rgb_len", "rgb_h", "rgb_w", "dep_off", "dep_len", "dep_h", "dep_w")
                ]
                _index = {str(stem): tuple(column[i] for column in columns) for i, stem in enumerate(stems)}
    return _index


def _file():
    handle = getattr(_local, "handle", None)
    if handle is None:
        paths = pack_paths()
        if paths is None:
            raise FileNotFoundError("GODEPTHV2_PACK_DIR is not set")
        handle = paths[1].open("rb")
        _local.handle = handle
    return handle


def load_packed(stem: str) -> tuple[np.ndarray, np.ndarray] | None:
    if not pack_ready():
        return None
    row = _load_index().get(stem)
    if row is None:
        return None
    rgb_off, rgb_len, rgb_h, rgb_w, dep_off, dep_len, dep_h, dep_w = row
    handle = _file()
    handle.seek(rgb_off)
    rgb = np.frombuffer(zlib.decompress(handle.read(rgb_len)), dtype=np.uint8).reshape(rgb_h, rgb_w, 3)
    handle.seek(dep_off)
    depth = np.frombuffer(zlib.decompress(handle.read(dep_len)), dtype=np.float16).reshape(dep_h, dep_w)
    return np.ascontiguousarray(rgb), depth.astype(np.float32)
