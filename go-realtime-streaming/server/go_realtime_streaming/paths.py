"""Resolve the streaming folder, the parent GoDepthV2 tree, and the default checkpoint."""

from __future__ import annotations

import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
SERVER_DIR = PACKAGE_DIR.parent
STREAM_ROOT = SERVER_DIR.parent
PUBLIC_ROOT = STREAM_ROOT.parent
PUBLIC_SRC = PUBLIC_ROOT / "src"
DEFAULT_CHECKPOINT = PUBLIC_ROOT / "weights" / "godepth-v2.pt"
MODEL_CHECKPOINTS = {
    "v2": DEFAULT_CHECKPOINT,
    "v2m": PUBLIC_ROOT / "weights" / "godepth-v2m.pt",
    "v2s": PUBLIC_ROOT / "weights" / "godepth-v2s.pt",
}
MODEL_LABELS = {
    "v2": "GoDepthV2",
    "v2m": "GoDepthV2M",
    "v2s": "GoDepthV2S",
}


def resolve_checkpoint(model: str | None = None, checkpoint: Path | None = None) -> Path:
    """Return an explicit checkpoint, a released model file, or the default."""

    if checkpoint is not None:
        return Path(checkpoint)
    if model:
        try:
            return MODEL_CHECKPOINTS[model]
        except KeyError as exc:
            raise ValueError(f"unknown model: {model}") from exc
    return DEFAULT_CHECKPOINT


def model_for_checkpoint(path: Path) -> str | None:
    """Return the released model name for a checkpoint path, if it is one."""

    resolved = Path(path).resolve()
    for name, candidate in MODEL_CHECKPOINTS.items():
        if candidate.resolve() == resolved:
            return name
    return None


def ensure_godepth_path() -> None:
    """Put the parent ``src`` directory on ``sys.path`` when it is present."""

    if PUBLIC_SRC.is_dir():
        text = str(PUBLIC_SRC)
        if text not in sys.path:
            sys.path.insert(0, text)
