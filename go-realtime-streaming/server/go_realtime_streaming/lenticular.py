"""Lenticular JPEG profile. Channel offsets are signed top-origin rows."""
from functools import lru_cache
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

MODES = ("standard", "tables", "aligned", "lenticular", "hybrid")


def alignment_rows(weaver) -> tuple[int, int]:
    """Measure the actual shader's B and R view mismatch relative to G once.

    Use the same sampling path for flipped images, reversed channels and cell
    offsets. Penalize large shifts and avoid changing already aligned channels.
    """
    if weaver.uniforms["pitch"] == 0:
        return (0, 0)
    ids = np.broadcast_to(np.arange(66, dtype=np.uint8)[:, None, None, None], (66, 2, 2, 3))
    image = weaver.weave_layers(ids)
    if image is None:
        image = weaver.drain()
    try:
        sample = image[:, ::13].astype(np.int16)
        green = sample[6:-6, :, 1]

        def choose(channel: int) -> int:
            def cost(dy):
                shifted = sample[6 - dy:len(sample) - 6 - dy, :, channel]
                return np.abs(shifted - green).mean() + 0.12 * abs(dy)
            return min(range(-6, 7), key=cost)

        return choose(0), choose(2)
    finally:
        weaver.release(image)


@lru_cache(maxsize=1)
def _base():
    buf = BytesIO()
    Image.new("RGB", (16, 16)).save(buf, "JPEG", quality=50)
    with Image.open(buf) as jpeg:
        y, c = np.array([jpeg.quantization[i] for i in (0, 1)], dtype=float)
    return np.array([16 * (y / 16) ** 0.15, c * 0.60])


@lru_cache(maxsize=100)
def quantization(quality: int):
    """Use the floating point profile before scaling, then round exactly once."""
    scale = 5000 // quality if quality < 50 else 200 - 2 * quality
    return np.clip(np.floor((_base() * scale + 50) / 100), 1, 255).astype(int).tolist()


def shift_bgr(bgr: np.ndarray, offsets: tuple[int, int]) -> np.ndarray:
    """Roll blue and red by signed row offsets. Zero offsets return the same array."""

    blue, red = offsets
    if blue == 0 and red == 0:
        return bgr
    shifted = bgr.copy()
    if blue:
        shifted[:, :, 0] = np.roll(bgr[:, :, 0], blue, axis=0)
    if red:
        shifted[:, :, 2] = np.roll(bgr[:, :, 2], red, axis=0)
    return shifted


def encode(bgr, quality: int, offsets: tuple[int, int], optimize: bool) -> bytes:
    rgb = cv2.cvtColor(shift_bgr(bgr, offsets), cv2.COLOR_BGR2RGB)
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", subsampling=2, optimize=optimize,
                              qtables=quantization(quality))
    return buf.getvalue()
