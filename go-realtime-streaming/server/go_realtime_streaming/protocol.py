"""Binary TCP packet framing (`LKG1`) and adaptive 4:2:0 JPEG encoding."""

from __future__ import annotations

import io
import struct
from dataclasses import dataclass

import cv2
import numpy as np

MAGIC = b"LKG1"
TYPE_VIDEO = 1
TYPE_AUDIO = 2
TYPE_END = 3
TYPE_ALIGNED = 4
ROW_SHIFTS = struct.Struct("!bb")
HEADER = struct.Struct("!4sBBHIQI")
VIDEO_PORT = 8766
AUDIO_PORT = 8767
STATUS_PORT = 8768
AUDIO_RATE = 48000
AUDIO_CHANNELS = 2
AUDIO_CHUNK_MS = 40


@dataclass(frozen=True)
class Packet:
    """One framed video, audio, or end-of-stream packet."""

    kind: int
    index: int
    media_ms: int
    payload: bytes


def pack_packet(kind: int, index: int, media_ms: int, payload: bytes, flags: int = 0) -> bytes:
    """Serialize one framed video, audio, or end-of-stream packet."""

    return HEADER.pack(MAGIC, kind, flags, 0, index, media_ms, len(payload)) + payload


def unpack_header(raw: bytes) -> tuple[int, int, int, int]:
    """Parse a 24-byte `LKG1` header into `(kind, index, media_ms, payload_len)`."""

    if len(raw) != HEADER.size:
        raise ValueError(f"expected {HEADER.size} header bytes, got {len(raw)}")
    magic, kind, _flags, _reserved, index, media_ms, payload_len = HEADER.unpack(raw)
    if magic != MAGIC:
        raise ValueError(f"invalid packet magic: {magic!r}")
    return kind, index, media_ms, payload_len


def read_packet(stream: io.BufferedIOBase | io.RawIOBase) -> Packet | None:
    """Read and parse one framed packet from a binary stream, returning None at EOF."""

    head = stream.read(HEADER.size)
    if not head:
        return None
    kind, index, media_ms, payload_len = unpack_header(head)
    payload = stream.read(payload_len)
    if len(payload) != payload_len:
        raise EOFError(f"truncated payload: expected {payload_len} bytes, got {len(payload)}")
    return Packet(kind=kind, index=index, media_ms=media_ms, payload=payload)


# Width/height pairs for which TurboJPEG's 16/8, 15/8, 13/8, 10/8,
# 9/8 and 8/8 IDCT scales round up to exactly 1440 x 2560. Other sizes
# can leave a short framebuffer row or change the decoder's output pitch.
TRANSMISSION_SIZES = {
    50: (720, 1280),
    53: (768, 1365),
    62: (886, 1575),
    80: (1152, 2048),
    89: (1280, 2275),
    100: (1440, 2560),
}


def transmission_frame(woven: np.ndarray, percent: int) -> np.ndarray:
    """Downsample the completed weave only for reduced transmission presets."""
    if percent == 100:
        return woven
    return cv2.resize(woven, TRANSMISSION_SIZES[percent], interpolation=cv2.INTER_AREA)


def encode_jpeg_420(bgr: np.ndarray, quality: int, *, optimize: bool = True) -> bytes:
    """Encode a BGR weave as a 4:2:0 JPEG at the requested quality."""

    ok, blob = cv2.imencode(
        ".jpg",
        bgr,
        [
            int(cv2.IMWRITE_JPEG_QUALITY),
            int(quality),
            # Per-frame Huffman tables shrink the stream without changing quantization.
            int(cv2.IMWRITE_JPEG_OPTIMIZE),
            int(optimize),
            int(cv2.IMWRITE_JPEG_SAMPLING_FACTOR),
            int(cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420),
        ],
    )
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return blob.tobytes()
