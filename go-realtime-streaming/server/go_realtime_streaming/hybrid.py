"""Choose a full JPEG, a skip, packed tiles, or a residual for one woven frame."""

from __future__ import annotations

import threading

import cv2
import numpy as np

from go_realtime_streaming.protocol import encode_jpeg_420

TILE = 32
GRID_COLS = 45
GRID_ROWS = 80
TILES = GRID_COLS * GRID_ROWS
BITMAP_BYTES = TILES // 8
SCREEN_W = GRID_COLS * TILE
SCREEN_H = GRID_ROWS * TILE
MODE_FULL = 0
MODE_SKIP = 1
MODE_TILES = 2
MODE_RESIDUAL = 3
MODE_NAMES = ("Full", "Skip", "Tiles", "Residual")
TILE_MEAN_THRESHOLD = 2.0
KEY_INTERVAL = 24


def changed_mask(frame: np.ndarray, reference: np.ndarray, threshold: float = TILE_MEAN_THRESHOLD) -> np.ndarray:
    """Return a row-major mask of tiles whose mean absolute difference exceeds ``threshold``."""

    current = np.ascontiguousarray(frame)
    previous = np.ascontiguousarray(reference)
    difference = np.abs(current.astype(np.int16) - previous.astype(np.int16))
    tiled = difference.reshape(GRID_ROWS, TILE, GRID_COLS, TILE, 3)
    return tiled.mean(axis=(1, 3, 4)) > threshold


def pack_bitmap(mask: np.ndarray) -> bytes:
    """Pack a tile mask. The least-significant bit of byte 0 is tile 0."""

    bits = np.packbits(mask.reshape(-1).astype(np.uint8), bitorder="little")
    return bits.tobytes()


def mosaic_shape(count: int) -> tuple[int, int]:
    """Return the packed mosaic width and height in pixels."""

    if count <= 0:
        return 0, 0
    columns = min(count, GRID_COLS)
    rows = (count + columns - 1) // columns
    return columns * TILE, rows * TILE


def pack_mosaic(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Pack the changed tiles of a BGR frame in row-major order."""

    positions = np.argwhere(mask)
    count = len(positions)
    columns = min(count, GRID_COLS)
    rows = (count + columns - 1) // columns
    mosaic = np.empty((rows * TILE, columns * TILE, 3), np.uint8)
    for number, (tile_y, tile_x) in enumerate(positions):
        mosaic_y, mosaic_x = divmod(number, columns)
        mosaic[mosaic_y * TILE : (mosaic_y + 1) * TILE, mosaic_x * TILE : (mosaic_x + 1) * TILE] = frame[
            tile_y * TILE : (tile_y + 1) * TILE, tile_x * TILE : (tile_x + 1) * TILE
        ]
    return mosaic


def scatter_bgr(reference: np.ndarray, mosaic: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return a copy of ``reference`` with the packed tiles written back."""

    output = reference.copy()
    positions = np.argwhere(mask)
    columns = min(len(positions), GRID_COLS)
    for number, (tile_y, tile_x) in enumerate(positions):
        mosaic_y, mosaic_x = divmod(number, columns)
        output[tile_y * TILE : (tile_y + 1) * TILE, tile_x * TILE : (tile_x + 1) * TILE] = mosaic[
            mosaic_y * TILE : (mosaic_y + 1) * TILE, mosaic_x * TILE : (mosaic_x + 1) * TILE
        ]
    return output


def residual_image(frame: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Center the BGR difference at 128 so it can travel in a standard JPEG."""

    difference = frame.astype(np.int16) - reference.astype(np.int16) + 128
    return np.clip(difference, 0, 255).astype(np.uint8)


def apply_residual(reference: np.ndarray, decoded: np.ndarray) -> np.ndarray:
    """Undo a centered residual. Values saturate at 0 and 255."""

    merged = reference.astype(np.int16) + decoded.astype(np.int16) - 128
    return np.clip(merged, 0, 255).astype(np.uint8)


def _decode(blob: bytes, shape: tuple[int, int, int]) -> np.ndarray:
    decoded = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
    if decoded is None or decoded.shape != shape:
        raise RuntimeError("hybrid JPEG did not decode to the expected shape")
    return decoded


class HybridState:
    """Remember the last reconstruction and pick the smallest safe packet."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.reference: np.ndarray | None = None
        self.sent = 0
        self.force_full = False
        self.last_full_bytes = 0

    def request_refresh(self) -> None:
        """The next encoded frame is a full JPEG. A skipped source frame leaves the Go behind."""

        with self.lock:
            self.force_full = True

    def build(self, frame: np.ndarray, quality: int, optimize: bool) -> tuple[int, bytes, int]:
        """Return ``(flags, payload, changed_tiles)`` for one BGR weave."""

        with self.lock:
            refresh = self.force_full
            self.force_full = False
            keyframe = self.sent % KEY_INTERVAL == 0
            self.sent += 1
        if self.reference is None or refresh or keyframe:
            count = TILES if self.reference is None else int(changed_mask(frame, self.reference).sum())
            return self._full(frame, quality, optimize, count)
        mask = changed_mask(frame, self.reference)
        count = int(mask.sum())
        if count == 0:
            return MODE_SKIP, b"", 0
        if count * 2 > TILES:
            return self._full(frame, quality, optimize, count)
        tiles = self._tile_payload(frame, mask, quality, optimize)
        residual = encode_jpeg_420(residual_image(frame, self.reference), quality, optimize=optimize)
        recent = self.last_full_bytes
        if recent and min(len(tiles), len(residual)) >= recent:
            return self._full(frame, quality, optimize, count)
        if len(tiles) <= len(residual):
            mosaic = _decode(tiles[BITMAP_BYTES:], (*mosaic_shape(count)[::-1], 3))
            self.reference = scatter_bgr(self.reference, mosaic, mask)
            return MODE_TILES, tiles, count
        decoded = _decode(residual, frame.shape)
        self.reference = apply_residual(self.reference, decoded)
        return MODE_RESIDUAL, residual, count

    def _full(self, frame: np.ndarray, quality: int, optimize: bool, count: int) -> tuple[int, bytes, int]:
        blob = encode_jpeg_420(frame, quality, optimize=optimize)
        self.reference = _decode(blob, frame.shape)
        self.last_full_bytes = len(blob)
        return MODE_FULL, blob, count

    def _tile_payload(self, frame: np.ndarray, mask: np.ndarray, quality: int, optimize: bool) -> bytes:
        mosaic = pack_mosaic(frame, mask)
        return pack_bitmap(mask) + encode_jpeg_420(mosaic, quality, optimize=optimize)
