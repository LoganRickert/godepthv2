"""Tile packing, mode choice, and residual reconstruction."""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(ROOT / "go"))

from go_realtime_streaming.hybrid import (  # noqa: E402
    BITMAP_BYTES,
    GRID_COLS,
    GRID_ROWS,
    MODE_FULL,
    MODE_RESIDUAL,
    MODE_SKIP,
    MODE_TILES,
    TILES,
    SCREEN_H,
    SCREEN_W,
    TILE,
    HybridState,
    apply_residual,
    changed_mask,
    pack_bitmap,
    pack_mosaic,
    residual_image,
    scatter_bgr,
)
from go_realtime_streaming.protocol import encode_jpeg_420  # noqa: E402
import reconstruct  # noqa: E402


def flat(value: int) -> np.ndarray:
    return np.full((SCREEN_H, SCREEN_W, 3), value, np.uint8)


class TestTiles(unittest.TestCase):
    def test_bitmap_and_mosaic_round_trip(self) -> None:
        frame = flat(7)
        frame[:TILE, :TILE, 0] = 255
        frame[2 * TILE : 3 * TILE, 3 * TILE : 4 * TILE, 1] = 128
        mask = np.zeros((GRID_ROWS, GRID_COLS), dtype=bool)
        mask[0, 0] = True
        mask[2, 3] = True
        bitmap = pack_bitmap(mask)
        self.assertEqual(len(bitmap), BITMAP_BYTES)
        self.assertEqual(bitmap[0] & 1, 1)
        index = 2 * GRID_COLS + 3
        self.assertEqual((bitmap[index // 8] >> (index % 8)) & 1, 1)
        restored = scatter_bgr(flat(7), pack_mosaic(frame, mask), mask)
        self.assertTrue(np.array_equal(restored[:TILE, :TILE], frame[:TILE, :TILE]))
        self.assertTrue(np.array_equal(
            restored[2 * TILE : 3 * TILE, 3 * TILE : 4 * TILE],
            frame[2 * TILE : 3 * TILE, 3 * TILE : 4 * TILE],
        ))
        self.assertEqual(int(restored[TILE : 2 * TILE, :TILE, 0].max()), 7)

        mosaic = pack_mosaic(frame, mask)
        raw = np.zeros((mosaic.shape[0], mosaic.shape[1], 4), np.uint8)
        raw[:, :, :3] = mosaic
        raw[:, :, 3] = 255
        canvas = np.zeros((SCREEN_H, SCREEN_W, 4), np.uint8)
        canvas[:, :, :3] = 7
        canvas[:, :, 3] = 255
        buffer = bytearray(canvas.tobytes())
        reconstruct.scatter_bgrx(buffer, raw.tobytes(), bitmap)
        painted = np.frombuffer(buffer, np.uint8).reshape(SCREEN_H, SCREEN_W, 4)
        self.assertTrue(np.array_equal(painted[:TILE, :TILE, :3], frame[:TILE, :TILE]))
        self.assertEqual(int(painted[TILE, 0, 0]), 7)
        self.assertEqual(int(painted[0, 0, 3]), 255)

    def test_small_block_marks_only_its_tiles(self) -> None:
        reference = flat(30)
        frame = reference.copy()
        frame[:TILE, :TILE] = 200
        frame[TILE : 2 * TILE, TILE : 2 * TILE] = 210
        mask = changed_mask(frame, reference)
        self.assertEqual(int(mask.sum()), 2)
        self.assertTrue(mask[0, 0] and mask[1, 1])
        self.assertFalse(mask[0, 1])

    def test_unchanged_frame_selects_skip_and_full_returns_on_schedule(self) -> None:
        state = HybridState()
        flags, _payload, _count = state.build(flat(40), 40, True)
        self.assertEqual(flags, MODE_FULL)
        for index in range(23):
            flags, payload, count = state.build(state.reference.copy(), 40, True)
            self.assertEqual((flags, payload, count), (MODE_SKIP, b"", 0), index)
        flags, payload, _count = state.build(state.reference.copy(), 40, True)
        self.assertEqual(flags, MODE_FULL)
        self.assertGreater(len(payload), 0)
        state.request_refresh()
        flags, payload, _count = state.build(state.reference.copy(), 40, True)
        self.assertEqual(flags, MODE_FULL)
        self.assertGreater(len(payload), 0)

    def test_small_change_sends_the_smaller_partial(self) -> None:
        state = HybridState()
        state.build(flat(40), 80, True)
        state.last_full_bytes = 5_000_000
        state.sent = 1
        frame = state.reference.copy()
        frame[:TILE, :TILE] = 220
        flags, payload, count = state.build(frame, 80, True)
        self.assertEqual(count, 1)
        self.assertIn(flags, (MODE_TILES, MODE_RESIDUAL))
        self.assertLess(len(payload), state.last_full_bytes)
        covered = state.reference.copy()
        covered[:] = 200
        flags, _payload, count = state.build(covered, 40, True)
        self.assertEqual(flags, MODE_FULL)
        self.assertGreater(count * 2, TILES)

    def test_residual_reconstructs_and_saturates(self) -> None:
        reference = np.full((64, 48, 3), 40, np.uint8)
        source = reference.copy()
        source[8:24, 8:24] = 180
        blob = encode_jpeg_420(residual_image(source, reference), 95, optimize=True)
        decoded = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
        restored = apply_residual(reference, decoded)
        self.assertLess(float(np.abs(restored.astype(np.int16) - source.astype(np.int16)).mean()), 3.0)
        bright = np.full((4, 4, 3), 250, np.uint8)
        dark = np.zeros((4, 4, 3), np.uint8)
        self.assertEqual(int(apply_residual(bright, np.full_like(bright, 200)).max()), 255)
        self.assertEqual(int(apply_residual(dark, np.full_like(dark, 40)).min()), 0)
        tiny = bytearray([250, 10, 0, 9])
        reconstruct.add_residual(tiny, bytes([200, 40, 0, 0]), width=1, height=1, stride=4)
        self.assertEqual(list(tiny), [255, 0, 0, 9])


if __name__ == "__main__":
    unittest.main()
