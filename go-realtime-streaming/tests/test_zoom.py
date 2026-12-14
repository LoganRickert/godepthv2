"""Portrait-window zoom checks."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(ROOT.parent / "src"))

from godepthv2.geometry import INPUT_H, INPUT_W
from go_realtime_streaming.stream import StreamOptions
from go_realtime_streaming.video import crop_size, extract_window, frame_zoom, preview_frame, window_travel


class TestZoom(unittest.TestCase):
    def test_width_fit_is_one(self) -> None:
        crop_w, _crop_h, letterbox = crop_size(1920, 1080, 1.0)
        self.assertEqual(crop_w, 1920)
        self.assertTrue(letterbox)

    def test_default_zoom_fits_the_height(self) -> None:
        zoom = frame_zoom(1920, 1080)
        self.assertGreater(zoom, 1.0)
        crop_w, crop_h, letterbox = crop_size(1920, 1080, zoom)
        self.assertFalse(letterbox)
        self.assertEqual(crop_h, 1080)
        self.assertLess(crop_w, 1920)
        self.assertEqual(window_travel(1920, 1080, zoom), 1920 - crop_w)

    def test_width_fit_letterboxes_a_landscape_frame(self) -> None:
        frame = np.full((1080, 1920, 3), 255, dtype=np.uint8)
        window = extract_window(frame, zoom=1.0)
        self.assertEqual(window.shape, (INPUT_H, INPUT_W, 3))
        self.assertTrue(np.all(window[0] == 0))
        self.assertTrue(np.all(window[-1] == 0))
        self.assertTrue(np.all(window[INPUT_H // 2] == 255))

    def test_default_crop_fills_the_frame(self) -> None:
        frame = np.full((1080, 1920, 3), 255, dtype=np.uint8)
        window = extract_window(frame)
        self.assertEqual(window.shape, (INPUT_H, INPUT_W, 3))
        self.assertTrue(np.all(window[0] == 255))
        self.assertTrue(np.all(window[-1] == 255))
        self.assertTrue(np.all(window[:, 0] == 255))
        self.assertTrue(np.all(window[:, -1] == 255))

    def test_preview_follows_zoom_and_x(self) -> None:
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame[:, :960] = (255, 0, 0)
        frame[:, 960:] = (0, 0, 255)
        zoom = frame_zoom(1920, 1080)
        left = preview_frame(frame, offset_x=0, zoom=zoom)
        right = preview_frame(frame, offset_x=window_travel(1920, 1080, zoom), zoom=zoom)
        self.assertEqual(left.shape[0], 1080)
        self.assertLess(left.shape[1], 1920)
        self.assertTrue(np.all(left[:, 0] == (255, 0, 0)))
        self.assertTrue(np.all(right[:, -1] == (0, 0, 255)))
        wide = preview_frame(frame, zoom=1.0)
        self.assertEqual(wide.shape[1], 1920)
        self.assertGreater(wide.shape[0], 1080)
        self.assertTrue(np.all(wide[0] == 0))

    def test_zoom_can_change_while_the_options_exist(self) -> None:
        options = StreamOptions(video=Path("clip.mp4"), host="go.local", zoom=2.5, offset_x=40)
        options.set_live(zoom=1.0, offset_x=0, offset_set=True)
        offset_x, _focus, _depth, _ease, _volume, zoom = options.read_live()
        self.assertEqual(zoom, 1.0)
        self.assertEqual(offset_x, 0)
        options.set_live(offset_x=120, offset_set=True)
        offset_x, _focus, _depth, _ease, _volume, zoom = options.read_live()
        self.assertEqual(offset_x, 120)
        self.assertEqual(zoom, 1.0)


if __name__ == "__main__":
    unittest.main()
