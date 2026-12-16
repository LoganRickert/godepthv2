"""Portrait-window zoom checks."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(ROOT.parent / "src"))

from godepthv2.geometry import INPUT_H, INPUT_W, MARGIN, TILE_W
from go_realtime_streaming.stream import StreamOptions
from go_realtime_streaming.video import DEFAULT_ZOOM, crop_size, extract_window, fit_height_zoom, preview_frame, window_travel


class TestZoom(unittest.TestCase):
    def test_width_fit_is_one(self) -> None:
        crop_w, _crop_h, letterbox = crop_size(1920, 1080, 1.0)
        self.assertEqual(crop_w, 1920)
        self.assertTrue(letterbox)

    def test_default_fits_full_frame_for_both_orientations(self) -> None:
        self.assertEqual(DEFAULT_ZOOM, 1.0)
        self.assertEqual(crop_size(540, 960, None), (540, 960, False))
        self.assertEqual(crop_size(1920, 1080, None), (1920, 1080, True))
        self.assertEqual(window_travel(540, 960, None), 0)

    def test_width_fit_letterboxes_a_landscape_frame(self) -> None:
        frame = np.full((1080, 1920, 3), 255, dtype=np.uint8)
        window = extract_window(frame, zoom=1.0)
        self.assertEqual(window.shape, (INPUT_H, INPUT_W, 3))
        self.assertTrue(np.all(window[0] == 0))
        self.assertTrue(np.all(window[-1] == 0))
        self.assertTrue(np.all(window[INPUT_H // 2] == 255))

    def test_full_short_edges_survive_the_renderer_margin_crop(self) -> None:
        frame = np.zeros((960, 540, 3), np.uint8)
        frame[:12] = (255, 0, 0)
        frame[-12:] = (0, 255, 0)
        frame[:, :12] = (0, 0, 255)
        frame[:, -12:] = (255, 255, 0)
        np.testing.assert_array_equal(preview_frame(frame, zoom=1), frame)
        tile = extract_window(frame)[:, MARGIN:MARGIN + TILE_W]
        self.assertEqual(tile[0, 70].tolist(), [255, 0, 0])
        self.assertEqual(tile[-1, 70].tolist(), [0, 255, 0])
        self.assertEqual(tile[128, 0].tolist(), [0, 0, 255])
        self.assertEqual(tile[128, -1].tolist(), [255, 255, 0])
        self.assertFalse(extract_window(frame, zoom=1.26)[:, MARGIN:-MARGIN].any())

    def test_tall_input_has_side_bars_at_minimum(self) -> None:
        frame = np.full((960, 270, 3), 255, np.uint8)
        self.assertEqual(preview_frame(frame, zoom=1).shape, (960, 540, 3))
        tile = extract_window(frame, zoom=1)[:, MARGIN:-MARGIN]
        self.assertFalse(tile[:, :35].any())
        self.assertTrue((tile[:, 35:105] == 255).all())
        self.assertFalse(tile[:, 105:].any())

    def test_zoom_uses_real_source_for_hidden_margins(self) -> None:
        frame = np.full((960, 540, 3), 255, dtype=np.uint8)
        frame[:, :110] = 0
        window = extract_window(frame, offset_x=110, zoom=2)
        self.assertFalse(window[:, :MARGIN].any())
        self.assertTrue((window[:, MARGIN:] == 255).all())

    def test_fit_height_preserves_vertical_edges(self) -> None:
        for w, h in [(1920, 1080), (960, 540), (720, 720), (540, 960), (320, 960)]:
            zoom = fit_height_zoom(w, h)
            self.assertEqual(crop_size(w, h, zoom)[:2], (min(w, round(h * 9 / 16)), h))
            self.assertEqual(preview_frame(np.zeros((h, w, 3), np.uint8), zoom=zoom).shape[0], h)
        self.assertEqual(fit_height_zoom(540, 960), 1.0)

    def test_preview_follows_zoom_and_x(self) -> None:
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame[:, :960] = (255, 0, 0)
        frame[:, 960:] = (0, 0, 255)
        zoom = fit_height_zoom(1920, 1080)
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
