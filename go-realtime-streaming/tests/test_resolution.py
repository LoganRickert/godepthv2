"""Live resolution controls and exact full-panel TurboJPEG output sizes."""

import unittest
from pathlib import Path

import cv2
import numpy as np

from go_realtime_streaming.pipeline import resize_views
from go_realtime_streaming.protocol import TRANSMISSION_SIZES, encode_jpeg_420, transmission_frame
from go_realtime_streaming.stream import StreamOptions


class TestResolution(unittest.TestCase):
    def test_independent_live_controls(self):
        options = StreamOptions(Path("clip.mp4"), "go.local")
        self.assertEqual(options.resolutions(), (100, 100))
        options.set_live(source_percent=75)
        self.assertEqual(options.resolutions(), (75, 100))
        options.set_live(transmission_percent=50)
        self.assertEqual(options.resolutions(), (75, 50))
        options.set_live(source_percent=100, transmission_percent=100)
        self.assertEqual(options.resolutions(), (100, 100))

    def test_source_layers_are_filtered_independently(self):
        views = np.zeros((2, 256, 140, 3), np.uint8)
        views[1].fill(255)
        for percent in (75, 50, 75):
            result = resize_views(views, percent)
            self.assertEqual(result.shape, (2, round(256 * percent / 100), round(140 * percent / 100), 3))
            self.assertTrue(np.all(result[0] == 0))
            self.assertTrue(np.all(result[1] == 255))
        self.assertIs(resize_views(views, 100), views)

    def test_transmission_sizes_scale_to_exact_panel(self):
        full = np.zeros((2560, 1440, 3), np.uint8)
        for percent, (width, height) in TRANSMISSION_SIZES.items():
            frame = transmission_frame(full, percent)
            jpeg = encode_jpeg_420(frame, 40)
            decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(decoded.shape, (height, width, 3))
            # TurboJPEG chooses the largest supported scale fitting both axes.
            sizes = [((width * n + 7) // 8, (height * n + 7) // 8) for n in range(16, 7, -1)]
            self.assertEqual(next((w, h) for w, h in sizes if w <= 1440 and h <= 2560), (1440, 2560))
        self.assertIs(transmission_frame(full, 100), full)
