"""JPEG quality floor checks."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))

from go_realtime_streaming.quality import QUALITY_INIT, QUALITY_MIN, QualityController
from go_realtime_streaming.stream import StreamOptions


class TestQualityFloor(unittest.TestCase):
    def test_auto_keeps_the_built_in_floor(self) -> None:
        controller = QualityController()
        self.assertEqual(controller.quality_min, QUALITY_MIN)
        controller.quality = QUALITY_MIN
        controller.after_send(80.0, 2)
        self.assertEqual(controller.current(), QUALITY_MIN)

    def test_manual_floor_stops_the_drop(self) -> None:
        controller = QualityController(28)
        self.assertEqual(controller.current(), max(28, QUALITY_INIT))
        controller.quality = 29
        controller.after_send(80.0, 2)
        self.assertEqual(controller.current(), 28)

    def test_floor_can_change_while_the_options_exist(self) -> None:
        options = StreamOptions(video=Path("clip.mp4"), host="go.local")
        self.assertIsNone(options.quality_floor())
        options.set_live(min_jpeg_quality=30, quality_set=True)
        self.assertEqual(options.quality_floor(), 30)
        options.set_live(min_jpeg_quality=None, quality_set=True)
        self.assertIsNone(options.quality_floor())


if __name__ == "__main__":
    unittest.main()
