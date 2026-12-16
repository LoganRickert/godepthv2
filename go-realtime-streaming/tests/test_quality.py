"""JPEG quality floor checks."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))

from go_realtime_streaming.quality import QUALITY_INIT, QUALITY_MIN, QualityController, huffman_cooldown
from go_realtime_streaming.stream import StreamOptions


class TestQualityFloor(unittest.TestCase):
    def test_custom_start_respects_manual_floor_and_ceiling(self) -> None:
        self.assertEqual(QualityController(25, 80, initial=12).current(), 25)
        self.assertEqual(QualityController(1, 10, initial=21).current(), 10)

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

    def test_live_ceiling_and_fixed_quality(self) -> None:
        options = StreamOptions(video=Path("clip.mp4"), host="go.local")
        controller = QualityController(*options.quality_limits())
        for _ in range(80):
            controller.after_encode(100_000)
        self.assertEqual(controller.current(), 80)
        options.set_live(max_jpeg_quality=75)
        controller.set_limits(*options.quality_limits())
        for _ in range(80):
            controller.after_encode(100_000)
        self.assertEqual(controller.current(), 75)
        controller.after_send(80, 2)
        self.assertLess(controller.current(), 75)
        controller.set_limits(65, 65)
        controller.after_send(80, 2)
        self.assertEqual(controller.current(), 65)
        controller.set_limits(None, 10)
        self.assertEqual(controller.current(), 10)

    def test_fast_send_does_not_adjust_quality_twice(self) -> None:
        controller = QualityController()
        controller.after_encode(100_000)
        controller.after_send(0.2, 0)
        self.assertEqual(controller.current(), QUALITY_INIT + 1)

    def test_static_scene_settles_near_budget(self) -> None:
        controller = QualityController(None, 100)
        history = []
        for _ in range(120):
            quality = controller.current()
            history.append(quality)
            controller.after_encode(200_000 + (quality - 65) * 4000)
            controller.after_send(0.2, 0)
        self.assertLessEqual(max(history[-60:]) - min(history[-60:]), 1)
        self.assertLessEqual(abs(controller.rolling_bytes() - 200_000), 4000)

    def test_slow_send_is_counted_once(self) -> None:
        controller = QualityController()
        controller.after_send(55, 0)
        controller.after_encode(250_000)
        self.assertEqual(controller.current(), QUALITY_INIT - 2)

    def test_live_video_budget(self) -> None:
        options = StreamOptions(video=Path("clip.mp4"), host="go.local")
        controller = QualityController(*options.quality_limits())
        self.assertEqual(controller.target_bytes, 200_000)
        controller.after_encode(300_000)
        self.assertEqual(controller.current(), QUALITY_INIT - 1)
        options.set_live(video_mbps=76.8)
        controller.set_limits(*options.quality_limits())
        self.assertEqual(controller.target_bytes, 400_000)
        controller.after_encode(300_000)
        self.assertEqual(controller.current(), QUALITY_INIT)
        options.set_live(video_mbps=20)
        controller.set_limits(*options.quality_limits())
        controller.after_encode(300_000)
        self.assertEqual(controller.current(), QUALITY_INIT - 1)

    def test_link_budget_survives_fast_sends_and_recovers(self) -> None:
        controller = QualityController(None, 100, 80.0)
        controller.after_send(50, 0, 325_000)
        self.assertAlmostEqual(controller.effective_mbps(), 80)
        for _ in range(7):
            controller.after_send(50, 0, 325_000)
        self.assertAlmostEqual(controller.effective_mbps(), 52 * 0.92)
        for _ in range(24):
            controller.after_send(0.2, 0, 250_000)
            controller.after_encode(250_000)
        self.assertGreater(controller.effective_mbps(), 52 * 0.92)
        self.assertLess(controller.effective_mbps(), 60)
        controller.set_limits(60, 100, 30)
        self.assertAlmostEqual(controller.effective_mbps(), 30)
        controller.after_encode(450_000)
        self.assertEqual(controller.current(), 60)

    def test_floor_can_change_while_the_options_exist(self) -> None:
        options = StreamOptions(video=Path("clip.mp4"), host="go.local")
        self.assertIsNone(options.quality_floor())
        options.set_live(min_jpeg_quality=30, quality_set=True)
        self.assertEqual(options.quality_floor(), 30)
        options.set_live(min_jpeg_quality=None, quality_set=True)
        self.assertIsNone(options.quality_floor())


class TestHuffmanCooldown(unittest.TestCase):
    def test_a_fast_encode_keeps_optimized_tables(self) -> None:
        self.assertEqual(huffman_cooldown(15.0, 0), 0)
        self.assertEqual(huffman_cooldown(33.0, 0), 0)

    def test_only_a_missed_frame_backs_off_for_one_second(self) -> None:
        self.assertEqual(huffman_cooldown(42.0, 0), 24)
        self.assertEqual(huffman_cooldown(10.0, 24), 23)
        self.assertEqual(huffman_cooldown(50.0, 1), 0)


if __name__ == "__main__":
    unittest.main()
