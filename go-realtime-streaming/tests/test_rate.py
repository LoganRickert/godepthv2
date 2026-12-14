"""Five-second frame-rate window."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))

from go_realtime_streaming.stream import FPS_AVERAGE_S, RateWindow, StreamOptions, listener_ready


class TestRateWindow(unittest.TestCase):
    def test_window_is_five_seconds(self) -> None:
        self.assertEqual(FPS_AVERAGE_S, 5.0)

    def test_rate_uses_only_the_recent_window(self) -> None:
        rate = RateWindow()
        self.assertEqual(rate.update(0.0, 0), 0.0)
        self.assertEqual(rate.update(1.0, 10), 10.0)
        self.assertAlmostEqual(rate.update(6.0, 70), 12.0)

    def test_reset_when_the_counter_goes_backwards(self) -> None:
        rate = RateWindow()
        rate.update(0.0, 0)
        rate.update(1.0, 30)
        self.assertEqual(rate.update(1.1, 0), 0.0)


class TestListenerReady(unittest.TestCase):
    def test_ready_when_waiting_or_holding(self) -> None:
        self.assertTrue(listener_ready({"waiting": True, "streaming": False}))
        self.assertTrue(listener_ready({"holding": True, "streaming": False, "waiting": True}))

    def test_not_ready_while_the_previous_stream_is_open(self) -> None:
        self.assertFalse(listener_ready({}))
        self.assertFalse(listener_ready({"waiting": True, "streaming": True}))
        self.assertFalse(listener_ready({"holding": False, "streaming": False, "waiting": False}))


class TestLoopFlag(unittest.TestCase):
    def test_loop_can_change_while_the_options_exist(self) -> None:
        options = StreamOptions(video=Path("clip.mp4"), host="go.local", loop=True)
        self.assertTrue(options.looping())
        options.set_live(loop=False)
        self.assertFalse(options.looping())


if __name__ == "__main__":
    unittest.main()
