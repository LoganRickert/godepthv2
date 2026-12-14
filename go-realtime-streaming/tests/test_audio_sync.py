"""Audio lines up once with the first painted frame, then keeps playing."""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.modules.setdefault("fcntl", types.ModuleType("fcntl"))
sys.path.insert(0, str(ROOT / "go"))

from listener import audio_action


class TestAudioSync(unittest.TestCase):
    def test_waits_until_a_frame_is_painted(self) -> None:
        self.assertEqual(audio_action(0, -1, False), "wait")
        self.assertEqual(audio_action(200, -1, False), "wait")

    def test_drops_only_the_audio_from_before_the_picture(self) -> None:
        self.assertEqual(audio_action(500, 1000, False), "drop")
        self.assertEqual(audio_action(920, 1000, False), "play")
        self.assertEqual(audio_action(0, 0, False), "play")

    def test_plays_every_later_chunk_without_waiting(self) -> None:
        self.assertEqual(audio_action(2000, 1000, True), "play")
        self.assertEqual(audio_action(500, 1000, True), "play")


if __name__ == "__main__":
    unittest.main()
