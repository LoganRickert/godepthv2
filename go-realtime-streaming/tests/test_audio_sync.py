"""Audio follows the painted media clock for the whole stream."""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.modules.setdefault("fcntl", types.ModuleType("fcntl"))
sys.path.insert(0, str(ROOT / "go"))
sys.path.insert(0, str(ROOT / "server"))

from listener import AudioSync, audio_action, audio_looped, note_painted, playback_ms, reset_playback
from go_realtime_streaming.audio import audio_chunk_late, audio_media_offset_ms


class TestAudioSync(unittest.TestCase):
    def test_waits_until_a_frame_is_painted(self) -> None:
        self.assertEqual(audio_action(0, -1, False), "wait")
        self.assertEqual(audio_action(200, -1, False), "wait")

    def test_drops_audio_from_before_the_picture(self) -> None:
        self.assertEqual(audio_action(500, 1000, False), "drop")
        self.assertEqual(audio_action(1200, 1000, False), "play")
        self.assertEqual(audio_action(200, 0, False), "play")

    def test_holds_audio_that_is_ahead_of_the_picture(self) -> None:
        self.assertEqual(audio_action(400, 0, False), "wait")
        self.assertEqual(audio_action(1500, 1000, True), "wait")

    def test_plays_audio_that_matches_the_painted_clock(self) -> None:
        self.assertEqual(audio_action(200, 0, True), "play")
        self.assertEqual(audio_action(1200, 1000, True), "play")

    def test_drops_audio_that_falls_behind_after_start(self) -> None:
        self.assertEqual(audio_action(500, 1000, True), "drop")
        self.assertEqual(audio_action(2000, 1000, True), "wait")

    def test_transient_jitter_keeps_pcm_continuous(self):
        sync = AudioSync()
        for drift in (-150, -140, 0, 100, 110, -140, 0):
            self.assertEqual(sync.decide(1200 + drift, 1000, True, True), "play")

    def test_only_drop_sustained_late_audio_with_a_replacement(self):
        sync = AudioSync()
        for i in range(6):
            self.assertEqual(sync.decide(1050 + i * 40, 1000 + i * 40, True, False), "play")
        self.assertEqual(sync.decide(1290, 1240, True, True), "drop")
        self.assertEqual(sync.decide(1330, 1280, True, True), "play")

    def test_sustained_lead_holds_until_picture_catches_up(self):
        sync = AudioSync()
        actions = [sync.decide(1320 + i * 40, 1000 + i * 40, True, False) for i in range(3)]
        self.assertEqual(actions, ["play", "play", "wait"])
        self.assertEqual(sync.decide(1400, 1080, True, False), "wait")
        self.assertEqual(sync.decide(1400, 1120, True, False), "play")

    def test_large_jumps_and_startup_still_sync_immediately(self):
        sync = AudioSync()
        self.assertEqual(sync.decide(500, 1000, True, False), "drop")
        self.assertEqual(sync.decide(1800, 1000, True, True), "wait")
        self.assertEqual(sync.decide(0, -1, False, False), "wait")
        self.assertEqual(sync.decide(1050, 1000, False, True), "drop")

    def test_loop_reset_is_a_backward_paint_jump(self) -> None:
        self.assertTrue(audio_looped(0, 2400))
        self.assertFalse(audio_looped(80, 40))
        self.assertFalse(audio_looped(-1, 2400))

    def test_painted_clock_can_move_backward_on_loop(self) -> None:
        reset_playback()
        note_painted(2400)
        self.assertEqual(playback_ms(), 2400)
        note_painted(0)
        self.assertEqual(playback_ms(), 0)
        reset_playback()
        self.assertEqual(playback_ms(), -1)

    def test_host_skips_late_audio_chunks(self) -> None:
        self.assertFalse(audio_chunk_late(80, 100))
        self.assertTrue(audio_chunk_late(80, 130))

    def test_container_start_offset_shifts_audio_media_time(self) -> None:
        self.assertEqual(audio_media_offset_ms(0.0, 0.0), 0)
        self.assertEqual(audio_media_offset_ms(0.0, 0.12), 120)
        self.assertEqual(audio_media_offset_ms(0.08, 0.0), -80)


if __name__ == "__main__":
    unittest.main()
