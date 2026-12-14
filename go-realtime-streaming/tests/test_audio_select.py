"""Pick a decodable audio track when the first one has no decoder."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))

from go_realtime_streaming.audio import choose_audio_stream, parse_decoder_names


DECODERS = """
Decoders:
 A..... = Audio
 ------
 A....D aac                  AAC (Advanced Audio Coding)
 A....D apac                 Marian's A-pac audio
 A....D mp3                  MP3 (MPEG audio layer 3)
 V....D hevc                 H.265 / HEVC
"""


class TestAudioSelect(unittest.TestCase):
    def test_parser_keeps_audio_decoders(self) -> None:
        names = parse_decoder_names(DECODERS)
        self.assertEqual(names, {"aac", "apac", "mp3"})

    def test_skips_apple_spatial_audio_for_aac(self) -> None:
        streams = [
            {"index": 1, "codec_name": "apple_apac"},
            {"index": 2, "codec_name": "aac"},
        ]
        self.assertEqual(choose_audio_stream(streams, {"aac", "mp3"}), 2)

    def test_uses_the_first_track_when_it_decodes(self) -> None:
        streams = [{"index": 1, "codec_name": "aac"}]
        self.assertEqual(choose_audio_stream(streams, {"aac"}), 1)

    def test_returns_none_when_nothing_decodes(self) -> None:
        streams = [{"index": 1, "codec_name": "apple_apac"}]
        self.assertIsNone(choose_audio_stream(streams, {"aac"}))

    def test_returns_none_without_audio(self) -> None:
        self.assertIsNone(choose_audio_stream([], {"aac"}))


if __name__ == "__main__":
    unittest.main()
