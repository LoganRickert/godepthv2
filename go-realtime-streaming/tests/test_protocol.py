"""Packet framing checks for the host streamer."""

from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(ROOT.parent / "src"))

from go_realtime_streaming.protocol import TYPE_VIDEO, encode_jpeg_420, pack_packet, read_packet, unpack_header


class TestProtocol(unittest.TestCase):
    def test_pack_and_read_roundtrip(self) -> None:
        payload = b"jpeg-bytes"
        blob = pack_packet(TYPE_VIDEO, 7, 280, payload)
        kind, index, media_ms, length = unpack_header(blob[:24])
        self.assertEqual((kind, index, media_ms, length), (TYPE_VIDEO, 7, 280, len(payload)))
        packet = read_packet(io.BytesIO(blob))
        self.assertIsNotNone(packet)
        assert packet is not None
        self.assertEqual(packet.kind, TYPE_VIDEO)
        self.assertEqual(packet.index, 7)
        self.assertEqual(packet.media_ms, 280)
        self.assertEqual(packet.payload, payload)
        flagged = pack_packet(TYPE_VIDEO, 3, 10, b"abc", 2)
        self.assertEqual(flagged[5], 2)

    def test_optimized_jpeg_keeps_decoded_pixels(self) -> None:
        image = np.random.default_rng(12).integers(0, 256, (256, 144, 3), dtype=np.uint8)
        for quality in (24, 40, 85):
            standard = encode_jpeg_420(image, quality, optimize=False)
            optimized = encode_jpeg_420(image, quality)
            self.assertLess(len(optimized), len(standard))
            expected = cv2.imdecode(np.frombuffer(standard, np.uint8), cv2.IMREAD_COLOR)
            actual = cv2.imdecode(np.frombuffer(optimized, np.uint8), cv2.IMREAD_COLOR)
            self.assertIsNotNone(actual)
            np.testing.assert_array_equal(actual, expected)

    def test_empty_stream_returns_none(self) -> None:
        self.assertIsNone(read_packet(io.BytesIO(b"")))


if __name__ == "__main__":
    unittest.main()
