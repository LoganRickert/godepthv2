"""Packet framing checks for the host streamer."""

from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(ROOT.parent / "src"))

from go_realtime_streaming.protocol import TYPE_VIDEO, pack_packet, read_packet, unpack_header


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

    def test_empty_stream_returns_none(self) -> None:
        self.assertIsNone(read_packet(io.BytesIO(b"")))


if __name__ == "__main__":
    unittest.main()
