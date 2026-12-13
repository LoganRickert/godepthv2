"""Offline packet framing and 4:4:4 JPEG round-trip checks."""

from __future__ import annotations

import io
import unittest

import cv2
import numpy as np

from godepthv2.protocol import (
    HEADER,
    TYPE_AUDIO,
    TYPE_END,
    TYPE_VIDEO,
    encode_jpeg_444,
    pack_packet,
    read_packet,
    unpack_header,
)


class TestPacketProtocol(unittest.TestCase):
    def test_packet_pack_and_parse_roundtrip(self) -> None:
        rgb = np.zeros((64, 48, 3), dtype=np.uint8)
        rgb[:, :24, 0] = 220
        rgb[:, 24:, 2] = 180
        jpeg = encode_jpeg_444(rgb, quality=40)
        decoded = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(decoded)
        self.assertEqual(decoded.shape, rgb.shape)

        wire = b"".join(
            [
                pack_packet(TYPE_VIDEO, 7, 583, jpeg),
                pack_packet(TYPE_AUDIO, 8, 600, b"\x00\x01\x02\x03"),
                pack_packet(TYPE_END, 9, 650, b""),
            ]
        )
        stream = io.BytesIO(wire)

        p0 = read_packet(stream)
        self.assertIsNotNone(p0)
        self.assertEqual((p0.kind, p0.index, p0.media_ms, p0.payload), (TYPE_VIDEO, 7, 583, jpeg))

        p1 = read_packet(stream)
        self.assertIsNotNone(p1)
        self.assertEqual((p1.kind, p1.index, p1.media_ms, p1.payload), (TYPE_AUDIO, 8, 600, b"\x00\x01\x02\x03"))

        p2 = read_packet(stream)
        self.assertIsNotNone(p2)
        self.assertEqual((p2.kind, p2.index, p2.media_ms, p2.payload), (TYPE_END, 9, 650, b""))

        self.assertIsNone(read_packet(stream))

    def test_reject_invalid_magic(self) -> None:
        bad = b"NOPE" + b"\x00" * (HEADER.size - 4)
        with self.assertRaises(ValueError):
            unpack_header(bad)


if __name__ == "__main__":
    unittest.main()
