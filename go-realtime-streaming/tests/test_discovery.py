"""DISC reply parsing checks."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(ROOT.parent / "src"))

from go_realtime_streaming.discovery import encode_frame, parse_disc_reply, parse_frame


class TestDiscovery(unittest.TestCase):
    def test_parse_disc_reply(self) -> None:
        raw = encode_frame({"ack": 0, "msg": {"val": {"hostname": "go-panel"}}})
        parsed = parse_frame(raw)
        self.assertEqual(parsed["ack"], 0)
        device = parse_disc_reply(raw, "device.local")
        self.assertEqual(device.host, "device.local")
        self.assertIn("go-panel", device.label)
        self.assertIn("device.local", device.label)

    def test_parse_plain_json_reply(self) -> None:
        device = parse_disc_reply(b'{"ack":0,"msg":{"val":"unit-a"}}\r', "go.local")
        self.assertEqual(device.label, "unit-a (go.local)")


if __name__ == "__main__":
    unittest.main()
