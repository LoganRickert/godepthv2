"""Playback card selection: USB adapter first, HDMI headphone second."""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.modules.setdefault("fcntl", types.ModuleType("fcntl"))
sys.path.insert(0, str(ROOT / "go"))

from listener import choose_audio_device


class TestAudioDevice(unittest.TestCase):
    def test_usb_adapter_wins_when_present(self) -> None:
        cards = {0: "audiocodec", 1: "Device", 2: "ahubhdmi"}
        self.assertEqual(choose_audio_device(cards, ""), "hw:Device,0")

    def test_hdmi_headphone_when_usb_is_absent(self) -> None:
        cards = {0: "audiocodec", 1: "ahubhdmi"}
        self.assertEqual(choose_audio_device(cards, ""), "hw:ahubhdmi,0")

    def test_hdmi_id_when_nothing_is_configured(self) -> None:
        self.assertEqual(choose_audio_device({}, ""), "hw:ahubhdmi,0")

    def test_configured_device_when_neither_card_exists(self) -> None:
        self.assertEqual(choose_audio_device({0: "audiocodec"}, "hw:0,0"), "hw:0,0")


if __name__ == "__main__":
    unittest.main()
