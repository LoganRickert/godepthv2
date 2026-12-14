"""Panel hold countdown after a stream ends."""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.modules.setdefault("fcntl", types.ModuleType("fcntl"))
sys.path.insert(0, str(ROOT / "go"))

from listener import HOLD_SECONDS, hold_remaining


class TestHold(unittest.TestCase):
    def test_hold_lasts_thirty_seconds(self) -> None:
        self.assertEqual(HOLD_SECONDS, 30.0)

    def test_remaining_counts_down(self) -> None:
        self.assertEqual(hold_remaining(40.0, 10.0), 30.0)
        self.assertEqual(hold_remaining(40.0, 39.5), 0.5)

    def test_remaining_stops_at_zero(self) -> None:
        self.assertEqual(hold_remaining(40.0, 40.0), 0.0)
        self.assertEqual(hold_remaining(40.0, 41.0), 0.0)
        self.assertEqual(hold_remaining(0.0, 12.0), 0.0)


if __name__ == "__main__":
    unittest.main()
