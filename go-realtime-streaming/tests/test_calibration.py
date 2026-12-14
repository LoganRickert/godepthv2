"""Default calibration and zero-slope fallback checks."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(ROOT.parent / "src"))

from go_realtime_streaming.calibration import DEFAULT_CALIBRATION, load_calibration, weave_uniforms


class TestCalibration(unittest.TestCase):
    def test_default_screen_and_zero_values(self) -> None:
        blob = load_calibration(None)
        inner = blob["calibration"]
        self.assertEqual(inner["screenW"]["value"], 1440)
        self.assertEqual(inner["screenH"]["value"], 2560)
        self.assertEqual(inner["pitch"]["value"], 0)
        self.assertEqual(inner["slope"]["value"], 0)
        self.assertEqual(inner["center"]["value"], 0)

    def test_zero_slope_does_not_divide_by_zero(self) -> None:
        uniforms = weave_uniforms(DEFAULT_CALIBRATION)
        self.assertEqual(uniforms["screenSize"], (1440.0, 2560.0))
        self.assertTrue(math.isfinite(uniforms["tilt"]))
        self.assertTrue(math.isfinite(uniforms["pitch"]))
        self.assertNotEqual(uniforms["tilt"], 0.0)


if __name__ == "__main__":
    unittest.main()
