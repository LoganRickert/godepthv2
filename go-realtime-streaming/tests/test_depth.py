"""Depth gain and ease math checks."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(ROOT.parent / "src"))

from go_realtime_streaming.depth import depth_gain, ease_weight, shape_stream_disparity


class TestDepth(unittest.TestCase):
    def test_depth_gain(self) -> None:
        self.assertEqual(depth_gain(0), 0.0)
        self.assertAlmostEqual(depth_gain(40), 0.2)
        self.assertEqual(depth_gain(200), 1.0)
        self.assertEqual(depth_gain(400), 1.0)

    def test_ease_zero_is_flat(self) -> None:
        delta = np.array([[-0.4, 0.0, 0.4]], dtype=np.float32)
        weight = ease_weight(delta, 0)
        np.testing.assert_array_equal(weight, np.ones_like(delta))

    def test_ease_reduces_off_focus_shift(self) -> None:
        nearer = np.linspace(0.0, 1.0, 16 * 16, dtype=np.float32).reshape(16, 16)
        straight = shape_stream_disparity(nearer, focus=0.5, depth=200, ease=0, blur=False)
        eased = shape_stream_disparity(nearer, focus=0.5, depth=200, ease=100, blur=False)
        focus_mask = np.abs(nearer - 0.5) < 0.05
        far_mask = np.abs(nearer - 0.5) > 0.35
        self.assertGreater(float(np.max(np.abs(straight))), 0.0)
        self.assertLess(float(np.mean(np.abs(eased[far_mask]))), float(np.mean(np.abs(straight[far_mask]))))
        if np.any(focus_mask):
            self.assertLessEqual(
                float(np.mean(np.abs(eased[focus_mask]))),
                float(np.mean(np.abs(straight[focus_mask]))) + 1e-5,
            )

    def test_lower_depth_reduces_shift(self) -> None:
        nearer = np.linspace(0.0, 1.0, 16 * 16, dtype=np.float32).reshape(16, 16)
        full = shape_stream_disparity(nearer, focus=0.5, depth=200, ease=0, blur=False)
        mild = shape_stream_disparity(nearer, focus=0.5, depth=40, ease=0, blur=False)
        self.assertLess(float(np.max(np.abs(mild))), float(np.max(np.abs(full))))


if __name__ == "__main__":
    unittest.main()
