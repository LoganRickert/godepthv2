"""The unsorted splat has to match the sorted splat, including a half-pixel tie."""

import unittest

import numpy as np

from godepthv2.geometry import INPUT_H, INPUT_W
from go_realtime_streaming.pipeline import _render_views_sorted, render_views_from_disparity


class TestFusedViews(unittest.TestCase):
    def test_random_frame_matches_sorted_splat(self):
        rng = np.random.default_rng(122)
        color = rng.integers(0, 256, (INPUT_H, INPUT_W, 3), dtype=np.uint8)
        disparity = rng.random((INPUT_H, INPUT_W), dtype=np.float32) * np.float32(8)
        disparity[:, 40:80] += np.float32(6)
        sorted_views = _render_views_sorted(color, disparity).copy()
        fused_views = render_views_from_disparity(color, disparity).copy()
        self.assertEqual(int(np.count_nonzero(sorted_views != fused_views)), 0)

    def test_half_pixel_tie_matches_sorted_splat(self):
        color = np.zeros((INPUT_H, INPUT_W, 3), np.uint8)
        color[:, :, 0] = np.arange(INPUT_W, dtype=np.uint8)[None, :]
        disparity = np.zeros((INPUT_H, INPUT_W), np.float32)
        disparity[:, 42] = np.float32(0.5)
        disparity[:, 43] = np.float32(0.5)
        sorted_views = _render_views_sorted(color, disparity).copy()
        fused_views = render_views_from_disparity(color, disparity).copy()
        self.assertEqual(int(np.count_nonzero(sorted_views != fused_views)), 0)


if __name__ == "__main__":
    unittest.main()
