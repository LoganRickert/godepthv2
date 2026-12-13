"""Pure-Python view synthesis and strip-weave smoke tests."""

from __future__ import annotations

import unittest

import numpy as np

from godepthv2.geometry import INPUT_H, INPUT_W, TILE_W, VIEW_COUNT, QuiltLayout
from godepthv2.preview import render_views
from godepthv2.strip_weave import RowStripWeaver


class TestWeave(unittest.TestCase):
    def test_pure_python_views_shape(self) -> None:
        rng = np.random.default_rng(0)
        color = rng.integers(0, 255, size=(INPUT_H, INPUT_W, 3), dtype=np.uint8)
        depth = np.linspace(0.0, 1.0, INPUT_H, dtype=np.float32)[:, None] * np.ones((1, INPUT_W), dtype=np.float32)
        views = render_views(color, depth)
        self.assertEqual(len(views), VIEW_COUNT)
        self.assertEqual(views[0].shape, (INPUT_H, TILE_W, 3))

    def test_row_strip_weaver_small_screen(self) -> None:
        uniforms = {
            "screenSize": [16, 24],
            "tile": [11, 6, 66],
            "viewPortion": [1.0, 1.0],
            "flipImageX": 0,
            "flipImageY": 0,
            "subp": 1.0 / (16 * 3),
            "tilt": -0.1,
            "pitch": 12.0,
            "center": 0.0,
            "invView": 0,
            "ri": 0,
            "bi": 2,
        }
        layout = QuiltLayout(columns=11, rows=6, tile_width=32, tile_height=48)
        weaver = RowStripWeaver(uniforms, layout)
        color = np.full((INPUT_H, INPUT_W, 3), 128, dtype=np.uint8)
        depth = np.full((INPUT_H, INPUT_W), 0.5, dtype=np.float32)
        woven, stats = weaver.weave(color, depth)
        self.assertEqual(woven.shape, (24, 16, 3))
        self.assertEqual(stats["quilt_bytes"], 0)
        self.assertGreater(stats["splat_rows"], 0)


if __name__ == "__main__":
    unittest.main()
