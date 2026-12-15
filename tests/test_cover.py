"""Cover-crop any photo to the 176×256 network window."""

from __future__ import annotations

import unittest

import numpy as np

from godepthv2.geometry import INPUT_H, INPUT_W, cover_rgb


class TestCoverRgb(unittest.TestCase):
    def test_wide_image_loses_the_sides(self) -> None:
        image = np.zeros((INPUT_H, INPUT_W * 3, 3), np.uint8)
        image[:, :INPUT_W] = (255, 0, 0)
        image[:, INPUT_W : INPUT_W * 2] = (0, 255, 0)
        image[:, INPUT_W * 2 :] = (0, 0, 255)
        covered = cover_rgb(image)
        self.assertEqual(covered.shape, (INPUT_H, INPUT_W, 3))
        self.assertTrue(np.all(covered == (0, 255, 0)))

    def test_tall_image_loses_the_top_and_bottom(self) -> None:
        image = np.zeros((INPUT_H * 3, INPUT_W, 3), np.uint8)
        image[:INPUT_H] = (255, 0, 0)
        image[INPUT_H : INPUT_H * 2] = (0, 255, 0)
        image[INPUT_H * 2 :] = (0, 0, 255)
        covered = cover_rgb(image)
        self.assertEqual(covered.shape, (INPUT_H, INPUT_W, 3))
        self.assertTrue(np.all(covered == (0, 255, 0)))


if __name__ == "__main__":
    unittest.main()
