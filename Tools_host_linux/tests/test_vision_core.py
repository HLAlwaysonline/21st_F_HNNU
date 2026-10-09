import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vision_core import VisionParams, analyze, otsu_threshold, white_runs, warp_birdseye


class VisionCoreTests(unittest.TestCase):
    def test_white_runs_include_last_pixel(self):
        row = np.asarray([255, 255, 0, 255, 255, 255], dtype=np.uint8)
        self.assertEqual(white_runs(row, 2), [(0, 1), (3, 5)])

    def test_bimodal_otsu_and_threshold(self):
        gray = np.asarray([[20, 20, 200, 200]], dtype=np.uint8)
        threshold = otsu_threshold(gray)
        self.assertGreaterEqual(threshold, 20)
        self.assertLess(threshold, 200)

    def test_track_center_and_deviation(self):
        frame = np.zeros((24, 40, 3), dtype=np.uint8)
        frame[:, 10:30] = 255
        result = analyze(
            frame, VisionParams(threshold=100, bottom_skip=0, min_width=10,
                                max_shift=4, lookahead=8)
        )
        self.assertEqual(result.rows_found, 24)
        self.assertEqual(result.target_row, 15)
        self.assertEqual(result.deviation_px, -1.0)
        self.assertEqual(result.left_points[0], (10, 23))
        self.assertEqual(result.right_points[0], (29, 23))

    def test_track_stops_at_missing_row(self):
        frame = np.zeros((20, 40, 3), dtype=np.uint8)
        frame[10:, 10:30] = 255
        result = analyze(
            frame, VisionParams(bottom_skip=0, min_width=10, lookahead=15)
        )
        self.assertEqual(result.rows_found, 10)
        self.assertIsNone(result.deviation_px)

    def test_perspective_requires_four_useful_corners(self):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            warp_birdseye(frame, [(0, 0)])
        warped = warp_birdseye(frame, [(20, 20), (140, 20), (150, 110), (10, 110)])
        self.assertEqual(warped.shape, frame.shape)


if __name__ == "__main__":
    unittest.main()
