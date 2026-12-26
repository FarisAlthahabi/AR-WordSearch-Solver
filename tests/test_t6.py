"""T6 unit tests: the NumPy-only modules against OpenCV.  python -m unittest discover -s tests -v"""
import os
import sys
import unittest

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]

import compare_t6                                                           # noqa: E402
from ar_wordsearch.t6 import (apply_homography, bilinear_sample,            # noqa: E402
                              connected_components, dilate, dlt, erode,
                              match_template_ncc, ncc_patches, opening,
                              ransac_homography, structuring_element,
                              warp_perspective)


class TestSmall(unittest.TestCase):
    def test_dlt_recovers_a_known_homography(self):
        H = np.array([[1.1, 0.1, 5], [0.05, 0.9, -3], [1e-4, 2e-4, 1]])
        src = np.random.default_rng(1).uniform(0, 300, (12, 2))
        np.testing.assert_allclose(dlt(src, apply_homography(H, src)), H, atol=1e-8)

    def test_ransac_ignores_outliers(self):
        H = np.array([[0.9, 0.2, 10], [-0.1, 1.0, 4], [2e-4, 0, 1]])
        rng = np.random.default_rng(2)
        src = rng.uniform(0, 400, (80, 2))
        dst = apply_homography(H, src)
        dst[:30] = rng.uniform(0, 400, (30, 2))
        est, mask = ransac_homography(src, dst, 2.0)
        self.assertGreaterEqual(int(mask[30:].sum()), 49)
        self.assertLessEqual(int(mask[:30].sum()), 1)
        self.assertLess(np.abs(apply_homography(est, src[30:]) - dst[30:]).max(), 1e-6)

    def test_bilinear_exact_on_a_linear_ramp(self):
        ramp = np.add.outer(3 * np.arange(10), 2 * np.arange(10)).astype(np.float64)
        sx, sy = np.array([2.25, 7.5]), np.array([3.75, 0.5])
        np.testing.assert_allclose(bilinear_sample(ramp, sx, sy), 2 * sx + 3 * sy)

    def test_identity_warp_keeps_the_image(self):
        img = np.random.default_rng(3).integers(0, 255, (30, 40), dtype=np.uint8)
        np.testing.assert_array_equal(warp_perspective(img, np.eye(3), (40, 30)), img)

    def test_ncc_properties(self):
        t = np.random.default_rng(4).uniform(0, 255, (8, 8))
        self.assertAlmostEqual(ncc_patches(t, t), 1.0)
        self.assertAlmostEqual(ncc_patches(t, 0.3 * t + 50), 1.0)     # gain and offset do not matter
        self.assertAlmostEqual(ncc_patches(t, 255 - t), -1.0)
        img = np.zeros((20, 20)); img[5:13, 7:15] = t
        r = match_template_ncc(img, t)
        self.assertEqual(np.unravel_index(r.argmax(), r.shape), (5, 7))

    def test_morphology_on_a_tiny_image(self):
        img = np.zeros((7, 7), np.uint8)
        img[2:5, 2:5] = 255
        img[0, 6] = 255                                               # an isolated speck
        se = structuring_element("rect", (3, 3))
        self.assertEqual(int(erode(img, se).sum() // 255), 1)         # only the centre survives
        np.testing.assert_array_equal(opening(img, se)[0], np.zeros(7))  # the speck is removed
        self.assertEqual(int(dilate(img, se)[1, 5]), 255)

    def test_components_two_squares_and_a_diagonal_touch(self):
        img = np.zeros((6, 6), np.uint8)
        img[0:2, 0:2] = 1
        img[2:4, 2:4] = 1                                             # touches the first one only diagonally
        self.assertEqual(connected_components(img, 8)[0], 1)
        self.assertEqual(connected_components(img, 4)[0], 2)


class TestAgainstOpenCV(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = compare_t6.run_all()

    def each(self):
        return self.res.values()

    def test_homography_matches(self):
        for r in self.each():
            self.assertLess(r["homography_dlt"]["corners_max_diff_px"], 1e-4)
            self.assertLess(r["homography_dlt"]["least_squares_max_diff_px"], 0.1)
            ra = r["homography_ransac"]
            self.assertEqual(ra["mine_false_inliers"], 0)
            self.assertGreaterEqual(ra["mine_inliers_correct"], ra["cv2_inliers_correct"] - 2)
            self.assertLess(ra["mine_max_error_on_good_px"], 3.0)

    def test_warp_matches(self):
        for r in self.each():
            for k in ("gray", "color"):
                self.assertLess(r["warp"][k]["mean_abs_diff"], 0.05)
                self.assertGreaterEqual(r["warp"][k]["pixels_within_1_level"], 0.999)
            self.assertGreaterEqual(r["warp"]["strong_perspective_with_border"]["pixels_within_2_levels"], 0.999)

    def test_ncc_matches(self):
        for r in self.each():
            self.assertLess(r["ncc"]["max_abs_diff_textured_windows"], 1e-3)
            self.assertEqual(r["ncc"]["best_match_position"], r["ncc"]["template_true_position"])
            light = r["ncc"]["lighting_change_gain0.5_offset40_at_true_position"]
            self.assertAlmostEqual(light["ncc_after"], 1.0, places=6)
            self.assertGreater(light["ssd_per_pixel_after"], 100)

    def test_morphology_identical(self):
        for r in self.each():
            for name, row in r["morphology"].items():
                if isinstance(row, dict):
                    self.assertTrue(row["element_equal"], name)
                    for k, v in row.items():
                        if k.endswith("pixels"):
                            self.assertEqual(v, 0, (name, k))
                else:
                    self.assertEqual(row, 0, name)

    def test_components_identical(self):
        for r in self.each():
            for conn in r["connected_components"].values():
                self.assertEqual(conn["count_mine"], conn["count_opencv"])
                self.assertTrue(conn["same_partition"])
                self.assertTrue(conn["stats_same_as_a_set"])


if __name__ == "__main__":
    unittest.main()
