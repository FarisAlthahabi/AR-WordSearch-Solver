"""Unit tests:  python -m unittest discover -s tests -v"""
import os
import sys
import unittest

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.dirname(os.path.abspath(__file__))]

from ground_truth import EXAMPLE_1, EXAMPLE_2                 # noqa: E402
from ar_wordsearch.grid import count_cells, detect_grid, order_corners  # noqa: E402
from ar_wordsearch.reader import read_grid                     # noqa: E402
from ar_wordsearch.search import load_words, search_all, search_word  # noqa: E402
from ar_wordsearch.solver import solve_image                   # noqa: E402

EX = os.path.join(ROOT, "examples")
WORDS = load_words(os.path.join(EX, "words.txt"))
EXPECTED_FOUND = {"CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "VISION", "MATRIX", "EDGE"}


class TestSearch(unittest.TestCase):
    G = [list(r) for r in ["CATX", "XAXX", "XXTX", "ABBA"]]

    def test_directions(self):
        self.assertEqual(search_word("CAT", self.G).cells, [(0, 0), (0, 1), (0, 2)])
        self.assertEqual(search_word("TAC", self.G).direction, (0, -1))
        self.assertEqual(search_word("CAT", [list("CXX"), list("XAX"), list("XXT")]).direction, (1, 1))

    def test_not_found_and_too_long(self):
        self.assertFalse(search_word("DOG", self.G).found)
        self.assertFalse(search_word("CATCATCAT", self.G).found)

    def test_palindrome_counted_once(self):
        m = search_word("ABBA", self.G)
        self.assertTrue(m.found)
        self.assertEqual(m.occurrences, 1)

    def test_repeated_word(self):
        g = [list("CATCAT"), list("XXXXXX")]
        self.assertEqual(search_word("CAT", g).occurrences, 2)

    def test_tolerant(self):
        g = [list("COT")]
        conf = np.array([[0.9, 0.5, 0.9]])
        top3 = [[[("C", .9)], [("O", .5), ("A", .49), ("D", .4)], [("T", .9)]]]
        m = search_word("CAT", g, conf, top3)
        self.assertTrue(m.found and m.doubtful)
        conf[0, 1] = 0.95                       # confident cell: no substitution
        self.assertFalse(search_word("CAT", g, conf, top3).found)


class TestGrid(unittest.TestCase):
    def test_order_corners_rotation_invariant(self):
        sq = np.float32([[10, 10], [110, 10], [110, 110], [10, 110]])
        for k in range(4):
            o = order_corners(np.roll(sq, k, axis=0))
            np.testing.assert_allclose(o, sq)

    def test_count_cells(self):
        for n in range(8, 17):
            prof = np.zeros(480, np.float32)
            step = 480 / n
            for i in range(n):
                c = int((i + 0.5) * step)
                prof[c - int(step * 0.25):c + int(step * 0.25)] = 1
            self.assertEqual(count_cells(prof)[0], n)

    def test_rejection(self):
        blank = np.full((720, 1280, 3), 200, np.uint8)
        self.assertIsNone(detect_grid(blank))
        text = blank.copy()                     # a page of text inside a frame, no grid
        cv2.rectangle(text, (300, 100), (980, 650), (0, 0, 0), 6)
        for y in range(150, 620, 35):
            cv2.putText(text, "The quick brown fox jumps over the lazy dog", (320, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        self.assertIsNone(detect_grid(text))


from ar_wordsearch.source import imread_unicode


class TestExamples(unittest.TestCase):
    def _check(self, name, gt):
        img = imread_unicode(os.path.join(EX, name))
        g = detect_grid(img)
        self.assertEqual((g.rows, g.cols), (len(gt), len(gt[0])))
        letters, _, _ = read_grid(g.warp(img), g.rows, g.cols)
        acc = np.mean([letters[r][c] == gt[r][c] for r in range(g.rows) for c in range(g.cols)])
        self.assertGreaterEqual(acc, 0.98)
        for rot in (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180):
            im = img if rot is None else cv2.rotate(img, rot)
            sol = solve_image(im, WORDS)
            found = {m.word for m in sol.results if m.found}
            self.assertEqual(found, EXPECTED_FOUND)

    def test_example_1(self):
        self._check("example_1.png", EXAMPLE_1)

    def test_example_2(self):
        self._check("example_2.jpg", EXAMPLE_2)


if __name__ == "__main__":
    unittest.main()
