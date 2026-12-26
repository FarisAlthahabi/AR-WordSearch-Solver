"""B2 unit tests: free-path ("Wasla") word search."""
import json
import os
import sys
import time
import unittest

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ar_wordsearch.path_search import build_trie, next_alternative, search_paths   # noqa: E402
from ar_wordsearch.search import load_words                                      # noqa: E402
from ar_wordsearch.solver import solve_image                                     # noqa: E402


def grid(*rows):
    return [list(r) for r in rows]


class TestPathSearch(unittest.TestCase):
    def test_bent_word(self):
        g = grid("CAXX", "XMXX", "XEXX", "XRAX")
        m = search_paths(["CAMERA"], g)[0]
        self.assertTrue(m.found)
        self.assertEqual(m.cells, [(0, 0), (0, 1), (1, 1), (2, 1), (3, 1), (3, 2)])

    def test_no_cell_is_used_twice(self):
        # "ABA" needs two different A cells; the grid has only one
        self.assertFalse(search_paths(["ABA"], grid("AB"))[0].found)
        self.assertTrue(search_paths(["ABA"], grid("ABA"))[0].found)

    def test_each_step_is_a_neighbour(self):
        g = grid("AXB", "XXX", "XXX")           # A and B are two cells apart: not neighbours
        self.assertFalse(search_paths(["AB"], g)[0].found)

    def test_diagonal_step(self):
        self.assertTrue(search_paths(["AB"], grid("AX", "XB"))[0].found)

    def test_alternatives_and_wrap_around(self):
        g = grid("ABX", "XXA", "XBX")           # "AB": two A/B neighbour pairs
        m = search_paths(["AB"], g)[0]
        self.assertGreaterEqual(len(m.paths), 2)
        first = list(m.cells)
        next_alternative([m])
        self.assertNotEqual(m.cells, first)
        for _ in range(len(m.paths) - 1):
            next_alternative([m])
        self.assertEqual(m.cells, first)         # wrapped back to the first one

    def test_straight_paths_come_first(self):
        g = grid("CAT", "XAX", "XXT")
        m = search_paths(["CAT"], g)[0]
        self.assertEqual(m.cells, [(0, 0), (0, 1), (0, 2)])      # 0 turns beats 1 turn

    def test_palindrome_is_one_path(self):
        self.assertEqual(len(search_paths(["ABA"], grid("ABA"))[0].paths), 1)

    def test_tolerant_search_marks_doubt(self):
        g = grid("CAX", "XMX", "XEX")
        conf = np.ones((3, 3)); conf[0, 0] = 0.3                 # C was read as X? (here: letter X)
        g[0][0] = "X"
        top3 = [[[(g[r][c], 1.0)] for c in range(3)] for r in range(3)]
        top3[0][0] = [("X", 0.5), ("C", 0.45), ("K", 0.3)]
        m = search_paths(["CAME"], g, conf, top3)[0]
        self.assertTrue(m.found and m.doubtful)
        self.assertEqual(m.cells[0], (0, 0))

    def test_confident_cells_are_never_replaced(self):
        g = grid("XAX", "XMX", "XEX")
        conf = np.ones((3, 3))
        top3 = [[[(g[r][c], 1.0), ("C", 0.9)] for c in range(3)] for r in range(3)]
        self.assertFalse(search_paths(["CAME"], g, conf, top3)[0].found)

    def test_trie_prefix_pruning_is_fast_on_a_big_grid(self):
        rng = np.random.default_rng(0)
        g = [[chr(65 + int(rng.integers(26))) for _ in range(16)] for _ in range(16)]
        words = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "VISION", "MATRIX", "EDGE", "ROBOT", "SOBEL"]
        t = time.perf_counter()
        search_paths(words, g)
        self.assertLess(time.perf_counter() - t, 0.05)      # inside one 33 ms frame, with slack

    def test_trie(self):
        root = build_trie(["AB", "ABC"])
        self.assertIsNone(root.kids["A"].word)
        self.assertEqual(root.kids["A"].kids["B"].word, "AB")
        self.assertEqual(root.kids["A"].kids["B"].kids["C"].word, "ABC")


from ar_wordsearch.source import imread_unicode


class TestWaslaSheet(unittest.TestCase):
    def test_sheet_is_solved_and_planted_paths_are_found(self):
        with open(os.path.join(ROOT, "examples", "wasla_truth.json")) as f:
            truth = json.load(f)
        img = imread_unicode(os.path.join(ROOT, "examples", "wasla_example.png"))
        sol = solve_image(img, load_words(os.path.join(ROOT, "examples", "wasla_words.txt")), "path")
        self.assertEqual(["".join(r) for r in sol.letters], truth["letters"])
        for m in sol.results:
            if m.word in truth["paths"]:
                planted = [tuple(p) for p in truth["paths"][m.word]]
                self.assertIn(planted, [[tuple(c) for c in p] for p in m.paths], m.word)
            else:
                self.assertFalse(m.found, m.word)


if __name__ == "__main__":
    unittest.main()
