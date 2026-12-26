"""B1 unit tests: Arabic letters (two-step reading) and words."""
import os
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]

from ar_wordsearch import arabic                                              # noqa: E402
from ar_wordsearch.reader_ar import (dot_features, dot_unit, read_grid_ar,    # noqa: E402
                                     split_cell)
from ar_wordsearch.search import detect_language, load_words, search_all     # noqa: E402
from ar_wordsearch.solver import solve_image                                  # noqa: E402

try:
    import make_arabic_sheet as M
    HAVE_SHEET = os.path.exists(os.path.join(M.FONTS_DIR, "tahomabd.ttf"))
except Exception:                                                             # Pillow or fonts missing
    HAVE_SHEET = False


def cell_with(dots_above=0, dots_below=0, size=96):
    """Synthetic cell: a flat bowl-like body with round dots above or below it."""
    img = np.zeros((size, size), np.uint8)
    cv2.rectangle(img, (24, 44), (72, 58), 255, -1)                 # body
    xs = {1: [48], 2: [40, 56], 3: [36, 48, 60]}
    for x in xs.get(dots_above, []):
        cv2.circle(img, (x, 30), 4, 255, -1)
    for x in xs.get(dots_below, []):
        cv2.circle(img, (x, 72), 4, 255, -1)
    return img


class TestWords(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(arabic.normalize_word("أَلْعَابٌ"), "العاب")      # alef, diacritics
        self.assertEqual(arabic.normalize_word("مدرسة"), "مدرسه")          # ta marbuta -> ha
        self.assertEqual(arabic.normalize_word("  كاميرا \n"), "كاميرا")

    def test_language_and_utf8_file(self):
        self.assertEqual(detect_language(["CAMERA"]), "en")
        self.assertEqual(detect_language(["CAMERA", "كاميرا"]), "ar")
        with tempfile.NamedTemporaryFile("wb", suffix=".txt", delete=False) as f:
            f.write("\ufeffكاميرا\nبكسل\nكاميرا\n".encode("utf-8"))          # BOM + a repeated word
        try:
            self.assertEqual(load_words(f.name), ["كاميرا", "بكسل"])
        finally:
            os.unlink(f.name)

    def test_shaping_joins_letters(self):
        self.assertEqual(len(arabic.shape("كتاب")), 4)
        self.assertNotEqual(arabic.shape("كتاب"), "كتاب"[::-1])          # presentation forms, not raw letters
        self.assertEqual(len(arabic.shape("لا")), 1)                     # lam-alef ligature

    def test_arabic_word_runs_right_to_left_as_a_direction(self):
        letters = [list("XXXX"), list("باتك"), list("XXXX")]
        res = search_all(["كتاب"], letters)[0]                         # written leftwards on row 1
        self.assertTrue(res.found)
        self.assertEqual(res.direction, (0, -1))


class TestTwoStepReader(unittest.TestCase):
    def test_dots_are_separated_from_the_body(self):
        body, box, dots = split_cell(cell_with(dots_above=2))
        self.assertEqual(len(dots), 2)
        self.assertTrue(all(d[1] < box[1] for d in dots))               # above the body

    def test_dot_count_and_position(self):
        unit = dot_unit([50.0, 52.0, 49.0, 51.0, 101.0])                # one merged pair is ignored
        self.assertAlmostEqual(unit, 50.5, delta=1.5)
        for n_above, n_below in ((1, 0), (2, 0), (3, 0), (0, 1), (0, 2)):
            body, box, dots = split_cell(cell_with(n_above, n_below))
            n, pos = dot_features(dots, box, 50.3)
            self.assertEqual(round(n), n_above + n_below)
            self.assertEqual(pos < 0.5, n_above > 0)                     # 0 = top of the body

    def test_merged_dots_are_counted_by_area(self):
        img = np.zeros((96, 96), np.uint8)
        cv2.rectangle(img, (24, 44), (72, 58), 255, -1)
        cv2.ellipse(img, (48, 30), (11, 4), 0, 0, 360, 255, -1)         # two dots touching = one blob
        body, box, dots = split_cell(img)
        self.assertEqual(len(dots), 1)
        n, _ = dot_features(dots, box, dots[0][2] / 2)
        self.assertAlmostEqual(n, 2.0)


@unittest.skipUnless(HAVE_SHEET, "needs Pillow and the Windows Arabic fonts to draw the sheet")
class TestSheets(unittest.TestCase):
    def test_seen_font_is_read_perfectly(self):
        img, letters, truth, words = M.make("arial.ttf", 12, 3, 64)
        gray = np.asarray(img)
        sol = solve_image(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), words)
        self.assertEqual(["".join(r) for r in sol.letters], ["".join(r) for r in letters])

    def test_held_out_font_words(self):
        img, letters, truth, words = M.make("tahomabd.ttf", 12, 3, 64)
        sol = solve_image(cv2.cvtColor(np.asarray(img), cv2.COLOR_GRAY2BGR), words)
        wrong = sum(sol.letters[r][c] != letters[r][c] for r in range(12) for c in range(12))
        self.assertLessEqual(wrong, 8)                                  # >= 94% on a font the templates never saw
        found = {m.word for m in sol.results if m.found}
        self.assertGreaterEqual(len(found & set(truth)), 7)
        self.assertNotIn("روبوت", found)                                 # absent word stays absent

    def test_read_grid_contract(self):
        img, letters, _, _ = M.make("arial.ttf", 12, 3, 64)
        cv2.imwrite(os.path.join(tempfile.gettempdir(), "ar_sheet_test.png"), np.asarray(img))
        # the grid warp of the Arabic reader is 96 px per cell
        self.assertEqual(read_grid_ar.cell_px, 96)


if __name__ == "__main__":
    unittest.main()
