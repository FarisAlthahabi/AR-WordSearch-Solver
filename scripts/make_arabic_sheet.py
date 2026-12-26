"""Make an Arabic word-search sheet (28 separate letters) with Pillow.

    python scripts/make_arabic_sheet.py [font] [n]      e.g.  tahomabd.ttf 12
    -> examples/arabic_<font>.png, examples/arabic_words.txt, examples/arabic_<font>_truth.json

Words are planted in the 8 straight directions (right-to-left is just the direction (0,-1));
the rest of the cells are filled so that EVERY one of the 28 letters appears (the reader is
tested on all of them).  Fonts in HELD_OUT are never used to build the templates.
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ar_wordsearch.arabic import AR_LETTERS, shape                              # noqa: E402

FONTS_DIR = r"C:\Windows\Fonts"
HELD_OUT = ["tahomabd.ttf", "segoeuib.ttf", "majalla.ttf", "arabtype.ttf"]       # not in the templates
WORDS = ["كاميرا", "بكسل", "حاسوب", "برنامج", "حروف", "جدول", "نموذج", "فلتر"]
ABSENT = ["روبوت"]
DIRS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
CELL, MARGIN = 64, 90


def plant(rng, n):
    letters = [[None] * n for _ in range(n)]
    truth = {}
    for w in sorted(WORDS, key=len, reverse=True):
        for _ in range(4000):
            dr, dc = DIRS[rng.integers(8)]
            r0, c0 = rng.integers(0, n, 2)
            cells = [(int(r0 + dr * i), int(c0 + dc * i)) for i in range(len(w))]
            if not all(0 <= r < n and 0 <= c < n for r, c in cells):
                continue
            if all(letters[r][c] in (None, ch) for (r, c), ch in zip(cells, w)):
                for (r, c), ch in zip(cells, w):
                    letters[r][c] = ch
                truth[w] = {"cells": cells, "direction": [dr, dc]}
                break
        else:
            raise RuntimeError("cannot place " + w)
    empty = [(r, c) for r in range(n) for c in range(n) if letters[r][c] is None]
    for r, c in empty:                                       # random filler
        letters[r][c] = AR_LETTERS[rng.integers(28)]
    present = {letters[r][c] for r in range(n) for c in range(n)}
    free = list(empty)
    rng.shuffle(free)
    for ch in AR_LETTERS:                                    # every one of the 28 letters must occur
        if ch not in present and free:
            r, c = free.pop()
            letters[r][c] = ch
    return letters, truth


def fit_font(path, size=CELL, hmax=0.58, wmax=0.80):
    """Font size so that the tallest letter is `hmax` of a cell high and the widest one fits `wmax`."""
    f = ImageFont.truetype(path, 100)
    hl = f.getbbox("ل")[3] - f.getbbox("ل")[1]
    wide = max(f.getbbox(c)[2] - f.getbbox(c)[0] for c in AR_LETTERS)
    return ImageFont.truetype(path, max(8, int(100 * min(hmax * size / hl, wmax * size / wide))))


def draw_rtl(d, text, right, y, font, fill):
    t = shape(text)
    l, tt, r, b = d.textbbox((0, 0), t, font=font)
    d.text((right - (r - l) - l, y), t, font=font, fill=fill)


def make(fontname="tahomabd.ttf", n=12, seed=3, size=CELL):
    rng = np.random.default_rng(seed)
    letters, truth = plant(rng, n)
    side = n * size
    W, H = side + 2 * MARGIN, side + 2 * MARGIN + 190
    img = Image.new("L", (W, H), 250)
    d = ImageDraw.Draw(img)
    font = fit_font(os.path.join(FONTS_DIR, fontname), size)
    small = ImageFont.truetype(os.path.join(FONTS_DIR, "tahoma.ttf"), 30)
    title = ImageFont.truetype(os.path.join(FONTS_DIR, "tahomabd.ttf"), 54)
    draw_rtl(d, "لغز الكلمات", W // 2 + 110, 14, title, 20)
    x0, y0 = MARGIN, MARGIN
    d.rectangle([x0 - 6, y0 - 6, x0 + side + 6, y0 + side + 6], outline=0, width=6)
    for r in range(n):
        for c in range(n):
            ch = letters[r][c]
            l, t, rr, b = d.textbbox((0, 0), ch, font=font)
            d.text((x0 + c * size + (size - (rr - l)) // 2 - l, y0 + r * size + (size - (b - t)) // 2 - t),
                   ch, font=font, fill=15)
    draw_rtl(d, "ابحث عن الكلمات", x0 + side, y0 + side + 28, small, 20)
    allw = WORDS + ABSENT
    for i, w in enumerate(allw):
        draw_rtl(d, w, x0 + side - (i % 3) * 230, y0 + side + 80 + (i // 3) * 40, small, 40)
    return img, letters, truth, allw


if __name__ == "__main__":
    fontname = sys.argv[1] if len(sys.argv) > 1 else HELD_OUT[0]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    img, letters, truth, allw = make(fontname, n)
    stem = "arabic_" + os.path.splitext(fontname)[0]
    img.save(os.path.join(ROOT, "examples", stem + ".png"))
    with open(os.path.join(ROOT, "examples", "arabic_words.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(allw) + "\n")
    with open(os.path.join(ROOT, "examples", stem + "_truth.json"), "w", encoding="utf-8") as f:
        json.dump({"letters": ["".join(r) for r in letters], "words": truth}, f, ensure_ascii=False, indent=1)
    print("wrote", stem, "%dx%d" % (n, n), "font", fontname)
