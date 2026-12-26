"""B1 evaluation of the Arabic reader on generated sheets -> results/b1_arabic.json

For every font: grid detection + warp + read_grid_ar, compared with the planted letters.
Fonts listed in the templates are 'seen'; the others are held out (never used to build templates).
Also: confusion pairs, errors caused by lost/extra dots, words found, and the smallest cell size
for which the dots are still visible.
"""
import collections
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import make_arabic_sheet as M                                                   # noqa: E402
from ar_wordsearch.arabic import AR_LETTERS                                     # noqa: E402
from ar_wordsearch.reader_ar import GROUP_OF, NOMINAL_DOTS, templates          # noqa: E402
from ar_wordsearch.solver import solve_image                                    # noqa: E402

SEEN = ["tahoma.ttf", "arial.ttf", "segoeui.ttf"]
HELD = M.HELD_OUT


def run(font, n=12, seed=3, size=64, blur=0):
    img, letters, truth, words = M.make(font, n, seed, size)
    arr = cv2.cvtColor(np.asarray(img), cv2.COLOR_GRAY2BGR)
    if blur:
        arr = cv2.GaussianBlur(arr, (0, 0), blur)
    sol = solve_image(arr, words, "line")
    if sol is None:
        return None
    got = sol.letters
    return letters, got, sol, words, truth


def errors_of(letters, got):
    errs = []
    for r, row in enumerate(letters):
        for c, ch in enumerate(row):
            if got[r][c] != ch:
                errs.append((ch, got[r][c]))
    return errs


def classify_error(true, pred):
    if GROUP_OF[true] == GROUP_OF.get(pred, -1):
        return "same body, wrong dots"
    return "wrong body"


def lost_dot_errors(errs):
    """errors where the predicted letter has FEWER dots than the true one (dots were not seen)"""
    return sum(1 for t, p in errs if NOMINAL_DOTS.get(p, 0) < NOMINAL_DOTS[t])


def accuracy(font, size=64, blur=0, n=12):
    res = run(font, n, 3, size, blur)
    if res is None:
        return None
    letters, got, sol, words, truth = res
    errs = errors_of(letters, got)
    found = sum(1 for m in sol.results if m.found)
    return {"accuracy": round(1 - len(errs) / (n * n), 3), "errors": len(errs),
            "errors_from_lost_dots": lost_dot_errors(errs), "words_found": "%d/%d" % (found, len(words) - 1)}


def sweep():
    out = {}
    for font in ("arial.ttf", "tahomabd.ttf"):
        out[font] = {}
        for size in (64, 48, 40, 34, 30, 26, 22):
            r = accuracy(font, size)
            out[font][str(size)] = r if r else "no grid detected"
            print("cell %2d px %-13s %s" % (size, font, out[font][str(size)]))
    return out


def blur_sweep():
    out = {}
    for font in ("arial.ttf", "tahomabd.ttf"):
        out[font] = {}
        for sigma in (0, 1.0, 1.5, 2.0, 2.5, 3.0):
            r = accuracy(font, 64, sigma)
            out[font][str(sigma)] = r if r else "no grid detected"
            print("blur %.1f %-13s %s" % (sigma, font, out[font][str(sigma)]))
    return out


def rotation_test():
    """The sheet turned by several angles (plus a mild tilt): words found and reading accuracy."""
    img, letters, truth, words = M.make("tahomabd.ttf", 12, 3, 64)
    arr = cv2.cvtColor(np.asarray(img), cv2.COLOR_GRAY2BGR)
    h, w = arr.shape[:2]
    out = {}
    for ang in (0, 30, 90, 150, 180, 270, 320):
        R = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 0.75)
        big = cv2.warpAffine(arr, R, (int(w * 1.3), int(h * 1.3)), borderValue=(120, 140, 160),
                             flags=cv2.INTER_AREA)
        sol = solve_image(big, words, "line")
        if sol is None:
            out[str(ang)] = "no grid detected"
            continue
        found = sum(1 for m in sol.results if m.found)
        out[str(ang)] = {"words_found": "%d/%d" % (found, len(words) - 1), "rotation_step": sol.rotation}
        print("rotation %3d deg: %s" % (ang, out[str(ang)]))
    return out


def main():
    out = {"fonts": {}}
    pair_counter = collections.Counter()
    kinds = collections.Counter()
    for font in SEEN + HELD:
        res = run(font)
        if res is None:
            out["fonts"][font] = {"detected": False}
            continue
        letters, got, sol, words, truth = res
        errs = errors_of(letters, got)
        n_cells = len(letters) * len(letters[0])
        for t, p in errs:
            pair_counter[(t, p)] += 1
            kinds[classify_error(t, p)] += 1
        found = sum(1 for m in sol.results if m.found)
        out["fonts"][font] = {"held_out": font in HELD, "accuracy": 1 - len(errs) / n_cells,
                              "errors": len(errs), "cells": n_cells,
                              "words_found": "%d/%d" % (found, len(words) - 1),
                              "rotation_found": sol.rotation}
        print("%-14s %s accuracy %.1f%%  errors %d  words %d/%d" % (
            font, "held-out" if font in HELD else "seen    ", 100 * (1 - len(errs) / n_cells),
            len(errs), found, len(words) - 1))
    out["error_kinds"] = dict(kinds)
    out["cell_size_sweep"] = sweep()
    out["blur_sweep"] = blur_sweep()
    out["rotation"] = rotation_test()
    out["top_confusions"] = [["%s->%s" % p, c] for p, c in pair_counter.most_common(10)]
    out["templates_fonts"] = [str(f) for f in np.load(os.path.join(ROOT, "ar_wordsearch", "data",
                                                                    "arabic_templates.npz"))["fonts"]]
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "b1_arabic.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ("error_kinds", "top_confusions")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
