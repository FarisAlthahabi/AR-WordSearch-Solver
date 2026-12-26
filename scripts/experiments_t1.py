"""T1 experiments on the warped example grids:

1. Noise: Gaussian vs Median vs Bilateral filter -> PSNR, time, reading accuracy.
2. Uneven lighting: Otsu vs Adaptive threshold (vs CLAHE+Otsu used by the reader).
3. Synthetic motion blur: reading accuracy and Laplacian sharpness per kernel length.

    python scripts/experiments_t1.py        -> results/t1_experiments.json
"""
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]

from ground_truth import EXAMPLE_1, EXAMPLE_2                       # noqa: E402
from ar_wordsearch.grid import detect_grid                           # noqa: E402
from ar_wordsearch.reader import (classify_many, extract_glyph,      # noqa: E402
                                  read_grid)
from ar_wordsearch.tracker import sharpness                          # noqa: E402

CASES = [("example_1.png", EXAMPLE_1), ("example_2.jpg", EXAMPLE_2)]


def accuracy(letters, gt):
    return float(np.mean([letters[r][c] == gt[r][c]
                          for r in range(len(gt)) for c in range(len(gt[0]))]))


def read_from_mask(mask, rows, cols):
    """Reading accuracy when the binarisation is given (threshold experiment)."""
    H, W = mask.shape
    ch, cw = H / rows, W / cols
    letters = [["?"] * cols for _ in range(rows)]
    pos, glyphs = [], []
    for r in range(rows):
        for c in range(cols):
            g = extract_glyph(mask[int(r * ch):int((r + 1) * ch), int(c * cw):int((c + 1) * cw)])
            if g is not None:
                pos.append((r, c))
                glyphs.append(g)
    for (r, c), t in zip(pos, classify_many(glyphs)):
        letters[r][c] = t[0][0]
    return letters


def motion_blur(img, length):
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0 / length
    return cv2.filter2D(img, -1, k)


def main():
    rng = np.random.default_rng(0)
    out = {"noise": [], "threshold": [], "motion_blur": []}
    for name, gt in CASES:
        img = cv2.imread(os.path.join(ROOT, "examples", name))
        g = detect_grid(img)
        clean = cv2.cvtColor(g.warp(img), cv2.COLOR_BGR2GRAY)
        R, C = g.rows, g.cols

        # 1 - noise filters
        for sigma in (15, 30, 45):
            noisy = (clean + rng.normal(0, sigma, clean.shape)).clip(0, 255).astype(np.uint8)
            filters = {
                "none": lambda x: x,
                "gaussian5": lambda x: cv2.GaussianBlur(x, (5, 5), 0),
                "median5": lambda x: cv2.medianBlur(x, 5),
                "bilateral9": lambda x: cv2.bilateralFilter(x, 9, 60, 7),
            }
            for fname, f in filters.items():
                t = time.perf_counter()
                den = f(noisy)
                dt = (time.perf_counter() - t) * 1000
                letters, _, _ = read_grid(den, R, C)
                row = {"image": name, "sigma": sigma, "filter": fname,
                       "psnr": round(cv2.PSNR(clean, den), 2), "ms": round(dt, 2),
                       "accuracy": accuracy(letters, gt)}
                out["noise"].append(row)
                print("noise", row)

        # 2 - uneven lighting: dark gradient + shadow
        h, w = clean.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        light = 0.35 + 0.65 * (xx / w)
        light *= 1 - 0.4 * np.exp(-(((xx - w * 0.3) ** 2 + (yy - h * 0.6) ** 2) / (2 * (w * 0.15) ** 2)))
        dark = (clean * light).clip(0, 255).astype(np.uint8)
        _, otsu = cv2.threshold(dark, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        adapt = cv2.adaptiveThreshold(dark, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY_INV, 51, 15)
        for tname, mask in (("otsu", otsu), ("adaptive", adapt)):
            row = {"image": name, "method": tname,
                   "accuracy": accuracy(read_from_mask(mask, R, C), gt)}
            out["threshold"].append(row)
            print("threshold", row)
        letters, _, _ = read_grid(dark, R, C)
        row = {"image": name, "method": "reader (median3+adaptive)", "accuracy": accuracy(letters, gt)}
        out["threshold"].append(row)
        print("threshold", row)

        # 3 - motion blur
        for L in (1, 5, 9, 15, 21):
            b = motion_blur(clean, L) if L > 1 else clean
            letters, _, _ = read_grid(b, R, C)
            row = {"image": name, "length": L, "sharpness": round(sharpness(b), 1),
                   "accuracy": accuracy(letters, gt)}
            out["motion_blur"].append(row)
            print("blur", row)

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "t1_experiments.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
