"""Evaluate the letter reader on the example sheets: accuracy, errors, confusion pairs.

    python scripts/eval_reader.py
Writes results/reader_eval.json
"""
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]

from ground_truth import EXAMPLE_1, EXAMPLE_2          # noqa: E402
from ar_wordsearch.grid import detect_grid             # noqa: E402
from ar_wordsearch.reader import read_grid, LETTERS    # noqa: E402

CASES = [("example_1.png", EXAMPLE_1), ("example_2.jpg", EXAMPLE_2)]


def main():
    confusion = np.zeros((26, 26), int)
    report = []
    for name, gt in CASES:
        img = cv2.imread(os.path.join(ROOT, "examples", name))
        g = detect_grid(img)
        t = time.perf_counter()
        L, C, T = read_grid(g.warp(img), g.rows, g.cols)
        dt = time.perf_counter() - t
        errors = []
        for r in range(g.rows):
            for c in range(g.cols):
                truth, pred = gt[r][c], L[r][c]
                if pred in LETTERS:
                    confusion[LETTERS.index(truth), LETTERS.index(pred)] += 1
                if truth != pred:
                    errors.append({"cell": [r, c], "truth": truth, "pred": pred,
                                   "top3": [[a, round(b, 3)] for a, b in T[r][c]]})
        n = g.rows * g.cols
        print(f"{name}: grid {g.rows}x{g.cols}, {n - len(errors)}/{n} correct, "
              f"read time {dt * 1000:.0f} ms, min conf {C.min():.2f}")
        for e in errors:
            print("   ", e)
        report.append({"image": name, "rows": g.rows, "cols": g.cols,
                       "accuracy": (n - len(errors)) / n, "errors": errors,
                       "read_ms": dt * 1000})
    off = confusion.copy()
    np.fill_diagonal(off, 0)
    pairs = [(LETTERS[i], LETTERS[j], int(off[i, j])) for i, j in zip(*np.nonzero(off))]
    print("confusions (truth -> pred):", pairs)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "reader_eval.json"), "w") as f:
        json.dump({"cases": report, "confusions": pairs,
                   "confusion_matrix": confusion.tolist(), "labels": LETTERS}, f, indent=1)


if __name__ == "__main__":
    main()
