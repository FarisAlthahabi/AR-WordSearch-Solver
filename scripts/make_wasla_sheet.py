"""Make a Wasla-style test sheet: the words are bent paths, not straight lines.

    python scripts/make_wasla_sheet.py        -> examples/wasla_example.png, examples/wasla_words.txt,
                                                 examples/wasla_truth.json (the planted paths)

The paths are random self-avoiding walks on the 8-neighbour grid, planted without sharing
cells; the other cells get random letters.  The sheet looks like the project examples
(title, thick black frame, letters, word list) so the grid detector treats it the same way.
"""
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N, CELL, MARGIN = 12, 64, 90
WORDS = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "VISION", "MATRIX", "EDGE"]
ABSENT = ["ROBOT"]                                     # in the list but not planted
NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def random_path(rng, length, used):
    """Self-avoiding walk with at least two direction changes (a really bent word)."""
    for _ in range(2000):
        r, c = rng.integers(0, N, 2)
        if (r, c) in used:
            continue
        path = [(int(r), int(c))]
        while len(path) < length:
            opts = [(path[-1][0] + dr, path[-1][1] + dc) for dr, dc in NB]
            opts = [p for p in opts if 0 <= p[0] < N and 0 <= p[1] < N and p not in used and p not in path]
            if not opts:
                break
            path.append(opts[rng.integers(len(opts))])
        steps = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:])]
        if len(path) == length and sum(1 for s, t in zip(steps, steps[1:]) if s != t) >= 2:
            return path
    raise RuntimeError("no free path")


def main(seed=7):
    rng = np.random.default_rng(seed)
    letters = [[None] * N for _ in range(N)]
    used, truth = set(), {}
    for w in sorted(WORDS, key=len, reverse=True):
        path = random_path(rng, len(w), used)
        for (r, c), ch in zip(path, w):
            letters[r][c] = ch
        used |= set(path)
        truth[w] = path
    for r in range(N):
        for c in range(N):
            if letters[r][c] is None:
                letters[r][c] = chr(65 + int(rng.integers(26)))
    side = N * CELL
    W, H = side + 2 * MARGIN, side + 2 * MARGIN + 190
    img = np.full((H, W, 3), 250, np.uint8)
    cv2.putText(img, "WORD SEARCH", (W // 2 - 190, 62), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (20, 20, 20), 4, cv2.LINE_AA)
    x0, y0 = MARGIN, MARGIN
    cv2.rectangle(img, (x0 - 6, y0 - 6), (x0 + side + 6, y0 + side + 6), (0, 0, 0), 6)
    for r in range(N):
        for c in range(N):
            ch = letters[r][c]
            (tw, th), _ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_DUPLEX, 1.5, 3)
            cv2.putText(img, ch, (x0 + c * CELL + (CELL - tw) // 2, y0 + r * CELL + (CELL + th) // 2),
                        cv2.FONT_HERSHEY_DUPLEX, 1.5, (15, 15, 15), 3, cv2.LINE_AA)
    cv2.putText(img, "FIND THESE WORDS", (x0, y0 + side + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
    allw = WORDS + ABSENT
    for i, w in enumerate(allw):
        cv2.putText(img, w, (x0 + (i % 3) * 230, y0 + side + 90 + (i // 3) * 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.imwrite(os.path.join(ROOT, "examples", "wasla_example.png"), img)
    with open(os.path.join(ROOT, "examples", "wasla_words.txt"), "w") as f:
        f.write("\n".join(allw) + "\n")
    with open(os.path.join(ROOT, "examples", "wasla_truth.json"), "w") as f:
        json.dump({"letters": ["".join(r) for r in letters], "paths": truth}, f, indent=1)
    print("wrote the Wasla sheet,", N, "x", N, "paths:", {w: len(p) for w, p in truth.items()})


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:2]))
