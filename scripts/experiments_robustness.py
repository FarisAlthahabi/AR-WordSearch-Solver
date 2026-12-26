"""Robustness measurements on synthetic views of example 1 (no camera needed):

1. Smallest cell size (px in the frame) that still reads correctly.
2. Largest tilt angle.
3. In-plane rotation.
4. Reprojection error of the grid corners (still frames and tracking).
5. Which letters get confused when the image is degraded.

    python scripts/experiments_robustness.py     -> results/robustness.json
"""
import collections
import json
import os
import sys
import tempfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests"), os.path.join(ROOT, "scripts")]

import make_test_video                                              # noqa: E402
from ground_truth import EXAMPLE_1, EXAMPLE_2                       # noqa: E402
from ar_wordsearch.app import App                                   # noqa: E402
from ar_wordsearch.grid import detect_grid                          # noqa: E402
from ar_wordsearch.reader import read_grid                          # noqa: E402
from ar_wordsearch.search import load_words                         # noqa: E402
from ar_wordsearch.solver import solve_image                        # noqa: E402

W, H, F = 1280, 720, 1000.0
WORDS = load_words(os.path.join(ROOT, "examples", "words.txt"))


def corner_error(found, truth):
    """Mean corner distance in px, independent of which corner comes first."""
    return min(float(np.linalg.norm(np.roll(found, k, axis=0) - truth, axis=1).mean())
               for k in range(4))


def view(sheet, ref, scale, tilt=0.0, angle=0.0, noise=3.0, seed=0):
    """Pinhole view of the sheet. Returns the frame and the true grid corners."""
    sh, sw = sheet.shape[:2]
    src = np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]])
    xy = (src - ref.mean(axis=0)) * scale                 # grid centre at the origin
    a, t = np.deg2rad(angle), np.deg2rad(tilt)
    xy = xy @ np.float32([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    X, Y, Z = xy[:, 0], xy[:, 1] * np.cos(t), F + xy[:, 1] * np.sin(t)
    dst = np.float32(np.stack([F * X / Z + W / 2, F * Y / Z + H / 2], axis=1))
    M = cv2.getPerspectiveTransform(src, dst)
    frame = cv2.warpPerspective(sheet, M, (W, H), flags=cv2.INTER_AREA,
                                borderValue=(95, 125, 160))
    rng = np.random.default_rng(seed)
    frame = (frame + rng.normal(0, noise, frame.shape)).clip(0, 255).astype(np.uint8)
    truth = cv2.perspectiveTransform(ref[None], M)[0]
    return frame, truth


def measure(frame, truth, gt):
    """Detection, letter accuracy, words found and corner error of one frame."""
    sol = solve_image(frame, WORDS)
    if sol is None or (sol.grid.rows, sol.grid.cols) != (len(gt), len(gt[0])):
        return {"detected": False, "accuracy": 0.0, "words": 0, "reproj_px": None}, []
    pairs = [(gt[r][c], sol.letters[r][c]) for r in range(len(gt)) for c in range(len(gt[0]))]
    wrong = [p for p in pairs if p[0] != p[1]]
    return {"detected": True,
            "accuracy": round(1 - len(wrong) / len(pairs), 4),
            "words": sum(m.found for m in sol.results),
            "reproj_px": round(corner_error(sol.grid.corners, truth), 2)}, wrong


def tracking_error(sheet_path, ref):
    """Run the live app on the synthetic video and compare with the true pose."""
    poses = []
    original = cv2.getPerspectiveTransform

    def record(src, dst, *args):
        M = original(src, dst, *args)
        poses.append(M)
        return M

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "v.mp4")
        cv2.getPerspectiveTransform = record
        try:
            make_test_video.main(sheet_path, path)
        finally:
            cv2.getPerspectiveTransform = original
        app = App(WORDS)
        cap = cv2.VideoCapture(path)
        free, hand = [], []
        for i, M in enumerate(poses):
            ok, frame = cap.read()
            if not ok:
                break
            app.process(frame)
            if app.state == "TRACK":
                truth = cv2.perspectiveTransform(ref[None], M)[0]
                (hand if 150 <= i < 230 else free).append(corner_error(app.grid.corners, truth))
        cap.release()

    def stats(v):
        return {"frames": len(v), "median_px": round(float(np.median(v)), 2),
                "p95_px": round(float(np.percentile(v, 95)), 2)}

    return {"no_hand": stats(free), "with_hand": stats(hand)}


def main():
    sheet_path = os.path.join(ROOT, "examples", "example_1.png")
    sheet = cv2.imread(sheet_path)
    ref = np.float32(detect_grid(sheet).corners)
    n = len(EXAMPLE_1)
    side = float(np.mean(np.linalg.norm(ref - np.roll(ref, -1, axis=0), axis=1)))
    out = {"cell_size": [], "tilt": [], "rotation": [], "confusions": {}}

    for cell in (40, 32, 24, 20, 18, 16, 14, 12, 10):
        row, _ = measure(*view(sheet, ref, cell * n / side), EXAMPLE_1)
        out["cell_size"].append(dict(cell_px=cell, **row))
        print("cell", out["cell_size"][-1])

    scale = 44 * n / side
    for tilt in (0, 15, 30, 45, 55, 60, 65, 70, 75):
        row, _ = measure(*view(sheet, ref, scale, tilt=tilt), EXAMPLE_1)
        out["tilt"].append(dict(deg=tilt, **row))
        print("tilt", out["tilt"][-1])

    for angle in range(0, 360, 30):
        row, _ = measure(*view(sheet, ref, scale, angle=angle), EXAMPLE_1)
        out["rotation"].append(dict(deg=angle, **row))
        print("rotation", out["rotation"][-1])

    # confusions on degraded versions of both warped example grids
    pairs, total, errors = collections.Counter(), 0, 0
    for name, gt in (("example_1.png", EXAMPLE_1), ("example_2.jpg", EXAMPLE_2)):
        img = cv2.imread(os.path.join(ROOT, "examples", name))
        g = detect_grid(img)
        clean = cv2.cvtColor(g.warp(img), cv2.COLOR_BGR2GRAY)
        for length in (9, 11, 13):
            k = np.zeros((length, length), np.float32)
            k[length // 2, :] = 1.0 / length
            letters, _, _ = read_grid(cv2.filter2D(clean, -1, k), g.rows, g.cols)
            for r in range(g.rows):
                for c in range(g.cols):
                    total += 1
                    if letters[r][c] != gt[r][c]:
                        errors += 1
                        pairs[(gt[r][c], letters[r][c])] += 1
    out["confusions"] = {"condition": "horizontal motion blur 9, 11, 13 px",
                         "cells": total, "errors": errors,
                         "top_pairs": [[a, b, c] for (a, b), c in pairs.most_common(8)]}
    print("confusions", out["confusions"])

    out["tracking_reprojection"] = tracking_error(sheet_path, ref)
    print("tracking", out["tracking_reprojection"])

    with open(os.path.join(ROOT, "results", "robustness.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
