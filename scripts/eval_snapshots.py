"""Evaluate real-camera snapshots saved in snapshots/ against EXAMPLE_1 ground truth."""
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from ar_wordsearch.search import load_words
from ar_wordsearch.solver import solve_image
from ar_wordsearch.source import imread_unicode
from ground_truth import EXAMPLE_1


def eval_snapshots(snap_dir=None, out_json=None):
    snap_dir = snap_dir or os.path.join(ROOT, "snapshots")
    out_json = out_json or os.path.join(ROOT, "results", "live_snapshots_eval.json")
    words = load_words(os.path.join(ROOT, "examples", "words.txt"))
    raw_files = sorted(
        p for p in glob.glob(os.path.join(snap_dir, "snap_*.png"))
        if not p.endswith("_ar.png")
    )

    records = []
    letter_accs = []
    words_found_counts = []
    cell_sizes = []

    for p in raw_files:
        name = os.path.basename(p)
        img = imread_unicode(p)
        if img is None:
            records.append({"file": name, "error": "cannot read"})
            continue
        sol = solve_image(img, words)
        if sol is None:
            records.append({"file": name, "detected": False})
            continue
        g = sol.grid
        # Estimate average cell size in pixels in the original camera frame
        c = g.corners
        w_top = float(np.linalg.norm(c[1] - c[0]))
        w_bot = float(np.linalg.norm(c[2] - c[3]))
        h_left = float(np.linalg.norm(c[3] - c[0]))
        h_right = float(np.linalg.norm(c[2] - c[1]))
        cell_px = 0.5 * ((w_top + w_bot) / (2 * g.cols) + (h_left + h_right) / (2 * g.rows))

        acc = None
        if g.rows == len(EXAMPLE_1) and g.cols == len(EXAMPLE_1[0]):
            matches = sum(
                sol.letters[r][col] == EXAMPLE_1[r][col]
                for r in range(g.rows) for col in range(g.cols)
            )
            acc = matches / (g.rows * g.cols)
            letter_accs.append(acc)

        found = [m.word for m in sol.results if m.found]
        doubtful = [m.word for m in sol.results if m.found and m.doubtful]
        not_found = [m.word for m in sol.results if not m.found]
        words_found_counts.append(len(found))
        cell_sizes.append(cell_px)

        records.append({
            "file": name,
            "detected": True,
            "grid_size": f"{g.rows}x{g.cols}",
            "rotation_deg": sol.rotation * 90,
            "est_cell_px": round(cell_px, 1),
            "letter_accuracy": round(acc, 4) if acc is not None else None,
            "words_found": len(found),
            "words_total": len(words),
            "doubtful_words": doubtful,
            "not_found_words": not_found,
        })

    summary = {
        "total_snapshots": len(raw_files),
        "detected_count": sum(1 for r in records if r.get("detected")),
        "mean_letter_accuracy": round(float(np.mean(letter_accs)), 4) if letter_accs else None,
        "min_letter_accuracy": round(float(np.min(letter_accs)), 4) if letter_accs else None,
        "max_letter_accuracy": round(float(np.max(letter_accs)), 4) if letter_accs else None,
        "mean_words_found": round(float(np.mean(words_found_counts)), 2) if words_found_counts else None,
        "min_cell_px": round(float(np.min(cell_sizes)), 1) if cell_sizes else None,
        "max_cell_px": round(float(np.max(cell_sizes)), 1) if cell_sizes else None,
        "snapshots": records,
    }

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    eval_snapshots()
