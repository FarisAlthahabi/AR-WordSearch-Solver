"""B2 timing: path search on 16x16 grids with 10 words -> results/b2_performance.json"""
import json, os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ar_wordsearch.path_search import search_paths

WORDS = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "VISION", "MATRIX", "EDGE", "ROBOT", "SOBEL"]


def main():
    rng = np.random.default_rng(0)
    exact, tolerant = [], []
    for _ in range(50):
        g = [[chr(65 + int(rng.integers(26))) for _ in range(16)] for _ in range(16)]
        t = time.perf_counter(); search_paths(WORDS, g); exact.append((time.perf_counter() - t) * 1000)
        conf = np.ones((16, 16)); conf[rng.random((16, 16)) < 0.1] = 0.5
        top3 = [[[(g[r][c], 1.0), (chr(65 + int(rng.integers(26))), .5), (chr(65 + int(rng.integers(26))), .4)]
                 for c in range(16)] for r in range(16)]
        t = time.perf_counter(); search_paths(WORDS, g, conf, top3); tolerant.append((time.perf_counter() - t) * 1000)
    out = {"grid": "16x16", "words": len(WORDS), "grids_tested": 50,
           "exact_search_ms": {"median": float(np.median(exact)), "max": float(max(exact))},
           "with_tolerant_pass_ms": {"median": float(np.median(tolerant)), "max": float(max(tolerant))},
           "frame_budget_ms_at_30fps": 33.3}
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "b2_performance.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
