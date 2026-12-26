"""Run the live App on a video without a window; print the state per frame,
occlusion ratio and FPS, and save a 2x2 collage of some frames.

    python scripts/run_video_test.py results/test_video.mp4 examples/words.txt results/collage.jpg
"""
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ar_wordsearch.app import App                 # noqa: E402
from ar_wordsearch.search import load_words       # noqa: E402


def main(video, words, collage, frames=(60, 170, 200, 290)):
    app = App(load_words(words), debug=True)
    cap = cv2.VideoCapture(video)
    states, occ, keep, ft = [], [], [], []
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        t = time.perf_counter()
        out = app.hud(app.process(f), None)
        ft.append(time.perf_counter() - t)
        i += 1
        states.append(app.state[0])
        occ.append(float(app.occluded.mean()) if app.state == "TRACK" and app.occluded is not None else -1)
        if i in frames:
            keep.append(cv2.resize(out, (640, 360)))
    print("states:", "".join(states))
    print("occlusion ratio (every 10th):", [round(o, 2) for o in occ[::10]])
    print("results:", [(m.word, m.found, m.doubtful) for m in app.results])
    print("median FPS %.1f, detections %d/%d" % (1 / np.median(ft), app.n_detect, i))
    while len(keep) < 4:
        keep.append(np.zeros((360, 640, 3), np.uint8))
    cv2.imwrite(collage, np.vstack([np.hstack(keep[:2]), np.hstack(keep[2:4])]))


if __name__ == "__main__":
    main(*sys.argv[1:4])
