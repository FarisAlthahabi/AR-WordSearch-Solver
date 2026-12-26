"""Command line entry point.

Live camera / video:
    python -m ar_wordsearch --source 0 --words words.txt
    python -m ar_wordsearch --source video.mp4 --words words.txt --out result.mp4
Single image (or a folder of images) -> solved image(s):
    python -m ar_wordsearch --source examples/example_2.jpg --words examples/words.txt --out solved.jpg

Free-path words (B2, "Wasla" style, a word may bend):
    python -m ar_wordsearch --source 0 --words words.txt --mode path

Keys: q/ESC quit, p/SPACE pause, s snapshot, r reset, d debug mode,
      n next alternative path (B2).
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

from .overlay import Overlay, status_bar, word_colors
from .path_search import next_alternative
from .search import load_words
from .solver import solve_image
from .source import IMAGE_EXT, VideoSource, imread_unicode, imwrite_unicode


WINDOW = "AR Word Search"


def screen_size():
    """Screen size in the units used by OpenCV windows (after Windows scaling)."""
    try:
        import ctypes
        u = ctypes.windll.user32
        return u.GetSystemMetrics(0), u.GetSystemMetrics(1)
    except (AttributeError, OSError):            # not Windows
        return 1280, 720


def fit_to_screen(img, view_height=None):
    """Smaller copy for display only, so the whole image is visible."""
    sw, sh = screen_size()
    h, w = img.shape[:2]
    max_h = view_height or sh - 110              # room for title bar and taskbar
    s = min(1.0, max_h / h, (sw - 40) / w)
    if s == 1.0:
        return img
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def show_image(img, view_height=None, on_next=None):
    """Show until a key is pressed or the window is closed with X.

    With `on_next` (B2), the key n calls it and shows the image it returns.
    """
    cv2.imshow(WINDOW, fit_to_screen(img, view_height))
    cv2.moveWindow(WINDOW, 20, 10)
    while True:
        key = cv2.waitKey(50)
        if key == ord("n") and on_next is not None:
            cv2.imshow(WINDOW, fit_to_screen(on_next(), view_height))
        elif key != -1:
            break
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


def solve_still(path, words, out_path=None, show=True, view_height=None, mode="line"):
    img = imread_unicode(path)
    if img is None:
        raise IOError("cannot read %s" % path)
    colors = word_colors(words)
    sol = solve_image(img, words, mode)
    if sol is None:
        print("%s: no grid found" % path)
        results = []
    else:
        results = sol.results
        print("%s: grid %dx%d, rotation %d x 90 deg" % (path, sol.grid.rows, sol.grid.cols,
                                                         sol.rotation))
        for row in sol.letters:
            print("   " + " ".join(row))
        for m in results:
            if m.found and m.path_mode:
                print("   %-10s %s path=%s%s" % (m.word, "FOUND" if not m.doubtful else "FOUND?",
                                                 m.cells, " (%d paths, n shows the next)" % len(m.paths)
                                                 if len(m.paths) > 1 else ""))
            elif m.found:
                print("   %-10s %s start=%s dir=%s%s" % (m.word, "FOUND" if not m.doubtful else
                                                         "FOUND?", m.start, m.direction,
                                                         " (x%d)" % m.occurrences
                                                         if m.occurrences > 1 else ""))
            else:
                print("   %-10s not found" % m.word)

    def render():
        if sol is None:
            return np.vstack([img, status_bar(img.shape[1], [], colors, large=True)])
        ov = Overlay()
        ov.build(sol.grid, results, colors)
        return np.vstack([ov.project(img, sol.grid),
                          status_bar(img.shape[1], results, colors, large=True)])

    out = render()
    if out_path:
        imwrite_unicode(out_path, out)
        print("saved", out_path)
    if show:
        def next_view():
            next_alternative(results)
            return render()
        show_image(out, view_height, next_view if mode == "path" and sol is not None else None)
    return sol


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ar_wordsearch", description="AR Word Search Solver")
    ap.add_argument("--source", default="0", help="camera index, video file, image or folder")
    ap.add_argument("--words", required=True, help="text file, one word per line")
    ap.add_argument("--out", help="output video (live) / image (still) / folder (folder)")
    ap.add_argument("--mirror", action="store_true", help="un-mirror selfie webcams")
    ap.add_argument("--debug", action="store_true", help="show corners, points, timings")
    ap.add_argument("--live", action="store_true",
                    help="run an image folder through the live state machine")
    ap.add_argument("--no-show", action="store_true", help="do not open a window")
    ap.add_argument("--view-height", type=int, default=None,
                    help="window height in px for still images (default: fit the screen)")
    ap.add_argument("--mode", choices=("line", "path"), default="line",
                    help="line: straight words (default); path: B2 free-path words, n = next alternative")
    ap.add_argument("--max-frames", type=int, default=None)
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):            # Arabic words / letters in a Windows console
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    words = load_words(a.words)
    show = not a.no_show
    src = a.source
    if src.lower().endswith(IMAGE_EXT):
        solve_still(src, words, a.out, show, a.view_height, a.mode)
        return
    if os.path.isdir(src) and not a.live:
        if a.out:
            os.makedirs(a.out, exist_ok=True)
        for name in sorted(os.listdir(src)):
            if name.lower().endswith(IMAGE_EXT):
                out = os.path.join(a.out, "solved_" + name) if a.out else None
                solve_still(os.path.join(src, name), words, out, show, a.view_height, a.mode)
        return

    from .app import run_live
    source = VideoSource(src, mirror=a.mirror, loop_images=False)
    stats, _ = run_live(source, words, a.debug, a.out, show=show, max_frames=a.max_frames,
                          mode=a.mode)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
