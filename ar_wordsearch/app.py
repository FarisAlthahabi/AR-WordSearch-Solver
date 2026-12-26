"""T4/T5 - Live application: state machine SEARCH -> LOCK -> READ -> TRACK -> LOST."""
import collections
import os
import time

import cv2
import numpy as np

from .grid import Grid, detect_grid
from .overlay import Overlay, draw_bar_on_frame, status_bar, word_colors
from .path_search import next_alternative
from .search import search_scores
from .solver import oriented_grid, read_oriented, reader_for, searcher
from .source import imwrite_unicode
from .tracker import (PaperTracker, occluded_cells, occlusion_mask_frame,
                      refine_pose_ecc, sharpness)

SEARCH, LOCK, READ, TRACK, LOST = "SEARCH", "LOCK", "READ", "TRACK", "LOST"

LOCK_FRAMES = 3          # grid seen this many frames in a row, without moving
LOCK_MOTION = 4.0        # px, max corner motion between LOCK frames
READ_VOTES = 3           # frames voting for every cell letter
ARABIC_VOTES = 8         # Arabic dots are tiny: average more frames
MIN_SHARPNESS = 40.0     # Laplacian variance of the warped grid
REDETECT_EVERY = 15      # full detection in TRACK (~7% of frames)
LOST_PATIENCE = 30       # frames in LOST before forgetting the paper
MAX_OCCLUDED = 0.5       # more occluded cells than this -> pose is not trusted
SMOOTH = 0.5             # pose smoothing (exponential moving average of corners)


def _best_roll(corners, ref):
    """Rotate the order of `corners` to match `ref` (paper may have turned)."""
    best = min(range(4), key=lambda j: np.linalg.norm(np.roll(corners, -j, 0) - ref, axis=1).mean())
    c = np.roll(corners, -best, 0)
    return c, float(np.linalg.norm(c - ref, axis=1).mean())


class App:
    def __init__(self, words, debug=False, mode="line"):
        self.words = words
        self.mode = mode                 # 'line' straight words, 'path' B2 free paths
        self.search = searcher(mode)
        self.read_grid = reader_for(words)   # English (T3) or Arabic (B1) letter reader
        self.colors = word_colors(words)
        self.debug = debug
        self.overlay = Overlay()
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        self.state = SEARCH
        self.grid = None              # oriented Grid (corners = smoothed pose)
        self.lock_count = 0
        self.prev_corners = None
        self.votes = None
        self.n_votes = 0
        self.rotation = 0
        self.letters = self.conf = self.top3 = None
        self.results = []
        self.ref_warp = None
        self.tracker = None
        self.frame_i = 0
        self.lost_count = 0
        self.occluded = None
        self.n_detect = 0
        self.timing = collections.OrderedDict()

    def _t(self, name, t0):
        self.timing[name] = (time.perf_counter() - t0) * 1000

    # ------------------------------------------------------------------ steps
    def _detect(self, frame):
        t0 = time.perf_counter()
        g = detect_grid(frame)
        self.n_detect += 1
        self._t("detect", t0)
        return g

    def _start_read(self, gray, grid):
        t0 = time.perf_counter()
        sol = read_oriented(gray, grid, self.words, self.mode)
        self._t("read", t0)
        self.rotation = sol.rotation
        self.grid = sol.grid
        self.votes = [[collections.Counter() for _ in range(sol.grid.cols)]
                      for _ in range(sol.grid.rows)]
        self.n_votes = 0
        self.score_frames = []
        self.top3 = sol.top3
        self._add_votes(sol.letters, sol.conf)      # first frame: only to set the orientation

    def _add_votes(self, letters, conf):
        for r, row in enumerate(letters):
            for c, ch in enumerate(row):
                self.votes[r][c][ch] += float(conf[r, c])
        self.n_votes += 1

    def _finish_read(self, gray):
        letters = [[v.most_common(1)[0][0] for v in row] for row in self.votes]
        conf = np.array([[v.most_common(1)[0][1] / self.n_votes for v in row]
                         for row in self.votes], np.float32)
        if self.score_frames and self.mode == "line":
            t0 = time.perf_counter()
            self.results = search_scores(self.words, np.mean(self.score_frames, axis=0))
            self._t("search", t0)
        elif letters != self.letters:        # search only when the matrix changed
            t0 = time.perf_counter()
            self.results = self.search(self.words, letters, conf, self.top3)
            self._t("search", t0)
        self.letters, self.conf = letters, conf
        self.ref_warp = self.grid.warp(gray)
        self.tracker = PaperTracker(gray, self.grid.corners)
        self._smooth_prev = self.grid.corners.copy()
        self.state = TRACK

    def _same_paper(self, gray, grid):
        """After LOST: is the re-detected grid the paper we already read?"""
        if self.ref_warp is None or {grid.rows, grid.cols} != {self.grid.rows, self.grid.cols}:
            return None
        for k in range(4):
            g = oriented_grid(grid, k)
            if (g.rows, g.cols) != (self.grid.rows, self.grid.cols):
                continue
            occ = occluded_cells(self.ref_warp, g.warp(gray), g.rows, g.cols)
            if occ.mean() < 0.15:
                return g
        return None

    def _set_pose(self, corners):
        """Pose smoothing over time (removes jitter, follows fast moves)."""
        old = self.grid.corners
        jump = np.linalg.norm(corners - old, axis=1).mean()
        a = 1.0 if jump > 25 else SMOOTH
        self.grid.update_homography(a * corners + (1 - a) * old)

    # ------------------------------------------------------------------ frame
    def process(self, frame):
        self.timing.clear()
        self.frame_i += 1
        t0 = time.perf_counter()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self._t("gray", t0)

        if self.state in (SEARCH, LOCK):
            g = self._detect(frame)
            if g is None:
                self.state, self.lock_count = SEARCH, 0
            else:
                moved = 1e9 if self.prev_corners is None or self.prev_corners.shape != g.corners.shape \
                    else _best_roll(g.corners, self.prev_corners)[1]
                self.lock_count = self.lock_count + 1 if moved < LOCK_MOTION else 1
                self.prev_corners = g.corners
                self.state = LOCK
                if self.lock_count >= LOCK_FRAMES and sharpness(g.warp(gray)) > MIN_SHARPNESS:
                    self._start_read(gray, g)
                    self.state = READ

        elif self.state == READ:
            g = self._detect(frame)
            if g is None:
                self.state = SEARCH
            else:
                c, moved = _best_roll(g.corners, self.grid.corners)
                g = Grid(c, self.grid.rows, self.grid.cols, g.score)
                w = g.warp(gray)
                if moved < LOCK_MOTION and sharpness(w) > MIN_SHARPNESS:   # no motion blur
                    t0 = time.perf_counter()
                    letters, conf, top3 = self.read_grid(g.warp(gray, self.read_grid.cell_px), g.rows, g.cols)
                    self._t("read", t0)
                    self.grid = g
                    self._add_votes(letters, conf)
                    scores = getattr(self.read_grid, "scores", None)     # Arabic reader only
                    if scores is not None:
                        self.score_frames.append(scores)
                    needed = READ_VOTES if scores is None else ARABIC_VOTES
                    if self.n_votes >= needed:
                        self._finish_read(gray)
                else:
                    self.grid = g

        elif self.state == TRACK:
            t0 = time.perf_counter()
            corners = self.tracker.update(gray)
            self._t("track", t0)
            if corners is None:
                self.state, self.lost_count = LOST, 0
                self.occluded = None
            else:
                # LK gives the motion, ECC against the read image removes the drift
                self.grid.update_homography(corners)
                t0 = time.perf_counter()
                fixed = refine_pose_ecc(self.grid, self.ref_warp, gray, self.occluded)
                self._t("ecc", t0)
                if fixed is not None:
                    corners = fixed
                    self.tracker.reanchor(fixed)
                self.grid.update_homography(self._smooth_prev)
                self._set_pose(corners)
                self._smooth_prev = self.grid.corners.copy()
                t0 = time.perf_counter()
                cur = self.grid.warp(frame)
                self.occluded = occluded_cells(self.ref_warp, cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY),
                                               self.grid.rows, self.grid.cols, cur)
                self.tracker.drop_occluded(self.grid, self.occluded)
                self._t("occlusion", t0)
                frac = float(self.occluded.mean())
                if frac > MAX_OCCLUDED:
                    # either the pose is wrong or (almost) everything is covered / a new
                    # sheet: stop drawing, try to find the same paper again
                    self.state, self.lost_count = LOST, 0
                    return self.render(frame)
                if self.frame_i % REDETECT_EVERY == 0 or self.tracker.needs_reseed:
                    g = self._detect(frame)
                    exclude = occlusion_mask_frame(self.grid, self.occluded, gray.shape)
                    if g is not None:
                        if {g.rows, g.cols} != {self.grid.rows, self.grid.cols}:
                            self.reset()                 # another paper
                            return self.render(frame)
                        c, d = _best_roll(g.corners, self.grid.corners)
                        if d < 15:                        # correct drift with the detection
                            self.grid.update_homography(c)
                            self._smooth_prev = c
                            self.tracker.reinit(gray, c, exclude)
                    elif self.tracker.needs_reseed:
                        self.tracker.reinit(gray, self.grid.corners, exclude)

        elif self.state == LOST:
            self.lost_count += 1
            g = self._detect(frame)
            if g is not None:
                same = self._same_paper(gray, g)
                if same is not None:                     # same paper: no need to read again
                    self.grid = same
                    self.tracker = PaperTracker(gray, same.corners)
                    self._smooth_prev = same.corners.copy()
                    self.state = TRACK
                else:
                    self.reset()
                    self.state, self.prev_corners, self.lock_count = LOCK, g.corners, 1
            elif self.lost_count > LOST_PATIENCE:
                self.reset()
        return self.render(frame)

    def next_alternative(self):
        """B2, key n: switch every word with several paths to its next alternative."""
        if self.mode == "path":
            next_alternative(self.results)

    # ------------------------------------------------------------------ draw
    def render(self, frame, fps=None):
        t0 = time.perf_counter()
        out = frame
        if self.state == TRACK and self.results:
            self.overlay.build(self.grid, self.results, self.colors, self.occluded)
            out = self.overlay.project(frame, self.grid)
        out = out.copy()
        if self.debug and self.grid is not None and self.state != SEARCH:
            cv2.polylines(out, [self.grid.corners.astype(np.int32)], True, (0, 255, 255), 2)
            for i, p in enumerate(self.grid.corners):
                cv2.putText(out, str(i + 1), tuple(int(v) for v in p),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            if self.tracker is not None and self.state == TRACK:
                for p in self.tracker.cur_pts.reshape(-1, 2).astype(int):
                    cv2.circle(out, tuple(p), 2, (0, 255, 0), -1)
        self._t("draw", t0)
        return out

    def hud(self, out, fps):
        bar = status_bar(out.shape[1], self.results or [], self.colors, self.state, fps)
        draw_bar_on_frame(out, bar)
        if self.debug:
            y = 25
            for k, v in self.timing.items():
                cv2.putText(out, "%s %.1f ms" % (k, v), (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (0, 0, 255), 2, cv2.LINE_AA)
                y += 22
            if self.tracker is not None and self.state == TRACK:
                cv2.putText(out, "reproj %.2f px  pts %d" % (self.tracker.reproj_error,
                                                            len(self.tracker.cur_pts)),
                            (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        return out


class Recorder:
    """Video writer whose playback speed matches reality.

    realtime=True (camera): frames arrive at an irregular rate, usually below `fps`,
    so each one is repeated (or skipped) according to the time it was captured.
    realtime=False (video file): one output frame per input frame.
    """

    def __init__(self, path, fps, realtime):
        self.path, self.fps, self.realtime = path, fps, realtime
        self.writer, self.start, self.count = None, None, 0

    def write(self, frame, t):
        if self.writer is None:
            h, w = frame.shape[:2]
            self.writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"),
                                          self.fps, (w, h))
            self.start = t
        # number of frames the file should hold by time t
        target = int((t - self.start) * self.fps) + 1 if self.realtime else self.count + 1
        while self.count < target:
            self.writer.write(frame)
            self.count += 1

    def skip(self, seconds):
        """Leave a pause out of the recording."""
        if self.start is not None:
            self.start += seconds

    def release(self):
        if self.writer is not None:
            self.writer.release()


def run_live(source, words, debug=False, out_path=None, snapshot_dir="snapshots",
             show=True, max_frames=None, mode="line"):
    app = App(words, debug, mode)
    recorder = None
    if out_path:
        recorder = Recorder(out_path, source.fps, realtime=source.kind == "camera")
    paused_at = 0.0
    times = collections.deque(maxlen=30)
    paused, frame, n = False, None, 0
    stats = {"frames": 0, "detections": 0, "fps": []}
    while True:
        if not paused or frame is None:
            frame = source.read()
            if frame is None:
                break
            t0 = time.perf_counter()          # also the capture time of this frame
            out = app.process(frame)
            times.append(time.perf_counter() - t0)
            fps = 1.0 / max(np.median(times), 1e-6)
            out = app.hud(out, fps)
            n += 1
            stats["frames"] = n
            stats["fps"].append(1.0 / max(times[-1], 1e-6))
            if recorder:
                recorder.write(out, t0)
        if show:
            cv2.imshow("AR Word Search", out)
            key = cv2.waitKey(0 if (paused and source.is_still) else 1) & 0xFF
            if key in (27, ord("q")):
                break
            if key in (ord("p"), ord(" ")):
                paused = not paused
                if paused:
                    paused_at = time.perf_counter()
                elif recorder:
                    recorder.skip(time.perf_counter() - paused_at)
            elif key == ord("s"):
                os.makedirs(snapshot_dir, exist_ok=True)
                p = os.path.join(snapshot_dir, "snap_%s.png" % time.strftime("%Y%m%d_%H%M%S"))
                imwrite_unicode(p, frame)
                imwrite_unicode(p.replace(".png", "_ar.png"), out)
                print("saved", p)
            elif key == ord("r"):
                app.reset()
            elif key == ord("d"):
                app.debug = not app.debug
            elif key == ord("n"):
                app.next_alternative()
        if max_frames and n >= max_frames:
            break
    stats["detections"] = app.n_detect
    stats["median_fps"] = float(np.median(stats["fps"])) if stats["fps"] else 0.0
    stats["detection_ratio"] = app.n_detect / max(n, 1)
    del stats["fps"]
    if recorder:
        recorder.release()
    source.release()
    if show:
        cv2.destroyAllWindows()
    return stats, app