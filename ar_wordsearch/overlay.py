"""T5 - AR overlay: lines on a grid-sized canvas, projected with the inverse homography."""
import cv2
import numpy as np

from . import arabic
from .grid import CELL_PX

# BGR colours (red, blue, green, orange, purple, teal, pink, brown, ...)
PALETTE = [(60, 76, 231), (222, 134, 46), (96, 174, 39), (18, 156, 243),
           (173, 68, 142), (133, 160, 22), (147, 67, 232), (43, 110, 141),
           (0, 200, 200), (200, 120, 0), (120, 120, 255), (80, 200, 120)]
NOT_FOUND = (130, 118, 110)
NOT_FOUND_EDGE = (110, 120, 255)
BAR_COLOR = (94, 55, 23)
ALPHA = 0.5


def word_colors(words):
    return {w: PALETTE[i % len(PALETTE)] for i, w in enumerate(words)}


def _polyline(grid, pts, width):
    """Thick polyline through the cell centres with round joins and round ends."""
    line = np.zeros((grid.H, grid.W), np.uint8)
    for p, q in zip(pts, pts[1:]):
        cv2.line(line, p, q, 255, width, cv2.LINE_AA)
    for p in pts:
        cv2.circle(line, p, max(width // 2, 1), 255, -1, cv2.LINE_AA)
    return line


def _direction_marks(grid, pts):
    """B2: a numbered disc "1" at the first letter and an arrow head at the last one,
    so the reading direction is clear.  Returns [(coverage image, colour), ...]."""
    out = []
    blank = lambda: np.zeros((grid.H, grid.W), np.uint8)       # noqa: E731
    r = int(CELL_PX * 0.27)
    ring, disc, text = blank(), blank(), blank()
    cv2.circle(ring, pts[0], r + 2, 255, -1, cv2.LINE_AA)
    cv2.circle(disc, pts[0], r, 255, -1, cv2.LINE_AA)
    (tw, th), _ = cv2.getTextSize("1", cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    cv2.putText(text, "1", (pts[0][0] - tw // 2, pts[0][1] + th // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, 255, 2, cv2.LINE_AA)
    d = np.float32(pts[-1]) - np.float32(pts[-2])
    d /= max(float(np.linalg.norm(d)), 1e-6)
    n = np.float32([-d[1], d[0]])
    c = np.float32(pts[-1])

    def head(scale):
        return np.int32([c + d * 0.36 * CELL_PX * scale,
                         c - d * 0.14 * CELL_PX * scale + n * 0.27 * CELL_PX * scale,
                         c - d * 0.14 * CELL_PX * scale - n * 0.27 * CELL_PX * scale])

    arrow_edge, arrow = blank(), blank()
    cv2.fillConvexPoly(arrow_edge, head(1.25), 255, cv2.LINE_AA)
    cv2.fillConvexPoly(arrow, head(1.0), 255, cv2.LINE_AA)
    out += [(ring, BAR_COLOR), (disc, (255, 255, 255)), (text, BAR_COLOR),
            (arrow_edge, BAR_COLOR), (arrow, (255, 255, 255))]
    return out


class Overlay:
    """Canvas (grid size) with one thick, round-capped line per found word.

    Lines are composited one over the other, so colours mix where words cross.
    `canvas` holds colours already multiplied by their opacity and `mask` the
    total opacity (0..255): result = frame * (1 - mask) + canvas.
    Rebuilt only when the results or the occluded cells change.
    """

    def __init__(self):
        self._key = None
        self._lines_key = None
        self._lines = None            # (canvas, mask) before removing occluded cells
        self.canvas = None
        self.mask = None

    def build(self, grid, results, colors, occluded=None):
        lines_key = (grid.rows, grid.cols,
                     tuple((m.word, tuple(m.cells), m.doubtful) for m in results))
        key = (lines_key, None if occluded is None else occluded.tobytes())
        if key == self._key:
            return
        self._key = key
        if lines_key != self._lines_key:         # slow part: only when results change
            self._lines_key = lines_key
            self._lines = self._draw_lines(grid, results, colors)
        canvas, mask = (a.copy() for a in self._lines)
        if occluded is not None:                 # never draw over a hand / pen
            for r, c in zip(*np.nonzero(occluded)):
                cell = np.s_[r * CELL_PX:(r + 1) * CELL_PX, c * CELL_PX:(c + 1) * CELL_PX]
                mask[cell] = 0
                canvas[cell] = 0
        self.canvas, self.mask = canvas, mask

    @staticmethod
    def _draw_lines(grid, results, colors):
        canvas = np.zeros((grid.H, grid.W, 3), np.float32)
        mask = np.zeros((grid.H, grid.W, 1), np.float32)
        thick = int(CELL_PX * 0.62)

        def blend(shape, color, alpha):
            """Composite one colour layer; `shape` is a 0..255 coverage image."""
            nonlocal canvas, mask
            a = shape[..., None].astype(np.float32) * (alpha / 255.0)
            canvas = canvas * (1 - a) + np.float32(color) * a
            mask = mask * (1 - a) + a

        for m in results:
            if not m.found:
                continue
            if m.path_mode:                           # B2: a bent word, drawn as a polyline
                pts = [tuple(int(v) for v in grid.cell_center_grid(*c)) for c in m.cells]
                blend(_polyline(grid, pts, thick), colors[m.word], ALPHA)
                if m.doubtful:
                    blend(_polyline(grid, pts, 2), (255, 255, 255), ALPHA)
                for shape, color in _direction_marks(grid, pts):
                    blend(shape, color, 0.95)
                continue
            p0 = tuple(int(v) for v in grid.cell_center_grid(*m.cells[0]))
            p1 = tuple(int(v) for v in grid.cell_center_grid(*m.cells[-1]))
            col = colors[m.word]
            # cv2.line with a large thickness draws round caps at both ends
            layers = [(col, thick)]
            if m.doubtful:      # thin white centre line marks "found with doubt"
                layers.append(((255, 255, 255), 2))
            for color, width in layers:
                line = np.zeros((grid.H, grid.W), np.uint8)
                cv2.line(line, p0, p1, 255, width, cv2.LINE_AA)
                blend(line, color, ALPHA)
        return (np.rint(canvas).astype(np.uint8),
                np.rint(mask[..., 0] * 255).astype(np.uint8))

    def project(self, frame, grid, H_inv=None):
        """Blend the canvas onto the frame through the inverse homography."""
        if self.canvas is None:
            return frame
        Hi = grid.H_inv if H_inv is None else H_inv
        h, w = frame.shape[:2]
        # only warp/blend inside the bounding box of the projected grid (speed)
        quad = cv2.perspectiveTransform(
            np.float32([[[0, 0]], [[grid.W, 0]], [[grid.W, grid.H]], [[0, grid.H]]]), Hi)
        x0, y0 = np.floor(quad.reshape(4, 2).min(axis=0)).astype(int)
        x1, y1 = np.ceil(quad.reshape(4, 2).max(axis=0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        out = frame.copy()
        if x1 <= x0 or y1 <= y0:
            return out
        T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64) @ Hi
        size = (x1 - x0, y1 - y0)
        col = cv2.warpPerspective(self.canvas, T, size)
        a = cv2.warpPerspective(self.mask, T, size).astype(np.float32) / 255.0
        a = a[..., None]
        roi = out[y0:y1, x0:x1].astype(np.float32)
        out[y0:y1, x0:x1] = np.clip(roi * (1 - a) + col + 0.5, 0, 255).astype(np.uint8)
        return out


def _round_rect(img, x0, y0, x1, y1, color, r):
    cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), color, -1)
    cv2.rectangle(img, (x0, y0 + r), (x1, y1 - r), color, -1)
    for cx in (x0 + r, x1 - r):
        for cy in (y0 + r, y1 - r):
            cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)


def _split_arabic(text):
    """'<arabic word><rest>' -> (word, rest); the rest ('?', ' 1/3') is drawn with OpenCV."""
    i = 0
    while i < len(text) and arabic.is_arabic(text[i]):
        i += 1
    return text[:i], text[i:]


def _chip(img, x, y, text, color, outline=None, scale=0.6, pad=7):
    ar, text = _split_arabic(text)
    px = int(scale * 40)
    ar_w, ar_h = arabic.text_size(ar, px) if ar else (0, 0)
    (tw, th), _ = cv2.getTextSize(text or "A", cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    tw = tw if text else 0
    th = max(th, ar_h)
    tw += ar_w + (4 if ar and text else 0)
    side = pad + 1
    x1, y1 = x + tw + 2 * side, y + th + 2 * pad
    _round_rect(img, x, y, x1, y1, outline or color, pad)
    if outline is not None:
        _round_rect(img, x + 3, y + 3, x1 - 3, y1 - 3, color, pad - 3)
    gap = ar_w + (4 if ar and text else 0)               # Arabic word first, then '?' / ' 1/3'
    if ar:
        arabic.draw_text(img, ar, x + side, y + pad + (th - ar_h) // 2, px, (255, 255, 255))
    if text:
        cv2.putText(img, text, (x + side + gap, y + th + pad), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (255, 255, 255), 2, cv2.LINE_AA)
    return x1 + 8


def status_bar(width, results, colors, state=None, fps=None, large=False):
    """Bar listing found words in their line colours, missing words in grey.

    large=True: the 150 px bar placed under solved still images.
    large=False: the compact 96 px bar drawn on the video frame.
    """
    if large:
        height, y, row_step, x_title, x_chips, scale, pad, base = 150, 20, 68, 24, 220, 0.75, 12, 29
    else:
        height, y, row_step, x_title, x_chips, scale, pad, base = 96, 10, 42, 12, 175, 0.6, 7, 24
    found = [m for m in results if m.found]
    missing = [m for m in results if not m.found]
    rows = [("FOUND %d/%d" % (len(found), len(results)), found, False),
            ("NOT FOUND", missing, True)]
    bar = np.full((height, width, 3), BAR_COLOR, np.uint8)       # dark navy
    for title, items, miss in rows:
        cv2.putText(bar, title, (x_title, y + base), cv2.FONT_HERSHEY_SIMPLEX, scale + 0.05,
                    (255, 255, 255), 2, cv2.LINE_AA)
        x = x_chips
        for m in items:
            word = m.word if (not arabic.is_arabic(m.word) or arabic.available()) \
                else "#%d" % (results.index(m) + 1)         # no Pillow: number instead of Arabic text
            label = word + ("?" if m.doubtful else "")
            if len(m.paths) > 1:                    # B2: which alternative is shown (key n)
                label += " %d/%d" % (m.index + 1, len(m.paths))
            if miss:
                x = _chip(bar, x, y, label, NOT_FOUND, outline=NOT_FOUND_EDGE,
                          scale=scale, pad=pad)
            else:
                x = _chip(bar, x, y, label, colors[m.word], scale=scale, pad=pad)
        y += row_step
    info = []
    if state:
        info.append(state)
    if fps is not None:
        info.append("%.1f FPS" % fps)
    if info:
        txt = "  ".join(info)
        (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.putText(bar, txt, (width - tw - 12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)
    return bar


def draw_bar_on_frame(frame, bar):
    """Status bar drawn on the video frame itself (semi transparent)."""
    h = bar.shape[0]
    roi = frame[-h:]
    frame[-h:] = cv2.addWeighted(roi, 0.25, bar, 0.75, 0)
    return frame
