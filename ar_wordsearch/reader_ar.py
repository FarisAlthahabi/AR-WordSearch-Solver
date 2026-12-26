"""B1 - Arabic letter reader: two-step classification (body shape, then dots).

Many Arabic letters share one body and differ only by dots (ب ت ث ن ي ...).  So a cell is read in two steps:

  1. Connected Components split the cell into the BODY (the big component) and the DOTS
     (small ones).  The dots are counted (by area, so touching dots still count) and located
     above / below the body.
  2. The body is matched with templates by NCC (same normalisation as the English reader) to
     get its GROUP of letters; then the dot count and position choose the final letter.

Templates are rendered from system fonts once, offline (scripts/build_arabic_templates.py)
and shipped in ar_wordsearch/data/arabic_templates.npz, so no font and no Pillow is needed
at run time.  No machine learning: templates + hand-made features, like the English reader.
"""
import os

import cv2
import numpy as np

from .arabic import AR_LETTERS
from .reader import binarize_grid, normalize_glyph

TEMPLATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "arabic_templates.npz")

# letters that share one body, told apart by the dots only
GROUPS = ["بتثني", "جحخ", "دذ", "رز", "سش", "صض", "طظ", "عغ", "فق", "ا", "ك", "ل", "م", "ه", "و"]
GROUP_OF = {ch: gi for gi, g in enumerate(GROUPS) for ch in g}
# nominal number of dots (used to build the templates and to check them)
NOMINAL_DOTS = {"ب": 1, "ت": 2, "ث": 3, "ن": 1, "ي": 2, "ج": 1, "ح": 0, "خ": 1, "د": 0, "ذ": 1,
                "ر": 0, "ز": 1, "س": 0, "ش": 3, "ص": 0, "ض": 1, "ط": 0, "ظ": 1, "ع": 0, "غ": 1,
                "ف": 1, "ق": 2, "ا": 0, "ك": 0, "ل": 0, "م": 0, "ه": 0, "و": 0}
# kaf has a small stroke inside its body that many fonts draw as a separate component (about
# 2-3 dots of area), or attach to the body: it accepts "no extra component" or "about 2 or more"
KAF = "ك"
assert set(NOMINAL_DOTS) == set(AR_LETTERS) == {c for g in GROUPS for c in g}

W_ASPECT = 0.25          # penalty on |log(aspect / template aspect)| of the body
W_DOT_COUNT = 0.22       # penalty per missing / extra dot
W_DOT_POS = 0.25         # penalty on the vertical position of the dots (0 = top, 1 = bottom of the body)
W_AMBIGUOUS = 0.30       # confidence lost when the dot area is not close to a whole number of dots

MAX_DOTS = 3
# unsharp mask before binarisation: a camera blurs the small dots until the threshold drops them
SHARPEN, SHARPEN_SIGMA = 2.5, 3.0


# --------------------------------------------------------------------------- step 1: split
def split_cell(cell_mask):
    """Split one binarised cell into body and dots.

    Returns None (empty cell) or (body_mask_tight, (x, y, w, h), dots) where dots is a list
    of (centre_x, centre_y, area) in cell coordinates.
    """
    h, w = cell_mask.shape
    n, lab, stats, cent = cv2.connectedComponentsWithStats(cell_mask, 8)[:4]
    body, body_area = None, 0
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if bw > 0.95 * w or bh > 0.95 * h:                       # frame line
            continue
        if max(bw, bh) < 0.22 * h:                               # too small to be a body (a dot)
            continue
        cx, cy = cent[i]
        if not (0.15 * w < cx < 0.85 * w and 0.12 * h < cy < 0.88 * h):
            continue
        if area > body_area:
            body, body_area = i, area
    if body is None:
        return None
    x, y, bw, bh, _ = stats[body]
    dots = []
    for i in range(1, n):
        if i == body:
            continue
        dx, dy, dw, dh, area = stats[i]
        cx, cy = cent[i]
        if area < 0.0016 * h * w or area > 0.55 * body_area:    # noise / not a dot
            continue
        if max(dw, dh) > 0.34 * h or not (0.05 * w < cx < 0.95 * w and 0.03 * h < cy < 0.97 * h):
            continue
        dots.append((float(cx), float(cy), float(area)))
    return ((lab[y:y + bh, x:x + bw] == body) * 255).astype(np.uint8), (int(x), int(y), int(bw), int(bh)), dots


def dot_unit(areas):
    """Area of ONE dot, estimated from all the dot components of the grid (robust to merged dots)."""
    a = np.asarray(areas, np.float64)
    if len(a) == 0:
        return None
    m = np.median(a)                           # most components are single dots ...
    return float(np.median(a[a <= 1.5 * m]))   # ... merged ones (2-3 dots) are bigger: drop them


def dot_features(dots, body_box, unit):
    """(number of dots as a float, vertical position 0..1 over the body or None)."""
    if not dots or unit is None:
        return 0.0, None
    area = sum(d[2] for d in dots)
    by, bh = body_box[1], max(body_box[3], 1)
    ycen = sum(d[1] * d[2] for d in dots) / area
    return area / unit, (ycen - by) / bh


# --------------------------------------------------------------------------- templates
_T = None


def templates():
    """body vectors (M, D), group (M,), aspect (M,), dot position per letter (28,), and the same
    for the 'merged' templates: whole letter with its dots touching the body (vectors, letter, aspect)"""
    global _T
    if _T is None:
        if not os.path.exists(TEMPLATE_FILE):
            raise FileNotFoundError("%s is missing: run  python scripts/build_arabic_templates.py" % TEMPLATE_FILE)
        z = np.load(TEMPLATE_FILE)
        _T = (z["vecs"], z["group"], z["aspect"], z["dot_pos"], z["m_vecs"], z["m_letter"], z["m_aspect"])
    return _T


# --------------------------------------------------------------------------- step 2: classify
_LET_GROUP = np.array([GROUP_OF[c] for c in AR_LETTERS])
_LET_DOTS = np.array([NOMINAL_DOTS[c] for c in AR_LETTERS], np.float32)
_LET_DOT_USED = np.array([c != KAF for c in AR_LETTERS], np.float32)
_KAF = AR_LETTERS.index(KAF)
MERGED_PENALTY = 0.10        # a letter whose dots touched its body is less likely than the usual case


def classify_many(bodies, ndots, ypos, return_scores=False):
    """Best three [(letter, score), ...] for every cell.

    bodies: tight body masks; ndots: dot count (float) per cell; ypos: dot position or None.
    score = body NCC - aspect penalty - dot-count penalty - dot-position penalty.
    """
    vecs, group, t_asp, dot_pos, m_vecs, m_letter, m_asp = templates()
    feats = [normalize_glyph(b) for b in bodies]
    V = np.stack([f[0] for f in feats])
    asp = np.array([f[1] for f in feats], np.float32)[:, None]
    ncc = V @ vecs.T - W_ASPECT * np.abs(np.log(asp / t_asp[None]))            # (N, M)
    body_score = np.stack([ncc[:, group == g].max(axis=1) for g in range(len(GROUPS))], axis=1)   # (N, groups)
    n = np.asarray(ndots, np.float32)[:, None]
    n_round = np.clip(np.rint(n), 0, MAX_DOTS)
    count_pen = W_DOT_COUNT * np.abs(n_round - _LET_DOTS[None]) * _LET_DOT_USED
    count_pen[:, _KAF] = W_DOT_COUNT * np.minimum(n_round[:, 0], np.maximum(0.0, 2.0 - n_round[:, 0]))
    score = body_score[:, _LET_GROUP] - count_pen
    # position only counts when both the cell and the letter have dots
    pos = np.array([np.nan if y is None else y for y in ypos], np.float32)[:, None]
    pen = W_DOT_POS * np.abs(pos - dot_pos[None])
    score = score - np.where(np.isnan(pen), 0.0, pen) * _LET_DOT_USED
    score = score - W_AMBIGUOUS * np.minimum(np.abs(n - n_round), 0.5)          # unsure dot area -> less confident
    # no dot found: maybe they touch the body (ي in Arial): compare with whole-letter templates
    merged = V @ m_vecs.T - W_ASPECT * np.abs(np.log(asp / m_asp[None]))          # (N, Mm)
    for li in range(len(AR_LETTERS)):
        sel = m_letter == li
        if sel.any():
            alt = merged[:, sel].max(axis=1) - MERGED_PENALTY
            if li == _KAF:        # no stroke found: only a kaf whose stroke touches the body is possible
                score[:, li] = np.where(n_round[:, 0] == 0, alt + MERGED_PENALTY - 0.05, score[:, li])
            else:
                score[:, li] = np.where(n_round[:, 0] == 0, np.maximum(score[:, li], alt), score[:, li])
    order = np.argsort(-score, axis=1)[:, :3]
    best = [[(AR_LETTERS[j], float(score[i, j])) for j in order[i]] for i in range(len(bodies))]
    return (best, score) if return_scores else best


def read_grid_ar(warped, rows, cols):
    """Same contract as reader.read_grid: (letters[rows][cols], conf, top3)."""
    gray = warped if warped.ndim == 2 else cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    block = 2 * round(51 * (H / rows) / 48 / 2) + 1              # adaptive window ~ one cell
    soft = gray.astype(np.float32)
    soft += SHARPEN * (soft - cv2.GaussianBlur(soft, (0, 0), SHARPEN_SIGMA))
    mask = binarize_grid(np.clip(soft, 0, 255).astype(np.uint8), block)
    ch, cw = H / rows, W / cols
    pos, splits = [], []
    for r in range(rows):
        for c in range(cols):
            s = split_cell(mask[int(r * ch):int((r + 1) * ch), int(c * cw):int((c + 1) * cw)])
            if s is not None:
                pos.append((r, c))
                splits.append(s)
    unit = dot_unit([d[2] for s in splits for d in s[2]])
    feats = [dot_features(s[2], s[1], unit) for s in splits]
    letters = [["?"] * cols for _ in range(rows)]
    conf = np.zeros((rows, cols), np.float32)
    top3 = [[[] for _ in range(cols)] for _ in range(rows)]
    # score of every letter in every cell, kept for the multi-frame search of the live app
    scores = np.full((rows, cols, len(AR_LETTERS)), np.nan, np.float32)
    if splits:
        res, all_scores = classify_many([s[0] for s in splits], [f[0] for f in feats],
                                        [f[1] for f in feats], return_scores=True)
        for (r, c), row in zip(pos, all_scores):
            scores[r, c] = row
        for (r, c), t in zip(pos, res):
            letters[r][c], conf[r, c], top3[r][c] = t[0][0], t[0][1], t
    read_grid_ar.scores = scores
    return letters, conf, top3

read_grid_ar.cell_px = 96           # dots are only 3-4 px at 48 px per cell: read from a bigger warp