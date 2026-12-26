"""T3 - Letter reader: Connected Components + Template Matching (NCC) + shape features.

No machine learning: every cell is compared with synthetic templates of A..Z
rendered by OpenCV in several fonts, using normalized cross-correlation
(the same quantity as cv2.matchTemplate with TM_CCOEFF_NORMED when template
and image have the same size). Two hand-made features - number of holes and
aspect ratio - separate the confusing pairs (O/Q/D, I/L, U/V ...).
"""
import string
import cv2
import numpy as np

LETTERS = string.ascii_uppercase
NORM = 32                                   # normalised glyph size (NORM x NORM)

FONTS = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX,
         cv2.FONT_HERSHEY_COMPLEX, cv2.FONT_HERSHEY_TRIPLEX,
         cv2.FONT_HERSHEY_PLAIN]
THICKNESS = [6, 9, 12]                       # at font scale 3 -> regular .. bold

# Topological feature: number of enclosed holes of each capital letter
HOLES = {c: 0 for c in LETTERS}
HOLES.update({"A": 1, "B": 2, "D": 1, "O": 1, "P": 1, "Q": 1, "R": 1})

W_HOLES = 0.20          # penalty per hole of difference
W_ASPECT = 0.25         # penalty on |log(aspect / template aspect)|
W_SYM = 0.50            # penalty on top/bottom symmetry difference


# --------------------------------------------------------------------------
# glyph normalisation (shared by templates and cells)
# --------------------------------------------------------------------------
def _count_holes(mask):
    cnts, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return 0
    min_area = 0.012 * mask.shape[0] * mask.shape[1]
    return sum(1 for i, h in enumerate(hier[0])
               if h[3] >= 0 and cv2.contourArea(cnts[i]) > min_area)


def normalize_glyph(mask):
    """mask: uint8 0/255 crop tight around the glyph -> (vector, aspect, holes)."""
    h, w = mask.shape
    aspect = h / max(w, 1)
    holes = _count_holes(mask)
    # keep the aspect ratio: fit the longer side to NORM-4 and centre
    s = (NORM - 4) / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    g = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((NORM, NORM), np.float32)
    y0, x0 = (NORM - nh) // 2, (NORM - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = g / 255.0
    canvas = cv2.GaussianBlur(canvas, (5, 5), 1.0)     # tolerate stroke-width differences
    v = canvas.ravel() - canvas.mean()
    v /= (np.linalg.norm(v) + 1e-6)                     # zero-mean, unit-norm -> NCC
    # top/bottom symmetry: NCC between the glyph and its vertical mirror
    # (separates O/Q, I/T, ... where one shape has an extra tail or bar)
    sym = float(v @ (np.flipud(v.reshape(NORM, NORM)).ravel()))
    return v, aspect, holes, sym


def _tight(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


# --------------------------------------------------------------------------
# templates
# --------------------------------------------------------------------------
def build_templates():
    vecs, labels, aspects, syms = [], [], [], []
    for ch in LETTERS:
        for f in FONTS:
            for t in THICKNESS:
                scale = 3.0 if f != cv2.FONT_HERSHEY_PLAIN else 6.0
                img = np.zeros((200, 200), np.uint8)
                cv2.putText(img, ch, (30, 160), f, scale, 255, t, cv2.LINE_AA)
                _, img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
                g = _tight(img)
                v, a, _, sy = normalize_glyph(g)
                vecs.append(v); labels.append(ch); aspects.append(a); syms.append(sy)
    vecs = np.stack(vecs)
    labels = np.array(labels)
    aspects = np.array(aspects)
    syms = np.array(syms)
    tmpl_aspect = {c: float(np.median(aspects[labels == c])) for c in LETTERS}
    tmpl_sym = {c: float(np.median(syms[labels == c])) for c in LETTERS}
    return vecs, labels, tmpl_aspect, tmpl_sym


_TEMPLATES = None


def templates():
    global _TEMPLATES
    if _TEMPLATES is None:
        _TEMPLATES = build_templates()
    return _TEMPLATES


# --------------------------------------------------------------------------
# cell extraction
# --------------------------------------------------------------------------
def binarize_grid(warped_gray, block=51):
    """Ink mask of the warped grid, robust to noise and uneven lighting.

    Median filter (salt & pepper / sensor noise) + Adaptive Gaussian threshold
    with a window of about one cell. In scripts/experiments_t1.py a global Otsu
    failed under a lighting gradient + shadow (57-60%),
    the adaptive threshold read 100%.
    """
    g = cv2.medianBlur(warped_gray, 3)
    return cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, block, 15)


def extract_glyph(cell_mask):
    """Pick the letter inside a cell with Connected Components.

    The component closest to the cell centre (and big enough) is the letter;
    frame-line fragments and specks near the borders are ignored.
    """
    h, w = cell_mask.shape
    n, lab, stats, cent = cv2.connectedComponentsWithStats(cell_mask, 8)
    best, best_d = None, 1e9
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 0.01 * h * w or bh < 0.25 * h:
            continue
        if bw > 0.95 * w or bh > 0.95 * h:          # frame line
            continue
        cx, cy = cent[i]
        if not (0.2 * w < cx < 0.8 * w and 0.2 * h < cy < 0.8 * h):
            continue
        d = (cx - w / 2) ** 2 + (cy - h / 2) ** 2
        if d < best_d:
            best, best_d = i, d
    if best is None:
        return None
    x, y, bw, bh, _ = stats[best]
    return ((lab[y:y + bh, x:x + bw] == best) * 255).astype(np.uint8)


_HOLES_ARR = np.array([HOLES[c] for c in LETTERS], np.float32)


def classify_many(glyphs):
    """Classify a list of glyph masks at once.

    Returns, for each glyph, the best three [(letter, score), ...].
    score = max NCC over the letter's templates - feature penalties.
    """
    vecs, labels, tmpl_aspect, tmpl_sym = templates()
    if not glyphs:
        return []
    feats = [normalize_glyph(g) for g in glyphs]
    V = np.stack([f[0] for f in feats])                         # (N, D)
    asp = np.array([f[1] for f in feats], np.float32)[:, None]
    hol = np.array([f[2] for f in feats], np.float32)[:, None]
    sym = np.array([f[3] for f in feats], np.float32)[:, None]
    t_asp = np.array([tmpl_aspect[c] for c in LETTERS], np.float32)[None]
    t_sym = np.array([tmpl_sym[c] for c in LETTERS], np.float32)[None]
    ncc = (V @ vecs.T).reshape(len(glyphs), 26, -1).max(axis=2)  # templates are letter-major
    score = (ncc - W_HOLES * np.abs(hol - _HOLES_ARR[None])
             - W_ASPECT * np.abs(np.log(asp / t_asp))
             - W_SYM * np.abs(sym - t_sym))
    order = np.argsort(-score, axis=1)[:, :3]
    return [[(LETTERS[j], float(score[i, j])) for j in order[i]] for i in range(len(glyphs))]


def classify(glyph):
    """Best three [(letter, score), ...] for one glyph."""
    return classify_many([glyph])[0]


def read_grid(warped, rows, cols):
    """Read every cell. Returns (letters[rows][cols], conf[rows][cols], top3[rows][cols])."""
    gray = warped if warped.ndim == 2 else cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    mask = binarize_grid(gray)
    H, W = mask.shape
    ch, cw = H / rows, W / cols
    letters = [["?"] * cols for _ in range(rows)]
    conf = np.zeros((rows, cols), np.float32)
    top3 = [[[] for _ in range(cols)] for _ in range(rows)]
    pos, glyphs = [], []
    for r in range(rows):
        for c in range(cols):
            y0, y1 = int(r * ch), int((r + 1) * ch)
            x0, x1 = int(c * cw), int((c + 1) * cw)
            g = extract_glyph(mask[y0:y1, x0:x1])
            if g is not None:
                pos.append((r, c))
                glyphs.append(g)
    for (r, c), t in zip(pos, classify_many(glyphs)):
        letters[r][c] = t[0][0]
        conf[r, c] = t[0][1]
        top3[r][c] = t
    return letters, conf, top3

read_grid.cell_px = 48              # size of a cell in the warp this reader wants
