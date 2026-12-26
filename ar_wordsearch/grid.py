"""T2 - Grid detection, perspective warp, rows/cols counting, cell map & neighbors."""
import cv2
import numpy as np

MIN_N, MAX_N = 8, 16
DETECT_WIDTH = 640          # grid detection runs on a downscaled copy
CELL_PX = 48                # cell size of the final square-cell warp

# 8 directions (drow, dcol)
DIRECTIONS = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)]


def order_corners(pts):
    """Order 4 points as TL, TR, BR, BL (stable for any rotation of the quad)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]                       # clockwise in image coords
    start = np.argmin(pts.sum(axis=1))               # top-left-most as first
    return np.roll(pts, -start, axis=0)


def _quad_candidates(gray_small):
    """Convex quadrilaterals from contours of a binarised image."""
    blur = cv2.GaussianBlur(gray_small, (5, 5), 0)
    binary = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY_INV, 31, 10)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    area_img = gray_small.shape[0] * gray_small.shape[1]
    quads = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 0.008 * area_img:          # ~ 8x8 cells of 8 px at 640x360
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            quads.append(order_corners(approx))
    return quads


def _profile(binary, axis):
    p = binary.mean(axis=axis).astype(np.float32)
    return cv2.GaussianBlur(p.reshape(-1, 1), (1, 9), 0).ravel()


def count_cells(profile):
    """Number of rows/cols from an ink projection profile.

    For each candidate N, compare the ink at the expected cell centres with the
    ink at the expected cell boundaries. The right N has letters at the centres
    and empty gaps at the boundaries. Returns (N, score).
    """
    L = len(profile)
    best_n, best_s = 0, -1.0
    norm = profile.max() + 1e-6
    for n in range(MIN_N, MAX_N + 1):
        step = L / n
        centers = ((np.arange(n) + 0.5) * step).astype(int)
        bounds = (np.arange(1, n) * step).astype(int)
        c = profile[np.clip(centers, 0, L - 1)]
        b = profile[np.clip(bounds, 0, L - 1)]
        # every column must contain ink and every gap must be (almost) empty
        s = (np.percentile(c, 20) - np.percentile(b, 80)) / norm
        if s > best_s:
            best_n, best_s = n, s
    return best_n, best_s


def _grid_score(gray, quad):
    """How much does the inside of `quad` look like a regular letter grid?"""
    S = 480
    dst = np.float32([[0, 0], [S, 0], [S, S], [0, S]])
    M = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    w = cv2.warpPerspective(gray, M, (S, S))
    m = int(S * 0.025)                                    # drop the frame lines
    w = w[m:S - m, m:S - m]
    _, b = cv2.threshold(w, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    nc, sc = count_cells(_profile(b, 0))
    nr, sr = count_cells(_profile(b, 1))
    return min(sc, sr), nr, nc


class Grid:
    """Result of grid detection: corners, homographies, size and cell map."""

    def __init__(self, corners, rows, cols, score):
        self.corners = np.asarray(corners, np.float32)      # TL TR BR BL, full-res frame
        self.rows, self.cols, self.score = rows, cols, score
        self.W, self.H = cols * CELL_PX, rows * CELL_PX
        self.update_homography()

    def update_homography(self, corners=None):
        if corners is not None:
            self.corners = np.asarray(corners, np.float32)
        dst = np.float32([[0, 0], [self.W, 0], [self.W, self.H], [0, self.H]])
        self.H_mat = cv2.getPerspectiveTransform(self.corners, dst)   # frame -> grid
        self.H_inv = np.linalg.inv(self.H_mat)                        # grid  -> frame

    def warp(self, img, cell=CELL_PX):
        """Square-cell warp of the grid; `cell` > CELL_PX gives a larger one (Arabic dots need it)."""
        if cell == CELL_PX:
            return cv2.warpPerspective(img, self.H_mat, (self.W, self.H), flags=cv2.INTER_LINEAR)
        s = cell / CELL_PX
        M = np.diag([s, s, 1.0]) @ self.H_mat
        return cv2.warpPerspective(img, M, (round(self.W * s), round(self.H * s)), flags=cv2.INTER_LINEAR)

    # ---- cell map ---------------------------------------------------------
    def cell_center_grid(self, r, c):
        return ((c + 0.5) * CELL_PX, (r + 0.5) * CELL_PX)

    def cell_center_frame(self, r, c):
        p = np.float32([[self.cell_center_grid(r, c)]])
        return tuple(cv2.perspectiveTransform(p, self.H_inv)[0, 0])

    def neighbors(self, r, c):
        out = []
        for dr, dc in DIRECTIONS:
            rr, cc = r + dr, c + dc
            if 0 <= rr < self.rows and 0 <= cc < self.cols:
                out.append((rr, cc))
        return out

    def cell_map(self):
        return {(r, c): {"center": self.cell_center_frame(r, c),
                         "neighbors": self.neighbors(r, c)}
                for r in range(self.rows) for c in range(self.cols)}


def refine_corners(gray, corners):
    """Sub-pixel refinement of the 4 frame corners."""
    pts = corners.reshape(-1, 1, 2).astype(np.float32).copy()
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    try:
        cv2.cornerSubPix(gray, pts, (5, 5), (-1, -1), crit)
    except cv2.error:
        return corners
    # do not accept large jumps (cornerSubPix can slide along the frame line)
    if np.max(np.linalg.norm(pts.reshape(4, 2) - corners, axis=1)) > 6:
        return corners
    return pts.reshape(4, 2)


def inset_to_inner_edge(gray, grid):
    """Move the corners from the outside to the inside of the thick black frame.

    The cells divide the area *inside* the frame evenly, so measuring from the
    outer edge shifts the cell centres. On the warped grid, the frame is the run
    of almost fully dark lines starting at each side; its thickness is measured
    per side and the inner rectangle is mapped back through the inverse homography.
    """
    w = grid.warp(gray)
    _, ink = cv2.threshold(w, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    limit = CELL_PX // 4                         # a frame is never thicker than this

    def thickness(strip):                        # strip[0] is the outermost line
        dark = strip.mean(axis=1) > 0.5
        idx = np.nonzero(dark[:limit])[0]
        return 0 if len(idx) == 0 else int(idx[-1]) + 1

    m = CELL_PX // 2                             # skip the perpendicular sides
    rows, cols = ink[:, m:-m], ink[m:-m].T
    t, b = thickness(rows), thickness(rows[::-1])
    l, r = thickness(cols), thickness(cols[::-1])
    inner = np.float32([[[l, t]], [[grid.W - r, t]],
                        [[grid.W - r, grid.H - b]], [[l, grid.H - b]]])
    return cv2.perspectiveTransform(inner, grid.H_inv).reshape(4, 2)


def detect_grid(frame, min_score=0.12):
    """Find the grid frame. Returns a Grid, or None ("no grid")."""
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    scale = DETECT_WIDTH / max(gray.shape[1], 1)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) \
        if scale < 1 else gray
    if scale >= 1:
        scale = 1.0
    best = None
    for q in _quad_candidates(small):
        s, nr, nc = _grid_score(small, q)
        if s < min_score:
            continue
        # prefer the most regular grid; on ties prefer the smaller (inner) quad
        key = (round(s, 2), -cv2.contourArea(q))
        if best is None or key > best[0]:
            best = (key, q, nr, nc, s)
    if best is None:
        return None
    _, q, nr, nc, s = best
    corners = refine_corners(gray, q / scale)
    grid = Grid(corners, nr, nc, s)
    grid.update_homography(inset_to_inner_edge(gray, grid))
    return grid
