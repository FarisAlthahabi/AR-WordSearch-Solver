"""T4 - Paper tracking with Lucas-Kanade optical flow + RANSAC homography,
and per-cell occlusion detection."""
import cv2
import numpy as np

from .grid import CELL_PX

MIN_POINTS = 25
MAX_REPROJ = 4.0        # px, mean reprojection error of the inliers


class PaperTracker:
    """Track feature points inside the grid; the homography from the reference
    points to the current points moves the 4 grid corners."""

    def __init__(self, gray, corners):
        self.reinit(gray, corners)

    def reinit(self, gray, corners, exclude=None):
        """Seed new points inside the grid; `exclude` (frame-size mask) marks
        occluded areas where no point may be seeded."""
        corners = np.asarray(corners, np.float32)
        mask = np.zeros(gray.shape, np.uint8)
        c = corners.mean(axis=0)
        cv2.fillConvexPoly(mask, ((corners - c) * 1.03 + c).astype(np.int32), 255)
        if exclude is not None:
            mask[exclude > 0] = 0
        pts = cv2.goodFeaturesToTrack(gray, maxCorners=400, qualityLevel=0.01,
                                      minDistance=7, mask=mask)
        if pts is None:
            pts = np.empty((0, 1, 2), np.float32)
        self.ref_pts = pts.astype(np.float32)
        self.cur_pts = self.ref_pts.copy()
        self.ref_corners = corners.copy()
        self.prev = gray
        self.n_init = len(pts)
        self.reproj_error = 0.0

    def update(self, gray):
        """Returns the new corners, or None when tracking is lost."""
        if len(self.cur_pts) < MIN_POINTS:
            return None
        lk = dict(winSize=(21, 21), maxLevel=3,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, self.cur_pts, None, **lk)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev, nxt, None, **lk)
        fb = np.linalg.norm((back - self.cur_pts).reshape(-1, 2), axis=1)
        good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.5)  # forward-backward check
        self.prev = gray
        self.ref_pts, self.cur_pts = self.ref_pts[good], nxt[good]
        if len(self.cur_pts) < MIN_POINTS:
            return None
        H, inl = cv2.findHomography(self.ref_pts, self.cur_pts, cv2.RANSAC, 3.0)
        if H is None:
            return None
        inl = inl.ravel().astype(bool)
        proj = cv2.perspectiveTransform(self.ref_pts[inl], H)
        self.reproj_error = float(np.linalg.norm(proj - self.cur_pts[inl], axis=2).mean())
        if inl.sum() < MIN_POINTS or self.reproj_error > MAX_REPROJ:
            return None
        # keep only inliers: points on a moving hand are dropped here
        self.ref_pts, self.cur_pts = self.ref_pts[inl], self.cur_pts[inl]
        return cv2.perspectiveTransform(self.ref_corners.reshape(-1, 1, 2), H).reshape(4, 2)

    def drop_occluded(self, grid, occluded):
        """Forget points that fall in occluded cells (they may sit on a hand)."""
        if len(self.cur_pts) == 0 or not occluded.any():
            return
        g = cv2.perspectiveTransform(self.cur_pts, grid.H_mat).reshape(-1, 2)
        r = np.floor(g[:, 1] / CELL_PX).astype(int)
        c = np.floor(g[:, 0] / CELL_PX).astype(int)
        inside = (r >= 0) & (r < grid.rows) & (c >= 0) & (c < grid.cols)
        bad = np.zeros(len(g), bool)
        bad[inside] = occluded[r[inside], c[inside]]
        self.ref_pts, self.cur_pts = self.ref_pts[~bad], self.cur_pts[~bad]

    def reanchor(self, corners):
        """The current points become the reference for the corrected corners."""
        self.ref_pts = self.cur_pts.copy()
        self.ref_corners = np.asarray(corners, np.float32).copy()

    @property
    def needs_reseed(self):
        return len(self.cur_pts) < 0.5 * max(self.n_init, 1)


def _flatten(gray):
    """Background normalisation: divide by a heavily blurred copy (removes
    shadows and lighting gradients, keeps the ink)."""
    g = gray.astype(np.float32) + 1.0
    bg = cv2.blur(g, (31, 31))
    return cv2.GaussianBlur(g / bg, (7, 7), 0)


def occluded_cells(ref_warp, cur_warp, rows, cols, cur_color=None,
                   thr_diff=0.22, thr_sat=45):
    """Cells covered by a hand, a pen ... (True = occluded).

    Two cues: (1) the cell no longer looks like the cell that was read
    (difference of background-normalised images); (2) the cell is coloured
    (paper and black ink have almost no saturation, skin does).
    """
    d = np.abs(_flatten(ref_warp) - _flatten(cur_warp))
    d = d[:rows * CELL_PX, :cols * CELL_PX].reshape(rows, CELL_PX, cols, CELL_PX).mean(axis=(1, 3))
    occ = d > thr_diff
    if cur_color is not None:
        sat = cv2.cvtColor(cur_color, cv2.COLOR_BGR2HSV)[..., 1].astype(np.float32)
        sat = sat[:rows * CELL_PX, :cols * CELL_PX].reshape(rows, CELL_PX, cols, CELL_PX)
        occ |= sat.mean(axis=(1, 3)) > thr_sat
    return occ


ECC_SCALE = 0.5


def refine_pose_ecc(grid, ref_warp, gray, occluded=None, iters=25):
    """Drift-free pose refinement: align the current warp of the grid to the
    reference warp (the image that was read) with ECC, using a homography
    motion model. Occluded cells are masked out. Returns corrected corners or None.
    """
    S = np.diag([ECC_SCALE, ECC_SCALE, 1.0])
    size = (int(grid.W * ECC_SCALE), int(grid.H * ECC_SCALE))
    cur = cv2.warpPerspective(gray, S @ grid.H_mat, size)
    ref = cv2.resize(ref_warp, size, interpolation=cv2.INTER_AREA)
    mask = None
    if occluded is not None and occluded.any():
        m = np.kron((~occluded).astype(np.uint8) * 255, np.ones((CELL_PX, CELL_PX), np.uint8))
        mask = cv2.resize(m, size, interpolation=cv2.INTER_NEAREST)
    Wm = np.eye(3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-4)
    try:
        cc, Wm = cv2.findTransformECC(ref, cur, Wm, cv2.MOTION_HOMOGRAPHY, crit, mask, 5)
    except cv2.error:
        return None
    if cc < 0.6:
        return None
    H_inv = grid.H_inv @ np.linalg.inv(S) @ Wm.astype(np.float64) @ S
    pts = np.float32([[[0, 0]], [[grid.W, 0]], [[grid.W, grid.H]], [[0, grid.H]]])
    new = cv2.perspectiveTransform(pts, H_inv).reshape(4, 2)
    if np.linalg.norm(new - grid.corners, axis=1).max() > 0.1 * grid.W:
        return None                      # implausible jump
    return new


def occlusion_mask_frame(grid, occluded, shape):
    """Occluded cells projected back into the frame (dilated), for seeding."""
    m = np.kron(occluded.astype(np.uint8) * 255, np.ones((CELL_PX, CELL_PX), np.uint8))
    m = cv2.warpPerspective(m, grid.H_inv, (shape[1], shape[0]))
    return cv2.dilate(m, np.ones((15, 15), np.uint8))


def sharpness(gray):
    """Variance of the Laplacian - low for motion blurred frames."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())
