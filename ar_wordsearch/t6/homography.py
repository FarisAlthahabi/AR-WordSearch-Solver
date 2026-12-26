"""T6 - Homography from scratch (NumPy only).

* `dlt`     : Direct Linear Transform with Hartley coordinate normalisation.
* `ransac_homography` : RANSAC around the DLT, tolerates outliers.

Convention: a homography H maps (x, y) -> (u, v) with
    [u', v', w]^T = H [x, y, 1]^T ,  u = u'/w , v = v'/w .
"""
import numpy as np


def apply_homography(H, pts):
    """Map an (N, 2) array of points through H."""
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    p = np.hstack([pts, np.ones((len(pts), 1))]) @ H.T
    return p[:, :2] / p[:, 2:3]


def normalizing_transform(pts):
    """Similarity T so that T(pts) has centroid 0 and mean distance sqrt(2)."""
    c = pts.mean(axis=0)
    d = np.linalg.norm(pts - c, axis=1).mean()
    s = np.sqrt(2.0) / d if d > 0 else 1.0
    return np.array([[s, 0, -s * c[0]],
                     [0, s, -s * c[1]],
                     [0, 0, 1.0]])


def dlt(src, dst, normalize=True):
    """Homography with dst ~ H src from >= 4 correspondences (least squares).

    Every pair gives two linear equations in the 9 entries of H:
        -x h1 - y h2 - h3                 + u x h7 + u y h8 + u h9 = 0
                        -x h4 - y h5 - h6 + v x h7 + v y h8 + v h9 = 0
    The solution is the right singular vector of the smallest singular value.
    """
    src = np.asarray(src, np.float64).reshape(-1, 2)
    dst = np.asarray(dst, np.float64).reshape(-1, 2)
    if len(src) < 4 or len(src) != len(dst):
        raise ValueError("need at least 4 point pairs")
    Ts = normalizing_transform(src) if normalize else np.eye(3)
    Td = normalizing_transform(dst) if normalize else np.eye(3)
    s = apply_homography(Ts, src)
    d = apply_homography(Td, dst)
    x, y, u, v = s[:, 0], s[:, 1], d[:, 0], d[:, 1]
    zero, one = np.zeros_like(x), np.ones_like(x)
    rows_u = np.stack([-x, -y, -one, zero, zero, zero, u * x, u * y, u], axis=1)
    rows_v = np.stack([zero, zero, zero, -x, -y, -one, v * x, v * y, v], axis=1)
    A = np.vstack([rows_u, rows_v])
    _, _, Vt = np.linalg.svd(A)
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts                  # undo the normalisation
    return H / H[2, 2]


def _reprojection_error(H, src, dst):
    return np.linalg.norm(apply_homography(H, src) - dst, axis=1)


def _non_degenerate(pts):
    """No three of the 4 sampled points are (almost) collinear."""
    for i in range(4):
        a, b, c = np.delete(pts, i, axis=0)
        cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(cross) < 1e-6:
            return False
    return True


def ransac_homography(src, dst, threshold=3.0, confidence=0.995, max_iters=2000, seed=0):
    """Robust homography. Returns (H, inlier_mask) or (None, None).

    Repeat: pick 4 random pairs -> DLT -> count pairs with reprojection error
    below `threshold` px. Keep the model with most inliers; the number of
    iterations shrinks as the inlier ratio w grows:  N = log(1-p) / log(1-w^4).
    Finally refit with all inliers of the best model.
    """
    src = np.asarray(src, np.float64).reshape(-1, 2)
    dst = np.asarray(dst, np.float64).reshape(-1, 2)
    n = len(src)
    if n < 4:
        return None, None
    rng = np.random.default_rng(seed)
    best_mask, best_count = None, 0
    iters, i = max_iters, 0
    while i < iters:
        i += 1
        idx = rng.choice(n, 4, replace=False)
        if not (_non_degenerate(src[idx]) and _non_degenerate(dst[idx])):
            continue
        try:
            H = dlt(src[idx], dst[idx])
        except np.linalg.LinAlgError:
            continue
        if not np.all(np.isfinite(H)):
            continue
        mask = _reprojection_error(H, src, dst) < threshold
        count = int(mask.sum())
        if count > best_count:
            best_count, best_mask = count, mask
            w = count / n
            if w >= 1.0:
                break
            iters = min(max_iters, int(np.ceil(np.log(1 - confidence) / np.log(1 - w ** 4 + 1e-12))))
    if best_mask is None or best_count < 4:
        return None, None
    H = dlt(src[best_mask], dst[best_mask])          # refit with every inlier
    mask = _reprojection_error(H, src, dst) < threshold
    return H, mask
