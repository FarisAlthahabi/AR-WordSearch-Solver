"""T6 - Inverse warping with bilinear interpolation (NumPy only, no pixel loops)."""
import numpy as np


def bilinear_sample(src, sx, sy, border=0):
    """Value of `src` at the real-valued positions (sx, sy), vectorised.

    The four neighbours of (sx, sy) are weighted by how close they are:
        out = (1-fx)(1-fy) I[y0,x0] + fx(1-fy) I[y0,x0+1]
            + (1-fx) fy   I[y0+1,x0] + fx fy   I[y0+1,x0+1]
    Neighbours outside the image take the constant `border` value.
    """
    h, w = src.shape[:2]
    x0 = np.floor(sx).astype(np.int64)
    y0 = np.floor(sy).astype(np.int64)
    fx = (sx - x0)
    fy = (sy - y0)
    color = src.ndim == 3
    if color:
        fx, fy = fx[..., None], fy[..., None]

    def fetch(yy, xx):
        inside = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
        v = src[np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)].astype(np.float64)
        return np.where(inside[..., None] if color else inside, v, float(border))

    out = ((1 - fx) * (1 - fy) * fetch(y0, x0) + fx * (1 - fy) * fetch(y0, x0 + 1)
           + (1 - fx) * fy * fetch(y0 + 1, x0) + fx * fy * fetch(y0 + 1, x0 + 1))
    if np.issubdtype(src.dtype, np.integer):
        out = np.clip(np.rint(out), np.iinfo(src.dtype).min, np.iinfo(src.dtype).max)
    return out.astype(src.dtype)


def warp_perspective(src, M, size, border=0):
    """Same contract as cv2.warpPerspective(src, M, size): M maps src -> dst.

    Inverse warping: for every DESTINATION pixel we compute where it comes from
    in the source (with M^-1) and sample there. This leaves no holes, unlike
    pushing source pixels forward.  size = (width, height).
    """
    w, h = size
    Minv = np.linalg.inv(np.asarray(M, np.float64))
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    den = Minv[2, 0] * xs + Minv[2, 1] * ys + Minv[2, 2]
    den = np.where(np.abs(den) < 1e-12, np.nan, den)
    sx = (Minv[0, 0] * xs + Minv[0, 1] * ys + Minv[0, 2]) / den
    sy = (Minv[1, 0] * xs + Minv[1, 1] * ys + Minv[1, 2]) / den
    bad = ~(np.isfinite(sx) & np.isfinite(sy))
    sx = np.where(bad, -10.0, sx)
    sy = np.where(bad, -10.0, sy)
    return bilinear_sample(src, sx, sy, border)
