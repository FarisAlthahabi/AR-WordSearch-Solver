"""T6 - Normalized Cross-Correlation template matching (NumPy only)."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def ncc_patches(a, b):
    """NCC of two equally sized patches, in [-1, 1]. 0 if one is flat."""
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 1e-12 else 0.0


def match_template_ncc(image, templ):
    """Same as cv2.matchTemplate(image, templ, cv2.TM_CCOEFF_NORMED).

    For the window W at every position and the template T (n pixels):
        R = sum((W - mean W) * (T - mean T)) /
            sqrt( sum((W - mean W)^2) * sum((T - mean T)^2) )
    Since T - mean T has zero mean, the numerator equals sum(W * (T - mean T)).
    Window sums come from integral images, so only one correlation is needed.
    Output shape: (H - h + 1, W - w + 1).  Flat windows give 0.
    """
    img = np.asarray(image, np.float64)
    t = np.asarray(templ, np.float64)
    H, W = img.shape
    h, w = t.shape
    n = h * w
    t0 = t - t.mean()
    t_energy = (t0 * t0).sum()

    def box_sum(a):                                   # sum over every h x w window
        c = np.zeros((H + 1, W + 1))
        c[1:, 1:] = a.cumsum(0).cumsum(1)
        return c[h:, w:] - c[:-h, w:] - c[h:, :-w] + c[:-h, :-w]

    s1 = box_sum(img)
    s2 = box_sum(img * img)
    window_energy = np.maximum(s2 - s1 * s1 / n, 0.0)  # sum((W - mean W)^2)
    windows = sliding_window_view(img, (h, w))        # a view, nothing is copied
    num = np.einsum("ijkl,kl->ij", windows, t0)
    den = np.sqrt(window_energy * t_energy)
    out = np.zeros_like(num)
    ok = den > 1e-9
    out[ok] = num[ok] / den[ok]
    return out


def match_template_ssd(image, templ):
    """Sum of squared differences map (for comparison with NCC)."""
    img = np.asarray(image, np.float64)
    t = np.asarray(templ, np.float64)
    windows = sliding_window_view(img, t.shape)
    return ((windows - t) ** 2).sum(axis=(2, 3))
