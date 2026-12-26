"""T6 - Morphology (erosion, dilation, opening, closing) in NumPy only."""
import numpy as np


def structuring_element(shape, ksize):
    """Rectangle, cross or ellipse (same layout as cv2.getStructuringElement).

    ksize = (width, height). Returns a uint8 array of 0/1 with the anchor at the centre.
    """
    kw, kh = ksize
    if shape == "rect":
        return np.ones((kh, kw), np.uint8)
    se = np.zeros((kh, kw), np.uint8)
    if shape == "cross":
        se[kh // 2, :] = 1
        se[:, kw // 2] = 1
        return se
    if shape == "ellipse":
        r, c = kh // 2, kw // 2
        inv_r2 = 1.0 / (r * r) if r else 0.0
        for i in range(kh):
            dy = i - r
            dx = int(round(c * np.sqrt(max((r * r - dy * dy) * inv_r2, 0.0)))) if abs(dy) <= r else 0
            if abs(dy) <= r:
                se[i, max(c - dx, 0):min(c + dx + 1, kw)] = 1
        return se
    raise ValueError(shape)


def _extreme(img, se, take_max, iterations=1):
    """Max (dilation) or min (erosion) of the image over the structuring element.

    For every element offset (dy, dx) we shift the whole image once, so the work is
    a loop over the few kernel cells, never over pixels:
        out(y, x) = op over {se = 1} of img(y + i - ay, x + j - ax)
    Outside the image the pixels are ignored (-inf for max, +inf for min).
    """
    se = np.asarray(se)
    kh, kw = se.shape
    ay, ax = kh // 2, kw // 2
    out = np.asarray(img)
    info = np.iinfo(out.dtype) if np.issubdtype(out.dtype, np.integer) else np.finfo(out.dtype)
    pad_value = info.min if take_max else info.max
    h, w = out.shape
    for _ in range(iterations):
        padded = np.full((h + kh - 1, w + kw - 1), pad_value, out.dtype)
        padded[ay:ay + h, ax:ax + w] = out
        acc = None
        for i, j in zip(*np.nonzero(se)):
            view = padded[i:i + h, j:j + w]
            acc = view.copy() if acc is None else (np.maximum if take_max else np.minimum)(acc, view, out=acc)
        out = acc
    return out


def dilate(img, se, iterations=1):
    return _extreme(img, se, True, iterations)


def erode(img, se, iterations=1):
    return _extreme(img, se, False, iterations)


def opening(img, se):
    """Erosion then dilation: removes specks smaller than the element."""
    return dilate(erode(img, se), se)


def closing(img, se):
    """Dilation then erosion: fills holes and gaps smaller than the element."""
    return erode(dilate(img, se), se)
