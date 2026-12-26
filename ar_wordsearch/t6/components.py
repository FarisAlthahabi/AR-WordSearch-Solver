"""T6 - Connected Components Labeling (two-pass with union-find, NumPy only)."""
import numpy as np


def _find(parent, a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]               # path halving
        a = parent[a]
    return a


def _union(parent, a, b):
    ra, rb = _find(parent, a), _find(parent, b)
    if ra != rb:
        parent[max(ra, rb)] = min(ra, rb)            # smaller id stays the root


def _row_runs(row):
    """(starts, ends) of the runs of non-zero pixels in a row (end inclusive)."""
    d = np.diff(np.concatenate([[0], (row > 0).astype(np.int8), [0]]))
    return np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1


def connected_components(binary, connectivity=8):
    """Label the 4- or 8-connected foreground regions of a binary image.

    Returns (count, labels, stats). `labels` is int32, background 0, regions 1..count
    in raster order of their first pixel. `stats` rows are (x, y, w, h, area) per label
    (row 0 = background) like cv2.connectedComponentsWithStats.

    Pass 1: split every row into runs of foreground pixels, give each run an id and
    unite it with the overlapping runs of the previous row (equivalence classes in a
    union-find forest).  Pass 2: replace every id by the number of its class.
    """
    img = np.asarray(binary) > 0
    H, W = img.shape
    slack = 1 if connectivity == 8 else 0            # diagonal contact counts for 8
    runs = []                                         # (row, start, end)
    parent = []
    prev = []                                         # run ids of the previous row
    for y in range(H):
        s, e = _row_runs(img[y])
        cur = []
        p = 0
        for a, b in zip(s, e):
            rid = len(runs)
            runs.append((y, int(a), int(b)))
            parent.append(rid)
            cur.append(rid)
            while p < len(prev) and runs[prev[p]][2] < a - slack:
                p += 1                                # previous runs that end before this one
            q = p
            while q < len(prev) and runs[prev[q]][1] <= b + slack:
                _union(parent, rid, prev[q])
                q += 1
        prev = cur
    # second pass: roots -> consecutive labels in raster order
    root_label = {}
    run_label = np.zeros(len(runs), np.int32)
    for rid in range(len(runs)):
        r = _find(parent, rid)
        if r not in root_label:
            root_label[r] = len(root_label) + 1
        run_label[rid] = root_label[r]
    labels = np.zeros((H, W), np.int32)
    for (y, a, b), lab in zip(runs, run_label):
        labels[y, a:b + 1] = lab
    n = len(root_label)
    stats = np.zeros((n + 1, 5), np.int32)
    stats[0] = [0, 0, W, H, int((labels == 0).sum())]
    if n:
        ys, xs = np.nonzero(labels)
        lab = labels[ys, xs]
        area = np.bincount(lab, minlength=n + 1)
        x0 = np.full(n + 1, W); x1 = np.full(n + 1, -1)
        y0 = np.full(n + 1, H); y1 = np.full(n + 1, -1)
        np.minimum.at(x0, lab, xs); np.maximum.at(x1, lab, xs)
        np.minimum.at(y0, lab, ys); np.maximum.at(y1, lab, ys)
        for k in range(1, n + 1):
            stats[k] = [x0[k], y0[k], x1[k] - x0[k] + 1, y1[k] - y0[k] + 1, area[k]]
    return n, labels, stats
