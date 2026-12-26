"""T6: compare the NumPy-only modules in ar_wordsearch/t6 with OpenCV on the project images.

    python scripts/compare_t6.py        -> results/t6_comparison.json
"""
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ar_wordsearch.grid import detect_grid                                    # noqa: E402
from ar_wordsearch.t6 import (apply_homography, bilinear_sample, closing,     # noqa: E402
                              connected_components, dilate, dlt, erode,
                              match_template_ncc, match_template_ssd, opening,
                              ransac_homography, structuring_element,
                              warp_perspective)


def timed(f, *a, **k):
    t = time.perf_counter()
    r = f(*a, **k)
    return r, (time.perf_counter() - t) * 1000


def homography_dlt(img):
    g = detect_grid(img)
    src = np.float32(g.corners)
    dst = np.float32([[0, 0], [g.W, 0], [g.W, g.H], [0, g.H]])
    ref = cv2.getPerspectiveTransform(src, dst)
    mine = dlt(src, dst)
    err = np.abs(apply_homography(mine, src) - apply_homography(ref, src)).max()
    # 30 well spread correspondences with noise: least squares vs cv2 (method 0)
    rng = np.random.default_rng(0)
    pts = rng.uniform([0, 0], [img.shape[1], img.shape[0]], (30, 2))
    q = apply_homography(ref, pts) + rng.normal(0, 0.3, (30, 2))
    ls_err = np.abs(apply_homography(dlt(pts, q), pts)
                    - apply_homography(cv2.findHomography(pts, q, 0)[0], pts)).max()
    return {"corners_max_diff_px": float(err), "least_squares_max_diff_px": float(ls_err)}


def homography_ransac(img):
    g = detect_grid(img)
    ref = cv2.getPerspectiveTransform(np.float32(g.corners),
                                      np.float32([[0, 0], [g.W, 0], [g.W, g.H], [0, g.H]]))
    rng = np.random.default_rng(1)
    pts = rng.uniform([0, 0], [img.shape[1], img.shape[0]], (100, 2))
    q = apply_homography(ref, pts) + rng.normal(0, 0.5, (100, 2))
    n_out = 40
    q[:n_out] = rng.uniform([0, 0], [g.W, g.H], (n_out, 2))        # 40% gross outliers
    (H, mask), ms = timed(ransac_homography, pts, q, 3.0)
    Hc, mc = cv2.findHomography(pts, q, cv2.RANSAC, 3.0)
    good = np.arange(100) >= n_out
    return {"outliers": n_out,
            "mine_inliers_correct": int((mask & good).sum()),
            "mine_false_inliers": int((mask & ~good).sum()),
            "cv2_inliers_correct": int((mc.ravel().astype(bool) & good).sum()),
            "mine_max_error_on_good_px": float(np.abs(apply_homography(H, pts[good]) - q[good]).max()),
            "cv2_max_error_on_good_px": float(np.abs(apply_homography(Hc, pts[good]) - q[good]).max()),
            "mine_ms": ms}


def warp(img):
    g = detect_grid(img)
    M = cv2.getPerspectiveTransform(np.float32(g.corners),
                                    np.float32([[0, 0], [g.W, 0], [g.W, g.H], [0, g.H]]))
    out = {}
    for name, im in (("gray", cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)), ("color", img)):
        mine, ms = timed(warp_perspective, im, M, (g.W, g.H))
        ref, ms_cv = timed(cv2.warpPerspective, im, M, (g.W, g.H))
        d = np.abs(mine.astype(int) - ref.astype(int))
        out[name] = {"mean_abs_diff": float(d.mean()), "max_abs_diff": int(d.max()),
                     "pixels_within_1_level": float((d <= 1).mean()),
                     "mine_ms": ms, "opencv_ms": ms_cv}
    # a strong perspective view where part of the output falls outside the source
    h, w = img.shape[:2]
    P = np.array([[0.8, 0.25, 90], [-0.1, 0.9, 40], [4e-4, 3e-4, 1]])
    mine = warp_perspective(img, P, (w, h))
    d = np.abs(mine.astype(int) - cv2.warpPerspective(img, P, (w, h)).astype(int))
    out["strong_perspective_with_border"] = {"mean_abs_diff": float(d.mean()),
                                              "pixels_within_2_levels": float((d <= 2).mean())}
    # bilinear sampling on a gradient is exact: f(x, y) = 2x + 3y
    ramp = (np.add.outer(3 * np.arange(20), 2 * np.arange(20))).astype(np.float64)
    sx, sy = np.array([[3.25, 7.5]]), np.array([[4.75, 2.1]])
    out["bilinear_exact_on_linear_ramp"] = float(abs(bilinear_sample(ramp, sx, sy)
                                                    - (2 * sx + 3 * sy)).max())
    return out


def ncc(img):
    g = detect_grid(img)
    gray = cv2.cvtColor(g.warp(img), cv2.COLOR_BGR2GRAY)
    cell = 48
    templ = gray[2 * cell + 8:2 * cell + 40, 3 * cell + 8:3 * cell + 40]      # a letter
    region = gray[:cell * 6, :cell * 6]
    mine, ms = timed(match_template_ncc, region, templ)
    ref, ms_cv = timed(cv2.matchTemplate, region, templ, cv2.TM_CCOEFF_NORMED)
    d = np.abs(mine - ref)
    best = np.unravel_index(mine.argmax(), mine.shape)
    # windows that are almost flat (blank paper) are where float32 OpenCV loses precision
    h = templ.shape[0]
    wstd = np.lib.stride_tricks.sliding_window_view(region.astype(np.float64), templ.shape).std(axis=(2, 3))
    textured = wstd > 1.0
    # NCC vs SSD at the true position when the lighting changes (gain 0.5, offset +40)
    dark = np.clip(region.astype(np.float64) * 0.5 + 40, 0, 255)
    ty, tx = 2 * cell + 8, 3 * cell + 8
    return {"max_abs_diff_textured_windows": float(d[textured].max()),
            "max_abs_diff_all_windows": float(d.max()),
            "mean_abs_diff": float(d.mean()),
            "near_flat_windows_share": float(1 - textured.mean()),
            "best_match_position": [int(best[1]), int(best[0])],
            "template_true_position": [tx, ty],
            "mine_ms": ms, "opencv_ms": ms_cv,
            "lighting_change_gain0.5_offset40_at_true_position": {
                "ncc_before": float(match_template_ncc(region, templ)[ty, tx]),
                "ncc_after": float(match_template_ncc(dark, templ)[ty, tx]),
                "ssd_per_pixel_before": float(match_template_ssd(region[ty - 4:ty + 36, tx - 4:tx + 36], templ)[4, 4] / templ.size),
                "ssd_per_pixel_after": float(match_template_ssd(dark[ty - 4:ty + 36, tx - 4:tx + 36], templ)[4, 4] / templ.size)}}


def morphology(img):
    g = detect_grid(img)
    gray = cv2.cvtColor(g.warp(img), cv2.COLOR_BGR2GRAY)
    binary = cv2.adaptiveThreshold(cv2.medianBlur(gray, 3), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 51, 15)
    out = {}
    shapes = {"rect": cv2.MORPH_RECT, "cross": cv2.MORPH_CROSS, "ellipse": cv2.MORPH_ELLIPSE}
    for name, code in shapes.items():
        for k in ((3, 3), (5, 5), (7, 3)):
            se = structuring_element(name, k)
            ref_se = cv2.getStructuringElement(code, k)
            row = {"element_equal": bool(np.array_equal(se, ref_se))}
            for op, mine, ref in (
                    ("erode", erode(binary, ref_se), cv2.erode(binary, ref_se)),
                    ("dilate", dilate(binary, ref_se), cv2.dilate(binary, ref_se)),
                    ("opening", opening(binary, ref_se), cv2.morphologyEx(binary, cv2.MORPH_OPEN, ref_se)),
                    ("closing", closing(binary, ref_se), cv2.morphologyEx(binary, cv2.MORPH_CLOSE, ref_se))):
                row[op + "_differing_pixels"] = int((mine != ref).sum())
            out["%s_%dx%d" % (name, k[0], k[1])] = row
    gray_se = np.ones((5, 5), np.uint8)
    out["grayscale_erode_5x5_differing_pixels"] = int((erode(gray, gray_se) != cv2.erode(gray, gray_se)).sum())
    out["grayscale_dilate_5x5_differing_pixels"] = int((dilate(gray, gray_se) != cv2.dilate(gray, gray_se)).sum())
    return out, binary


def components(binary):
    out = {}
    for conn in (4, 8):
        (n, labels, stats), ms = timed(connected_components, binary, conn)
        n_cv, lab_cv, st_cv, _ = cv2.connectedComponentsWithStats(binary, connectivity=conn)
        same_partition = n == n_cv - 1 and bool(np.array_equal(labels, lab_cv))
        if not same_partition and n == n_cv - 1:          # same regions, different numbering?
            pairs = np.unique(np.stack([labels.ravel(), lab_cv.ravel()]), axis=1)
            same_partition = pairs.shape[1] == n_cv and len(set(pairs[0])) == n_cv
        out["connectivity_%d" % conn] = {
            "count_mine": n, "count_opencv": n_cv - 1,
            "same_partition": same_partition,
            "labels_identical": bool(np.array_equal(labels, lab_cv)),
            "stats_same_as_a_set": bool(np.array_equal(np.array(sorted(map(tuple, stats[1:]))),
                                                      np.array(sorted(map(tuple, st_cv[1:, :5]))))),
            "mine_ms": ms}
    return out


from ar_wordsearch.source import imread_unicode


def run_all():
    res = {}
    for name in ("example_1.png", "example_2.jpg"):
        img = imread_unicode(os.path.join(ROOT, "examples", name))
        morph, binary = morphology(img)
        res[name] = {"homography_dlt": homography_dlt(img), "homography_ransac": homography_ransac(img),
                     "warp": warp(img), "ncc": ncc(img), "morphology": morph,
                     "connected_components": components(binary)}
    return res


if __name__ == "__main__":
    result = run_all()
    with open(os.path.join(ROOT, "results", "t6_comparison.json"), "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result, indent=1))
