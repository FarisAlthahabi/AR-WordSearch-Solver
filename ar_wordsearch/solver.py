"""Single-image pipeline: detect -> warp -> read (4 orientations) -> search."""
from dataclasses import dataclass
from typing import List

import cv2
import numpy as np

from .grid import Grid, detect_grid
from .reader import read_grid
from .search import Match, detect_language, score_results, search_all


@dataclass
class Solution:
    grid: Grid
    letters: list
    conf: np.ndarray
    top3: list
    results: List[Match]
    rotation: int                     # how many 90 deg turns were applied


def oriented_grid(grid, k):
    """Grid whose warp is the original warp rotated by k*90 deg counter-clockwise."""
    if k % 4 == 0:
        return grid
    corners = np.roll(grid.corners, -k, axis=0)
    rows, cols = (grid.cols, grid.rows) if k % 2 else (grid.rows, grid.cols)
    return Grid(corners, rows, cols, grid.score)


def searcher(mode):
    """Search function of a mode: 'line' (straight words) or 'path' (B2, free paths)."""
    if mode == "path":
        from .path_search import search_paths
        return search_paths
    return search_all


def reader_for(words):
    """Letter reader of the language of the word list: English (T3) or Arabic (B1)."""
    if detect_language(words) == "ar":
        from .reader_ar import read_grid_ar
        return read_grid_ar
    return read_grid


def read_oriented(frame, grid, words, mode="line"):
    """Try the 4 rotations; keep the one where the search finds the most words.

    Letters such as N S Z H O X look the same upside down, so the orientation is
    decided by the number of words found and only then by the mean confidence.
    """
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    search = searcher(mode)
    read = reader_for(words)
    base = grid.warp(gray, read.cell_px)
    best = None
    for k in range(4):
        w = np.rot90(base, k).copy()
        rows, cols = (grid.cols, grid.rows) if k % 2 else (grid.rows, grid.cols)
        letters, conf, top3 = read(w, rows, cols)
        results = search(words, letters, conf, top3)
        key = (score_results(results), float(conf.mean()))
        if best is None or key > best[0]:
            best = (key, k, letters, conf, top3, results)
    _, k, letters, conf, top3, results = best
    return Solution(oriented_grid(grid, k), letters, conf, top3, results, k)


def solve_image(frame, words, mode="line"):
    grid = detect_grid(frame)
    if grid is None:
        return None
    return read_oriented(frame, grid, words, mode)
