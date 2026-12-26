"""T3 - Search engine: 8 directions, exact then tolerant search."""
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .arabic import AR_LETTERS, is_arabic, normalize_word
from .grid import DIRECTIONS

LOW_CONF = 0.75          # cells under this confidence may be replaced by a candidate
MAX_SUBST = 2            # tolerant search: at most 2 replaced letters
MIN_WORD_SCORE = -0.085  # score search: mean gap to the best letter of each cell
SURE_WORD_SCORE = -0.04  # below this the word is shown as "found with doubt"


@dataclass
class Match:
    word: str
    found: bool = False
    doubtful: bool = False                       # "found with doubt" (tolerant search)
    start: Optional[Tuple[int, int]] = None
    direction: Optional[Tuple[int, int]] = None
    cells: List[Tuple[int, int]] = field(default_factory=list)
    occurrences: int = 0                         # how many distinct placements exist
    # B2 (free paths): every path found, the shown one is paths[index]
    path_mode: bool = False
    paths: List[List[Tuple[int, int]]] = field(default_factory=list)
    path_doubtful: List[bool] = field(default_factory=list)
    index: int = 0
    truncated: bool = False                      # more paths exist than were kept

    def select(self, i):
        """Show alternative number i (wraps around)."""
        self.index = i % len(self.paths)
        self.cells = self.paths[self.index]
        self.doubtful = self.path_doubtful[self.index]
        self.start = self.cells[0]


def detect_language(words):
    """'ar' when the word list contains Arabic letters (B1), else 'en'."""
    return "ar" if any(is_arabic(w) for w in words) else "en"


def load_words(path):
    with open(path, encoding="utf-8-sig") as f:          # UTF-8, with or without BOM
        words = [normalize_word(w) if is_arabic(w) else w.strip().upper() for w in f if w.strip()]
        words = [w for w in words if w]
    seen, out = set(), []
    for w in words:                              # a word repeated in the file -> once
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out


def _placements(rows, cols, n):
    """All straight lines of length n: (start, direction, cells)."""
    for r in range(rows):
        for c in range(cols):
            for dr, dc in DIRECTIONS:
                er, ec = r + dr * (n - 1), c + dc * (n - 1)
                if 0 <= er < rows and 0 <= ec < cols:
                    yield (r, c), (dr, dc), [(r + dr * i, c + dc * i) for i in range(n)]


def _unique(hits):
    """Drop placements that cover the same cells (palindromes read both ways)."""
    seen, out = set(), []
    for h in hits:
        key = frozenset(h[2])
        if key not in seen:
            seen.add(key)
            out.append(h)
    return out


def search_word(word, letters, conf=None, top3=None):
    rows, cols = len(letters), len(letters[0])
    m = Match(word)
    if len(word) < 2 or len(word) > max(rows, cols):
        return m
    exact = [p for p in _placements(rows, cols, len(word))
             if all(letters[r][c] == ch for (r, c), ch in zip(p[2], word))]
    exact = _unique(exact)
    if exact:
        m.found, (m.start, m.direction, m.cells) = True, exact[0]
        m.occurrences = len(exact)
        return m
    if conf is None or top3 is None:
        return m
    # tolerant search: a mismatch is allowed only on a low-confidence cell whose
    # alternative candidates (2nd/3rd) contain the wanted letter
    best = None
    for p in _placements(rows, cols, len(word)):
        subst, cost = 0, 0.0
        for (r, c), ch in zip(p[2], word):
            if letters[r][c] == ch:
                continue
            cands = [a for a, _ in top3[r][c][1:]] if top3[r][c] else []
            if conf[r][c] >= LOW_CONF or ch not in cands:
                subst = MAX_SUBST + 1
                break
            subst += 1
            cost += top3[r][c][0][1] - dict(top3[r][c])[ch]   # score gap
        if subst <= MAX_SUBST and (best is None or (subst, cost) < best[0]):
            best = ((subst, cost), p)
    if best is not None:
        m.found, m.doubtful = True, True
        m.start, m.direction, m.cells = best[1]
        m.occurrences = 1
    return m


def search_all(words, letters, conf=None, top3=None):
    return [search_word(w, letters, conf, top3) for w in words]


def search_scores(words, scores):
    """Word-guided search on letter scores (rows, cols, letters) averaged over several frames.

    Instead of reading each cell first and then matching strings, every straight line is
    rated by how close the wanted letters are to the best letter of their cells.
    """
    rows, cols = scores.shape[:2]
    gap = scores - scores.max(axis=2, keepdims=True)
    gap = np.where(np.isnan(gap), -1.0, gap)                  # empty cell: never matches
    out = []
    for word in words:
        m = Match(word)
        out.append(m)
        if len(word) < 2 or len(word) > max(rows, cols):
            continue
        idx = [AR_LETTERS.index(ch) for ch in word]
        best = max(((float(np.mean([gap[r, c, i] for (r, c), i in zip(p[2], idx)])), p)
                    for p in _placements(rows, cols, len(word))), key=lambda t: t[0], default=None)
        if best is not None and best[0] >= MIN_WORD_SCORE:
            m.found, m.doubtful, m.occurrences = True, best[0] < SURE_WORD_SCORE, 1
            m.start, m.direction, m.cells = best[1]
    return out


def score_results(results):
    """Used to choose the grid orientation: exact finds count most."""
    return sum(2 if (m.found and not m.doubtful) else (1 if m.found else 0) for m in results)