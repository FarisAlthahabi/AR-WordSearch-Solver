"""B2 - Free-path words ("Wasla" style).

A word is a chain of cells where every next letter is any of the 8 neighbours of the
previous one, and no cell is used twice.  The search is a Backtracking walk over the
grid that moves *together with a Trie of the wanted words*: as soon as the letters
read so far are not the beginning of any word, that branch is cut.

Tolerant search works the same way: a cell with low confidence also offers its 2nd and
3rd candidates as letters, and at most MAX_SUBST replaced cells are allowed per path.
"""
from .grid import DIRECTIONS
from .search import LOW_CONF, MAX_SUBST, Match

MAX_PATHS = 100          # alternatives kept per word (the rest are only counted)


class _Node:
    __slots__ = ("kids", "word")

    def __init__(self):
        self.kids = {}
        self.word = None


def build_trie(words):
    """Prefix tree of the words: root -> letter -> letter ..., `word` marks an end."""
    root = _Node()
    for w in words:
        node = root
        for ch in w:
            node = node.kids.setdefault(ch, _Node())
        node.word = w
    return root


def _turns(path):
    steps = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:])]
    return sum(1 for s, t in zip(steps, steps[1:]) if s != t)


def _walk(trie, cand, rows, cols, max_paths):
    """Backtracking over the grid guided by the trie.

    cand[r][c] = list of (letter, is_substitution) the cell may stand for.
    Returns {word: {path: substitutions}} and the set of words with more paths than kept.
    """
    nb = [[[(r + dr, c + dc) for dr, dc in DIRECTIONS
            if 0 <= r + dr < rows and 0 <= c + dc < cols] for c in range(cols)] for r in range(rows)]
    seen = [[False] * cols for _ in range(rows)]
    path = []
    found, truncated = {}, set()

    def record(word, subs):
        key = tuple(path)
        if word == word[::-1]:                       # a palindrome read backwards is the same path
            key = min(key, key[::-1])
        d = found.setdefault(word, {})
        if key in d:
            return
        if len(d) >= max_paths:
            truncated.add(word)
        else:
            d[key] = subs

    def visit(r, c, node, subs):
        for ch, is_sub in cand[r][c]:
            s = subs + is_sub
            child = node.kids.get(ch) if s <= MAX_SUBST else None
            if child is None:                        # no word starts like this: cut the branch
                continue
            path.append((r, c))
            seen[r][c] = True
            if child.word is not None:
                record(child.word, s)
            if child.kids:
                for rr, cc in nb[r][c]:
                    if not seen[rr][cc]:
                        visit(rr, cc, child, s)
            seen[r][c] = False
            path.pop()

    for r in range(rows):
        for c in range(cols):
            visit(r, c, trie, 0)
    return found, truncated


def _match(word, hits, truncated):
    m = Match(word, path_mode=True)
    if not hits:
        return m
    ordered = sorted(hits.items(), key=lambda kv: (kv[1], _turns(kv[0]), kv[0]))
    m.paths = [list(p) for p, _ in ordered]
    m.path_doubtful = [s > 0 for _, s in ordered]
    m.occurrences = len(ordered)
    m.truncated = word in truncated
    m.found = True
    m.select(0)
    return m


def search_paths(words, letters, conf=None, top3=None, max_paths=MAX_PATHS):
    """Match for every word, with all its paths (best first, straightest first)."""
    rows, cols = len(letters), len(letters[0])
    usable = [w for w in words if 2 <= len(w) <= rows * cols]
    exact_cand = [[[(letters[r][c], 0)] for c in range(cols)] for r in range(rows)]
    found, truncated = _walk(build_trie(usable), exact_cand, rows, cols, max_paths)
    missing = [w for w in usable if w not in found]
    if missing and conf is not None and top3 is not None:
        tol = []
        for r in range(rows):
            row = []
            for c in range(cols):
                cands = [(letters[r][c], 0)]
                if conf[r][c] < LOW_CONF and top3[r][c]:
                    cands += [(a, 1) for a, _ in top3[r][c][1:]]
                row.append(cands)
            tol.append(row)
        more, more_trunc = _walk(build_trie(missing), tol, rows, cols, max_paths)
        found.update(more)
        truncated |= more_trunc
    return [_match(w, found.get(w), truncated) for w in words]


def next_alternative(results):
    """Key `n`: show the next alternative path of every word that has several."""
    for m in results:
        if len(m.paths) > 1:
            m.select(m.index + 1)
    return results
