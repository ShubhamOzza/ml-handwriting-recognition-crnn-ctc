"""Edit distance, character error rate, word accuracy, and the lexicon decoder."""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def _lev(a, b):
    n, m = len(a), len(b)
    prev = np.arange(m + 1)
    cur = np.zeros(m + 1, dtype=np.int64)
    for i in range(1, n + 1):
        cur[0] = i
        for j in range(1, m + 1):
            c = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + c)
        prev, cur = cur, prev
    return prev[m]


def _codes(s: str) -> np.ndarray:
    return np.array([ord(c) for c in s], dtype=np.int64)


def edit_distance(a: str, b: str) -> int:
    return int(_lev(_codes(a), _codes(b)))


def score(truth: list[str], pred: list[str]) -> dict:
    d = np.array([edit_distance(t, p) for t, p in zip(truth, pred)])
    chars = sum(len(t) for t in truth)
    return {"n": len(truth), "cer": float(d.sum() / chars), "word_accuracy": float(np.mean(d == 0)),
            "mean_edit_distance": float(d.mean())}


@njit(cache=True)
def _nearest(q, flat, starts, lens):
    best, arg = 1 << 30, -1
    for k in range(len(starts)):
        if abs(lens[k] - len(q)) >= best:
            continue
        d = _lev(q, flat[starts[k]:starts[k] + lens[k]])
        if d < best:
            best, arg = d, k
    return arg


class Lexicon:
    """Training-set words ordered by frequency, so ties go to the more common word."""

    def __init__(self, words: list[str]):
        vals, counts = np.unique(np.array(words), return_counts=True)
        order = np.lexsort((vals, -counts))
        self.words = [str(vals[i]) for i in order]
        codes = [_codes(w) for w in self.words]
        self.lens = np.array([len(c) for c in codes], dtype=np.int64)
        self.starts = np.concatenate([[0], np.cumsum(self.lens)[:-1]]).astype(np.int64)
        self.flat = np.concatenate(codes)
        self.set = set(self.words)

    def decode(self, pred: str) -> str:
        if pred in self.set or not pred:
            return pred if pred else self.words[0]
        return self.words[_nearest(_codes(pred), self.flat, self.starts, self.lens)]
