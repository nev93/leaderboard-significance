"""Multiple-comparison control."""

from __future__ import annotations

import numpy as np


def benjamini_hochberg(p, q: float = 0.05) -> np.ndarray:
    """Boolean mask of hypotheses rejected by the Benjamini-Hochberg step-up procedure at FDR q."""
    p = np.asarray(p, dtype=float)
    m = p.size
    if m == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(p, kind="mergesort")
    thresh = q * np.arange(1, m + 1) / m
    passed = p[order] <= thresh
    reject = np.zeros(m, dtype=bool)
    if passed.any():
        last = np.max(np.nonzero(passed)[0])
        reject[order[: last + 1]] = True
    return reject


def holm(p, alpha: float = 0.05) -> np.ndarray:
    """Boolean mask of hypotheses rejected by Holm's step-down procedure (FWER alpha)."""
    p = np.asarray(p, dtype=float)
    m = p.size
    order = np.argsort(p, kind="mergesort")
    reject = np.zeros(m, dtype=bool)
    for i, idx in enumerate(order):
        if p[idx] <= alpha / (m - i):
            reject[idx] = True
        else:
            break
    return reject
