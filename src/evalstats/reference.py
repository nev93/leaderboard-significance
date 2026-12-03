"""Second implementations (separately coded, same session, same author), written apart from the vectorised code.

They use plain Python loops, exact rational arithmetic where it is cheap, and textbook formulas, and
share no helper code with the rest of the package (only the standard library, plus NumPy for the
sandwich estimator). They are slow on purpose. The test suite and ``pipeline/crosscheck.py`` compare
the fast code against these.
"""

from __future__ import annotations

import math
import statistics
from fractions import Fraction


def mcnemar_p(a: list[float], b: list[float]) -> float:
    """Two-sided exact McNemar p-value: doubled lower binomial tail in exact rational arithmetic."""
    n_ab = sum(1 for x, y in zip(a, b, strict=True) if x == 1 and y == 0)
    n_ba = sum(1 for x, y in zip(a, b, strict=True) if x == 0 and y == 1)
    k = n_ab + n_ba
    if k == 0:
        return 1.0
    lo = min(n_ab, n_ba)
    tail = sum(Fraction(math.comb(k, i), 2**k) for i in range(lo + 1))
    return float(min(Fraction(1), 2 * tail))


def paired_se(a: list[float], b: list[float]) -> float:
    d = [x - y for x, y in zip(a, b, strict=True)]
    return statistics.stdev(d) / math.sqrt(len(d))


def _by_group(d: list[float], groups: list) -> dict:
    out: dict = {}
    for x, g in zip(d, groups, strict=True):
        out.setdefault(g, []).append(x)
    return out


def stratified_macro(d: list[float], groups: list) -> tuple[float, float]:
    """(macro mean, SE treating groups as fixed strata)."""
    gs = _by_group(d, groups)
    G = len(gs)
    means = [statistics.fmean(v) for v in gs.values()]
    var_sum = sum(statistics.variance(v) / len(v) for v in gs.values())
    return statistics.fmean(means), math.sqrt(var_sum) / G


def cluster_macro(d: list[float], groups: list) -> tuple[float, float]:
    """(macro mean, SE treating groups as a random sample of groups)."""
    means = [statistics.fmean(v) for v in _by_group(d, groups).values()]
    return statistics.fmean(means), statistics.stdev(means) / math.sqrt(len(means))


def cr1_sandwich(d: list[float], groups: list) -> tuple[float, float]:
    """Intercept-only OLS with the CR1 cluster sandwich, written as the matrix formula."""
    import numpy as np

    y = np.array(d, dtype=float)
    Xd = np.ones((y.size, 1))
    bread = np.linalg.inv(Xd.T @ Xd)
    beta = bread @ Xd.T @ y
    resid = y - Xd @ beta
    meat = np.zeros((1, 1))
    labels = list(dict.fromkeys(groups))
    for g in labels:
        idx = [i for i, h in enumerate(groups) if h == g]
        sg = Xd[idx].T @ resid[idx]
        meat += np.outer(sg, sg)
    G = len(labels)
    n = y.size
    k = 1
    V = (G / (G - 1)) * ((n - 1) / (n - k)) * bread @ meat @ bread
    return float(beta[0]), float(math.sqrt(V[0, 0]))


def max_t_rank_sets(
    scores: list[float], boot: list[list[float]], se: list[list[float]], alpha: float = 0.05
) -> tuple[list[int], list[int], float]:
    """Rank sets from given bootstrap score draws, by explicit loops over pairs and draws."""
    m = len(scores)
    tmax = []
    for draw in boot:
        best = 0.0
        for j in range(m):
            for k in range(j + 1, m):
                if se[j][k] > 0:
                    t = abs((draw[j] - draw[k]) - (scores[j] - scores[k])) / se[j][k]
                    best = max(best, t)
        tmax.append(best)
    tmax.sort()
    c = tmax[math.ceil((1 - alpha) * len(tmax)) - 1]
    lower, upper = [], []
    for j in range(m):
        above = sum(1 for k in range(m) if k != j and se[k][j] > 0 and (scores[k] - scores[j]) / se[k][j] > c)
        below = sum(1 for k in range(m) if k != j and se[j][k] > 0 and (scores[j] - scores[k]) / se[j][k] > c)
        lower.append(1 + above)
        upper.append(m - below)
    return lower, upper, c


def bh_reject(p: list[float], q: float = 0.05) -> list[bool]:
    """Benjamini-Hochberg via the largest i with p_(i) <= q i / m, written as a loop."""
    m = len(p)
    ranked = sorted(range(m), key=lambda i: (p[i], i))
    cutoff = 0
    for r, i in enumerate(ranked, start=1):
        if p[i] <= q * r / m:
            cutoff = r
    keep = set(ranked[:cutoff])
    return [i in keep for i in range(m)]


def mde_by_search(sigma_d: float, n: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """MDE by bisection on the exact normal power function (both tails), not the closed form."""
    from statistics import NormalDist

    N = NormalDist()
    zc = N.inv_cdf(1 - alpha / 2)
    se = sigma_d / math.sqrt(n)

    def pw(delta: float) -> float:
        mu = delta / se
        return (1 - N.cdf(zc - mu)) + N.cdf(-zc - mu)

    lo, hi = 0.0, 20 * se
    for _ in range(200):
        mid = (lo + hi) / 2
        if pw(mid) < power:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2
