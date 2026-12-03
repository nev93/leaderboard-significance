"""Paired comparisons of two models scored on the same items.

Every function takes two equal-length score vectors ``a`` and ``b`` (one entry per item, same item
order) and reports the mean paired difference ``mean(a - b)`` with a standard error, a 95% interval and
a two-sided p-value.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

Z975 = float(stats.norm.ppf(0.975))


@dataclass(frozen=True)
class PairedResult:
    """Result of a paired comparison. ``diff`` is ``mean(a) - mean(b)`` on the input scale."""

    diff: float
    se: float
    ci_low: float
    ci_high: float
    p: float
    n: int
    method: str
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        out = {
            "diff": self.diff,
            "se": self.se,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "p": self.p,
            "n": self.n,
            "method": self.method,
        }
        out.update(self.extra)
        return out


def _pair(a, b) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("a and b must be 1-D arrays of the same length")
    if a.size < 2:
        raise ValueError("need at least two items")
    if np.isnan(a).any() or np.isnan(b).any():
        raise ValueError("scores contain NaN")
    return a, b


def is_binary(x) -> bool:
    x = np.asarray(x, dtype=float)
    return bool(np.all((x == 0) | (x == 1)))


def iid_se(d: np.ndarray) -> float:
    """Standard error of the mean of paired differences, treating items as an iid sample."""
    d = np.asarray(d, dtype=float)
    return float(np.std(d, ddof=1) / np.sqrt(d.size))


def mcnemar_exact(a, b) -> PairedResult:
    """Exact McNemar test for binary scores.

    Only discordant items carry information: ``n_ab`` items where ``a`` is right and ``b`` wrong, ``n_ba``
    the reverse. Under the null each discordant item is a fair coin, so the two-sided p-value is
    ``min(1, 2 * P(X <= min(n_ab, n_ba)))`` with ``X ~ Binomial(n_ab + n_ba, 1/2)``.
    The interval is the normal interval with the iid paired SE.
    """
    a, b = _pair(a, b)
    if not (is_binary(a) and is_binary(b)):
        raise ValueError("mcnemar_exact needs 0/1 scores")
    n_ab = int(np.sum((a == 1) & (b == 0)))
    n_ba = int(np.sum((a == 0) & (b == 1)))
    k = n_ab + n_ba
    p = 1.0 if k == 0 else float(min(1.0, 2.0 * stats.binom.cdf(min(n_ab, n_ba), k, 0.5)))
    d = a - b
    se = iid_se(d)
    diff = float(d.mean())
    return PairedResult(
        diff,
        se,
        diff - Z975 * se,
        diff + Z975 * se,
        p,
        int(a.size),
        "mcnemar_exact",
        {"n_a_only": n_ab, "n_b_only": n_ba},
    )


def paired_t(a, b) -> PairedResult:
    """Paired t-test on per-item differences (for continuous scores)."""
    a, b = _pair(a, b)
    d = a - b
    n = d.size
    diff = float(d.mean())
    se = iid_se(d)
    if se == 0.0:
        p = 1.0 if diff == 0.0 else 0.0
        half = 0.0
    else:
        t = diff / se
        p = float(2.0 * stats.t.sf(abs(t), n - 1))
        half = float(stats.t.ppf(0.975, n - 1)) * se
    return PairedResult(diff, se, diff - half, diff + half, p, int(n), "paired_t")


def signflip_exact(a, b, max_exact: int = 20, n_resamples: int = 100_000, seed: int = 0) -> PairedResult:
    """Sign-flip (paired permutation) test of mean(a - b) = 0.

    Exact enumeration when there are at most ``max_exact`` non-zero differences, otherwise Monte Carlo
    with ``n_resamples`` random sign vectors (p-value uses the (k+1)/(R+1) convention).
    """
    a, b = _pair(a, b)
    d = a - b
    nz = d[d != 0]
    obs = abs(nz.sum())
    k = nz.size
    if k == 0:
        p = 1.0
        method = "signflip_exact"
    elif k <= max_exact:
        signs = ((np.arange(2**k)[:, None] >> np.arange(k)) & 1) * 2 - 1
        sums = np.abs(signs @ nz)
        p = float(np.mean(sums >= obs - 1e-12))
        method = "signflip_exact"
    else:
        rng = np.random.default_rng(seed)
        hits = 0
        done = 0
        while done < n_resamples:
            r = min(10_000, n_resamples - done)
            s = rng.integers(0, 2, size=(r, k)) * 2 - 1
            hits += int(np.sum(np.abs(s @ nz) >= obs - 1e-12))
            done += r
        p = (hits + 1) / (n_resamples + 1)
        method = "signflip_mc"
    se = iid_se(d)
    diff = float(d.mean())
    return PairedResult(diff, se, diff - Z975 * se, diff + Z975 * se, float(p), int(d.size), method)


def paired_bootstrap_ci(a, b, n_boot: int = 10_000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap interval for mean(a - b), resampling items (the pairs stay together)."""
    a, b = _pair(a, b)
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def compare(a, b, clusters=None, method: str = "auto") -> PairedResult:
    """Compare two models on the same items with a sensible default test.

    - binary scores, no clusters: exact McNemar;
    - continuous scores, no clusters: paired t;
    - with ``clusters``: cluster-robust (CR1) z-test on the item-level mean difference
      (see :func:`evalstats.cluster.cluster_robust_mean`).
    """
    if clusters is not None:
        from evalstats.cluster import cluster_robust_mean

        return cluster_robust_mean(np.asarray(a, float) - np.asarray(b, float), clusters)
    if method == "auto":
        method = "mcnemar" if (is_binary(a) and is_binary(b)) else "t"
    if method == "mcnemar":
        return mcnemar_exact(a, b)
    if method == "t":
        return paired_t(a, b)
    if method == "signflip":
        return signflip_exact(a, b)
    raise ValueError(f"unknown method {method!r}")
