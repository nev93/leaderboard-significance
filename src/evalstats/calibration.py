"""Does an error bar predict what happens on held-out items?

Split the items into two halves, compute the gap and its SE on each half, and form
``z = (d1 - d2) / sqrt(s1^2 + s2^2)``. If the SE method correctly describes how much a gap moves between
two halves drawn the way the split draws them, |z| exceeds 1.96 about 5% of the time.

For a random half-split of N = 2h units without replacement, Var(d1 - d2) = 2 S^2 / h exactly, and
E[s1^2 + s2^2] = 2 S^2 / h as well, so the check is valid without a finite-population correction.
"""

from __future__ import annotations

import numpy as np

Z975 = 1.959963984540054


def replication_z(d1, s1, d2, s2) -> np.ndarray:
    d1, s1, d2, s2 = (np.asarray(x, dtype=float) for x in (d1, s1, d2, s2))
    den = np.sqrt(s1**2 + s2**2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, (d1 - d2) / den, np.nan)


def exceedance(z, threshold: float = Z975) -> float:
    z = np.asarray(z, dtype=float)
    z = z[np.isfinite(z)]
    return float(np.mean(np.abs(z) > threshold)) if z.size else float("nan")


def random_half(n: int, rng: np.random.Generator) -> np.ndarray:
    """Boolean mask selecting a uniformly random floor(n/2) of n units."""
    mask = np.zeros(n, dtype=bool)
    mask[rng.permutation(n)[: n // 2]] = True
    return mask


def half_within_strata(strata, rng: np.random.Generator) -> np.ndarray:
    """Random half of the items inside every stratum (each stratum keeps items in both halves)."""
    strata = np.asarray(strata)
    mask = np.zeros(strata.size, dtype=bool)
    for g in np.unique(strata):
        idx = np.nonzero(strata == g)[0]
        mask[idx[rng.permutation(idx.size)[: idx.size // 2]]] = True
    return mask


def half_of_clusters(clusters, rng: np.random.Generator) -> np.ndarray:
    """Mask selecting all items of a random floor(G/2) of the G clusters."""
    clusters = np.asarray(clusters)
    labels = np.unique(clusters)
    chosen = labels[random_half(labels.size, rng)]
    return np.isin(clusters, chosen)
