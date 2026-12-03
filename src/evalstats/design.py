"""Vectorised all-pairs statistics for a score matrix (models x items).

A leaderboard score is a weighted sum of stratum means: ``score_j = sum_s W_s * mean_{i in s} X[j, i]``.
That covers a plain item mean (one stratum, W = 1), a macro mean over subjects (one stratum per subject,
W = 1/G) and a multi-benchmark average (blocks from several benchmarks, each scaled by 1/B).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class Block:
    """One stratum: a (models x items) matrix and its weight in the leaderboard score."""

    X: np.ndarray
    weight: float


class StratifiedDesign:
    """A score defined as a weighted sum of stratum means over a common set of models."""

    def __init__(self, blocks: list[Block]):
        if not blocks:
            raise ValueError("need at least one block")
        m = blocks[0].X.shape[0]
        for b in blocks:
            if b.X.ndim != 2 or b.X.shape[0] != m:
                raise ValueError("all blocks must have the same number of models")
            if b.X.shape[1] < 2:
                raise ValueError("every stratum needs at least two items")
        self.blocks = [Block(np.asarray(b.X, dtype=float), float(b.weight)) for b in blocks]
        self.m = m

    @classmethod
    def mean(cls, X: np.ndarray) -> StratifiedDesign:
        return cls([Block(X, 1.0)])

    @classmethod
    def macro(cls, X: np.ndarray, strata) -> StratifiedDesign:
        strata = np.asarray(strata)
        labels = np.unique(strata)
        return cls([Block(X[:, strata == g], 1.0 / labels.size) for g in labels])

    @classmethod
    def combine(cls, designs: list[StratifiedDesign], weights: list[float] | None = None) -> StratifiedDesign:
        if weights is None:
            weights = [1.0 / len(designs)] * len(designs)
        blocks = [Block(b.X, b.weight * w) for d, w in zip(designs, weights, strict=True) for b in d.blocks]
        return cls(blocks)

    @property
    def n_items(self) -> int:
        return int(sum(b.X.shape[1] for b in self.blocks))

    def scores(self) -> np.ndarray:
        return sum(b.weight * b.X.mean(axis=1) for b in self.blocks)

    def pairwise(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (D, SE): D[j, k] = score_j - score_k and its stratified (fixed-strata) SE."""
        s = self.scores()
        D = s[:, None] - s[None, :]
        V = np.zeros((self.m, self.m))
        for b in self.blocks:
            n = b.X.shape[1]
            C = np.cov(b.X, ddof=1)
            C = np.atleast_2d(C)
            dv = np.diag(C)
            V += b.weight**2 * (dv[:, None] + dv[None, :] - 2 * C) / n
        V = np.maximum(V, 0.0)
        return D, np.sqrt(V)

    def bootstrap_scores(self, n_boot: int, rng: np.random.Generator) -> np.ndarray:
        """Stratified item bootstrap of the score: returns (n_boot x models)."""
        out = np.zeros((n_boot, self.m))
        for b in self.blocks:
            n = b.X.shape[1]
            counts = rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot)
            out += b.weight * (counts @ b.X.T) / n
        return out


def cluster_sample_pairwise(X: np.ndarray, clusters) -> tuple[np.ndarray, np.ndarray]:
    """Macro mean over clusters, clusters treated as a sample: (D, SE) with SE = sd(cluster diffs)/sqrt(G)."""
    clusters = np.asarray(clusters)
    labels, inv = np.unique(clusters, return_inverse=True)
    G = labels.size
    M = np.stack([X[:, inv == g].mean(axis=1) for g in range(G)], axis=1)  # models x G
    s = M.mean(axis=1)
    D = s[:, None] - s[None, :]
    C = np.atleast_2d(np.cov(M, ddof=1))
    dv = np.diag(C)
    V = np.maximum((dv[:, None] + dv[None, :] - 2 * C) / G, 0.0)
    return D, np.sqrt(V)


def cr1_pairwise(X: np.ndarray, clusters) -> tuple[np.ndarray, np.ndarray]:
    """Item-weighted mean with cluster-robust CR1 SE, for all pairs: (D, SE)."""
    clusters = np.asarray(clusters)
    labels, inv = np.unique(clusters, return_inverse=True)
    G = labels.size
    n = X.shape[1]
    xbar = X.mean(axis=1)
    n_g = np.bincount(inv, minlength=G)
    S = np.stack([X[:, inv == g].sum(axis=1) for g in range(G)], axis=1)  # models x G
    E = S - xbar[:, None] * n_g[None, :]
    EE = E @ E.T
    dv = np.diag(EE)
    V = np.maximum(G / (G - 1) * (dv[:, None] + dv[None, :] - 2 * EE), 0.0) / n**2
    D = xbar[:, None] - xbar[None, :]
    return D, np.sqrt(V)


def cr3_pairwise(X: np.ndarray, clusters) -> tuple[np.ndarray, np.ndarray]:
    """Item-weighted mean with a leave-one-cluster-out (jackknife, CR3-type) SE, for all pairs: (D, SE).

    SE^2 = (G-1)/G * sum_g (d_(-g) - mean_g d_(-g))^2, where d_(-g) is the pair's difference with cluster g removed.
    """
    clusters = np.asarray(clusters)
    labels, inv = np.unique(clusters, return_inverse=True)
    G = labels.size
    n = X.shape[1]
    tot = X.sum(axis=1)
    n_g = np.bincount(inv, minlength=G)
    S = np.stack([X[:, inv == g].sum(axis=1) for g in range(G)], axis=1)  # models x G
    M = (tot[:, None] - S) / (n - n_g)[None, :]  # leave-one-cluster-out means, models x G
    Mc = M - M.mean(axis=1, keepdims=True)
    K = Mc @ Mc.T / G  # covariance over clusters (ddof 0)
    dv = np.diag(K)
    V = np.maximum((G - 1) * (dv[:, None] + dv[None, :] - 2 * K), 0.0)
    xbar = tot / n
    return xbar[:, None] - xbar[None, :], np.sqrt(V)


def iid_pairwise(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return StratifiedDesign.mean(X).pairwise()


def mcnemar_pairwise(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact McNemar p-values for all pairs of binary rows. Returns (P, n_ab, n_ba)."""
    Xi = np.asarray(X, dtype=np.float64)
    if not np.all((Xi == 0) | (Xi == 1)):
        raise ValueError("binary matrix required")
    A = Xi @ (1.0 - Xi).T  # A[j,k] = #items j right, k wrong
    n_ab = np.rint(A).astype(np.int64)
    n_ba = n_ab.T
    k = n_ab + n_ba
    lo = np.minimum(n_ab, n_ba)
    P = np.where(k == 0, 1.0, np.minimum(1.0, 2.0 * stats.binom.cdf(lo, np.maximum(k, 1), 0.5)))
    return P, n_ab, n_ba


def z_pvalues(D: np.ndarray, SE: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(SE > 0, np.abs(D) / SE, np.where(D == 0, 0.0, np.inf))
    return 2 * stats.norm.sf(z)


def t_pvalues(D: np.ndarray, SE: np.ndarray, df: int) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(SE > 0, np.abs(D) / SE, np.where(D == 0, 0.0, np.inf))
    return 2 * stats.t.sf(t, df)


def upper(M: np.ndarray) -> np.ndarray:
    """Upper-triangle entries (j < k) as a flat vector."""
    j, k = np.triu_indices(M.shape[0], k=1)
    return M[j, k]
