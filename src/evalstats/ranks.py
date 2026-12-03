"""Simultaneous confidence sets for ranks.

Construction (single-step version of Mogstad, Romano, Shaikh & Wilhelm, 2024): build simultaneous
(1 - alpha) intervals for every pairwise gap with a max-|t| bootstrap, then read off for each model how
many others are significantly above and below it. With probability >= 1 - alpha (asymptotically), every
model's true rank lies inside its set at the same time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from evalstats.design import StratifiedDesign


@dataclass
class RankSets:
    scores: np.ndarray
    lower: np.ndarray  # best rank each model could hold (1 = top)
    upper: np.ndarray  # worst rank
    critical_value: float
    better: np.ndarray  # better[j, k]: j significantly above k (simultaneous)

    @property
    def width(self) -> np.ndarray:
        return self.upper - self.lower + 1

    def could_be_top(self, k: int = 1) -> np.ndarray:
        """Indices of models whose rank set intersects ranks 1..k."""
        return np.nonzero(self.lower <= k)[0]


def max_t_critical(boot: np.ndarray, D: np.ndarray, SE: np.ndarray, alpha: float) -> float:
    """(1 - alpha) critical value of max over pairs of |(D* - D)| / SE (pairs with SE = 0 are skipped)."""
    j, k = np.triu_indices(D.shape[0], k=1)
    keep = SE[j, k] > 0
    j, k = j[keep], k[keep]
    if j.size == 0:
        return float("inf")
    se = SE[j, k]
    d = D[j, k]
    tmax = np.zeros(boot.shape[0])
    step = max(1, 2_000_000 // max(1, j.size))
    for start in range(0, boot.shape[0], step):
        bb = boot[start : start + step]
        t = np.abs((bb[:, j] - bb[:, k]) - d) / se
        tmax[start : start + step] = t.max(axis=1)
    order = np.sort(tmax)
    idx = int(np.ceil((1 - alpha) * order.size)) - 1
    return float(order[idx])


def rank_sets_from_boot(
    scores: np.ndarray, D: np.ndarray, SE: np.ndarray, boot: np.ndarray, alpha: float = 0.05
) -> RankSets:
    c = max_t_critical(boot, D, SE, alpha)
    with np.errstate(divide="ignore", invalid="ignore"):
        better = np.where(SE > 0, D / SE > c, False)
    m = scores.size
    lower = 1 + better.sum(axis=0)  # models significantly above j
    upper = m - better.sum(axis=1)  # minus models significantly below j
    return RankSets(scores, lower.astype(int), upper.astype(int), c, better)


def rank_confidence_sets(design: StratifiedDesign, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> RankSets:
    """Simultaneous rank confidence sets for every model in ``design``."""
    rng = np.random.default_rng(seed)
    scores = design.scores()
    D, SE = design.pairwise()
    boot = design.bootstrap_scores(n_boot, rng)
    return rank_sets_from_boot(scores, D, SE, boot, alpha)


def count_tiers(better: np.ndarray, scores: np.ndarray) -> int:
    """Length of the longest chain of models, ordered by score, each significantly above the next."""
    order = np.argsort(-scores, kind="mergesort")
    best = {}
    for idx in order[::-1]:
        below = [best[k] for k in best if better[idx, k]]
        best[idx] = 1 + (max(below) if below else 0)
    return int(max(best.values())) if best else 0
