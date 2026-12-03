"""Standard errors when items come in groups (subjects, source datasets, prompt templates).

Two different questions, two different standard errors:

- **Fixed clusters (stratified).** The benchmark's subjects are fixed; only the items inside each subject
  are a sample. This is the right error bar for "would these two models differ on a fresh draw of
  questions from the *same* subjects?".
- **Clusters as a sample.** The subjects themselves are a sample from a wider population of subjects.
  This is the right error bar for "would they differ on a benchmark built from *other* subjects like these?".
  It is never smaller in expectation, and is often much larger.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from evalstats.paired import Z975, PairedResult


def _groups(clusters) -> tuple[np.ndarray, np.ndarray]:
    clusters = np.asarray(clusters)
    labels, inv = np.unique(clusters, return_inverse=True)
    return labels, inv


def stratified_macro(d, clusters) -> PairedResult:
    """Macro-averaged paired difference (mean over clusters of the within-cluster mean difference).

    SE treats clusters as fixed strata: ``SE^2 = sum_g s_g^2 / n_g / G^2``. Requires >= 2 items per cluster.
    This is how MMLU is scored on the Open LLM Leaderboard (mean of 57 subject accuracies).
    """
    d = np.asarray(d, dtype=float)
    labels, inv = _groups(clusters)
    G = labels.size
    n_g = np.bincount(inv)
    if np.any(n_g < 2):
        raise ValueError("every cluster needs at least two items")
    s1 = np.bincount(inv, weights=d)
    s2 = np.bincount(inv, weights=d * d)
    mean_g = s1 / n_g
    var_g = (s2 - n_g * mean_g**2) / (n_g - 1)
    var_g = np.maximum(var_g, 0.0)
    diff = float(mean_g.mean())
    se = float(np.sqrt(np.sum(var_g / n_g)) / G)
    p = float(2 * stats.norm.sf(abs(diff / se))) if se > 0 else (1.0 if diff == 0 else 0.0)
    return PairedResult(
        diff, se, diff - Z975 * se, diff + Z975 * se, p, int(d.size), "stratified_macro", {"n_clusters": int(G)}
    )


def cluster_macro(d, clusters) -> PairedResult:
    """Macro-averaged paired difference, treating the clusters as a random sample of clusters.

    The macro mean is a mean of G cluster-level differences, so ``SE = sd(cluster means) / sqrt(G)`` and the
    test is a t-test with ``G - 1`` degrees of freedom. Within-cluster noise is included automatically.
    """
    d = np.asarray(d, dtype=float)
    labels, inv = _groups(clusters)
    G = labels.size
    if G < 2:
        raise ValueError("need at least two clusters")
    n_g = np.bincount(inv)
    mean_g = np.bincount(inv, weights=d) / n_g
    diff = float(mean_g.mean())
    se = float(np.std(mean_g, ddof=1) / np.sqrt(G))
    if se > 0:
        p = float(2 * stats.t.sf(abs(diff / se), G - 1))
        half = float(stats.t.ppf(0.975, G - 1)) * se
    else:
        p, half = (1.0 if diff == 0 else 0.0), 0.0
    return PairedResult(diff, se, diff - half, diff + half, p, int(d.size), "cluster_macro", {"n_clusters": int(G)})


def cluster_robust_mean(d, clusters) -> PairedResult:
    """Item-weighted mean difference with a cluster-robust (CR1) SE.

    ``SE^2 = G/(G-1) * sum_g (sum_{i in g} (d_i - dbar))^2 / n^2`` -- the intercept-only OLS sandwich with
    the usual small-sample factor (as in Stata and statsmodels). Test: t with G - 1 df.
    """
    d = np.asarray(d, dtype=float)
    labels, inv = _groups(clusters)
    G = labels.size
    if G < 2:
        raise ValueError("need at least two clusters")
    n = d.size
    diff = float(d.mean())
    e_g = np.bincount(inv, weights=d - diff)
    se = float(np.sqrt(G / (G - 1) * np.sum(e_g**2)) / n)
    if se > 0:
        p = float(2 * stats.t.sf(abs(diff / se), G - 1))
        half = float(stats.t.ppf(0.975, G - 1)) * se
    else:
        p, half = (1.0 if diff == 0 else 0.0), 0.0
    return PairedResult(diff, se, diff - half, diff + half, p, int(n), "cluster_robust_cr1", {"n_clusters": int(G)})


def design_effect(d, clusters) -> float:
    """Ratio of the CR1 variance to the iid variance of the item-weighted mean difference."""
    d = np.asarray(d, dtype=float)
    iid_var = np.var(d, ddof=1) / d.size
    if iid_var == 0:
        return float("nan")
    return float(cluster_robust_mean(d, clusters).se ** 2 / iid_var)
