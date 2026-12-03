import numpy as np
import pytest

from evalstats import reference as ref
from evalstats.cluster import cluster_macro, cluster_robust_mean, stratified_macro
from evalstats.design import (
    StratifiedDesign,
    cluster_sample_pairwise,
    cr1_pairwise,
    cr3_pairwise,
    iid_pairwise,
    mcnemar_pairwise,
    upper,
)


@pytest.fixture
def data():
    rng = np.random.default_rng(11)
    m, n = 7, 240
    groups = np.repeat(np.arange(12), 20)
    ability = rng.normal(0, 1, m)
    diff = rng.normal(0, 1, n) + np.repeat(rng.normal(0, 0.7, 12), 20)
    p = 1 / (1 + np.exp(-(ability[:, None] - diff[None, :])))
    X = (rng.random((m, n)) < p).astype(float)
    return X, groups


def test_iid_pairwise_matches_reference(data):
    X, _ = data
    D, SE = iid_pairwise(X)
    for j in range(X.shape[0]):
        for k in range(X.shape[0]):
            if j != k:
                assert D[j, k] == pytest.approx(X[j].mean() - X[k].mean(), abs=1e-12)
                assert SE[j, k] == pytest.approx(ref.paired_se(X[j].tolist(), X[k].tolist()), rel=1e-9)


def test_macro_and_cluster_pairwise_match_scalar_versions(data):
    X, g = data
    D, SE = StratifiedDesign.macro(X, g).pairwise()
    Dc, SEc = cluster_sample_pairwise(X, g)
    Dr, SEr = cr1_pairwise(X, g)
    for j, k in [(0, 1), (2, 5), (6, 3)]:
        d = X[j] - X[k]
        s = stratified_macro(d, g)
        assert (D[j, k], SE[j, k]) == pytest.approx((s.diff, s.se), rel=1e-9)
        c = cluster_macro(d, g)
        assert (Dc[j, k], SEc[j, k]) == pytest.approx((c.diff, c.se), rel=1e-9)
        r = cluster_robust_mean(d, g)
        assert (Dr[j, k], SEr[j, k]) == pytest.approx((r.diff, r.se), rel=1e-9)


def test_combined_design_is_weighted_sum(data):
    X, g = data
    d1 = StratifiedDesign.mean(X[:, :100])
    d2 = StratifiedDesign.macro(X[:, 100:], g[100:])
    comb = StratifiedDesign.combine([d1, d2])
    assert comb.scores() == pytest.approx(0.5 * d1.scores() + 0.5 * d2.scores())
    _, s1 = d1.pairwise()
    _, s2 = d2.pairwise()
    _, sc = comb.pairwise()
    assert sc == pytest.approx(np.sqrt(0.25 * s1**2 + 0.25 * s2**2))


def test_mcnemar_pairwise_matches_reference(data):
    X, _ = data
    P, n_ab, n_ba = mcnemar_pairwise(X)
    for j in range(4):
        for k in range(4):
            if j != k:
                assert P[j, k] == pytest.approx(ref.mcnemar_p(X[j].tolist(), X[k].tolist()), rel=1e-9)
    assert np.all(n_ab == n_ba.T)
    assert upper(P).size == X.shape[0] * (X.shape[0] - 1) // 2


def test_bootstrap_scores_centre_and_spread(data):
    X, g = data
    des = StratifiedDesign.macro(X, g)
    boot = des.bootstrap_scores(4000, np.random.default_rng(0))
    assert boot.mean(axis=0) == pytest.approx(des.scores(), abs=0.01)
    D, SE = des.pairwise()
    bd = boot[:, 0] - boot[:, 1]
    assert bd.std(ddof=1) == pytest.approx(SE[0, 1], rel=0.1)


def test_cr3_matches_bruteforce_jackknife():
    rng = np.random.default_rng(3)
    X = (rng.random((4, 60)) < 0.6).astype(float)
    g = np.repeat(np.arange(6), [5, 10, 15, 8, 12, 10])
    D, SE = cr3_pairwise(X, g)
    j, k = 0, 2
    dg = np.array([(X[j, g != c].mean() - X[k, g != c].mean()) for c in range(6)])
    se = np.sqrt((6 - 1) / 6 * np.sum((dg - dg.mean()) ** 2))
    assert np.isclose(SE[j, k], se)
    assert np.isclose(D[j, k], X[j].mean() - X[k].mean())
