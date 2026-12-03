import numpy as np
import pytest

from evalstats import reference as ref
from evalstats.cluster import cluster_macro, cluster_robust_mean, design_effect, stratified_macro


def _clustered(rng, G=12, per=(3, 40), shift_sd=0.2):
    groups, d = [], []
    for g in range(G):
        n = int(rng.integers(*per))
        mu = rng.normal(0, shift_sd)
        d.extend(rng.normal(mu, 0.5, n).tolist())
        groups.extend([f"g{g}"] * n)
    return np.array(d), groups


@pytest.mark.parametrize("seed", range(15))
def test_against_reference(seed):
    rng = np.random.default_rng(seed)
    d, groups = _clustered(rng)
    s = stratified_macro(d, groups)
    m, se = ref.stratified_macro(d.tolist(), groups)
    assert s.diff == pytest.approx(m, rel=1e-10, abs=1e-12) and s.se == pytest.approx(se, rel=1e-10)
    c = cluster_macro(d, groups)
    m, se = ref.cluster_macro(d.tolist(), groups)
    assert c.diff == pytest.approx(m, rel=1e-10, abs=1e-12) and c.se == pytest.approx(se, rel=1e-10)
    r = cluster_robust_mean(d, groups)
    m, se = ref.cr1_sandwich(d.tolist(), groups)
    assert r.diff == pytest.approx(m, rel=1e-10, abs=1e-12) and r.se == pytest.approx(se, rel=1e-10)


def test_cr1_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(7)
    d, groups = _clustered(rng)
    codes = np.unique(groups, return_inverse=True)[1]
    fit = sm.OLS(d, np.ones((d.size, 1))).fit(cov_type="cluster", cov_kwds={"groups": codes})
    r = cluster_robust_mean(d, groups)
    assert r.se == pytest.approx(float(fit.bse[0]), rel=1e-10)


def test_cluster_se_exceeds_stratified_with_cluster_effects():
    rng = np.random.default_rng(0)
    d, groups = _clustered(rng, G=40, shift_sd=0.3)
    assert cluster_macro(d, groups).se > 2 * stratified_macro(d, groups).se
    assert design_effect(d, groups) > 2


def test_no_cluster_effect_gives_similar_ses():
    rng = np.random.default_rng(0)
    d, groups = _clustered(rng, G=60, per=(30, 31), shift_sd=0.0)
    ratio = cluster_macro(d, groups).se / stratified_macro(d, groups).se
    assert 0.75 < ratio < 1.3
