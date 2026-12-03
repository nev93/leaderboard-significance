import numpy as np
import pytest
from scipy import stats

from evalstats import reference as ref
from evalstats.paired import compare, mcnemar_exact, paired_bootstrap_ci, paired_t, signflip_exact


def _binary_pair(rng, n, pa, pb):
    return (rng.random(n) < pa).astype(float), (rng.random(n) < pb).astype(float)


@pytest.mark.parametrize("seed", range(20))
def test_mcnemar_matches_reference_and_scipy(seed):
    rng = np.random.default_rng(seed)
    a, b = _binary_pair(rng, int(rng.integers(5, 400)), rng.random(), rng.random())
    r = mcnemar_exact(a, b)
    assert r.p == pytest.approx(ref.mcnemar_p(a.tolist(), b.tolist()), rel=1e-9, abs=1e-12)
    k = r.extra["n_a_only"] + r.extra["n_b_only"]
    if k:
        assert r.p == pytest.approx(stats.binomtest(r.extra["n_a_only"], k, 0.5).pvalue, rel=1e-9)
    assert r.se == pytest.approx(ref.paired_se(a.tolist(), b.tolist()), rel=1e-12)


def test_identical_models_are_never_separated():
    a = np.array([1, 0, 1, 1, 0, 0, 1.0])
    for fn in (mcnemar_exact, paired_t, signflip_exact):
        assert fn(a, a.copy()).p == 1.0


def test_planted_difference_is_detected():
    rng = np.random.default_rng(1)
    b = (rng.random(2000) < 0.5).astype(float)
    a = b.copy()
    flip = np.flatnonzero(b == 0)[:200]
    a[flip] = 1.0
    assert mcnemar_exact(a, b).p < 1e-40
    assert signflip_exact(a, b).p < 1e-3


@pytest.mark.parametrize("seed", range(10))
def test_paired_t_matches_scipy(seed):
    rng = np.random.default_rng(seed)
    a = rng.random(50)
    b = a + rng.normal(0.02, 0.1, 50)
    r = paired_t(a, b)
    s = stats.ttest_rel(a, b)
    assert r.p == pytest.approx(s.pvalue, rel=1e-9)


def test_signflip_exact_by_brute_force():
    d = np.array([1, -1, 1, 1, 1, 0, 1, -1, 1.0])
    import itertools

    nz = d[d != 0]
    obs = abs(nz.sum())
    hits = sum(
        abs(sum(s * x for s, x in zip(signs, nz, strict=False))) >= obs
        for signs in itertools.product([-1, 1], repeat=nz.size)
    )
    r = signflip_exact(d, np.zeros_like(d))
    assert r.p == pytest.approx(hits / 2**nz.size)


def test_signflip_monte_carlo_close_to_exact():
    rng = np.random.default_rng(3)
    d = rng.normal(0.3, 1, 18)
    exact = signflip_exact(d, np.zeros(18), max_exact=20).p
    mc = signflip_exact(d, np.zeros(18), max_exact=5, n_resamples=200_000, seed=1).p
    assert mc == pytest.approx(exact, abs=0.01)


def test_compare_dispatch_and_bootstrap():
    rng = np.random.default_rng(4)
    a, b = _binary_pair(rng, 300, 0.6, 0.5)
    assert compare(a, b).method == "mcnemar_exact"
    assert compare(a + 0.1, b).method == "paired_t"
    lo, hi = paired_bootstrap_ci(a, b, seed=0)
    r = mcnemar_exact(a, b)
    assert lo < r.diff < hi
    assert (hi - lo) == pytest.approx(r.ci_high - r.ci_low, rel=0.15)


def test_input_validation():
    with pytest.raises(ValueError):
        mcnemar_exact([1, 0], [1, 0, 1])
    with pytest.raises(ValueError):
        mcnemar_exact([0.5, 1], [1, 0])
