import numpy as np
import pytest

from evalstats import power
from evalstats import reference as ref
from evalstats.multiple import benjamini_hochberg, holm


@pytest.mark.parametrize("sigma,n", [(0.4, 1172), (0.3, 14042), (0.5, 100), (0.2, 817)])
def test_mde_closed_form_matches_bisection(sigma, n):
    assert power.mde(sigma, n) == pytest.approx(ref.mde_by_search(sigma, n), rel=1e-3)


def test_mde_power_by_simulation():
    sigma, n = 1.0, 400
    delta = power.mde(sigma, n)
    assert power.simulate_power_z(n, delta, sigma, n_sims=20_000, seed=1) == pytest.approx(0.8, abs=0.015)


def test_mcnemar_power_at_mde_is_near_target():
    n, p_ab, p_ba = 1172, 0.10, 0.07
    delta = power.mde(power.sigma_d_binary(p_ab, p_ba), n)
    # choose discordances with the same total and gap = MDE
    tot = p_ab + p_ba
    pa, pb = (tot + delta) / 2, (tot - delta) / 2
    pw = power.simulate_power_mcnemar(n, pa, pb, n_sims=20_000, seed=2)
    assert 0.74 < pw < 0.84


def test_n_required_inverts_mde():
    n = power.n_required(0.01, 0.4)
    assert power.mde(0.4, n) <= 0.01 < power.mde(0.4, n - 1)


@pytest.mark.parametrize("seed", range(10))
def test_bh_matches_reference_and_statsmodels(seed):
    rng = np.random.default_rng(seed)
    p = np.concatenate([rng.random(40), rng.random(10) * 1e-3])
    ours = benjamini_hochberg(p, 0.05)
    assert ours.tolist() == ref.bh_reject(p.tolist(), 0.05)
    mt = pytest.importorskip("statsmodels.stats.multitest")
    assert ours.tolist() == mt.multipletests(p, 0.05, method="fdr_bh")[0].tolist()
    assert holm(p).tolist() == mt.multipletests(p, 0.05, method="holm")[0].tolist()
