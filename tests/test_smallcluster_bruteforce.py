"""CR1/CR2/CR3, Bell-McCaffrey df and the wild bootstrap in independent/smallcluster.py vs explicit matrix formulas."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "independent"))
import smallcluster as sc  # noqa: E402

SIZES = [[3, 5, 2, 7], [100, 3, 3, 3, 3, 3, 3, 3], [1, 1, 2, 9, 4, 6], [10] * 5]


def brute(y, cl):
    """Explicit (X'X)^-1 X' A_g e_g e_g' A_g' X (X'X)^-1 for X = 1, and BM df from G'G eigenvalues."""
    n = y.size
    X = np.ones((n, 1))
    H = X @ X.T / n
    e = y - y.mean()
    groups = np.unique(cl)
    G = groups.size
    out = {"cr1": 0.0, "cr2": 0.0, "cr3": 0.0}
    Gm = []
    for g in groups:
        idx = cl == g
        Hgg = H[np.ix_(idx, idx)]
        I = np.eye(idx.sum())
        w, U = np.linalg.eigh(I - Hgg)
        A2 = U @ np.diag(w**-0.5) @ U.T
        A3 = U @ np.diag(w**-1.0) @ U.T
        xg = X[idx]
        for k, A in (("cr1", I), ("cr2", A2), ("cr3", A3)):
            s = xg.T @ A @ e[idx]
            out[k] += float(s @ s) / n**2
        # Bell-McCaffrey: G_g = (I - H)_g' A_g X_g (X'X)^-1
        IH = (np.eye(n) - H)[idx, :]
        Gm.append(IH.T @ A2 @ xg / n)
    out["cr1"] *= G / (G - 1)
    Gmat = np.hstack(Gm)
    lam = np.linalg.eigvalsh(Gmat.T @ Gmat)
    out["df"] = lam.sum() ** 2 / np.sum(lam**2)
    return out


@pytest.mark.parametrize("sizes", SIZES)
def test_closed_forms_match_bruteforce(sizes):
    rng = np.random.default_rng(len(sizes))
    cl = np.repeat(np.arange(len(sizes)), sizes)
    y = rng.choice([-1.0, 0.0, 1.0], size=cl.size) + rng.normal(0, 0.1, cl.size)
    S = np.array([y[cl == g].sum() for g in range(len(sizes))])[None, :]
    n_g = np.array(sizes, dtype=float)
    b = brute(y, cl)
    assert sc.v_cr1(S, n_g)[0] == pytest.approx(b["cr1"], rel=1e-10)
    assert sc.v_cr2(S, n_g)[0] == pytest.approx(b["cr2"], rel=1e-10)
    assert sc.v_cr3(S, n_g)[0] == pytest.approx(b["cr3"], rel=1e-10)
    assert sc.bm_df(n_g) == pytest.approx(b["df"], rel=1e-8)


def test_known_bm_values():
    # values reproduced independently by a reviewer's from-scratch implementation
    assert sc.bm_df(np.array([3, 5, 2, 7.0])) == pytest.approx(2.399086, abs=1e-6)
    assert sc.bm_df(np.array([100, 3, 3, 3, 3, 3, 3, 3.0])) == pytest.approx(1.384921, abs=1e-6)


def test_balanced_cr2_equals_cr1_and_df_is_G_minus_1():
    rng = np.random.default_rng(0)
    S = rng.normal(size=(3, 8))
    n_g = np.full(8, 5.0)
    assert np.allclose(sc.v_cr2(S, n_g), sc.v_cr1(S, n_g))
    assert sc.bm_df(n_g) == pytest.approx(7.0)


def test_jackknife_bruteforce():
    rng = np.random.default_rng(1)
    sizes = np.array([4, 1, 7, 3, 5])
    cl = np.repeat(np.arange(5), sizes)
    y = rng.normal(size=cl.size)
    S = np.array([y[cl == g].sum() for g in range(5)])[None, :]
    th = np.array([y[cl != g].mean() for g in range(5)])
    want = 4 / 5 * np.sum((th - th.mean()) ** 2)
    assert sc.v_jackknife(S, sizes.astype(float))[0] == pytest.approx(want, rel=1e-10)


def test_wild_bootstrap_matches_loop():
    rng = np.random.default_rng(2)
    n1, n2 = np.array([3.0, 5, 2, 4]), np.array([6.0, 1, 3])
    y1 = [rng.normal(0.3, 1, int(k)) for k in n1]
    y2 = [rng.normal(0.0, 1, int(k)) for k in n2]
    S1 = np.array([[v.sum() for v in y1]])
    S2 = np.array([[v.sum() for v in y2]])
    W1 = sc.wild_weights(rng, 99, 4, "webb")
    W2 = sc.wild_weights(rng, 99, 3, "webb")
    p = sc.wcr_two_sample_p(S1, n1, S2, n2, W1, W2)[0]
    a, b = np.concatenate(y1), np.concatenate(y2)
    mu0 = np.concatenate([a, b]).mean()

    def tstat(parts1, parts2):
        def m_v(parts):
            yy = np.concatenate(parts)
            m = yy.mean()
            E = np.array([(v - m).sum() for v in parts])
            G = len(parts)
            return m, G / (G - 1) * np.sum(E**2) / yy.size**2
        m1, v1 = m_v(parts1)
        m2, v2 = m_v(parts2)
        return (m1 - m2) / np.sqrt(v1 + v2)

    t0 = tstat(y1, y2)
    tb = [tstat([mu0 + w * (v - mu0) for w, v in zip(W1[i], y1)],
                [mu0 + w * (v - mu0) for w, v in zip(W2[i], y2)]) for i in range(99)]
    assert p == pytest.approx(np.mean(np.abs(tb) >= abs(t0)))


def test_twoway_cgm_reduces_to_sum_minus_cell():
    rng = np.random.default_rng(3)
    D = rng.normal(size=(30, 6))
    m, V, vr, vc, ve = sc.twoway_cgm(D)
    E = D - D.mean()
    n = D.size
    assert vr == pytest.approx(30 / 29 * np.sum(E.sum(1) ** 2) / n**2)
    assert vc == pytest.approx(6 / 5 * np.sum(E.sum(0) ** 2) / n**2)
    assert V == pytest.approx(vr + vc - ve) or V == pytest.approx(max(vr, vc))


def test_twoway_fallback_fires_and_is_flagged():
    # 2 x 2 checkerboard: all row and column sums are zero, so V_rows = V_cols = 0 while V_cells > 0 and
    # V = -V_cells <= 0: the fallback max(V_rows, V_cols) is used (here 0) and flagged.
    D = np.array([[1.0, -1.0], [-1.0, 1.0]])
    m, V, vr, vc, ve, flag = sc.twoway_cgm(D, return_flag=True)
    assert ve > 0 and vr == pytest.approx(0) and vc == pytest.approx(0) and flag and V == pytest.approx(0)
    # a table with a large column effect and small noise: the formula is used, no fallback
    rng = np.random.default_rng(0)
    D2 = rng.normal(0, 0.1, (30, 5)) + np.array([0, 0.5, 1, 1.5, 2])
    _, V2, vr2, vc2, ve2, flag2 = sc.twoway_cgm(D2, return_flag=True)
    assert not flag2 and V2 == pytest.approx(vr2 + vc2 - ve2)


def test_fallback_uses_the_larger_one_way_variance():
    # negative V with non-zero one-way terms: rows have a small effect, the cell variance is large
    rng = np.random.default_rng(3)
    D = rng.normal(0, 1, (4, 3))
    D = D - D.mean(1, keepdims=True) + rng.normal(0, 0.01, (4, 1))  # row means almost equal
    D = D - D.mean(0, keepdims=True) + rng.normal(0, 0.01, (1, 3))  # column means almost equal
    _, V, vr, vc, ve, flag = sc.twoway_cgm(D, return_flag=True)
    assert flag and V == pytest.approx(max(vr, vc)) and V > 0


def test_naive_between_language_sd_is_biased_low_with_shared_problems():
    """Languages share problems, so the per-language sampling errors are positively correlated and subtracting
    the mean per-language sampling variance over-corrects: the naive SD is below the truth, the crossed-ANOVA
    SD is not (up to Monte Carlo error)."""
    rng = np.random.default_rng(11)
    P, L, reps = 250, 11, 400
    b = np.linspace(-0.11, 0.11, L)                     # true language effects (SD about 0.07)
    true_sd = b.std(ddof=1)
    naive, anova = [], []
    for _ in range(reps):
        a = rng.normal(0, 0.6, (P, 1))                 # shared problem effect (row effect)
        D = a + b[None, :] + rng.normal(0, 0.3, (P, L))
        naive.append(sc.naive_between_sd(D))
        anova.append(sc.anova_between_sd(D))
    # the naive estimator subtracts the full per-column variance (incl. the shared problem variance)
    assert np.mean(naive) < 0.9 * true_sd
    assert abs(np.mean(anova) - true_sd) < 0.1 * true_sd


def test_wild_twoway_p_is_uniform_under_null_and_small_under_effect():
    rng = np.random.default_rng(5)
    W = sc.wild_weights(rng, 199, 8, "webb")
    ps = [sc.wild_twoway_p(rng.normal(0, 1, (40, 8)) + rng.normal(0, 0.3, (1, 8)), 0.0, W) for _ in range(60)]
    assert 0.2 < np.mean(ps) < 0.8
    assert sc.wild_twoway_p(rng.normal(1.0, 0.3, (40, 8)), 0.0, W) < 0.05
