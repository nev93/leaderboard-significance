"""Cluster-robust variances of a mean (intercept-only model) and a restricted wild cluster bootstrap.

All functions take per-cluster sums, so they are vectorised over many pairs at once.
S: (..., G) per-cluster sums of the outcome; n_g: (G,) cluster sizes.
Closed forms (intercept-only, X = 1, H = 11'/n, so H_gg = (n_g/n) J):
  CR1 = G/(G-1) * sum_g E_g^2 / n^2
  CR2 = sum_g E_g^2 / (1 - p_g) / n^2           ((I - H_gg)^(-1/2) acts on 1_g as (1 - p_g)^(-1/2))
  CR3 = sum_g E_g^2 / (1 - p_g)^2 / n^2         ((I - H_gg)^(-1))
with E_g the cluster sum of residuals and p_g = n_g / n. tests/test_smallcluster_bruteforce.py checks
each against the explicit matrix formula.
"""
import numpy as np


def residual_sums(S, n_g):
    n = n_g.sum()
    mean = S.sum(-1) / n
    return mean, S - mean[..., None] * n_g


def v_cr1(S, n_g):
    G, n = n_g.size, n_g.sum()
    _, E = residual_sums(S, n_g)
    return G / (G - 1) * np.sum(E**2, -1) / n**2


def v_cr2(S, n_g):
    n = n_g.sum()
    _, E = residual_sums(S, n_g)
    return np.sum(E**2 / (1 - n_g / n), -1) / n**2


def v_cr3(S, n_g):
    n = n_g.sum()
    _, E = residual_sums(S, n_g)
    return np.sum(E**2 / (1 - n_g / n) ** 2, -1) / n**2


def v_jackknife(S, n_g):
    """Leave-one-cluster-out jackknife variance of the pooled mean."""
    G, n = n_g.size, n_g.sum()
    theta = (S.sum(-1)[..., None] - S) / (n - n_g)
    return (G - 1) / G * np.sum((theta - theta.mean(-1, keepdims=True)) ** 2, -1)


def bm_df(n_g):
    """Bell-McCaffrey df for CR2, intercept-only, iid working model."""
    n = n_g.sum()
    cg = 1 / (n * np.sqrt(1 - n_g / n))
    u = n_g * cg
    K = np.diag(n_g * cg**2) - np.outer(u, u) / n
    lam = np.linalg.eigvalsh(K)
    return lam.sum() ** 2 / np.sum(lam**2)


def wild_weights(rng, B, G, kind):
    if kind == "rademacher":
        return rng.choice([-1.0, 1.0], size=(B, G))
    if kind == "webb":
        vals = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])
        return vals[rng.integers(0, 6, size=(B, G))]
    raise ValueError(kind)


def wcr_two_sample_p(S1, n1, S2, n2, W1, W2):
    """Restricted (null-imposed) wild cluster bootstrap-t p-value for H0: mean_1 = mean_2.

    S1: (P, G1), S2: (P, G2) per-cluster sums for P pairs; W1: (B, G1), W2: (B, G2) weights.
    The statistic is (m1 - m2) / sqrt(CR1_1 + CR1_2). Under H0 both halves have the pooled mean mu0;
    restricted residual sums R_g = S_g - n_g mu0 are multiplied by w_g. Returns (P,) p-values.
    """
    N1, N2 = n1.sum(), n2.sum()
    G1, G2 = n1.size, n2.size
    mu0 = (S1.sum(1) + S2.sum(1)) / (N1 + N2)
    t_obs = (S1.sum(1) / N1 - S2.sum(1) / N2) / np.sqrt(v_cr1(S1, n1) + v_cr1(S2, n2))

    def boot(S, n_g, W, N, G):
        R = S - mu0[:, None] * n_g
        delta = (R @ W.T) / N                      # (P, B): m* - mu0
        sq = (R**2) @ (W**2).T                     # sum w^2 R^2
        cross = (R * n_g) @ W.T                    # sum w n R
        ssq = sq - 2 * delta * cross + delta**2 * np.sum(n_g**2)
        return delta, G / (G - 1) * ssq / N**2

    d1, v1 = boot(S1, n1, W1, N1, G1)
    d2, v2 = boot(S2, n2, W2, N2, G2)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_b = (d1 - d2) / np.sqrt(v1 + v2)
    t_b = np.nan_to_num(t_b, nan=0.0)
    with np.errstate(invalid="ignore"):
        p = np.mean(np.abs(t_b) >= np.abs(t_obs)[:, None], 1)
    return np.where(np.isfinite(t_obs), p, 1.0)


def twoway_cgm(D, return_flag=False):
    """Two-way (rows x columns) Cameron-Gelbach-Miller variance of the grand mean of a full P x L table.

    V = V_rows + V_cols - V_cells, each a CR1-type sandwich with its own G/(G-1) factor; returns
    (mean, V, V_rows, V_cols, V_cells).

    Fallback (documented; tested in tests/test_smallcluster_bruteforce.py): V can be <= 0 because the
    subtracted cell term is not guaranteed to be smaller than the sum of the other two. CGM software repairs a
    non-positive-semidefinite matrix by zeroing negative eigenvalues; for a scalar that would be V = 0, which
    gives a zero-width interval. Here V is instead replaced by max(V_rows, V_cols), a one-way variance that is
    never zero unless both one-way variances are. This is conservative relative to CGM's repair, not equal to
    it. With return_flag=True a sixth element, a boolean array that is True where the fallback was used, is
    returned so callers can count how often it fires.
    """
    P, L = D.shape[-2:]
    n = P * L
    m = D.mean((-2, -1))
    E = D - m[..., None, None]
    vr = P / (P - 1) * np.sum(E.sum(-1) ** 2, -1) / n**2
    vc = L / (L - 1) * np.sum(E.sum(-2) ** 2, -1) / n**2
    ve = n / (n - 1) * np.sum(E**2, (-2, -1)) / n**2
    V = vr + vc - ve
    fell_back = ~(V > 0)
    V = np.where(fell_back, np.maximum(vr, vc), V)
    return (m, V, vr, vc, ve, fell_back) if return_flag else (m, V, vr, vc, ve)


def anova_between_sd(D):
    """Exploratory: SD (same units as D) of the true column (language) effects in a P x L table, from the
    crossed ANOVA component (MS_col - MS_resid) / P, floored at 0. Unlike subtracting the mean per-column
    sampling variance, it removes the row (problem) effects before estimating the residual variance, so it does
    not over-correct when column errors share the rows."""
    P, L = D.shape[-2:]
    col = D.mean(-2)
    row = D.mean(-1)
    m = D.mean((-2, -1))
    res = D - row[..., :, None] - col[..., None, :] + m[..., None, None]
    ms_col = P * np.sum((col - m[..., None]) ** 2, -1) / (L - 1)
    ms_res = np.sum(res**2, (-2, -1)) / ((P - 1) * (L - 1))
    return np.sqrt(np.maximum((ms_col - ms_res) / P, 0))


def naive_between_sd(D):
    """The estimator of mgsm_real.analyse_pair: observed variance of column means minus the mean per-column
    sampling variance (rows treated as independent within a column), floored at 0."""
    P, L = D.shape[-2:]
    col = D.mean(-2)
    se2 = D.var(-2, ddof=1) / P
    return np.sqrt(np.maximum(col.var(-1, ddof=1) - se2.mean(-1), 0))


def wild_twoway_p(D, m0, W):
    """Restricted wild cluster bootstrap-t for H0: grand mean = m0 along the column (language) dimension, with
    the three-term two-way variance (MacKinnon, Nielsen & Webb 2021). W: (B, L) weights. Returns the p-value."""
    P, L = D.shape
    u = D - m0
    _, V, *_ = twoway_cgm(D)
    t_obs = (D.mean() - m0) / np.sqrt(V)
    Db = u[None, :, :] * W[:, None, :]
    _, Vb, *_ = twoway_cgm(Db)
    tb = Db.mean((1, 2)) / np.sqrt(Vb)
    return float(np.mean(np.abs(tb) >= abs(t_obs)))
