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


def twoway_cgm(D):
    """Two-way (rows x columns) Cameron-Gelbach-Miller variance of the grand mean of a full P x L table.

    V = V_rows + V_cols - V_cells, each a CR1-type sandwich with its own G/(G-1) factor; returns
    (mean, V, V_rows, V_cols, V_cells). If V <= 0 it falls back to max(V_rows, V_cols).
    """
    P, L = D.shape[-2:]
    n = P * L
    m = D.mean((-2, -1))
    E = D - m[..., None, None]
    vr = P / (P - 1) * np.sum(E.sum(-1) ** 2, -1) / n**2
    vc = L / (L - 1) * np.sum(E.sum(-2) ** 2, -1) / n**2
    ve = n / (n - 1) * np.sum(E**2, (-2, -1)) / n**2
    V = vr + vc - ve
    V = np.where(V > 0, V, np.maximum(vr, vc))
    return m, V, vr, vc, ve
