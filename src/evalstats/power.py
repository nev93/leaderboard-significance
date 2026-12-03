"""Minimum detectable effects and power for paired comparisons."""

from __future__ import annotations

import numpy as np
from scipy import stats


def mde(sigma_d: float, n: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest true mean paired difference detected with the given power by a two-sided z-test.

    ``MDE = (z_{1-alpha/2} + z_{power}) * sigma_d / sqrt(n)``, with ``sigma_d`` the SD of per-item differences.
    """
    return float((stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)) * sigma_d / np.sqrt(n))


def n_required(delta: float, sigma_d: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Items needed to detect a true paired difference ``delta`` (same units as ``sigma_d``)."""
    if delta == 0:
        raise ValueError("delta must be non-zero")
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return int(np.ceil((z * sigma_d / abs(delta)) ** 2))


def sigma_d_binary(p_ab: float, p_ba: float) -> float:
    """SD of the per-item difference of two binary scores with discordance probabilities p_ab, p_ba."""
    delta = p_ab - p_ba
    return float(np.sqrt(p_ab + p_ba - delta**2))


def simulate_power_mcnemar(
    n: int, p_ab: float, p_ba: float, alpha: float = 0.05, n_sims: int = 10_000, seed: int = 0
) -> float:
    """Monte Carlo power of the exact McNemar test for n items with discordance probabilities p_ab, p_ba."""
    rng = np.random.default_rng(seed)
    cells = rng.multinomial(n, [p_ab, p_ba, 1 - p_ab - p_ba], size=n_sims)
    b, c = cells[:, 0], cells[:, 1]
    k = b + c
    p = np.where(k == 0, 1.0, np.minimum(1.0, 2 * stats.binom.cdf(np.minimum(b, c), np.maximum(k, 1), 0.5)))
    return float(np.mean(p < alpha))


def simulate_power_z(
    n: int, delta: float, sigma_d: float, alpha: float = 0.05, n_sims: int = 10_000, seed: int = 0
) -> float:
    """Monte Carlo power of the two-sided z-test with Gaussian per-item differences."""
    rng = np.random.default_rng(seed)
    d = rng.normal(delta, sigma_d, size=(n_sims, n))
    z = d.mean(axis=1) / (d.std(axis=1, ddof=1) / np.sqrt(n))
    return float(np.mean(np.abs(z) > stats.norm.ppf(1 - alpha / 2)))
