"""mgsm_real.analyse_pair on a synthetic table: two-way SE equals smallcluster.twoway_cgm; counts are consistent."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "independent"))
import mgsm_real as mr  # noqa: E402
import smallcluster as sc  # noqa: E402


def test_analyse_pair_synthetic():
    rng = np.random.default_rng(5)
    P, L = 250, 6
    u = rng.normal(0, 1, (P, 1))
    A = (rng.random((P, L)) < 1 / (1 + np.exp(-(1 + u + 0.3)))).astype(float)
    B = (rng.random((P, L)) < 1 / (1 + np.exp(-(1 + u)))).astype(float)
    r = mr.analyse_pair(A, B, [f"l{j}" for j in range(L)])
    _, V, *_ = sc.twoway_cgm((A - B)[None])
    assert r["estimators"]["two_way_t"]["se_pts"] == pytest.approx(100 * np.sqrt(V[0]))
    assert r["gap_pts"] == pytest.approx(100 * (A - B).mean())
    assert len(r["per_language"]) == L
    assert r["n_languages_abs_gap_le_5_problems"] == sum(p["abs_gap_problems"] <= 5 for p in r["per_language"])
    for p in r["per_language"]:
        assert p["problems_a_only"] - p["problems_b_only"] == pytest.approx(p["gap_pts"] * P / 100)
