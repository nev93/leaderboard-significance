"""case-studies/ple/ple_significance.py: estimators against brute force / scipy, and the committed data against published numbers."""

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

PLE = Path(__file__).resolve().parents[1] / "case-studies" / "ple"
sys.path.insert(0, str(PLE))
import ple_significance as ps  # noqa: E402


def test_paired_matches_scipy_and_cr2_equals_t():
    rng = np.random.default_rng(1)
    d = rng.normal(0.05, 0.2, 29)
    r = ps.paired(d, rng, full=False, loco=False)
    ref = stats.ttest_1samp(d, 0.0)
    assert r["t"] == pytest.approx(ref.statistic) and r["p_t"] == pytest.approx(ref.pvalue)
    # one cluster-level difference per task: CR2 with Bell-McCaffrey df is the paired t with G-1 df
    assert r["se_cr2"] == pytest.approx(r["se"], rel=1e-9) and r["df_bm"] == pytest.approx(28.0, abs=1e-6)


def test_signflip_matches_exact_enumeration():
    rng = np.random.default_rng(2)
    d = rng.normal(0.1, 0.2, 10)
    obs = abs(d.sum())
    exact = np.mean([abs((np.array(s) * d).sum()) >= obs - 1e-12 for s in product([-1, 1], repeat=10)])
    assert ps.signflip_p(d, rng, B=200_000) == pytest.approx(exact, abs=0.004)


def test_wild_and_t_calibration_under_null():
    rng = np.random.default_rng(3)
    rej_t = rej_w = 0
    R = 600
    for _ in range(R):
        d = rng.standard_t(5, 29) * 0.15
        rej_t += stats.ttest_1samp(d, 0).pvalue < 0.05
        rej_w += ps.wild_p(d, rng, B=399) < 0.05
    assert 0.02 < rej_t / R < 0.085 and 0.02 < rej_w / R < 0.085


def test_loco_matches_manual():
    rng = np.random.default_rng(4)
    d = rng.normal(0.08, 0.2, 29)
    r = ps.paired(d, rng, full=False)
    gaps = [np.delete(d, i).mean() for i in range(29)]
    assert r["loco"]["gap_min"] == pytest.approx(min(gaps)) and r["loco"]["gap_max"] == pytest.approx(max(gaps))
    ps_ = [stats.ttest_1samp(np.delete(d, i), 0).pvalue for i in range(29)]
    assert r["loco"]["p_max"] == pytest.approx(max(ps_)) and r["loco"]["frac_p_lt_05"] == pytest.approx(
        np.mean(np.array(ps_) < 0.05)
    )


def test_holm_known_values():
    assert ps.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert ps.holm([0.5]) == pytest.approx([0.5])


def test_twoway_ss_hand_example():
    Y = np.array([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0], [3.0, 4.0, 7.0]])
    r = ps.twoway_ss(Y)
    assert r["ss_model"] + r["ss_harness"] + r["ss_resid"] == pytest.approx(r["ss_total"])
    # additive part only: no interaction
    A = np.add.outer([0.0, 1.0, 2.0], [0.0, 5.0, 9.0])
    assert ps.twoway_ss(A)["ss_resid"] == pytest.approx(0.0, abs=1e-12)


def test_committed_data_reproduce_published_means():
    tasks, att = ps.load_tasks()
    assert len(tasks) == 29
    pub = {
        ("Hy4", "terminus-2"): 0.349,
        ("Hy4-flash", "terminus-2"): 0.172,
        ("GLM-5.3", "terminus-2"): 0.266,
        ("Inkling-2-Small", "terminus-2"): 0.231,
        ("Inkling-2-Mini", "terminus-2"): 0.157,
        ("GLM-5.3-Flash", "terminus-2"): 0.273,
        ("Inkling-2-Small", "codex"): 0.278,
        ("Inkling-2-Mini", "codex"): 0.212,
        ("GLM-5.3-Flash", "codex"): 0.152,
    }
    for run, v in pub.items():
        assert att[run].shape == (29, 3) and att[run].mean() == pytest.approx(v, abs=0.0006)
        for t in ps.ZERO_TASKS:
            assert np.all(att[run][tasks.index(t)] == 0)


def test_grid_cells():
    rows = ps.load_grid()
    cell = {(r["set"], r["domain"], r["model"], r["harness"]): float(r["score"]) for r in rows}
    assert cell[("dev", "overall", "Gemini 4 Neon", "hermes")] == 0.599
    assert cell[("test", "overall", "DeepSeek-V4.1-Flash", "codex")] == 0.041
    assert cell[("test", "overall", "DeepSeek-V4.1-Flash", "opencode")] == 0.225
    full, harn, Y, _, _ = ps.grid_matrix(rows, "test")
    assert len(full) == 21 and Y.shape == (21, 7)
