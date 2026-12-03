import numpy as np
import pytest

from evalstats import reference as ref
from evalstats.calibration import exceedance, half_of_clusters, half_within_strata, random_half, replication_z
from evalstats.design import StratifiedDesign, cluster_sample_pairwise, upper
from evalstats.ranks import count_tiers, rank_confidence_sets, rank_sets_from_boot


def _sim(rng, true_acc, n):
    return (rng.random((len(true_acc), n)) < np.asarray(true_acc)[:, None]).astype(float)


def test_rank_sets_match_reference_loops():
    rng = np.random.default_rng(5)
    X = _sim(rng, [0.8, 0.78, 0.7, 0.69, 0.5, 0.49], 300)
    des = StratifiedDesign.mean(X)
    s = des.scores()
    D, SE = des.pairwise()
    boot = des.bootstrap_scores(300, np.random.default_rng(1))
    rs = rank_sets_from_boot(s, D, SE, boot)
    lo, hi, c = ref.max_t_rank_sets(s.tolist(), boot.tolist(), SE.tolist())
    assert rs.critical_value == pytest.approx(c)
    assert rs.lower.tolist() == lo and rs.upper.tolist() == hi


def test_identical_models_share_all_ranks():
    rng = np.random.default_rng(0)
    row = _sim(rng, [0.6], 500)
    X = np.repeat(row, 4, axis=0)
    rs = rank_confidence_sets(StratifiedDesign.mean(X), n_boot=200)
    assert rs.lower.tolist() == [1, 1, 1, 1] and rs.upper.tolist() == [4, 4, 4, 4]


def test_well_separated_models_get_exact_ranks():
    rng = np.random.default_rng(0)
    X = _sim(rng, [0.9, 0.6, 0.3], 2000)
    rs = rank_confidence_sets(StratifiedDesign.mean(X), n_boot=500)
    assert rs.lower.tolist() == [1, 2, 3] and rs.upper.tolist() == [1, 2, 3]
    assert count_tiers(rs.better, rs.scores) == 3


def test_simultaneous_coverage_is_at_least_nominal():
    true = np.array([0.72, 0.71, 0.70, 0.66, 0.60, 0.59])
    true_rank = np.argsort(np.argsort(-true)) + 1
    rng = np.random.default_rng(42)
    covered = 0
    reps = 150
    for r in range(reps):
        X = _sim(rng, true, 400)
        rs = rank_confidence_sets(StratifiedDesign.mean(X), n_boot=300, seed=r)
        covered += bool(np.all((rs.lower <= true_rank) & (true_rank <= rs.upper)))
    assert covered / reps >= 0.9


def test_replication_z_calibrated_under_random_split():
    rng = np.random.default_rng(3)
    X = _sim(rng, rng.uniform(0.3, 0.8, 12), 1200)
    exc = []
    for _ in range(40):
        h = random_half(X.shape[1], rng)
        D1, S1 = StratifiedDesign.mean(X[:, h]).pairwise()
        D2, S2 = StratifiedDesign.mean(X[:, ~h]).pairwise()
        exc.append(exceedance(replication_z(upper(D1), upper(S1), upper(D2), upper(S2))))
    assert np.mean(exc) == pytest.approx(0.05, abs=0.02)


def test_cluster_split_exposes_stratified_se():
    rng = np.random.default_rng(9)
    m, G, per = 10, 40, 30
    groups = np.repeat(np.arange(G), per)
    ability = rng.normal(0, 0.5, m)
    # model-by-cluster interaction: models have different strengths on different clusters
    inter = rng.normal(0, 0.6, (m, G))
    logits = ability[:, None] + np.repeat(inter, per, axis=1)
    X = (rng.random((m, G * per)) < 1 / (1 + np.exp(-logits))).astype(float)
    strat, clus = [], []
    for _ in range(40):
        h = half_of_clusters(groups, rng)
        for _name, fn, store in (
            ("strat", lambda Y, g: StratifiedDesign.macro(Y, g).pairwise(), strat),
            ("clus", cluster_sample_pairwise, clus),
        ):
            D1, S1 = fn(X[:, h], groups[h])
            D2, S2 = fn(X[:, ~h], groups[~h])
            store.append(exceedance(replication_z(upper(D1), upper(S1), upper(D2), upper(S2))))
    assert np.mean(strat) > 0.25
    assert np.mean(clus) == pytest.approx(0.05, abs=0.04)


def test_split_helpers():
    rng = np.random.default_rng(0)
    assert random_half(11, rng).sum() == 5
    strata = np.repeat([0, 1, 2], [4, 6, 9])
    h = half_within_strata(strata, rng)
    assert [int(h[strata == g].sum()) for g in range(3)] == [2, 3, 4]
    c = half_of_clusters(strata, rng)
    assert set(np.unique(strata[c]).tolist()) | set(np.unique(strata[~c]).tolist()) == {0, 1, 2}
    assert not set(np.unique(strata[c])) & set(np.unique(strata[~c]))
