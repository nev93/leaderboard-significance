"""S9: re-derive the pipeline's key numbers with the second-implementation reference code and compare.

Exit status is non-zero if any check fails. Writes results/crosscheck.json.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import ALPHA, CONTAMINATED, N_BOOT, SEED, TARGETS  # noqa: E402
from common import BENCH_ORDER, RESULTS  # noqa: E402
from load import average_design, load_snapshot  # noqa: E402

from evalstats import reference as ref  # noqa: E402
from evalstats.calibration import half_of_clusters  # noqa: E402
from evalstats.design import StratifiedDesign, cluster_sample_pairwise  # noqa: E402

N01 = NormalDist()


def ref_pair(benches, j, k, target):
    """(gap, se, p) for models j, k on target, using only reference functions (proportion units)."""
    if target in ("average", "average_cmmlu"):
        gaps, ses2 = [], []
        for b in BENCH_ORDER:
            if target == "average_cmmlu" and b == "mmlu":
                bench = benches[b]
                d = [x - y for x, y in zip(bench.X[j].tolist(), bench.X[k].tolist(), strict=True)]
                g, s = ref.cluster_macro(d, bench.clusters.tolist())
            else:
                g, s, _ = ref_pair(benches, j, k, b)
            gaps.append(g)
            ses2.append(s * s)
        gap = sum(gaps) / 6
        se = math.sqrt(sum(ses2)) / 6
        return gap, se, 2 * (1 - N01.cdf(abs(gap) / se)) if se > 0 else 1.0
    bench = benches[target]
    a, b = bench.X[j].tolist(), bench.X[k].tolist()
    if target == "mmlu":
        d = [x - y for x, y in zip(a, b, strict=True)]
        gap, se = ref.stratified_macro(d, bench.clusters.tolist())
        return gap, se, 2 * (1 - N01.cdf(abs(gap) / se)) if se > 0 else 1.0
    gap = sum(a) / len(a) - sum(b) / len(b)
    se = ref.paired_se(a, b)
    if bench.binary:
        return gap, se, ref.mcnemar_p(a, b)
    return gap, se, float(stats.ttest_rel(a, b).pvalue)


def main() -> int:
    models, benches = load_snapshot()
    name_to_row = {n: i for i, n in enumerate(models.eval_name)}
    checks = {}

    # 0. scores in models.csv vs matrices
    worst = 0.0
    for b in BENCH_ORDER:
        s = benches[b].design().scores() * 100
        worst = max(worst, float(np.max(np.abs(s - models[f"recomputed_{b}"].to_numpy()))))
        worst_pub = float(np.max(np.abs(s - models[f"published_{b}"].to_numpy())))
        checks[f"parity_{b}_max_abs_pts"] = worst_pub
    checks["matrix_vs_models_csv_max_abs_pts"] = worst

    # 1. P1 adjacent pairs
    p1 = pd.read_csv(RESULTS / "p1_adjacent_top.csv")
    dev = {"gap": 0.0, "se": 0.0, "p": 0.0, "sig_flips": 0}
    for _, r in p1.iterrows():
        j, k = name_to_row[r.model_hi], name_to_row[r.model_lo]
        g, s, p = ref_pair(benches, j, k, r.target)
        dev["gap"] = max(dev["gap"], abs(100 * g - r.gap_pts))
        dev["se"] = max(dev["se"], abs(100 * s - r.se_pts))
        dev["p"] = max(dev["p"], abs(p - r.p))
        dev["sig_flips"] += int((p < ALPHA) != bool(r.sig))
    checks["P1_max_abs_dev"] = dev

    # 2. P4 rank sets: same bootstrap draws, reference loops
    p4 = pd.read_csv(RESULTS / "p4_rank_sets.csv")
    T_all = np.flatnonzero(models.in_top.to_numpy() & (models.fullname != CONTAMINATED).to_numpy())
    T = T_all[np.argsort(-models.recomputed_average.to_numpy()[T_all], kind="mergesort")]
    rs_mismatch = 0
    crit_dev = 0.0
    indep = {}
    for i, target in enumerate(TARGETS):
        des = average_design(benches, T) if target == "average" else benches[target].design(T)
        rng = np.random.default_rng(SEED + i)
        s = des.scores()
        _, SE = des.pairwise()
        boot = des.bootstrap_scores(N_BOOT, rng)
        lo, hi, c = ref.max_t_rank_sets(s.tolist(), boot.tolist(), SE.tolist(), ALPHA)
        tab = p4[p4.target == target].set_index("model")
        for pos, j in enumerate(T):
            row = tab.loc[models.eval_name.iloc[j]]
            rs_mismatch += int(row.rank_lower != lo[pos] or row.rank_upper != hi[pos])
        crit_dev = max(
            crit_dev,
            abs(c - json.loads((RESULTS / "results.json").read_text())["P4_rank_sets_top"][target]["critical_value"]),
        )
        # independent resampling procedure (index draws instead of multinomial counts, different stream)
        rng2 = np.random.default_rng(SEED + 777 + i)
        boot2 = np.zeros((N_BOOT, T.size))
        for blk in des.blocks:
            n = blk.X.shape[1]
            idx = rng2.integers(0, n, size=(N_BOOT, n))
            for bstart in range(0, N_BOOT, 200):
                boot2[bstart : bstart + 200] += blk.weight * blk.X[:, idx[bstart : bstart + 200]].mean(axis=2).T
        lo2, hi2, c2 = ref.max_t_rank_sets(s.tolist(), boot2.tolist(), SE.tolist(), ALPHA)
        same = np.mean([(lo[q] == lo2[q]) and (hi[q] == hi2[q]) for q in range(T.size)])
        width_dev = np.mean(np.abs((np.array(hi) - np.array(lo)) - (np.array(hi2) - np.array(lo2))))
        indep[target] = {
            "crit_same_draws": c,
            "crit_independent_draws": c2,
            "share_identical_sets": float(same),
            "mean_abs_width_diff": float(width_dev),
        }
    checks["P4_same_draws_rank_set_mismatches"] = rs_mismatch
    checks["P4_same_draws_crit_abs_dev"] = crit_dev
    checks["P4_independent_bootstrap"] = indep

    # 3. P5 on a random subset of pairs
    R = np.flatnonzero(models.in_random.to_numpy())
    rng = np.random.default_rng(SEED + 5)
    mm = benches["mmlu"]
    X = mm.X[R]
    _, SEs = StratifiedDesign.macro(X, mm.clusters).pairwise()
    _, SEc = cluster_sample_pairwise(X, mm.clusters)
    worst = 0.0
    for _ in range(200):
        j, k = rng.choice(R.size, 2, replace=False)
        d = (X[j] - X[k]).tolist()
        _, s1 = ref.stratified_macro(d, mm.clusters.tolist())
        _, s2 = ref.cluster_macro(d, mm.clusters.tolist())
        worst = max(worst, abs(s1 - SEs[j, k]) / max(s1, 1e-12), abs(s2 - SEc[j, k]) / max(s2, 1e-12))
    checks["P5_max_rel_dev_se"] = worst

    # 4. P6 subject split: replication z for random pairs with reference code
    worst = 0.0
    for sidx in range(3):
        rng = np.random.default_rng(SEED + 1000 + sidx)
        # reproduce the analysis RNG stream: (a) splits consume the generator first
        from evalstats.calibration import half_within_strata, random_half

        for target in BENCH_ORDER:
            bench = benches[target]
            if target == "mmlu":
                half_within_strata(bench.clusters, rng)
            else:
                random_half(bench.X.shape[1], rng)
        mask = half_of_clusters(mm.clusters, rng)
        D1, S1 = cluster_sample_pairwise(X[:, mask], mm.clusters[mask])
        D2, S2 = cluster_sample_pairwise(X[:, ~mask], mm.clusters[~mask])
        pr = np.random.default_rng(sidx)
        for _ in range(100):
            j, k = pr.choice(R.size, 2, replace=False)
            d = X[j] - X[k]
            g1, s1 = ref.cluster_macro(d[mask].tolist(), mm.clusters[mask].tolist())
            g2, s2 = ref.cluster_macro(d[~mask].tolist(), mm.clusters[~mask].tolist())
            zr = (g1 - g2) / math.sqrt(s1**2 + s2**2)
            zf = (D1[j, k] - D2[j, k]) / math.sqrt(S1[j, k] ** 2 + S2[j, k] ** 2)
            worst = max(worst, abs(zr - zf))
    checks["P6_cluster_z_max_abs_dev"] = worst

    # 5. P3 MDE closed form vs bisection
    res = json.loads((RESULTS / "results.json").read_text())
    worst = 0.0
    for e in res["P3_mde"].values():
        if "sigma_d" in e:
            worst = max(worst, abs(100 * ref.mde_by_search(e["sigma_d"], e["n_items"]) - e["mde_pts_formula"]))
    checks["P3_mde_max_abs_dev_pts"] = worst

    passed = {
        "parity": all(checks[f"parity_{b}_max_abs_pts"] <= 0.05 for b in BENCH_ORDER),
        "matrix": checks["matrix_vs_models_csv_max_abs_pts"] < 1e-4,
        "P1": dev["gap"] < 1e-8 and dev["se"] < 1e-8 and dev["p"] < 1e-6 and dev["sig_flips"] == 0,
        "P4_same_draws": rs_mismatch == 0 and crit_dev < 1e-9,
        "P4_independent": all(
            v["share_identical_sets"] >= 0.8
            and abs(v["crit_independent_draws"] - v["crit_same_draws"]) / v["crit_same_draws"] < 0.075
            for v in indep.values()
        ),
        "P5": checks["P5_max_rel_dev_se"] < 1e-8,
        "P6": checks["P6_cluster_z_max_abs_dev"] < 1e-8,
        "P3": checks["P3_mde_max_abs_dev_pts"] < 0.01,
    }
    passed = {k: bool(v) for k, v in passed.items()}
    out = {"checks": checks, "passed": passed, "all_passed": all(passed.values())}
    (RESULTS / "crosscheck.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(passed, indent=1))
    return 0 if out["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
