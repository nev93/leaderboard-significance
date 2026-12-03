"""Independent re-implementation of the core statistics (written from PREREG.md section 2-3 only).

Written 3 Dec 2026 (late evening, Europe/Warsaw) by a separate AI agent session that had not read
src/evalstats/ or pipeline/ statistics code. Compares against the committed results/ files.
Run: python independent/core_check.py  (about 1-2 min)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from snapshot_io import BENCHES, CONTAMINATED, load, score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "independent_core_check.json"


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return float(min(1.0, 2 * stats.binom.cdf(k, n, 0.5)))


def se_bench(data, b, i, j):
    """SE (proportion units) of the score gap between models i and j, pre-registered primary method."""
    X = data[b]["X"]
    d = X[i] - X[j]
    if b != "mmlu":
        return d.std(ddof=1) / np.sqrt(d.size)
    c = data[b]["clusters"]
    groups = np.unique(c)
    G = groups.size
    v = 0.0
    for g in groups:
        dg = d[c == g]
        v += dg.var(ddof=1) / dg.size
    return np.sqrt(v) / G


def se_mmlu_cluster(data, i, j):
    X, c = data["mmlu"]["X"], data["mmlu"]["clusters"]
    d = X[i] - X[j]
    m = np.array([d[c == g].mean() for g in np.unique(c)])
    return m.std(ddof=1) / np.sqrt(m.size), m.size


def main():
    meta, data = load()
    res = {}
    # 1. McNemar on Kotawala table counts
    k = pd.read_csv(ROOT / "results" / "replication_kotawala_pairs.csv")
    mine = np.array([mcnemar_exact(int(b), int(c)) for b, c in zip(k.n_12, k.n_21)])
    res["kotawala_exact_p_max_abs_diff"] = float(np.max(np.abs(mine - k.p_exact.to_numpy())))
    # 2. Top set and adjacent census on the Average
    T = np.flatnonzero(meta.in_top.to_numpy() & (meta.fullname != CONTAMINATED).to_numpy())
    avg = np.mean([score(data, b, T) for b in BENCHES], axis=0)
    T = T[np.argsort(-avg, kind="mergesort")]
    avg = np.sort(avg)[::-1]
    rows = []
    for r in range(T.size - 1):
        i, j = T[r], T[r + 1]
        se = np.sqrt(sum(se_bench(data, b, i, j) ** 2 for b in BENCHES) / 36)
        gap = avg[r] - avg[r + 1]
        p = 2 * stats.norm.sf(abs(gap) / se) if se > 0 else 1.0
        rows.append((gap * 100, se * 100, p))
    rows = np.array(rows)
    ref = pd.read_csv(ROOT / "results" / "p1_adjacent_top.csv")
    ref = ref[ref.target == "average"]
    res["n_top"] = int(T.size)
    res["adjacent_supported_unadjusted"] = int((rows[:, 2] < 0.05).sum())
    res["adjacent_gap_max_abs_diff_pts"] = float(np.max(np.abs(rows[:, 0] - ref.gap_pts.to_numpy())))
    res["adjacent_se_max_abs_diff_pts"] = float(np.max(np.abs(rows[:, 1] - ref.se_pts.to_numpy())))
    res["median_gap_pts"] = float(np.median(rows[:, 0]))
    res["median_se_pts"] = float(np.median(rows[:, 1]))
    # 3. Rank sets on the Average: max-|t| bootstrap, items resampled within benchmark (and MMLU subject)
    rng = np.random.default_rng(777)  # deliberately not the pipeline seed
    B = 2000
    m = T.size
    iu = np.triu_indices(m, 1)
    D = (avg[:, None] - avg[None, :])[iu]
    SE = np.zeros(len(iu[0]))
    for a, (i, j) in enumerate(zip(T[iu[0]], T[iu[1]])):
        SE[a] = np.sqrt(sum(se_bench(data, b, i, j) ** 2 for b in BENCHES) / 36)
    boot = np.zeros((B, m))
    for b in BENCHES:
        X = data[b]["X"][T]
        if b == "mmlu":
            c = data[b]["clusters"]
            groups = np.unique(c)
            acc = np.zeros((B, m))
            for g in groups:
                Xg = X[:, c == g]
                w = rng.multinomial(Xg.shape[1], np.full(Xg.shape[1], 1 / Xg.shape[1]), size=B)
                acc += (w @ Xg.T) / Xg.shape[1]
            boot += acc / groups.size / 6
        else:
            n = X.shape[1]
            w = rng.multinomial(n, np.full(n, 1 / n), size=B)
            boot += (w @ X.T) / n / 6
    Db = (boot[:, :, None] - boot[:, None, :])[:, iu[0], iu[1]]
    ok = SE > 0
    tmax = np.max(np.abs(Db[:, ok] - D[ok]) / SE[ok], axis=1)
    crit = float(np.quantile(tmax, 0.95))
    sig = np.zeros((m, m), dtype=bool)
    s = ok & (np.abs(D) > crit * np.where(ok, SE, 1))
    sig[iu[0][s], iu[1][s]] = True  # row model significantly above column model (D>0 by ordering)
    lower = 1 + sig.sum(0)
    res["rank_sets_critical_value"] = crit
    res["could_be_first"] = int((lower == 1).sum())
    p4 = pd.read_csv(ROOT / "results" / "p4_rank_sets.csv")
    res["could_be_first_pipeline"] = int(((p4.target == "average") & (p4.rank_lower == 1)).sum())
    # 4. P5: MMLU stratified vs cluster on the random sample
    R = np.flatnonzero(meta.in_random.to_numpy())
    X, c = data["mmlu"]["X"][R], data["mmlu"]["clusters"]
    groups = np.unique(c)
    G = groups.size
    means = np.stack([X[:, c == g].mean(1) for g in groups], 1)  # models x G
    vars_ = []
    iu = np.triu_indices(R.size, 1)
    Dm = means[iu[0]] - means[iu[1]]  # pairs x G
    for gi, g in enumerate(groups):
        Xg = X[:, c == g]
        ng = Xg.shape[1]
        # within-subject variance of paired differences, for all pairs: E[d^2]-mean^2 with ddof=1
        s1 = Xg @ Xg.T
        diag = np.diag(s1)
        ssq = diag[iu[0]] + diag[iu[1]] - 2 * s1[iu]
        mean = Dm[:, gi]
        vars_.append((ssq - ng * mean**2) / (ng - 1) / ng)
    se_strat = np.sqrt(np.sum(vars_, axis=0)) / G
    dmac = Dm.mean(1)
    se_clu = Dm.std(1, ddof=1) / np.sqrt(G)
    with np.errstate(divide="ignore", invalid="ignore"):
        p_s = 2 * stats.norm.sf(np.abs(dmac) / se_strat)
        p_c = 2 * stats.t.sf(np.abs(dmac) / se_clu, G - 1)
    p_s = np.nan_to_num(p_s, nan=1.0)
    p_c = np.nan_to_num(p_c, nan=1.0)
    res["P5_n_pairs"] = int(dmac.size)
    res["P5_se_ratio_median"] = float(np.nanmedian(se_clu / se_strat))
    res["P5_share_sig_stratified"] = float((p_s < 0.05).mean())
    res["P5_share_sig_cluster"] = float((p_c < 0.05).mean())
    res["P5_share_sig_stratified_not_cluster"] = float(((p_s < 0.05) & (p_c >= 0.05)).mean())
    pipe = json.load(open(ROOT / "results" / "results.json"))
    res["P5_pipeline"] = {k: pipe["P5_mmlu_clustering"][k] for k in
                          ("se_ratio_median", "share_sig_stratified", "share_sig_cluster",
                           "share_sig_stratified_not_cluster")}
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
