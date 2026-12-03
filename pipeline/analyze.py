"""S5: the pre-registered analyses P1-P7 (PREREG.md section 3) on the frozen snapshot.

Writes results/results.json and per-analysis CSV tables. Deterministic given the snapshot and seeds.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BENCH_ORDER, RESULTS, SEED  # noqa: E402
from load import average_design, load_snapshot  # noqa: E402

from evalstats import power  # noqa: E402
from evalstats.calibration import (  # noqa: E402
    exceedance,
    half_of_clusters,
    half_within_strata,
    random_half,
    replication_z,
)
from evalstats.design import (  # noqa: E402
    StratifiedDesign,
    cluster_sample_pairwise,
    cr1_pairwise,
    cr3_pairwise,
    iid_pairwise,
    mcnemar_pairwise,
    t_pvalues,
    upper,
    z_pvalues,
)
from evalstats.multiple import benjamini_hochberg  # noqa: E402
from evalstats.ranks import count_tiers, rank_confidence_sets  # noqa: E402

ALPHA = 0.05
N_BOOT = 2000
N_PER_DECILE = 44
N_SPLITS = 100
GAP_BINS = [0, 0.5, 1, 2, 3, 5, np.inf]
GAP_LABELS = ["[0,0.5)", "[0.5,1)", "[1,2)", "[2,3)", "[3,5)", ">=5"]
TARGETS = BENCH_ORDER + ["average"]
CT = "average_cmmlu"  # Average with the cluster (subjects-as-sample) SE for the MMLU component (PREREG section 2)
TARGETS_C = TARGETS + [CT]
CONTAMINATED = "Contamination/contaminated_proof_7b_v1.0_safetensor"


def pairwise_tests(benches, rows, target: str, mmlu_mode: str = "stratified"):
    """(D, SE, P) for all pairs of `rows` on `target`, in proportion units, using the pre-registered test."""
    if target == CT:
        target, mmlu_mode = "average", "cluster"
    if target == "average":
        des = average_design(benches, rows)
        D, SE = des.pairwise()
        if mmlu_mode == "cluster":
            V = np.zeros_like(SE)
            for b in BENCH_ORDER:
                if b == "mmlu":
                    _, s = cluster_sample_pairwise(benches[b].X[rows], benches[b].clusters)
                else:
                    _, s = benches[b].design(rows).pairwise()
                V += s**2 / 36
            SE = np.sqrt(V)
        return D, SE, z_pvalues(D, SE)
    bench = benches[target]
    X = bench.X[rows]
    if target == "mmlu":
        if mmlu_mode == "cluster":
            D, SE = cluster_sample_pairwise(X, bench.clusters)
            G = np.unique(bench.clusters).size
            return D, SE, t_pvalues(D, SE, G - 1)
        D, SE = bench.design(rows).pairwise()
        return D, SE, z_pvalues(D, SE)
    D, SE = iid_pairwise(X)
    if bench.binary:
        P, _, _ = mcnemar_pairwise(X)
    else:
        P = t_pvalues(D, SE, X.shape[1] - 1)
    return D, SE, P


def target_scores(benches, rows, target):
    if target in ("average", CT):
        return average_design(benches, rows).scores()
    return benches[target].design(rows).scores()


def p1_adjacent(models, benches, T, out, tag="P1_adjacent_top", fname="p1_adjacent_top"):
    rows_out = []
    summary = {}
    for target in TARGETS_C:
        s = target_scores(benches, T, target)
        D, SE, P = pairwise_tests(benches, T, target)
        order = np.argsort(-s, kind="mergesort")
        j, k = order[:-1], order[1:]
        p = P[j, k]
        bh = benjamini_hochberg(p, ALPHA)
        for r in range(j.size):
            rows_out.append(
                {
                    "target": target,
                    "rank": r + 1,
                    "model_hi": models.eval_name.iloc[T[j[r]]],
                    "model_lo": models.eval_name.iloc[T[k[r]]],
                    "frame_rank_hi": int(models.frame_rank.iloc[T[j[r]]]),
                    "frame_rank_lo": int(models.frame_rank.iloc[T[k[r]]]),
                    "gap_pts": 100 * D[j[r], k[r]],
                    "se_pts": 100 * SE[j[r], k[r]],
                    "p": p[r],
                    "sig": bool(p[r] < ALPHA),
                    "sig_bh": bool(bh[r]),
                }
            )
        summary[target] = {
            "n_pairs": int(j.size),
            "n_sig": int(np.sum(p < ALPHA)),
            "n_sig_bh": int(bh.sum()),
            "median_gap_pts": float(np.median(100 * D[j, k])),
            "median_se_pts": float(np.median(100 * SE[j, k])),
        }
    pd.DataFrame(rows_out).to_csv(RESULTS / f"{fname}.csv", index=False, float_format="%.10g")
    out[tag] = summary


def p2_resolution(models, benches, R, out):
    rows_out = []
    summary = {}
    fine = np.arange(0, 10.25, 0.25)
    # inverse-survival weights: each model counts 1/(share of its decile's 44 drawn models that survived)
    dec = models.decile.to_numpy()[R]
    cnt = {int(d): int(np.sum(dec == d)) for d in np.unique(dec)}
    w = np.array([1.0 / (np.sum(dec == d) / N_PER_DECILE) for d in dec])
    W = upper(w[:, None] * w[None, :])
    out["sample_survivors_per_decile"] = {"n_drawn_per_decile": N_PER_DECILE, "n_survived": cnt}
    for target in TARGETS_C:
        D, SE, P = pairwise_tests(benches, R, target)
        gap = np.abs(upper(D)) * 100
        sig = upper(P) < ALPHA
        b = np.digitize(gap, GAP_BINS) - 1
        per_bin = {}
        for i, lab in enumerate(GAP_LABELS):
            m = b == i
            per_bin[lab] = {
                "n_pairs": int(m.sum()),
                "share_sig": float(sig[m].mean()) if m.any() else None,
                "share_sig_weighted": float((W[m] * sig[m]).sum() / W[m].sum()) if m.any() else None,
            }
            rows_out.append(
                {
                    "target": target,
                    "gap_bin": lab,
                    "n_pairs": int(m.sum()),
                    "share_sig": float(sig[m].mean()) if m.any() else np.nan,
                }
            )
        # smallest gap (0.25-pt bins) from which every bin has share_sig >= threshold
        shares = []
        for lo in fine:
            m = (gap >= lo) & (gap < lo + 0.25)
            shares.append(sig[m].mean() if m.sum() >= 20 else np.nan)
        shares = np.array(shares)

        def first_stable(th, shares=shares):
            for i in range(len(fine)):
                tail = shares[i:]
                tail = tail[~np.isnan(tail)]
                if tail.size and np.all(tail >= th):
                    return float(fine[i])
            return None

        summary[target] = {
            "n_pairs": int(gap.size),
            "share_sig_all_pairs": float(sig.mean()),
            "bins": per_bin,
            "gap_pts_for_50pct_sig": first_stable(0.5),
            "gap_pts_for_80pct_sig": first_stable(0.8),
            "share_pairs_gap_below_1pt": float(np.mean(gap < 1)),
            "share_sig_all_pairs_weighted": float((W * sig).sum() / W.sum()),
            "share_pairs_gap_below_1pt_weighted": float((W * (gap < 1)).sum() / W.sum()),
        }
        if target == "gsm8k":
            sc = target_scores(benches, R, "gsm8k")
            both_floor = upper((sc[:, None] < 0.01) & (sc[None, :] < 0.01))
            summary[target]["n_pairs_both_models_below_1pct"] = int(both_floor.sum())
            summary[target]["share_sig_excluding_both_at_floor"] = float(sig[~both_floor].mean())
            summary[target]["bins_excluding_both_at_floor"] = {
                lab: {
                    "n_pairs": int((b[~both_floor] == i).sum()),
                    "share_sig": float(sig[~both_floor][b[~both_floor] == i].mean())
                    if (b[~both_floor] == i).any()
                    else None,
                }
                for i, lab in enumerate(GAP_LABELS)
            }
    pd.DataFrame(rows_out).to_csv(RESULTS / "p2_resolution_curve.csv", index=False, float_format="%.10g")
    out["P2_resolution_random"] = summary


def p3_mde(benches, T, out, tag="P3_mde"):
    res = {}
    for target in TARGETS_C:
        s = target_scores(benches, T, target)
        D, SE, _ = pairwise_tests(benches, T, target)
        order = np.argsort(-s, kind="mergesort")
        se_adj = SE[order[:-1], order[1:]]
        med_se = float(np.median(se_adj))
        z = stats.norm.ppf(1 - ALPHA / 2) + stats.norm.ppf(0.8)
        mde_pts = 100 * z * med_se
        n_items = benches[target].X.shape[1] if target in BENCH_ORDER else None
        entry = {"median_adjacent_se_pts": 100 * med_se, "mde_pts": mde_pts}
        if n_items is not None:
            sigma_d = med_se * np.sqrt(n_items)
            entry["n_items"] = int(n_items)
            entry["sigma_d"] = float(sigma_d)
            entry["mde_pts_formula"] = 100 * power.mde(sigma_d, n_items)
            entry["items_for_1pt_gap"] = int(power.n_required(0.01, sigma_d))
            if benches[target].binary:
                X = benches[target].X[T]
                _, n_ab, n_ba = mcnemar_pairwise(X)
                disc = np.median((n_ab + n_ba)[order[:-1], order[1:]] / n_items)
                delta = power.mde(np.sqrt(disc), n_items)
                entry["median_adjacent_discordance"] = float(disc)
                pa, pb = (disc + delta) / 2, (disc - delta) / 2
                entry["mc_power_mcnemar_at_mde"] = power.simulate_power_mcnemar(
                    n_items, pa, pb, n_sims=10_000, seed=SEED
                )
            else:
                entry["mc_power_z_at_mde"] = power.simulate_power_z(
                    n_items, power.mde(sigma_d, n_items), sigma_d, n_sims=10_000, seed=SEED
                )
        res[target] = entry
    out[tag] = res


def p4_ranks(models, benches, T, out, tag="P4_rank_sets_top", fname="p4_rank_sets"):
    res = {}
    tables = []
    for i, target in enumerate(TARGETS):
        des = average_design(benches, T) if target == "average" else benches[target].design(T)
        rs = rank_confidence_sets(des, n_boot=N_BOOT, alpha=ALPHA, seed=SEED + i)
        order = np.argsort(-rs.scores, kind="mergesort")
        for pos, j in enumerate(order):
            tables.append(
                {
                    "target": target,
                    "point_rank": pos + 1,
                    "model": models.eval_name.iloc[T[j]],
                    "score_pts": 100 * rs.scores[j],
                    "rank_lower": int(rs.lower[j]),
                    "rank_upper": int(rs.upper[j]),
                }
            )
        res[target] = {
            "n_models": int(T.size),
            "critical_value": rs.critical_value,
            "n_could_be_first": int(np.sum(rs.lower == 1)),
            "n_could_be_top5": int(np.sum(rs.lower <= 5)),
            "median_width": float(np.median(rs.width)),
            "n_exact_rank": int(np.sum(rs.width == 1)),
            "n_tiers": count_tiers(rs.better, rs.scores),
        }
    pd.DataFrame(tables).to_csv(RESULTS / f"{fname}.csv", index=False, float_format="%.10g")
    out[tag] = res


def p5_cluster(benches, R, out):
    X = benches["mmlu"].X[R]
    g = benches["mmlu"].clusters
    D, SEs = StratifiedDesign.macro(X, g).pairwise()
    _, SEc = cluster_sample_pairwise(X, g)
    G = np.unique(g).size
    ratio = upper(SEc) / upper(SEs)
    ps = upper(z_pvalues(D, SEs))
    pc = upper(t_pvalues(D, SEc, G - 1))
    sig_s, sig_c = ps < ALPHA, pc < ALPHA
    ratio = ratio[np.isfinite(ratio)]
    out["P5_mmlu_clustering"] = {
        "n_pairs": int(ps.size),
        "se_ratio_median": float(np.median(ratio)),
        "se_ratio_q25": float(np.quantile(ratio, 0.25)),
        "se_ratio_q75": float(np.quantile(ratio, 0.75)),
        "share_sig_stratified": float(sig_s.mean()),
        "share_sig_cluster": float(sig_c.mean()),
        "share_sig_stratified_not_cluster": float(np.mean(sig_s & ~sig_c)),
        "share_of_stratified_sig_lost_under_cluster": float(np.mean(~sig_c[sig_s])) if sig_s.any() else None,
    }


def cluster_structure(benches, out):
    res = {}
    for b in ("mmlu", "hellaswag"):
        c = benches[b].clusters
        c = c[c != ""]
        _, n_g = np.unique(c, return_counts=True)
        res[b] = {
            "n_clusters": int(n_g.size),
            "effective_clusters": float(n_g.sum() ** 2 / np.sum(n_g.astype(float) ** 2)),
            "largest_cluster_share": float(n_g.max() / n_g.sum()),
            "cluster_size_min_median_max": [int(n_g.min()), float(np.median(n_g)), int(n_g.max())],
        }
    out["cluster_structure"] = res


def _drop_largest_cr1(X, c):
    labels, counts = np.unique(c, return_counts=True)
    keep = c != labels[np.argmax(counts)]
    return cr1_pairwise(X[:, keep], c[keep])


def _halves(fn, X, mask, clusters):
    D1, S1 = fn(X[:, mask], clusters[mask])
    D2, S2 = fn(X[:, ~mask], clusters[~mask])
    return upper(D1), upper(S1), upper(D2), upper(S2)


def p6_p7_calibration(benches, R, out):
    t0 = time.time()
    full_gap = {}
    for target in BENCH_ORDER:
        D, _, _ = pairwise_tests(benches, R, target)
        full_gap[target] = np.abs(upper(D)) * 100
    bins = {t: np.digitize(full_gap[t], GAP_BINS) - 1 for t in full_gap}

    def strat_fn(X, c):
        return StratifiedDesign.macro(X, c).pairwise()

    def iid_fn(X, c):
        return iid_pairwise(X)

    hs = benches["hellaswag"]
    labelled = hs.clusters != ""
    coverage = float(labelled.mean())
    run_c = coverage >= 0.95
    records = []
    p7 = {"stratified": [], "cluster": []}
    bm = bins["mmlu"]
    for sidx in range(N_SPLITS):
        rng = np.random.default_rng(SEED + 1000 + sidx)
        # (a) random item split
        for target in BENCH_ORDER:
            bench = benches[target]
            X = bench.X[R]
            if target == "mmlu":
                mask = half_within_strata(bench.clusters, rng)
                d1, s1, d2, s2 = _halves(strat_fn, X, mask, bench.clusters)
                method = "stratified"
            else:
                mask = random_half(X.shape[1], rng)
                d1, s1, d2, s2 = _halves(iid_fn, X, mask, bench.clusters)
                method = "iid"
            z = replication_z(d1, s1, d2, s2)
            records.append(_rec(sidx, "a_random_item", target, method, z, bins[target]))
        # (b) MMLU subject split
        mm = benches["mmlu"]
        X = mm.X[R]
        mask = half_of_clusters(mm.clusters, rng)
        d1, s1, d2, s2 = _halves(strat_fn, X, mask, mm.clusters)
        records.append(_rec(sidx, "b_mmlu_subject", "mmlu", "stratified", replication_z(d1, s1, d2, s2), bins["mmlu"]))
        c1, cs1, c2, cs2 = _halves(cluster_sample_pairwise, X, mask, mm.clusters)
        records.append(_rec(sidx, "b_mmlu_subject", "mmlu", "cluster", replication_z(c1, cs1, c2, cs2), bins["mmlu"]))
        G1 = np.unique(mm.clusters[mask]).size
        G2 = np.unique(mm.clusters[~mask]).size
        # P7: sign replication
        for name, (a1, b1, a2, b2), pfun1, pfun2 in (
            ("stratified", (d1, s1, d2, s2), lambda d, s: z_pvalues(d, s), lambda d, s: z_pvalues(d, s)),
            (
                "cluster",
                (c1, cs1, c2, cs2),
                lambda d, s, g=G1: t_pvalues(d, s, g - 1),
                lambda d, s, g=G2: t_pvalues(d, s, g - 1),
            ),
        ):
            sig1 = pfun1(a1, b1) < ALPHA
            sig2 = pfun2(a2, b2) < ALPHA
            same = np.sign(a1) == np.sign(a2)
            rec7 = {
                "n_sig_half1": int(sig1.sum()),
                "same_sign": float(same[sig1].mean()) if sig1.any() else np.nan,
                "same_sign_and_sig": float((same & sig2)[sig1].mean()) if sig1.any() else np.nan,
            }
            for i in range(len(GAP_LABELS)):
                mb = sig1 & (bm == i)
                rec7[f"same_sign_bin{i}"] = float(same[mb].mean()) if mb.any() else np.nan
                rec7[f"same_sign_and_sig_bin{i}"] = float((same & sig2)[mb].mean()) if mb.any() else np.nan
            p7[name].append(rec7)
        # (c) HellaSwag activity split
        if run_c:
            Xh = hs.X[R][:, labelled]
            ch = hs.clusters[labelled]
            mask = half_of_clusters(ch, rng)
            d1, s1, d2, s2 = _halves(iid_fn, Xh, mask, ch)
            records.append(
                _rec(sidx, "c_hellaswag_activity", "hellaswag", "iid", replication_z(d1, s1, d2, s2), bins["hellaswag"])
            )
            d1, s1, d2, s2 = _halves(cr1_pairwise, Xh, mask, ch)
            records.append(
                _rec(sidx, "c_hellaswag_activity", "hellaswag", "cr1", replication_z(d1, s1, d2, s2), bins["hellaswag"])
            )
            # exploratory (not pre-registered): leave-one-cluster-out SE, and CR1 without the largest cluster
            for meth, fn in (("cr3_exploratory", cr3_pairwise), ("cr1_drop_largest_exploratory", _drop_largest_cr1)):
                d1, s1, d2, s2 = _halves(fn, Xh, mask, ch)
                z = replication_z(d1, s1, d2, s2)
                records.append(_rec(sidx, "c_hellaswag_activity", "hellaswag", meth, z, bins["hellaswag"]))
        if sidx % 10 == 0:
            print(f"  split {sidx}: {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(records)
    df.to_csv(RESULTS / "p6_calibration_by_split.csv", index=False, float_format="%.10g")
    summ = {}
    for (split, target, method), g in df.groupby(["split", "target", "method"]):
        key = f"{split}|{target}|{method}"
        summ[key] = {
            "mean_exceedance": float(g.exceed_all.mean()),
            "p2.5": float(g.exceed_all.quantile(0.025)),
            "p97.5": float(g.exceed_all.quantile(0.975)),
            "by_gap_bin": {lab: float(g[f"exceed_{i}"].mean()) for i, lab in enumerate(GAP_LABELS)},
        }
    out["P6_calibration"] = {
        "n_splits": N_SPLITS,
        "hellaswag_label_coverage": coverage,
        "c_run": run_c,
        "results": summ,
    }
    out["P7_sign_replication_mmlu_subject_split"] = {
        k: {m: float(np.nanmean([r[m] for r in v])) for m in v[0]} for k, v in p7.items()
    }


def _rec(sidx, split, target, method, z, binidx):
    r = {"split_index": sidx, "split": split, "target": target, "method": method, "exceed_all": exceedance(z)}
    for i in range(len(GAP_LABELS)):
        m = binidx == i
        r[f"exceed_{i}"] = exceedance(z[m]) if m.any() else np.nan
    return r


def duplicates(benches, T):
    """Pairs in T with zero discordant items on every benchmark (answer-identical)."""
    m = T.size
    same = np.ones((m, m), dtype=bool)
    for b in BENCH_ORDER:
        X = benches[b].X[T]
        if benches[b].binary:
            _, n_ab, n_ba = mcnemar_pairwise(X)
            same &= (n_ab + n_ba) == 0
        else:
            same &= np.abs(X[:, None, :] - X[None, :, :]).max(axis=2) < 1e-12
    np.fill_diagonal(same, False)
    return same


def main() -> int:
    RESULTS.mkdir(exist_ok=True)
    models, benches = load_snapshot()
    R = np.flatnonzero(models.in_random.to_numpy())
    T_all = np.flatnonzero(models.in_top.to_numpy())
    # primary T: drop the contaminated demonstration model (DEVIATIONS 6); sensitivity sets below
    T_with_cont = T_all
    T_all = np.array([i for i in T_all if models.fullname.iloc[i] != CONTAMINATED])
    # T ordered by recomputed Average (descending) for stable tables
    T = T_all[np.argsort(-models.recomputed_average.to_numpy()[T_all], kind="mergesort")]
    out = {
        "n_models_snapshot": int(len(models)),
        "n_random": int(R.size),
        "n_top": int(T.size),
        "n_items": {b: int(benches[b].X.shape[1]) for b in BENCH_ORDER},
        "seed": SEED,
    }
    print(f"R = {R.size}, T = {T.size}", flush=True)
    p1_adjacent(models, benches, T, out)
    print("P1 done", flush=True)
    p2_resolution(models, benches, R, out)
    print("P2 done", flush=True)
    p3_mde(benches, T, out)
    print("P3 done", flush=True)
    p4_ranks(models, benches, T, out)
    print("P4 done", flush=True)
    p5_cluster(benches, R, out)
    print("P5 done", flush=True)
    # robustness: drop answer-identical duplicates from T (keep the first in T order)
    same = duplicates(benches, T)
    keep = np.ones(T.size, dtype=bool)
    for i in range(T.size):
        if keep[i]:
            keep[np.flatnonzero(same[i])[np.flatnonzero(same[i]) > i]] = False

    # sensitivity sets for T (P1, P3, P4): with the contaminated demo model; only models still on the hub
    def by_avg(idx):
        return idx[np.argsort(-models.recomputed_average.to_numpy()[idx], kind="mergesort")]

    sens = {}
    for tag, idx in (
        ("with_contaminated_model", by_avg(T_with_cont)),
        ("available_on_hub_only", by_avg(np.array([i for i in T if bool(models.available_on_hub.iloc[i])]))),
    ):
        sub = {"n_models": int(idx.size)}
        p1_adjacent(models, benches, idx, sub, tag="P1", fname=f"sens_{tag}_p1")
        p3_mde(benches, idx, sub, tag="P3")
        p4_ranks(models, benches, idx, sub, tag="P4", fname=f"sens_{tag}_p4")
        sens[tag] = sub
    out["sensitivity_T"] = sens
    out["T_frame_ranks"] = {
        "min": int(models.frame_rank.iloc[T].min()),
        "max": int(models.frame_rank.iloc[T].max()),
        "ranks": sorted(int(x) for x in models.frame_rank.iloc[T]),
    }
    out["robustness_dedup"] = {
        "n_answer_identical_pairs_in_top": int(np.triu(same).sum()),
        "n_top_after_dedup": int(keep.sum()),
    }
    if keep.sum() < T.size:
        sub = {}
        p1_adjacent(models, benches, T[keep], sub, fname="robust_p1_adjacent_dedup")
        p4_ranks(models, benches, T[keep], sub, tag="P4", fname="robust_p4_rank_sets_dedup")
        out["robustness_dedup"].update({"P1": sub["P1_adjacent_top"], "P4": sub["P4"]})
    cluster_structure(benches, out)
    p6_p7_calibration(benches, R, out)
    print("P6/P7 done", flush=True)
    (RESULTS / "results.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: out[k] for k in ("n_models_snapshot", "n_random", "n_top")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
