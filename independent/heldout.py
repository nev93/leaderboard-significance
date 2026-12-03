"""Post-hoc (DEVIATIONS.md entries 12 and 13): decision-level replication across halves of MMLU's 57 subjects,
and small-cluster intervals on halves of HellaSwag activities and MMLU subjects.

Independent of src/evalstats (numpy/scipy only). Random sample R, all 55,945 pairs, 100 splits.
Every rate is a mean over splits, reported with its Monte Carlo SE (sd over splits / sqrt(100)) and the
2.5-97.5 percentiles of the per-split rate. The split draws use the same generator and order as the first
version of this script (commit ce00473), so the earlier columns are unchanged; the wild bootstrap, the top-set
decision table and the macro rows use separate generators.
Run: python independent/heldout.py   (about 15 minutes)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import smallcluster as sc  # noqa: E402
from snapshot_io import CONTAMINATED, load  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "heldout_decisions_smallcluster.json"
N_SPLITS = 100
SEED = 20261203
ALPHA = 0.05
WILD_B = 399
WILD_PAIRS = 10_000
Z = stats.norm.ppf(1 - ALPHA / 2)


def summarize(rates):
    a = np.array(rates, dtype=float)
    return {"mean": float(a.mean()), "mc_se": float(a.std(ddof=1) / np.sqrt(a.size)),
            "p2.5": float(np.percentile(a, 2.5)), "p97.5": float(np.percentile(a, 97.5))}


def exceed(d1, v1, d2, v2, df1=None, df2=None):
    v = v1 + v2
    ok = v > 0
    z = np.zeros_like(d1)
    z[ok] = (d1[ok] - d2[ok]) / np.sqrt(v[ok])
    if df1 is None:
        crit = Z
    else:
        df = v**2 / (v1**2 / df1 + v2**2 / df2)
        crit = stats.t.ppf(1 - ALPHA / 2, np.where(ok, df, 1))
    return (np.abs(z) > crit) & ok


def decision_table(X, c, iu, rng):
    """MMLU macro (mean of subject means), 28 vs 29 subject halves. Item-level (subjects fixed) vs subject-cluster."""
    groups = np.unique(c)
    G = groups.size
    means = np.stack([X[:, c == g].mean(1) for g in groups], 1)
    wv = np.zeros((len(iu[0]), G))
    for gi, g in enumerate(groups):
        Xg = X[:, c == g]
        ng = Xg.shape[1]
        P = Xg @ Xg.T
        dg = np.diag(P)
        ssq = dg[iu[0]] + dg[iu[1]] - 2 * P[iu]
        mu = means[iu[0], gi] - means[iu[1], gi]
        wv[:, gi] = (ssq - ng * mu**2) / (ng - 1) / ng
    Dm = means[iu[0]] - means[iu[1]]
    full_gap = np.abs(Dm.mean(1)) * 100
    bins = [0, 1, 2, 5, np.inf]
    labels = ["<1", "1-2", "2-5", ">=5"]
    keys = ("n", "same_sign", "same_sign_sig", "opposite_sig", "pred_same_sign", "n_sign_fail", "n_opposite_sig")
    acc = {m: {"n_sig_h1": [], "same_sign": [], "same_sign_sig": [], "opposite_sig": [], "pred_same_sign": [],
               "n_opposite_sig": [], "by": {lb: {k: [] for k in keys} for lb in labels}}
           for m in ("item_level_subjects_fixed", "subject_cluster")}
    for _ in range(N_SPLITS):
        h = np.zeros(G, dtype=bool)
        h[rng.choice(G, 28, replace=False)] = True
        res = {}
        for half, mask in (("1", h), ("2", ~h)):
            Gh = mask.sum()
            d = Dm[:, mask].mean(1)
            se_s = np.sqrt(wv[:, mask].sum(1)) / Gh
            se_c = Dm[:, mask].std(1, ddof=1) / np.sqrt(Gh)
            with np.errstate(divide="ignore", invalid="ignore"):
                ps = np.nan_to_num(2 * stats.norm.sf(np.abs(d) / se_s), nan=1.0)
                pc = np.nan_to_num(2 * stats.t.sf(np.abs(d) / se_c, Gh - 1), nan=1.0)
            res[half] = (d, ps, pc, se_s, se_c)
        d1, d2 = res["1"][0], res["2"][0]
        hb = np.digitize(np.abs(d1) * 100, bins) - 1
        for m, k in (("item_level_subjects_fixed", 1), ("subject_cluster", 2)):
            s1 = res["1"][k] < ALPHA
            s2 = res["2"][k] < ALPHA
            se1, se2 = res["1"][k + 2], res["2"][k + 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                pred = stats.norm.cdf(np.abs(d1) / np.sqrt(se1**2 + se2**2))
            same = np.sign(d1) == np.sign(d2)
            a = acc[m]
            a["n_sig_h1"].append(int(s1.sum()))
            a["same_sign"].append(float(same[s1].mean()))
            a["same_sign_sig"].append(float((same & s2)[s1].mean()))
            a["opposite_sig"].append(float((~same & s2)[s1].mean()))
            a["pred_same_sign"].append(float(np.nanmean(pred[s1])))
            a["n_opposite_sig"].append(int((~same & s2 & s1).sum()))
            for bi, lb in enumerate(labels):
                sel = s1 & (hb == bi)
                b = a["by"][lb]
                b["n"].append(int(sel.sum()))
                b["n_sign_fail"].append(int((~same & sel).sum()))
                b["n_opposite_sig"].append(int((~same & s2 & sel).sum()))
                if sel.sum():
                    b["same_sign"].append(float(same[sel].mean()))
                    b["same_sign_sig"].append(float((same & s2)[sel].mean()))
                    b["opposite_sig"].append(float((~same & s2)[sel].mean()))
                    b["pred_same_sign"].append(float(np.nanmean(pred[sel])))
    A = {}
    for m, a in acc.items():
        fails = {lb: float(np.mean(b["n_sign_fail"])) for lb, b in a["by"].items()}
        tot = sum(fails.values())
        A[m] = {"mean_n_sig_half1": float(np.mean(a["n_sig_h1"])),
                "same_sign": summarize(a["same_sign"]),
                "same_sign_and_sig": summarize(a["same_sign_sig"]),
                "opposite_sign_and_sig": summarize(a["opposite_sig"]),
                "mean_n_opposite_sign_and_sig_per_split": float(np.mean(a["n_opposite_sig"])),
                "normal_theory_predicted_same_sign": float(np.mean(a["pred_same_sign"])),
                "by_half1_gap_pts": {lb: {"mean_n": float(np.mean(b["n"])),
                                          "same_sign": summarize(b["same_sign"]) if b["same_sign"] else None,
                                          "same_sign_and_sig": summarize(b["same_sign_sig"]) if b["same_sign_sig"] else None,
                                          "opposite_sign_and_sig": summarize(b["opposite_sig"]) if b["opposite_sig"] else None,
                                          "normal_theory_predicted_same_sign": float(np.mean(b["pred_same_sign"])) if b["pred_same_sign"] else None,
                                          "mean_n_sign_failures": fails[lb],
                                          "share_of_all_sign_failures": fails[lb] / tot if tot else None,
                                          "mean_n_opposite_sign_and_sig": float(np.mean(b["n_opposite_sig"]))}
                                     for lb, b in a["by"].items()}}
    A["share_pairs_full_gap_ge5"] = float((full_gap >= 5).mean())
    A["n_pairs"] = int(len(iu[0]))
    return A


def main():
    meta, data = load()
    R = np.flatnonzero(meta.in_random.to_numpy())
    T = np.flatnonzero(meta.in_top.to_numpy() & (meta.fullname != CONTAMINATED).to_numpy())
    iu = np.triu_indices(R.size, 1)
    rng = np.random.default_rng(SEED)
    rng_boot = np.random.default_rng(SEED + 1)
    out = {"n_pairs": int(len(iu[0])), "n_splits": N_SPLITS, "seed": SEED,
           "wild_bootstrap": {"draws": WILD_B, "pairs_per_split": WILD_PAIRS, "seed": SEED + 1,
                              "type": "restricted (null imposed), CR1 t statistic, Rademacher and Webb weights"}}

    out["A_decision_replication_mmlu_subject_split"] = decision_table(data["mmlu"]["X"][R], data["mmlu"]["clusters"], iu, rng)
    print("A done", flush=True)

    def calib(bench, subsets, label):
        Xb, cb = data[bench]["X"][R], data[bench]["clusters"]
        allg = np.unique(cb)
        S_all = np.stack([Xb[:, cb == g].sum(1) for g in allg], 1)
        n_all = np.array([(cb == g).sum() for g in allg], dtype=float)
        Q_all = np.stack([(Xb[:, cb == g] ** 2).sum(1) for g in allg], 1)
        cross = np.stack([(lambda Zm: (Zm @ Zm.T)[iu])(Xb[:, cb == g]) for g in allg], 1)
        Sd_all = S_all[iu[0]] - S_all[iu[1]]
        Qd_all = Q_all[iu[0]] + Q_all[iu[1]] - 2 * cross
        Mmacro = (S_all / n_all)[iu[0]] - (S_all / n_all)[iu[1]]
        fullgap = np.abs(Sd_all.sum(1) / n_all.sum()) * 100
        small = fullgap < 5
        res = {}
        for Gsub in subsets:
            names = ("iid_z", "cr1_z", "cr1_t", "loco_jackknife_z", "loco_jackknife_t", "cr3_t", "cr2_bm",
                     "wild_rademacher", "wild_webb", "cr2_bm_on_wild_subsample")
            if bench == "mmlu":
                names += ("macro_cluster_t",)
            rates = {k: [] for k in names}
            rates_small = {k: [] for k in names if not k.startswith("wild") and k != "cr2_bm_on_wild_subsample"}
            dfs, effs = [], []
            for _ in range(N_SPLITS):
                pick = np.arange(allg.size) if Gsub is None else rng.choice(allg.size, Gsub, replace=False)
                perm = rng.permutation(pick)
                halves = (perm[: len(perm) // 2], perm[len(perm) // 2:])
                r = []
                for idx in halves:
                    S, ng = Sd_all[:, idx], n_all[idx]
                    n = ng.sum()
                    mean = S.sum(1) / n
                    Q = Qd_all[:, idx].sum(1)
                    V = {"iid": (Q - n * mean**2) / (n - 1) / n, "cr1": sc.v_cr1(S, ng), "cr2": sc.v_cr2(S, ng),
                         "cr3": sc.v_cr3(S, ng), "jk": sc.v_jackknife(S, ng)}
                    dfbm = sc.bm_df(ng)
                    effs.append(n**2 / np.sum(ng**2))
                    dfs.append(dfbm)
                    r.append((mean, V, dfbm, idx.size))
                (m1, V1, f1, G1), (m2, V2, f2, G2) = r
                ex = {"iid_z": exceed(m1, V1["iid"], m2, V2["iid"]),
                      "cr1_z": exceed(m1, V1["cr1"], m2, V2["cr1"]),
                      "cr1_t": exceed(m1, V1["cr1"], m2, V2["cr1"], G1 - 1, G2 - 1),
                      "loco_jackknife_z": exceed(m1, V1["jk"], m2, V2["jk"]),
                      "loco_jackknife_t": exceed(m1, V1["jk"], m2, V2["jk"], G1 - 1, G2 - 1),
                      "cr3_t": exceed(m1, V1["cr3"], m2, V2["cr3"], G1 - 1, G2 - 1),
                      "cr2_bm": exceed(m1, V1["cr2"], m2, V2["cr2"], f1, f2)}
                if bench == "mmlu":
                    a1, a2 = Mmacro[:, halves[0]], Mmacro[:, halves[1]]
                    ex["macro_cluster_t"] = exceed(a1.mean(1), a1.var(1, ddof=1) / G1, a2.mean(1),
                                                   a2.var(1, ddof=1) / G2, G1 - 1, G2 - 1)
                for k, e in ex.items():
                    rates[k].append(float(e.mean()))
                    rates_small[k].append(float(e[small].mean()))
                sub = rng_boot.choice(Sd_all.shape[0], WILD_PAIRS, replace=False)
                rates["cr2_bm_on_wild_subsample"].append(float(ex["cr2_bm"][sub].mean()))
                for kind in ("rademacher", "webb"):
                    W1 = sc.wild_weights(rng_boot, WILD_B, G1, kind)
                    W2 = sc.wild_weights(rng_boot, WILD_B, G2, kind)
                    p = sc.wcr_two_sample_p(Sd_all[sub][:, halves[0]], n_all[halves[0]],
                                            Sd_all[sub][:, halves[1]], n_all[halves[1]], W1, W2)
                    rates[f"wild_{kind}"].append(float((p < ALPHA).mean()))
            res["all" if Gsub is None else f"G={Gsub}"] = {
                "clusters_per_half": (allg.size if Gsub is None else Gsub) / 2,
                "median_effective_clusters_per_half": float(np.median(effs)),
                "median_bm_df_per_half": float(np.median(dfs)),
                "exceedance": {k: summarize(v) for k, v in rates.items()},
                "exceedance_gap_lt5": {k: summarize(v) for k, v in rates_small.items()},
            }
            print(label, Gsub, {k: round(np.mean(v), 4) for k, v in rates.items()}, flush=True)
        return res

    out["B_small_cluster_hellaswag_activity_split"] = calib("hellaswag", [None], "hellaswag")
    out["B_small_cluster_mmlu_micro_subject_split"] = calib("mmlu", [None, 20, 10], "mmlu")
    iuT = np.triu_indices(T.size, 1)
    out["A_top_set_T37"] = decision_table(data["mmlu"]["X"][T], data["mmlu"]["clusters"], iuT,
                                          np.random.default_rng(SEED + 2))
    OUT.write_text(json.dumps(out, indent=2))
    print("done", flush=True)


if __name__ == "__main__":
    main()
