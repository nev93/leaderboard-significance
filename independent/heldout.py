"""Post-hoc addition (DEVIATIONS.md entry 12, 3 Dec 2026): decision-level replication on held-out
MMLU subjects, and small-cluster intervals on held-out HellaSwag activities and MMLU subjects.

Independent of src/evalstats (uses only numpy/scipy). Random sample R, all 55,945 pairs, 100 splits.
Run: python independent/heldout.py   (a few minutes)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from snapshot_io import load  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "heldout_decisions_smallcluster.json"
N_SPLITS = 100
SEED = 20261203
ALPHA = 0.05


def cluster_sums(X, c, groups):
    """models x G matrices of per-cluster item sums and cluster sizes."""
    S = np.stack([X[:, c == g].sum(1) for g in groups], 1)
    n = np.array([(c == g).sum() for g in groups], dtype=float)
    return S, n


def pair_diff(A, iu):
    return A[iu[0]] - A[iu[1]]


def micro_mean_variances(Sd, n_g, Q):
    """For paired differences pooled over items (micro mean) with clusters.

    Sd: pairs x G per-cluster sums of d; n_g: cluster sizes; Q: pairs scalar sum of d^2 (for iid).
    Returns mean and variances: iid, CR1, CR2 (Bell-McCaffrey), jackknife (leave-one-cluster-out),
    plus the Bell-McCaffrey degrees of freedom (depends only on cluster sizes).
    """
    n = n_g.sum()
    G = n_g.size
    mean = Sd.sum(1) / n
    E = Sd - mean[:, None] * n_g[None, :]  # per-cluster sums of residuals
    v_iid = (Q - n * mean**2) / (n - 1) / n
    v_cr1 = G / (G - 1) * np.sum(E**2, 1) / n**2
    p = n_g / n
    v_cr2 = np.sum(E**2 / (1 - p)[None, :], 1) / n**2
    theta = (Sd.sum(1)[:, None] - Sd) / (n - n_g)[None, :]
    v_jk = (G - 1) / G * np.sum((theta - theta.mean(1, keepdims=True)) ** 2, 1)
    # Bell-McCaffrey / Imbens-Kolesar df for an intercept-only model, iid working model
    cg = 1 / (n * np.sqrt(1 - p))
    u = n_g * cg
    K = np.diag(n_g * cg**2) - np.outer(u, u) / n
    lam = np.linalg.eigvalsh(K)
    df_bm = lam.sum() ** 2 / np.sum(lam**2)
    return mean, {"iid": v_iid, "cr1": v_cr1, "cr2": v_cr2, "loco_jackknife": v_jk}, df_bm, G


def exceed(d1, v1, d2, v2, df1=None, df2=None):
    v = v1 + v2
    ok = v > 0
    z = np.zeros_like(d1)
    z[ok] = (d1[ok] - d2[ok]) / np.sqrt(v[ok])
    if df1 is None:
        crit = stats.norm.ppf(1 - ALPHA / 2)
    else:
        df = v**2 / (v1**2 / df1 + v2**2 / df2)
        crit = stats.t.ppf(1 - ALPHA / 2, np.where(ok, df, 1))
    return (np.abs(z) > crit) & ok


def summarize(rates):
    a = np.array(rates)
    return {"mean": float(a.mean()), "p2.5": float(np.percentile(a, 2.5)), "p97.5": float(np.percentile(a, 97.5))}


def main():
    meta, data = load()
    R = np.flatnonzero(meta.in_random.to_numpy())
    iu = np.triu_indices(R.size, 1)
    rng = np.random.default_rng(SEED)
    out = {"n_pairs": int(len(iu[0])), "n_splits": N_SPLITS, "seed": SEED}

    # ---------- A. Decision-level replication, MMLU macro, subject split (28 vs 29) ----------
    X, c = data["mmlu"]["X"][R], data["mmlu"]["clusters"]
    groups = np.unique(c)
    G = groups.size
    means = np.stack([X[:, c == g].mean(1) for g in groups], 1)
    # per-subject within-subject variance of paired differences / n_g, all pairs
    wv = np.zeros((len(iu[0]), G))
    for gi, g in enumerate(groups):
        Xg = X[:, c == g]
        ng = Xg.shape[1]
        P = Xg @ Xg.T
        dg = np.diag(P)
        ssq = dg[iu[0]] + dg[iu[1]] - 2 * P[iu]
        mu = means[iu[0], gi] - means[iu[1], gi]
        wv[:, gi] = (ssq - ng * mu**2) / (ng - 1) / ng
    Dm = pair_diff(means, iu)
    full_gap = np.abs(Dm.mean(1)) * 100
    bins = [0, 1, 2, 5, np.inf]
    labels = ["<1", "1-2", "2-5", ">=5"]
    acc = {m: {"n_sig_h1": [], "same_sign": [], "same_sign_sig": [], "opposite_sig": [],
               "by_h1_gap": {lb: {"n": [], "same_sign": [], "same_sign_sig": [], "opposite_sig": []} for lb in labels}}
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
            res[half] = (d, ps, pc)
        d1, d2 = res["1"][0], res["2"][0]
        hb = np.digitize(np.abs(d1) * 100, bins) - 1
        for m, k in (("item_level_subjects_fixed", 1), ("subject_cluster", 2)):
            s1 = res["1"][k] < ALPHA
            s2 = res["2"][k] < ALPHA
            same = np.sign(d1) == np.sign(d2)
            a = acc[m]
            a["n_sig_h1"].append(int(s1.sum()))
            a["same_sign"].append(float(same[s1].mean()))
            a["same_sign_sig"].append(float((same & s2)[s1].mean()))
            a["opposite_sig"].append(float((~same & s2)[s1].mean()))
            for bi, lb in enumerate(labels):
                sel = s1 & (hb == bi)
                b = a["by_h1_gap"][lb]
                b["n"].append(int(sel.sum()))
                if sel.sum():
                    b["same_sign"].append(float(same[sel].mean()))
                    b["same_sign_sig"].append(float((same & s2)[sel].mean()))
                    b["opposite_sig"].append(float((~same & s2)[sel].mean()))
    A = {}
    for m, a in acc.items():
        A[m] = {"mean_n_sig_half1": float(np.mean(a["n_sig_h1"])),
                "same_sign": summarize(a["same_sign"]),
                "same_sign_and_sig": summarize(a["same_sign_sig"]),
                "opposite_sign_and_sig": summarize(a["opposite_sig"]),
                "by_half1_gap_pts": {lb: {"mean_n": float(np.mean(b["n"])),
                                          "same_sign": float(np.mean(b["same_sign"])) if b["same_sign"] else None,
                                          "same_sign_and_sig": float(np.mean(b["same_sign_sig"])) if b["same_sign_sig"] else None,
                                          "opposite_sign_and_sig": float(np.mean(b["opposite_sig"])) if b["opposite_sig"] else None}
                                     for lb, b in a["by_h1_gap"].items()}}
    A["share_pairs_full_gap_ge5"] = float((full_gap >= 5).mean())
    out["A_decision_replication_mmlu_subject_split"] = A
    print("A done", flush=True)

    # ---------- B. Small-cluster intervals: micro mean with clusters ----------
    def calib(bench, subsets, label):
        Xb, cb = data[bench]["X"][R], data[bench]["clusters"]
        allg = np.unique(cb)
        S_all, n_all = cluster_sums(Xb, cb, allg)
        Q_all = np.stack([(Xb[:, cb == g] ** 2).sum(1) for g in allg], 1)  # per-model sum of squares by cluster
        # paired: sum of d^2 = sum xa^2 + xb^2 - 2 xa xb per cluster; cross term needs Gram per cluster
        cross = np.stack([(lambda Z: (Z @ Z.T)[iu])(Xb[:, cb == g]) for g in allg], 1)
        Sd_all = pair_diff(S_all, iu)
        Qd_all = Q_all[iu[0]] + Q_all[iu[1]] - 2 * cross
        fullgap = np.abs(Sd_all.sum(1) / n_all.sum()) * 100
        small = fullgap < 5
        res = {}
        for Gsub in subsets:
            rates = {k: [] for k in ("iid_z", "cr1_z", "cr1_t", "loco_jackknife_z", "cr2_bm")}
            rates_small = {k: [] for k in rates}
            dfs, effs = [], []
            for _ in range(N_SPLITS):
                pick = np.arange(allg.size) if Gsub is None else rng.choice(allg.size, Gsub, replace=False)
                perm = rng.permutation(pick)
                halves = (perm[: len(perm) // 2], perm[len(perm) // 2:])
                r = []
                for idx in halves:
                    mean, V, dfbm, Gh = micro_mean_variances(Sd_all[:, idx], n_all[idx], Qd_all[:, idx].sum(1))
                    ng = n_all[idx]
                    effs.append(ng.sum() ** 2 / np.sum(ng**2))
                    dfs.append(dfbm)
                    r.append((mean, V, dfbm, Gh))
                (m1, V1, f1, G1), (m2, V2, f2, G2) = r
                ex = {"iid_z": exceed(m1, V1["iid"], m2, V2["iid"]),
                      "cr1_z": exceed(m1, V1["cr1"], m2, V2["cr1"]),
                      "cr1_t": exceed(m1, V1["cr1"], m2, V2["cr1"], G1 - 1, G2 - 1),
                      "loco_jackknife_z": exceed(m1, V1["loco_jackknife"], m2, V2["loco_jackknife"]),
                      "cr2_bm": exceed(m1, V1["cr2"], m2, V2["cr2"], f1, f2)}
                for k, e in ex.items():
                    rates[k].append(float(e.mean()))
                    rates_small[k].append(float(e[small].mean()))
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
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps(out["A_decision_replication_mmlu_subject_split"], indent=1))


if __name__ == "__main__":
    main()
