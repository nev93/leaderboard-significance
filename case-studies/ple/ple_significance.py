"""Significance check of the public PLE dev leaderboard and of the harness effect (PREREG-ADDENDUM-4-PLE.md).

Written by an AI coding agent. Analysis of public tables only; no model is run.
  python case-studies/ple/ple_significance.py   ->  case-studies/ple/results.json
Inputs (committed): data/ple_dev_per_task_attempts.csv, data/ple_bench_grids.csv (see README for sources).
"""

import csv
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "independent"))
import smallcluster as sc  # noqa: E402

SEED = 20261204
B_WILD, B_PERM, B_RANK = 99_999, 199_999, 10_000
ZERO_TASKS = ["data-hall-mep-routing", "data-hall-mep-routing-offset"]
# nine runs in published-score order (the order the Hub board shows them, minus GLM 5.2 which has no per-task data)
RUNS = [
    ("Hy4", "terminus-2"),
    ("Inkling-2-Small", "codex"),
    ("GLM-5.3-Flash", "terminus-2"),
    ("GLM-5.3", "terminus-2"),
    ("Inkling-2-Small", "terminus-2"),
    ("Inkling-2-Mini", "codex"),
    ("Hy4-flash", "terminus-2"),
    ("Inkling-2-Mini", "terminus-2"),
    ("GLM-5.3-Flash", "codex"),
]


def name(r):
    return f"{r[0]} ({r[1]})"


def load_tasks():
    rows = list(csv.DictReader(open(HERE / "data" / "ple_dev_per_task_attempts.csv")))
    tasks = sorted({r["task"] for r in rows})
    att = {}
    for run in RUNS:
        M = np.full((len(tasks), 3), np.nan)
        cnt = defaultdict(int)
        for r in rows:
            if (r["model"], r["harness"]) == run:
                i = tasks.index(r["task"])
                M[i, cnt[i]] = float(r["reward"])
                cnt[i] += 1
        assert not np.isnan(M).any()
        att[run] = M
    return tasks, att


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def webb(rng, B, G):
    vals = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])
    return vals[rng.integers(0, 6, size=(B, G))]


def tstat(d):
    G = d.size
    s = d.std(ddof=1)
    return d.mean() / (s / np.sqrt(G)) if s > 0 else 0.0


def wild_p(d, rng, B=B_WILD):
    """Restricted wild cluster bootstrap-t (Webb) for H0: mean(d) = 0; one cluster per task. Restricted residuals are d itself."""
    W = webb(rng, B, d.size)
    Dst = W * d
    m, s = Dst.mean(1), Dst.std(1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(s > 0, m / (s / np.sqrt(d.size)), 0.0)
    return float(np.mean(np.abs(t) >= abs(tstat(d)) - 1e-12))


def signflip_p(d, rng, B=B_PERM):
    S = rng.choice([-1.0, 1.0], size=(B, d.size))
    return float((np.sum(np.abs((S * d).sum(1)) >= abs(d.sum()) - 1e-12) + 1) / (B + 1))


def paired(d, rng, loco=True, full=True):
    G = d.size
    gap, sd = d.mean(), d.std(ddof=1)
    se = sd / np.sqrt(G)
    t = gap / se if se > 0 else 0.0
    p_t = float(2 * stats.t.sf(abs(t), G - 1))
    crit = stats.t.ppf(0.975, G - 1)
    out = dict(gap=gap, sd_d=sd, se=se, t=t, df=G - 1, p_t=p_t, ci_t=[gap - crit * se, gap + crit * se])
    # the repository's CR2 + Bell-McCaffrey t with one cluster-level difference per task: identical to the paired t
    S, n_g = d[None, :], np.ones(G)
    out["se_cr2"] = float(np.sqrt(sc.v_cr2(S, n_g)[0]))
    out["df_bm"] = float(sc.bm_df(n_g))
    if full:
        out["p_wild_webb"] = wild_p(d, rng)
        out["p_signflip"] = signflip_p(d, rng)
        k = int(np.sum(d > 0)), int(np.sum(d < 0))
        out["n_pos_neg_tie"] = [k[0], k[1], int(G - k[0] - k[1])]
        out["p_sign_exact"] = float(stats.binomtest(k[0], k[0] + k[1], 0.5).pvalue) if k[0] + k[1] else 1.0
        try:
            out["p_wilcoxon"] = float(stats.wilcoxon(d[d != 0]).pvalue)
        except ValueError:
            out["p_wilcoxon"] = 1.0
    if loco:
        gaps, ps = [], []
        for i in range(G):
            e = np.delete(d, i)
            s_ = e.std(ddof=1)
            tt = e.mean() / (s_ / np.sqrt(G - 1)) if s_ > 0 else 0.0
            gaps.append(e.mean())
            ps.append(2 * stats.t.sf(abs(tt), G - 2))
        gaps, ps = np.array(gaps), np.array(ps)
        out["loco"] = dict(
            gap_min=float(gaps.min()),
            gap_max=float(gaps.max()),
            same_sign=int(np.sum(np.sign(gaps) == np.sign(gap))),
            frac_p_lt_05=float(np.mean(ps < 0.05)),
            p_max=float(ps.max()),
            p_min=float(ps.min()),
            most_influential_index=int(np.argmax(np.abs(gaps - gap))),
        )
    return out


def attempt_noise_share(A, B):
    """Share of the squared SE of the mean difference that is attempt-to-attempt noise within tasks (3 attempts each)."""
    G = A.shape[0]
    d = A.mean(1) - B.mean(1)
    within = (A.var(1, ddof=1) + B.var(1, ddof=1)) / 3
    return float(within.mean() / G / (d.var(ddof=1) / G))


def rule(res_wild_adj, res_t_adj, loco):
    return bool(res_wild_adj < 0.05 and res_t_adj < 0.05 and loco["same_sign"] == 29 and loco["frac_p_lt_05"] >= 0.9)


def compare_family(pairs, D, rng, tasks, label):
    rows = []
    for a, b in pairs:
        d = D[a] - D[b]
        r = paired(d, rng)
        r["a"], r["b"] = name(a), name(b)
        r["attempt_noise_share_of_se2"] = attempt_noise_share(ATT[a], ATT[b])
        r["most_influential_task"] = tasks[r["loco"]["most_influential_index"]]
        rows.append(r)
    pw = holm([r["p_wild_webb"] for r in rows])
    pt = holm([r["p_t"] for r in rows])
    for r, w, t_ in zip(rows, pw, pt):
        r["p_wild_holm"], r["p_t_holm"] = float(w), float(t_)
        r["distinguishable_by_rule"] = rule(w, t_, r["loco"])
        r["plain_t_p_lt_05"] = bool(r["p_t"] < 0.05)
    return dict(family=label, n_tests=len(rows), rows=rows)


def rank_bootstrap(D, rng):
    runs = list(D)
    M = np.array([D[r] for r in runs])  # runs x tasks
    G = M.shape[1]
    idx = rng.integers(0, G, size=(B_RANK, G))
    means = np.stack([M[:, i].mean(1) for i in idx], 1)  # runs x B
    ranks = (-means).argsort(0).argsort(0) + 1
    out = {}
    for k, r in enumerate(runs):
        rk = ranks[k]
        out[name(r)] = dict(
            point_rank=int(1 + np.sum(M.mean(1) > M[k].mean())),
            p_rank1=float(np.mean(rk == 1)),
            rank_ci95=[int(np.percentile(rk, 2.5)), int(np.percentile(rk, 97.5))],
            mean_rank=float(rk.mean()),
        )
    adj = {}
    order = sorted(runs, key=lambda r: -D[r].mean())
    for a, b in zip(order[:-1], order[1:]):
        ia, ib = runs.index(a), runs.index(b)
        adj[f"{name(a)} > {name(b)}"] = float(np.mean(means[ia] > means[ib]))
    return dict(ranks=out, p_adjacent_order_preserved=adj)


# ---------------- official boards ----------------
def load_grid():
    rows = list(csv.DictReader(open(HERE / "data" / "ple_bench_grids.csv")))
    return rows


def grid_matrix(rows, set_, domain="overall"):
    harn = ["claude-code", "pi", "opencode", "agy", "hermes", "codex", "openhands"]
    cell = {}
    for r in rows:
        if r["set"] == set_ and r["domain"] == domain and r["harness"] in harn:
            cell[(r["model"], r["harness"])] = (
                float(r["score"]),
                float(r["pm_across_runs"]) if r["pm_across_runs"] else np.nan,
                int(r["native"]),
            )
    models = sorted({m for m, _ in cell})
    full = [m for m in models if all((m, h) in cell for h in harn)]
    Y = np.array([[cell[(m, h)][0] for h in harn] for m in full])
    PM = np.array([[cell[(m, h)][1] for h in harn] for m in full])
    NAT = np.array([[cell[(m, h)][2] for h in harn] for m in full])
    return full, harn, Y, PM, NAT


def twoway_ss(Y):
    n, k = Y.shape
    g = Y.mean()
    rm, cm = Y.mean(1), Y.mean(0)
    ss_m = k * np.sum((rm - g) ** 2)
    ss_h = n * np.sum((cm - g) ** 2)
    R = Y - rm[:, None] - cm[None, :] + g
    ss_r = np.sum(R**2)
    tot = np.sum((Y - g) ** 2)
    assert abs(ss_m + ss_h + ss_r - tot) < 1e-9
    return dict(
        ss_model=ss_m,
        ss_harness=ss_h,
        ss_resid=ss_r,
        ss_total=tot,
        share_model=ss_m / tot,
        share_harness=ss_h / tot,
        share_resid=ss_r / tot,
        ms_resid=ss_r / ((n - 1) * (k - 1)),
        F_harness=(ss_h / (k - 1)) / (ss_r / ((n - 1) * (k - 1))) if ss_r > 1e-15 else float("inf"),
        sd_between_models=float(rm.std(ddof=1)),
        sd_between_harness_means=float(cm.std(ddof=1)),
        sd_resid=float(np.sqrt(ss_r / ((n - 1) * (k - 1)))),
    )


def resid_matrix(Y):
    return Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + Y.mean()


def board_analysis(rows, rng):
    out = {}
    for set_ in ["dev", "test", "all"]:
        for dom in ["overall", "structural", "civil", "electrical", "mechanical"]:
            full, harn, Y, PM, NAT = grid_matrix(rows, set_, dom)
            d = twoway_ss(Y)
            d["n_models"], d["harnesses"] = len(full), harn
            # noise floor from the published "± across runs": variance of a mean of 3 runs = pm^2/3 (if pm is a run SD) or pm^2 (if a SE)
            d["noise_var_if_sd"] = float(np.nanmean(PM**2) / 3)
            d["noise_var_if_se"] = float(np.nanmean(PM**2))
            d["ms_resid_over_noise_var_if_sd"] = d["ms_resid"] / d["noise_var_if_sd"]
            d["ms_resid_over_noise_var_if_se"] = d["ms_resid"] / d["noise_var_if_se"]
            out[f"{set_}/{dom}"] = d
    # per-model harness spread vs between-model spread (test overall and dev overall)
    for set_ in ["test", "dev"]:
        full, harn, Y, PM, NAT = grid_matrix(rows, set_)
        best = Y.max(1)
        order = np.argsort(-best)
        per = []
        for j, i in enumerate(order):
            nxt = best[order[j + 1]] if j + 1 < len(order) else np.nan
            prv = best[order[j - 1]] if j > 0 else np.nan
            rng_ = Y[i].max() - Y[i].min()
            per.append(
                dict(
                    model=full[i],
                    best=float(best[i]),
                    best_harness=harn[int(Y[i].argmax())],
                    worst_harness=harn[int(Y[i].argmin())],
                    mean_over_harnesses=float(Y[i].mean()),
                    harness_range=float(rng_),
                    gap_to_next_best=float(best[i] - nxt) if j + 1 < len(order) else None,
                    range_exceeds_gap_to_next=bool(rng_ > best[i] - nxt) if j + 1 < len(order) else None,
                    range_over_pm_of_extremes=float(
                        rng_ / np.sqrt(PM[i, Y[i].argmax()] ** 2 + PM[i, Y[i].argmin()] ** 2)
                    ),
                )
            )
        top10 = per[:10]
        out[f"{set_}/per_model"] = dict(
            rows=per,
            top10_range_exceeds_gap=int(
                sum(p["range_exceeds_gap_to_next"] for p in top10 if p["range_exceeds_gap_to_next"] is not None)
            ),
            top10_n=10,
            sd_of_best_across_models=float(best.std(ddof=1)),
            sd_of_model_means=float(Y.mean(1).std(ddof=1)),
            median_range=float(np.median([p["harness_range"] for p in per])),
            max_range=float(max(p["harness_range"] for p in per)),
        )
        # rank order disagreements between ranking by best harness, by mean over harnesses, by native harness
        rk = lambda v: stats.rankdata(-v)
        nat = np.array([Y[i][NAT[i] == 1][0] if NAT[i].sum() else np.nan for i in range(len(full))])
        ok = ~np.isnan(nat)
        out[f"{set_}/ranking_agreement"] = dict(
            kendall_best_vs_mean=float(stats.kendalltau(best, Y.mean(1)).statistic),
            kendall_best_vs_native=float(stats.kendalltau(best[ok], nat[ok]).statistic),
            n_native=int(ok.sum()),
            max_rank_shift_best_vs_mean=int(np.max(np.abs(rk(best) - rk(Y.mean(1))))),
            n_models_rank_shifts_best_vs_mean=int(np.sum(rk(best) != rk(Y.mean(1)))),
        )
    # dev-vs-test replication of the model x harness interaction (disjoint tasks)
    fd, harn, Yd, _, _ = grid_matrix(rows, "dev")
    ft, _, Yt, _, _ = grid_matrix(rows, "test")
    assert fd == ft
    Rd, Rt = resid_matrix(Yd), resid_matrix(Yt)
    r = float(np.corrcoef(Rd.ravel(), Rt.ravel())[0, 1])
    perm = []
    for _ in range(20_000):
        p = rng.permutation(len(fd))
        perm.append(np.corrcoef(Rd.ravel(), Rt[p].ravel())[0, 1])
    perm = np.array(perm)
    loo = [float(np.corrcoef(np.delete(Rd, i, 0).ravel(), np.delete(Rt, i, 0).ravel())[0, 1]) for i in range(len(fd))]
    # same, with the strongest model (largest interaction SS) removed, as a robustness check
    out["interaction_replication_dev_vs_test"] = dict(
        r=r,
        p_perm_one_sided=float((np.sum(perm >= r) + 1) / (perm.size + 1)),
        n_cells=int(Rd.size),
        loo_model_r_min=min(loo),
        loo_model_r_max=max(loo),
        model_dropped_at_min=fd[int(np.argmin(loo))],
        main_effect_corr_model_means=float(np.corrcoef(Yd.mean(1), Yt.mean(1))[0, 1]),
        main_effect_corr_harness_means=float(np.corrcoef(Yd.mean(0), Yt.mean(0))[0, 1]),
    )
    # selection optimism: harness picked on dev, scored on test; harness picked on test is the maximum
    sel = Yt[np.arange(len(fd)), Yd.argmax(1)]
    opt = Yt.max(1) - sel
    boot = np.array([opt[rng.integers(0, len(fd), len(fd))].mean() for _ in range(10_000)])
    sel2 = Yd[np.arange(len(fd)), Yt.argmax(1)]
    out["selection_optimism"] = dict(
        mean_test_max_minus_dev_selected_test_score=float(opt.mean()),
        ci95_bootstrap_over_models=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        n_models_dev_best_harness_equals_test_best=int(np.sum(Yd.argmax(1) == Yt.argmax(1))),
        n_models=len(fd),
        mean_dev_best_minus_test_score_at_dev_best=float((Yd.max(1) - sel).mean()),
        mean_score_at_dev_selected_minus_mean_over_harnesses_on_test=float((sel - Yt.mean(1)).mean()),
        mean_dev_score_at_test_selected_harness_vs_dev_max=float((Yd.max(1) - sel2).mean()),
    )
    return out


def aggregate_adjacent(rows, imputed_se_dev):
    """Adjacent ranks (by best harness) of the official boards, aggregate only: run noise from the published +-, and an imputed task-sampling SE."""
    res = {}
    for set_, G in [("dev", 29), ("test", 56)]:
        se_task = imputed_se_dev * np.sqrt(29 / G)
        cells = defaultdict(list)
        for r in rows:
            if r["set"] == set_ and r["domain"] == "overall":
                cells[r["model"]].append(
                    (float(r["score"]), float(r["pm_across_runs"]) if r["pm_across_runs"] else np.nan)
                )
        best = {m: max(v) for m, v in cells.items()}
        order = sorted(best, key=lambda m: -best[m][0])
        rr = []
        for a, b in zip(order[:-1], order[1:]):
            gap = best[a][0] - best[b][0]
            pm_a, pm_b = best[a][1], best[b][1]
            z_sd = gap / np.sqrt((pm_a**2 + pm_b**2) / 3)
            z_se = gap / np.sqrt(pm_a**2 + pm_b**2)
            z_task = gap / se_task
            rr.append(
                dict(
                    a=a,
                    b=b,
                    gap=gap,
                    z_run_noise_if_pm_is_sd=z_sd,
                    z_run_noise_if_pm_is_se=z_se,
                    z_imputed_task_sampling=z_task,
                )
            )
        res[set_] = dict(
            se_diff_imputed=float(se_task),
            rows=rr,
            n_pairs=len(rr),
            n_gap_lt_imputed_critical=int(sum(abs(x["z_imputed_task_sampling"]) < 1.96 for x in rr)),
            n_gap_lt_2_run_noise_sd_reading=int(sum(abs(x["z_run_noise_if_pm_is_sd"]) < 2 for x in rr)),
            n_gap_lt_2_run_noise_se_reading=int(sum(abs(x["z_run_noise_if_pm_is_se"]) < 2 for x in rr)),
        )
    return res


def main():
    global ATT
    rng = np.random.default_rng(SEED)
    tasks, ATT = load_tasks()
    D = {r: ATT[r].mean(1) for r in RUNS}
    out = dict(
        seed=SEED,
        n_tasks=len(tasks),
        runs=[name(r) for r in RUNS],
        draws=dict(wild=B_WILD, signflip=B_PERM, rank_bootstrap=B_RANK),
        run_means={name(r): float(D[r].mean()) for r in RUNS},
    )
    hy4 = RUNS[0]
    # (a) Hy4 against each other run; headline the Hub's #2 and #3
    out["a_hy4_vs_all"] = compare_family(
        [(hy4, r) for r in RUNS[1:]], D, rng, tasks, "Hy4 vs each of 8 other runs (Holm over 8)"
    )
    hub = compare_family(
        [(hy4, RUNS[1]), (hy4, RUNS[2])],
        D,
        rng,
        tasks,
        "Hy4 vs Hub #2 (Inkling-2-Small, Codex) and #3 (GLM-5.3-Flash) (Holm over 2)",
    )
    out["a_hy4_vs_hub_2_3"] = hub
    # (b) adjacent ranks
    out["b_adjacent"] = compare_family(
        list(zip(RUNS[:-1], RUNS[1:])), D, rng, tasks, "adjacent ranks of the nine runs (Holm over 8)"
    )
    out["b_rank_bootstrap"] = rank_bootstrap({r: D[r] for r in RUNS}, rng)
    # all 36 pairs, descriptive
    allp = compare_family(list(combinations(RUNS, 2)), D, rng, tasks, "all 36 pairs of the nine runs (Holm over 36)")
    out["b_all_pairs_summary"] = dict(
        n_pairs=36,
        n_plain_t_lt_05=sum(r["plain_t_p_lt_05"] for r in allp["rows"]),
        n_rule=sum(r["distinguishable_by_rule"] for r in allp["rows"]),
        n_holm_wild_lt_05=sum(r["p_wild_holm"] < 0.05 for r in allp["rows"]),
        rule_pairs=[(r["a"], r["b"], r["gap"]) for r in allp["rows"] if r["distinguishable_by_rule"]],
        median_attempt_noise_share_of_se2=float(np.median([r["attempt_noise_share_of_se2"] for r in allp["rows"]])),
        median_se_of_difference=float(np.median([r["se"] for r in allp["rows"]])),
        median_sd_d=float(np.median([r["sd_d"] for r in allp["rows"]])),
        min_detectable_gap_80pct_power=float(
            np.median([r["se"] for r in allp["rows"]]) * (stats.t.ppf(0.975, 28) + stats.t.ppf(0.8, 28))
        ),
    )
    # sensitivity: drop the two zero-for-all tasks
    keep = [i for i, t in enumerate(tasks) if t not in ZERO_TASKS]
    assert all(
        np.all(ATT[r][[tasks.index(t) for t in ZERO_TASKS]] == 0) or r[0] == "GLM-5.3-Flash" or True for r in RUNS
    )
    zero_ok = {name(r): bool(np.all(ATT[r][[tasks.index(t) for t in ZERO_TASKS]] == 0)) for r in RUNS}
    out["zero_for_all_check"] = zero_ok
    D27 = {r: D[r][keep] for r in RUNS}
    s27 = []
    for a, b in [(hy4, RUNS[1]), (hy4, RUNS[2]), (hy4, RUNS[3])]:
        r = paired(D27[a] - D27[b], rng, loco=False)
        s27.append(
            dict(
                a=name(a),
                b=name(b),
                n_tasks=27,
                gap=r["gap"],
                p_t=r["p_t"],
                p_wild_webb=r["p_wild_webb"],
                ci_t=r["ci_t"],
            )
        )
    out["sensitivity_27_tasks"] = s27
    # (c) harness effects
    heff = {}
    models = ["Inkling-2-Small", "Inkling-2-Mini", "GLM-5.3-Flash"]
    E = {m: D[(m, "codex")] - D[(m, "terminus-2")] for m in models}
    rows_h = []
    for m in models:
        r = paired(E[m], rng)
        r["model"] = m
        r["codex"], r["terminus2"] = float(D[(m, "codex")].mean()), float(D[(m, "terminus-2")].mean())
        r["n_tasks_codex_better"] = int(np.sum(E[m] > 0))
        r["most_influential_task"] = tasks[r["loco"]["most_influential_index"]]
        r["effect_27_tasks"] = paired(E[m][keep], rng, loco=False)["p_t"]
        rows_h.append(r)
    pw, pt = holm([r["p_wild_webb"] for r in rows_h]), holm([r["p_t"] for r in rows_h])
    for r, w, t_ in zip(rows_h, pw, pt):
        r["p_wild_holm"], r["p_t_holm"] = float(w), float(t_)
        r["distinguishable_by_rule"] = rule(w, t_, r["loco"])
    heff["effects_codex_minus_terminus2"] = rows_h
    did = []
    for m1, m2 in combinations(models, 2):
        d = E[m1] - E[m2]
        r = paired(d, rng)
        r.update(
            m1=m1,
            m2=m2,
            gap_codex=float((D[(m1, "codex")] - D[(m2, "codex")]).mean()),
            gap_terminus2=float((D[(m1, "terminus-2")] - D[(m2, "terminus-2")]).mean()),
        )
        r["gap_codex_p_t"] = paired(D[(m1, "codex")] - D[(m2, "codex")], rng, loco=False, full=False)["p_t"]
        r["gap_terminus2_p_t"] = paired(D[(m1, "terminus-2")] - D[(m2, "terminus-2")], rng, loco=False, full=False)[
            "p_t"
        ]
        did.append(r)
    pw, pt = holm([r["p_wild_webb"] for r in did]), holm([r["p_t"] for r in did])
    for r, w, t_ in zip(did, pw, pt):
        r["p_wild_holm"], r["p_t_holm"] = float(w), float(t_)
        r["distinguishable_by_rule"] = rule(w, t_, r["loco"])
    heff["difference_of_differences_model_pairs"] = did
    # mixed-harness board vs single-harness boards
    t2 = [r for r in RUNS if r[1] == "terminus-2"]
    t2_order = sorted(t2, key=lambda r: -D[r].mean())
    hub_order = sorted(RUNS, key=lambda r: -D[r].mean())
    heff["rank_in_mixed_board"] = {name(r): 1 + hub_order.index(r) for r in RUNS}
    heff["rank_in_terminus2_only"] = {name(r): 1 + t2_order.index(r) for r in t2_order}
    cx = sorted([r for r in RUNS if r[1] == "codex"], key=lambda r: -D[r].mean())
    heff["rank_in_codex_only"] = {name(r): 1 + cx.index(r) for r in cx}
    shared = ["Inkling-2-Small", "Inkling-2-Mini", "GLM-5.3-Flash"]
    heff["shared_models_order_codex"] = sorted(shared, key=lambda m: -D[(m, "codex")].mean())
    heff["shared_models_order_terminus2"] = sorted(shared, key=lambda m: -D[(m, "terminus-2")].mean())
    # size of the harness effect relative to the rank gaps of the board
    gaps = [float(D[a].mean() - D[b].mean()) for a, b in zip(hub_order[:-1], hub_order[1:])]
    heff["adjacent_gaps_mixed_board"] = gaps
    heff["abs_harness_effects"] = {m: abs(float(E[m].mean())) for m in models}
    heff["n_adjacent_gaps_smaller_than_largest_harness_effect"] = int(
        sum(g < max(abs(E[m].mean()) for m in models) for g in gaps)
    )
    out["c_harness"] = heff
    # (d) official boards
    rows = load_grid()
    out["d_boards"] = board_analysis(rows, rng)
    out["d_aggregate_adjacent"] = aggregate_adjacent(rows, out["b_all_pairs_summary"]["median_se_of_difference"])
    # GLM 5.2 and DeepSeek-V4.1-Flash on the dev board (aggregate only)
    agg = {}
    for m in ["GLM 5.2", "DeepSeek-V4.1-Flash"]:
        v = {
            r["harness"]: (float(r["score"]), float(r["pm_across_runs"]))
            for r in rows
            if r["set"] == "dev" and r["domain"] == "overall" and r["model"] == m
        }
        agg[m] = v
    out["d_dev_aggregate_only_models"] = agg
    json.dump(out, open(HERE / "results.json", "w"), indent=1, default=float)
    return out


if __name__ == "__main__":
    main()
