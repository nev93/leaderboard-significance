"""Replication checks against the three prior analyses of the archived Open LLM Leaderboard v1.

(1) Kotawala (arXiv 2605.30315), section 6.1: five 7-8B models x four tasks, 40 pairs, "unresolved" = the
    McNemar Wald statistic |T| < z_.975 + z_.8 = 2.80 (resolution ratio q < 1). Re-run on the same five models.
    The same criterion is then applied to the random sample R of this repository, by gap bin.
(2) Kankaras (Zenodo 10.5281/zenodo.23007588), Table 4: OLL v1 MMLU, share of pairs distinguishable, error on
    a score, top-five pairs. Our analogues, on R and on the top set T.
(3) Vaatainen (Zenodo 10.5281/zenodo.22839458): resolution bound delta >= 2.80 sqrt(d/n); we check that every
    pair of R at or above the bound is significant (p < 0.05) under the exact McNemar test.

Writes results/replication_prior.json and results/replication_kotawala_pairs.csv.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RAW, RESULTS  # noqa: E402
from fetch_oll_v1 import fetch_model  # noqa: E402
from load import load_snapshot  # noqa: E402

from evalstats.design import mcnemar_pairwise, upper  # noqa: E402
from evalstats.multiple import benjamini_hochberg  # noqa: E402

KOT_MODELS = [
    "meta-llama/Meta-Llama-3-8B",
    "meta-llama/Meta-Llama-3-8B-Instruct",
    "mistralai/Mistral-7B-Instruct-v0.2",
    "google/gemma-7b",
    "google/gemma-7b-it",
]
KOT_BENCH = ["arc", "hellaswag", "winogrande", "gsm8k"]
CRIT = stats.norm.ppf(0.975) + stats.norm.ppf(0.8)  # 2.80


def wald(x, y):
    a = int(np.sum((x == 1) & (y == 0)))
    b = int(np.sum((x == 0) & (y == 1)))
    return a, b, (a - b) / np.sqrt(a + b) if a + b else 0.0


def kotawala(out):
    d = RAW / "replication"
    frames = {}
    for name in KOT_MODELS:
        row = pd.Series(
            {
                "eval_name": name.replace("/", "_"),
                "fullname": name,
                "details_repo": "open-llm-leaderboard-old/details_" + name.replace("/", "__"),
            }
        )
        meta = fetch_model(row, d)
        assert meta["status"] == "ok", (name, meta["status"])
        frames[name] = pd.read_parquet(d / f"{row['eval_name']}.parquet")
    recs = []
    for b in KOT_BENCH:
        scores = {}
        for name, df in frames.items():
            x = df[df.bench == b].sort_values("key").set_index("key").score
            scores[name] = x
        keys = set.intersection(*[set(s.index) for s in scores.values()])
        for m1, m2 in itertools.combinations(KOT_MODELS, 2):
            x = scores[m1].loc[sorted(keys)].to_numpy()
            y = scores[m2].loc[sorted(keys)].to_numpy()
            a, bb, T = wald(x, y)
            n = len(keys)
            p_asym = float(stats.chi2.sf((a - bb) ** 2 / (a + bb), 1)) if a + bb else 1.0
            p_exact = float(min(1.0, 2 * stats.binom.cdf(min(a, bb), a + bb, 0.5))) if a + bb else 1.0
            recs.append(
                {
                    "bench": b,
                    "model_1": m1,
                    "model_2": m2,
                    "n_items": n,
                    "delta_pp": 100 * (x.mean() - y.mean()),
                    "n_12": a,
                    "n_21": bb,
                    "wald_T": T,
                    "unresolved_q_lt_1": bool(abs(T) < CRIT),
                    "p_asymptotic": p_asym,
                    "p_exact": p_exact,
                }
            )
    df = pd.DataFrame(recs)
    df.to_csv(RESULTS / "replication_kotawala_pairs.csv", index=False, float_format="%.6g")
    pair = {"google/gemma-7b", "meta-llama/Meta-Llama-3-8B"}
    g = df[(df.bench == "hellaswag") & df.apply(lambda r: {r.model_1, r.model_2} == pair, axis=1)]
    gap = df.delta_pp.abs()
    out["kotawala_same_models"] = {
        "n_pairs": int(len(df)),
        "n_unresolved": int(df.unresolved_q_lt_1.sum()),
        "by_bench_unresolved": df.groupby("bench").unresolved_q_lt_1.sum().astype(int).to_dict(),
        "unresolved_gap_le_2pp": [int(df.unresolved_q_lt_1[gap <= 2].sum()), int((gap <= 2).sum())],
        "unresolved_gap_2_5pp": [
            int(df.unresolved_q_lt_1[(gap > 2) & (gap <= 5)].sum()),
            int(((gap > 2) & (gap <= 5)).sum()),
        ],
        "unresolved_gap_gt_5pp": [int(df.unresolved_q_lt_1[gap > 5].sum()), int((gap > 5).sum())],
        "hellaswag_gemma7b_vs_llama3_8b": g.iloc[0].to_dict() if len(g) else None,
        "published": {"n_pairs": 40, "n_unresolved": 11},
    }


def wald_matrix(X):
    P, n_ab, n_ba = mcnemar_pairwise(X)
    k = n_ab + n_ba
    with np.errstate(divide="ignore", invalid="ignore"):
        T = np.where(k > 0, (n_ab - n_ba) / np.sqrt(np.maximum(k, 1)), 0.0)
    return P, n_ab, n_ba, T


def ours(out):
    models, benches = load_snapshot()
    R = np.flatnonzero(models.in_random.to_numpy())
    # (1b) Kotawala's criterion on R (four tasks), by gap bin
    gaps, unres = [], []
    per_bench = {}
    for b in KOT_BENCH:
        X = benches[b].X[R]
        _, n_ab, n_ba, T = wald_matrix(X)
        gp = 100 * np.abs(upper(n_ab - n_ba)) / X.shape[1]
        u = np.abs(upper(T)) < CRIT
        gaps.append(gp)
        unres.append(u)
        per_bench[b] = float(u.mean())
    gp, u = np.concatenate(gaps), np.concatenate(unres)
    out["kotawala_criterion_on_R"] = {
        "n_pairs": int(gp.size),
        "share_unresolved": float(u.mean()),
        "by_bench_share_unresolved": per_bench,
        "share_unresolved_by_gap": {
            lab: float(u[m].mean())
            for lab, m in (("<=2pp", gp <= 2), ("2-5pp", (gp > 2) & (gp <= 5)), (">5pp", gp > 5))
        },
        "n_pairs_by_gap": {
            lab: int(m.sum()) for lab, m in (("<=2pp", gp <= 2), ("2-5pp", (gp > 2) & (gp <= 5)), (">5pp", gp > 5))
        },
    }
    # (2) Kankaras-style MMLU
    X = benches["mmlu"].X[R]
    n = X.shape[1]
    P, n_ab, n_ba, _ = wald_matrix(X)
    p = upper(P)
    sc = X.mean(axis=1)
    out["kankaras_style_mmlu_on_R"] = {
        "n_models": int(R.size),
        "n_items": int(n),
        "share_pairs_significant_exact_mcnemar": float((p < 0.05).mean()),
        "share_pairs_significant_BH_0.05": float(benjamini_hochberg(p, 0.05).mean()),
        "median_score_se_pts": float(100 * np.median(np.sqrt(sc * (1 - sc) / n))),
    }
    # top-five of the top set by MMLU score
    T_all = np.flatnonzero(
        models.in_top.to_numpy() & (models.fullname != "Contamination/contaminated_proof_7b_v1.0_safetensor")
    )
    Xt = benches["mmlu"].X[T_all]
    top5 = np.argsort(-Xt.mean(axis=1), kind="mergesort")[:5]
    Pt, *_ = mcnemar_pairwise(Xt[top5])
    out["kankaras_style_mmlu_on_R"]["top5_of_T_pairs_significant"] = [
        int((upper(Pt) < 0.05).sum()),
        int(upper(Pt).size),
    ]
    # (3) Vaatainen's bound: no significant pair below delta = 2.80 sqrt(d/n)
    viol, tot = 0, 0
    for b in ("arc", "hellaswag", "winogrande", "gsm8k", "mmlu"):
        Xb = benches[b].X[R]
        Pb, a_, c_, _ = wald_matrix(Xb)
        nb = Xb.shape[1]
        d = upper(a_ + c_) / nb
        delta = np.abs(upper(a_ - c_)) / nb
        above = delta >= CRIT * np.sqrt(d / nb)
        viol += int(np.sum(above & (upper(Pb) >= 0.05)))
        tot += int(above.sum())
    out["vaatainen_bound_on_R"] = {"pairs_at_or_above_bound": tot, "not_significant_at_5pct": viol}


def main() -> int:
    out = {}
    kotawala(out)
    ours(out)
    (RESULTS / "replication_prior.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
