"""Exploratory slice: Gemma-family checkpoints (not pre-registered; see DEVIATIONS.md, entry 11).

Re-uses the pre-registered tests unchanged (pairwise_tests, rank_confidence_sets) on
  (a) the two official Google checkpoints google/gemma-7b and google/gemma-7b-it (per-item data fetched for the
      Kotawala replication, aligned to the snapshot item set),
  (b) the Gemma fine-tunes that have per-item data in the frozen snapshot, and
  (c) three non-Gemma 7-8B reference models from the same replication fetch.
No new compute beyond local statistics. Writes results/gemma_slice.json and results/gemma_slice_pairs.csv.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import CT, pairwise_tests  # noqa: E402
from common import BENCH_ORDER, RAW, RESULTS, SEED, SNAP  # noqa: E402
from load import Bench, average_design, load_snapshot  # noqa: E402

from evalstats.ranks import count_tiers, rank_confidence_sets  # noqa: E402

OFFICIAL = ["google/gemma-7b", "google/gemma-7b-it"]
REFERENCE = ["meta-llama/Meta-Llama-3-8B", "meta-llama/Meta-Llama-3-8B-Instruct", "mistralai/Mistral-7B-Instruct-v0.2"]
ALPHA = 0.05


def aligned_row(name: str, bench: str) -> np.ndarray:
    z = np.load(SNAP / f"{bench}.npz", allow_pickle=False)
    df = pd.read_parquet(RAW / "replication" / f"{name.replace('/', '_')}.parquet")
    x = df[df.bench == bench].set_index(["task", "key"]).score
    idx = pd.MultiIndex.from_arrays([z["tasks"], z["keys"]])
    row = x.reindex(idx)
    if row.isna().any():
        raise ValueError(f"{name} {bench}: {int(row.isna().sum())} snapshot items missing")
    return row.to_numpy(float)


def main() -> int:
    models, benches = load_snapshot()
    fine = models[models.fullname.str.contains("gemma", case=False)]
    names = list(fine.fullname) + OFFICIAL + REFERENCE
    family = [True] * len(fine) + [True] * len(OFFICIAL) + [False] * len(REFERENCE)
    rows_idx = list(fine.index)
    sub = {}
    for b in BENCH_ORDER:
        X = np.vstack([benches[b].X[rows_idx]] + [aligned_row(n, b)[None, :] for n in OFFICIAL + REFERENCE])
        sub[b] = Bench(b, X, benches[b].clusters, benches[b].tasks, benches[b].binary)
    m = len(names)
    allr = np.arange(m)
    fam = np.array([i for i in range(m) if family[i]])

    out = {
        "models": names,
        "n_snapshot_gemma_finetunes": len(fine),
        "n_official": len(OFFICIAL),
        "note": "exploratory, not pre-registered; pre-registered tests reused unchanged",
    }
    res = {}
    for target in ["average", CT] + BENCH_ORDER:
        D, SE, P = pairwise_tests(sub, allr, target)
        res[target] = (D, SE, P)
    D, SE, P = res["average"]
    score = average_design(sub, allr).scores()
    out["scores_average_pts"] = {n: round(100 * float(s), 3) for n, s in zip(names, score, strict=True)}

    # all pairs, Gemma family (official + fine-tunes)
    j, k = np.triu_indices(len(fam), 1)
    jj, kk = fam[j], fam[k]
    out["family_pairs"] = {
        "n_models": int(fam.size),
        "n_pairs": int(jj.size),
        "n_sig_average": int(np.sum(P[jj, kk] < ALPHA)),
        "n_sig_average_cluster_mmlu": int(np.sum(res[CT][2][jj, kk] < ALPHA)),
        "median_abs_gap_pts": float(np.median(100 * np.abs(D[jj, kk]))),
        "median_se_pts": float(np.median(100 * SE[jj, kk])),
    }
    unres = [
        (names[a], names[b], float(100 * abs(D[a, b])), float(100 * SE[a, b]), float(P[a, b]))
        for a, b in zip(jj, kk, strict=True)
        if P[a, b] >= ALPHA
    ]
    out["family_unresolved_pairs"] = unres

    # adjacent orderings in the Gemma family
    order = fam[np.argsort(-score[fam], kind="mergesort")]
    adj = []
    for a, b in zip(order[:-1], order[1:], strict=True):
        adj.append(
            {
                "hi": names[a],
                "lo": names[b],
                "gap_pts": float(100 * D[a, b]),
                "se_pts": float(100 * SE[a, b]),
                "p": float(P[a, b]),
                "sig": bool(P[a, b] < ALPHA),
            }
        )
    out["family_adjacent"] = adj
    out["family_adjacent_summary"] = {"n": len(adj), "n_sig": sum(a["sig"] for a in adj)}

    # rank sets within the Gemma family
    rs = rank_confidence_sets(average_design(sub, fam), n_boot=2000, seed=SEED)
    out["family_rank_sets"] = {
        names[fam[i]]: {
            "rank_best": int(rs.lower[i]),
            "rank_worst": int(rs.upper[i]),
            "score_pts": float(100 * rs.scores[i]),
        }
        for i in range(fam.size)
    }
    out["family_could_be_first"] = [names[fam[i]] for i in rs.could_be_top(1)]
    out["family_distinguishable_tiers"] = int(count_tiers(rs.better, rs.scores))

    # official pair and official vs references, per benchmark
    a, b = names.index(OFFICIAL[0]), names.index(OFFICIAL[1])
    out["official_7b_vs_7b_it"] = {
        t: {
            "gap_pts": float(100 * res[t][0][b, a]),
            "se_pts": float(100 * res[t][1][b, a]),
            "p": float(res[t][2][b, a]),
        }
        for t in ["average", CT] + BENCH_ORDER
    }
    refs = {}
    for o in OFFICIAL:
        for r in REFERENCE:
            ia, ib = names.index(o), names.index(r)
            refs[f"{o} - {r}"] = {
                t: {"gap_pts": float(100 * res[t][0][ia, ib]), "p": float(res[t][2][ia, ib])} for t in ["average"]
            }
    out["official_vs_reference_average"] = refs

    # minimum detectable gap on the Average for the Gemma-family pairs (normal approximation, as in the main analysis)
    se_med = float(np.median(SE[jj, kk]))
    out["mde_80_average_pts_at_median_se"] = float(100 * (1.959964 + 0.841621) * se_med)

    # all pairs table
    recs = []
    for t, (D_, SE_, P_) in res.items():
        for x, y in zip(*np.triu_indices(m, 1), strict=True):
            recs.append(
                {
                    "target": t,
                    "model_1": names[x],
                    "model_2": names[y],
                    "gap_pts": 100 * (D_[x, y]),
                    "se_pts": 100 * SE_[x, y],
                    "p": P_[x, y],
                }
            )
    pd.DataFrame(recs).to_csv(RESULTS / "gemma_slice_pairs.csv", index=False, float_format="%.10g")
    (RESULTS / "gemma_slice.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    print(
        json.dumps(
            {
                k: out[k]
                for k in [
                    "scores_average_pts",
                    "family_pairs",
                    "family_adjacent_summary",
                    "family_could_be_first",
                    "family_distinguishable_tiers",
                    "mde_80_average_pts_at_median_se",
                ]
            },
            indent=1,
        )
    )
    print(json.dumps(out["family_unresolved_pairs"], indent=1))
    print(json.dumps(out["family_adjacent"], indent=1))
    print(json.dumps(out["family_rank_sets"], indent=1))
    print(json.dumps(out["official_7b_vs_7b_it"], indent=1))
    print(json.dumps(out["official_vs_reference_average"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
