"""Crossed problems x languages analysis on real MGSM per-item outputs
(PREREG-ADDENDUM-3-MGSM-REAL.md, written before any data were read).

Data: Meta's gated `meta-llama/Llama-3.1-{405B,70B,8B}-Instruct-evals` datasets (Details_mgsm*.parquet*).
They are downloaded to data/meta_llama_evals/ (git-ignored; never commit them: licence). Only aggregate results
are written to results/mgsm_real.json. Built with Llama; data (c) Meta, used under Meta's licence.

Token: HF_TOKEN from the environment, else the cached login at ~/.cache/huggingface/token (never printed).

  python independent/mgsm_real.py --download      # fetch files (needs access + token)
  python independent/mgsm_real.py --schema        # step 1: columns, row counts, language values; no outcomes
  python independent/mgsm_real.py                 # analysis (stops if the schema mapping is ambiguous)
"""
import argparse
import hashlib
import json
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import smallcluster as sc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "meta_llama_evals"
OUT = ROOT / "results" / "mgsm_real.json"
REPOS = {"405B": "meta-llama/Llama-3.1-405B-Instruct-evals",
         "70B": "meta-llama/Llama-3.1-70B-Instruct-evals",
         "8B": "meta-llama/Llama-3.1-8B-Instruct-evals"}
P_EXPECTED = 250
LANG_CANDIDATES = ["subtask_name", "language", "lang"]
CORRECT_CANDIDATES = ["is_correct", "correct", "pass", "exact_match"]
EXPECTED_CANDIDATES = ["input_correct_responses", "target", "answer", "expected_answer"]
PARSED_CANDIDATES = ["output_parsed_answer", "parsed_answer", "prediction"]


def token():
    t = os.environ.get("HF_TOKEN")
    if t:
        return t
    f = Path.home() / ".cache" / "huggingface" / "token"
    return f.read_text().strip() if f.exists() else None


def download():
    from huggingface_hub import hf_hub_download, list_repo_files
    tok = token()
    if not tok:
        sys.exit("No HF token: set HF_TOKEN or log in (~/.cache/huggingface/token is missing).")
    for tag, repo in REPOS.items():
        files = [f for f in list_repo_files(repo, repo_type="dataset", token=tok)
                 if "mgsm" in f.lower() and "details" in f.lower() and "metrics_details" not in f.lower()]
        print(tag, "files:", files)
        for f in files:
            hf_hub_download(repo, f, repo_type="dataset", token=tok, local_dir=DATA / tag)


def read_frames():
    out = {}
    for tag in REPOS:
        fs = sorted((DATA / tag).rglob("*mgsm*Details*")) or sorted((DATA / tag).rglob("Details_mgsm*"))
        fs = [f for f in fs if f.is_file() and "metrics_details" not in f.name.lower()]
        if not fs:
            sys.exit(f"No MGSM details file under {DATA / tag}; run --download first.")
        out[tag] = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    return out


def pick(cols, cands, what):
    hit = [c for c in cands if c in cols]
    if len(hit) != 1:
        sys.exit(f"Ambiguous or missing {what} column (candidates found: {hit}; columns: {list(cols)}). "
                 "Stop: fix the mapping in this script without looking at outcomes.")
    return hit[0]


def schema_report(frames):
    for tag, df in frames.items():
        print(tag, "rows", len(df), "columns", list(df.columns))
        for c in LANG_CANDIDATES:
            if c in df.columns:
                print("  ", c, "values:", df[c].value_counts().to_dict())


def build_matrices(frames):
    """Return {model: (P, L) 0/1 array}, languages list, log. Problems aligned by row order within language."""
    log, per_model = [], {}
    for tag, df in frames.items():
        lc = pick(df.columns, LANG_CANDIDATES, "language")
        cc = pick(df.columns, CORRECT_CANDIDATES, "correct") if any(c in df.columns for c in CORRECT_CANDIDATES) else None
        ec = pick(df.columns, EXPECTED_CANDIDATES, "expected answer")
        per_model[tag] = {}
        for lang, g in df.groupby(lc, sort=True):
            g = g.reset_index(drop=True)
            if len(g) != P_EXPECTED:
                log.append(f"{tag}/{lang}: {len(g)} rows, dropped")
                continue
            if cc is not None:
                corr = g[cc].astype(float).to_numpy()
            else:
                pc = pick(df.columns, PARSED_CANDIDATES, "parsed answer")
                corr = (g[pc].astype(str).str.strip() == g[ec].astype(str).str.strip()).astype(float).to_numpy()
            per_model[tag][lang] = (corr, g[ec].astype(str).str.strip().to_numpy())
    langs = sorted(set.intersection(*[set(v) for v in per_model.values()]))
    keep = []
    for lang in langs:
        ref = per_model["405B"][lang][1]
        ok = all((per_model[t][lang][1] == ref).all() for t in per_model)
        if ok:
            keep.append(lang)
        else:
            log.append(f"{lang}: expected answers differ across models, dropped")
    # answers must also agree across languages (same problem at same index)
    base = per_model["405B"][keep[0]][1] if keep else None
    final = []
    for lang in keep:
        if (per_model["405B"][lang][1] == base).all():
            final.append(lang)
        else:
            log.append(f"{lang}: expected answers differ from {keep[0]} at some index, dropped")
    if len(final) < 2:
        sys.exit(f"Fewer than 2 usable languages after checks: {log}")
    mats = {t: np.stack([per_model[t][lang][0] for lang in final], 1) for t in per_model}
    return mats, final, log


def analyse_pair(CA, CB, langs):
    """CA, CB: (P, L) 0/1. Paired difference analysis, estimators of mgsm_crossed.py with t(L-1)."""
    D = CA - CB
    P, L = D.shape
    n = P * L
    m, V2, vr, vc, ve = sc.twoway_cgm(D[None])
    m, V2, vr, vc, ve = float(m[0]), float(V2[0]), float(vr[0]), float(vc[0]), float(ve[0])
    E = D - m
    v_iid = float(np.sum(E**2) / (n - 1) / n)
    tc, zc = stats.t.ppf(0.975, L - 1), stats.norm.ppf(0.975)
    est = {"iid_z": (v_iid, zc), "problem_cluster_z": (vr, zc), "language_cluster_t": (vc, tc), "two_way_t": (V2, tc)}
    res = {"gap_pts": 100 * m, "languages": L, "problems": P,
           "estimators": {k: {"se_pts": 100 * np.sqrt(v), "ci95_pts": [100 * (m - c * np.sqrt(v)), 100 * (m + c * np.sqrt(v))],
                              "excludes_zero": bool(abs(m) > c * np.sqrt(v))} for k, (v, c) in est.items()}}
    res["se_ratio_two_way_over_problem"] = float(np.sqrt(V2 / vr))
    res["se_ratio_iid_over_problem"] = float(np.sqrt(v_iid / vr))
    widest = max(est, key=lambda k: est[k][0] * est[k][1] ** 2)
    res["widest_interval"] = widest
    gl = D.mean(0)
    se_l = D.std(0, ddof=1) / np.sqrt(P)
    per = []
    for j, lang in enumerate(langs):
        b = int(((CA[:, j] == 1) & (CB[:, j] == 0)).sum())
        c_ = int(((CA[:, j] == 0) & (CB[:, j] == 1)).sum())
        per.append({"language": lang, "gap_pts": 100 * float(gl[j]), "se_pts": 100 * float(se_l[j]),
                    "problems_a_only": b, "problems_b_only": c_,
                    "exact_mcnemar_p": float(stats.binomtest(b, b + c_, 0.5).pvalue) if b + c_ else 1.0,
                    "abs_gap_problems": int(abs(b - c_))})
    res["per_language"] = per
    res["n_languages_abs_gap_le_5_problems"] = int(sum(p["abs_gap_problems"] <= 5 for p in per))
    res["n_languages_significant_exact_mcnemar_5pct"] = int(sum(p["exact_mcnemar_p"] < 0.05 for p in per))
    res["observed_sd_of_language_gaps_pts"] = float(100 * gl.std(ddof=1))
    nc = float(gl.var(ddof=1) - np.mean(se_l**2))
    res["noise_corrected_between_language_sd_pts"] = float(100 * np.sqrt(max(nc, 0)))
    loo = [float(np.delete(D, j, 1).mean()) * 100 for j in range(L)]
    res["leave_one_language_out_gap_range_pts"] = [min(loo), max(loo)]
    res["variance_shares_of_two_way"] = {"problem": vr, "language": vc, "cell": ve, "two_way_total": V2}
    return res


def predictions_check(models, pairs):
    """Evaluate the pre-stated predictions P0-P7 mechanically; returns {id: bool or value}."""
    g = {k: v for k, v in pairs.items()}
    acc = models
    out = {"P0": {"405B": 88 <= acc["405B"] <= 94, "70B": 83 <= acc["70B"] <= 90, "8B": 60 <= acc["8B"] <= 74}}
    big = ["405B-8B", "70B-8B"]
    out["P1"] = all(g[p]["gap_pts"] > 12 and all(e["excludes_zero"] for e in g[p]["estimators"].values()) for p in big)
    a = g["405B-70B"]
    out["P2"] = 2 <= a["gap_pts"] <= 6 and a["estimators"]["problem_cluster_z"]["excludes_zero"]
    out["P3"] = {"ratio_ge_1.2": a["se_ratio_two_way_over_problem"] >= 1.2,
                 "two_way_includes_zero_problem_does_not": (not a["estimators"]["two_way_t"]["excludes_zero"])
                 and a["estimators"]["problem_cluster_z"]["excludes_zero"]}
    b = g["70B-8B"]
    out["P4"] = (b["observed_sd_of_language_gaps_pts"] >= 5 and b["noise_corrected_between_language_sd_pts"] >= 3
                 and b["se_ratio_two_way_over_problem"] >= 1.2)
    out["P5"] = (a["n_languages_significant_exact_mcnemar_5pct"] < a["languages"] / 2
                 and a["n_languages_abs_gap_le_5_problems"] >= 1)
    out["P6"] = all(v["se_ratio_iid_over_problem"] < 1 for v in g.values())
    out["P7"] = {"language_never_widest": all(v["widest_interval"] != "language_cluster_t" for v in g.values()),
                 "two_way_widest_in_at_least_2_of_3": sum(v["widest_interval"] == "two_way_t" for v in g.values()) >= 2}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--schema", action="store_true")
    a = ap.parse_args()
    if a.download:
        return download()
    frames = read_frames()
    if a.schema:
        return schema_report(frames)
    mats, langs, log = build_matrices(frames)
    shas = {t: hashlib.sha256(m.astype(np.uint8).tobytes()).hexdigest() for t, m in mats.items()}
    acc = {t: 100 * float(m.mean()) for t, m in mats.items()}
    pairs = {f"{x}-{y}": analyse_pair(mats[x], mats[y], langs) for x, y in combinations(["405B", "70B", "8B"], 2)}
    out = {"attribution": "Built with Llama. Per-item data (c) Meta, used under Meta's licence; not redistributed here.",
           "addendum": "PREREG-ADDENDUM-3-MGSM-REAL.md", "languages": langs, "problems": P_EXPECTED, "load_log": log,
           "mean_accuracy_pct": acc, "accuracy_by_language_pct": {t: {l: 100 * float(m[:, j].mean()) for j, l in enumerate(langs)}
                                                                   for t, m in mats.items()},
           "matrix_sha256": shas, "pairs": pairs, "predictions": predictions_check(acc, pairs),
           "design_fact": {"smallest_exact_mcnemar_p_gap_of_5_of_250": 0.0625, "gap_of_6": 0.03125}}
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("languages", "mean_accuracy_pct", "predictions")}, indent=1))


if __name__ == "__main__":
    main()
