"""PREREG section 4: run-to-run noise of the archived harness.

For snapshot models whose dataset card lists more than one run of a (small) benchmark, compare the latest run
(the one used in the analysis) with the previous run on the same items. Reports the share of items whose score
changed and the median absolute change in the benchmark score. Environment changes between runs (library
versions, hardware, batch size) are part of what is measured; this is the variation a reader of the archived
board is exposed to, not a pure sampling-noise estimate.

Usage: python pipeline/rerun_noise.py [--max-models 60]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BENCHMARKS, ORG, RESULTS, SEED, SNAP  # noqa: E402
from fetch_oll_v1 import FILE_RE, HF, _candidates, _get, _norm_ts, read_task  # noqa: E402

SMALL = ["arc", "truthfulqa", "winogrande", "gsm8k"]


def runs_in_card(readme: str) -> dict[str, list[tuple[str, str]]]:
    """task|shots -> [(timestamp, path)] for every non-'latest' split, sorted by time."""
    meta = yaml.safe_load(readme.split("---", 2)[1]) or {}
    out: dict[str, list[tuple[str, str]]] = {}
    for cfg in meta.get("configs", []) or []:
        for df in cfg.get("data_files", []) or []:
            if df.get("split") == "latest":
                continue
            paths = df.get("path") or []
            for pth in [paths] if isinstance(paths, str) else paths:
                m = FILE_RE.search(pth)
                if m:
                    out.setdefault(f"{m.group('task')}|{m.group('shots')}", []).append((_norm_ts(m.group("ts")), pth))
    return {k: sorted(v) for k, v in out.items()}


def read_any(s, repo, rev, pattern, metric):
    last = None
    for path in _candidates(pattern):
        try:
            return read_task(s, repo, rev, path, metric)
        except Exception as e:  # noqa: BLE001
            last = e
    raise last


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-models", type=int, default=60)
    args = ap.parse_args()
    models = pd.read_csv(SNAP / "models.csv")
    pool = models[(models.status == "ok") & models.in_random].sort_values("eval_name")
    pool = pool.sample(frac=1.0, random_state=SEED)
    s = requests.Session()
    rows, n_checked, n_with_rerun = [], 0, 0
    for _, m in pool.iterrows():
        if n_with_rerun >= args.max_models:
            break
        repo = f"{ORG}/details_{m.fullname.replace('/', '__')}"
        r = _get(s, f"{HF}/datasets/{repo}/resolve/{m.revision}/README.md")
        n_checked += 1
        if r.status_code != 200:
            continue
        runs = runs_in_card(r.text)
        found = False
        for bench in SMALL:
            task_pat, shots, metric, _ = BENCHMARKS[bench]
            for key, lst in runs.items():
                task, sh = key.rsplit("|", 1)
                if int(sh) != shots or not __import__("re").match(rf"^{task_pat}$", task) or len(lst) < 2:
                    continue
                (ts0, p0), (ts1, p1) = lst[-2], lst[-1]
                try:
                    a = read_any(s, repo, m.revision, p0, metric).set_index("key").score
                    b = read_any(s, repo, m.revision, p1, metric).set_index("key").score
                except Exception as e:  # noqa: BLE001
                    rows.append({"model": m.fullname, "bench": bench, "error": repr(e)[:120]})
                    continue
                if set(a.index) != set(b.index):
                    rows.append({"model": m.fullname, "bench": bench, "error": "item sets differ"})
                    continue
                b = b.loc[a.index]
                found = True
                rows.append(
                    {
                        "model": m.fullname,
                        "bench": bench,
                        "run_prev": ts0,
                        "run_last": ts1,
                        "n_items": int(a.size),
                        "share_items_changed": float(np.mean(~np.isclose(a.to_numpy(), b.to_numpy()))),
                        "abs_change_pts": float(100 * abs(a.mean() - b.mean())),
                    }
                )
        n_with_rerun += found
        print(n_checked, n_with_rerun, flush=True)
    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "rerun_noise.csv", index=False, float_format="%.6g")
    ok = df[df.get("error").isna()] if "error" in df else df
    summ = {"n_models_checked": n_checked, "n_models_with_two_runs": int(ok.model.nunique()), "by_bench": {}}
    for b, g in ok.groupby("bench"):
        summ["by_bench"][b] = {
            "n_model_runs_pairs": int(len(g)),
            "share_pairs_any_item_changed": float((g.share_items_changed > 0).mean()),
            "median_share_items_changed_among_changed": float(g.share_items_changed[g.share_items_changed > 0].median())
            if (g.share_items_changed > 0).any()
            else None,
            "median_abs_change_pts_among_changed": float(g.abs_change_pts[g.share_items_changed > 0].median())
            if (g.share_items_changed > 0).any()
            else None,
            "median_share_items_changed": float(g.share_items_changed.median()),
            "median_abs_change_pts": float(g.abs_change_pts.median()),
            "q90_abs_change_pts": float(g.abs_change_pts.quantile(0.9)),
            "max_abs_change_pts": float(g.abs_change_pts.max()),
        }
    (RESULTS / "rerun_noise.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
