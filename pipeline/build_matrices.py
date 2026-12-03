"""S1b: parity gate, item alignment and the frozen snapshot (data/snapshot/).

Reads data/raw/models/*.parquet written by fetch_oll_v1.py, applies the pre-registered parity gate and
item-set check, and writes one matrix per benchmark plus models.csv and manifest.json.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BENCH_ORDER, BENCHMARKS, CONTENTS_REV, PARITY_TOL, RAW, SNAP  # noqa: E402
from fetch_oll_v1 import frame_ranks  # noqa: E402


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def content_hash(df: pd.DataFrame) -> str:
    """Hash of the per-item content (bench, task, key, score), independent of the parquet encoding."""
    d = df[["bench", "task", "key", "score"]].sort_values(["bench", "task", "key"]).reset_index(drop=True)
    buf = io.StringIO()
    d.to_csv(buf, index=False, float_format="%.10g")
    return sha256_bytes(buf.getvalue().encode())


def recompute(df: pd.DataFrame) -> dict[str, float]:
    out = {}
    for b in BENCH_ORDER:
        x = df[df.bench == b]
        out[b] = 100 * (x.groupby("task").score.mean().mean() if b == "mmlu" else x.score.mean())
    return out


def activity_label(example_head: str) -> str | None:
    if ": " in example_head:
        lab = example_head.split(": ", 1)[0]
        if 0 < len(lab) <= 60:
            return lab
    return None


def main() -> int:
    sample = pd.read_csv(RAW / "sample.csv")
    fr = frame_ranks(pd.read_parquet(RAW / "contents.parquet")).set_index("eval_name")
    rows, frames = [], {}
    for _, r in sample.iterrows():
        name = r["eval_name"]
        meta_p = RAW / "models" / f"{name}.json"
        rec = {
            "eval_name": name,
            "fullname": r["fullname"],
            "in_random": bool(r["in_random"]),
            "in_top": bool(r["in_top"]),
            "decile": int(r["decile"]),
            "published_average": float(r["Average ⬆️"]),
            "frame_rank": int(fr.at[name, "frame_rank"]),
            "available_on_hub": bool(r["Available on the hub"]),
        }
        for b in BENCH_ORDER:
            rec[f"published_{b}"] = float(r[BENCHMARKS[b][3]])
        if not meta_p.exists():
            rec["status"] = "not_fetched"
            rows.append(rec)
            continue
        meta = json.loads(meta_p.read_text())
        rec["revision"] = meta.get("revision")
        if meta["status"] != "ok":
            rec["status"] = meta["status"]
            rows.append(rec)
            continue
        df = pd.read_parquet(RAW / "models" / f"{name}.parquet")
        rec["content_sha256"] = content_hash(df)
        if df.score.isna().any():
            rec["status"] = "missing_scores"
            rows.append(rec)
            continue
        rc = recompute(df)
        bad = [b for b in BENCH_ORDER if abs(rc[b] - rec[f"published_{b}"]) > PARITY_TOL]
        for b in BENCH_ORDER:
            rec[f"recomputed_{b}"] = rc[b]
        rec["recomputed_average"] = float(np.mean([rc[b] for b in BENCH_ORDER]))
        rec["status"] = f"parity_{bad[0]}" if bad else "ok"
        rec["parity_failures"] = ";".join(bad)
        rows.append(rec)
        if not bad:
            frames[name] = df
    models = pd.DataFrame(rows)
    models["itemset_failures"] = ""

    # modal item set per benchmark, among parity-passing models
    keysets = {}
    for b in BENCH_ORDER:
        counts: dict[tuple, int] = {}
        per_model = {}
        for name, df in frames.items():
            x = df[df.bench == b]
            ks = tuple(sorted(zip(x.task, x.key, strict=True)))
            per_model[name] = ks
            counts[ks] = counts.get(ks, 0) + 1
        modal = max(counts, key=counts.get)
        keysets[b] = modal
        for name, ks in per_model.items():
            if ks != modal:
                i = models.index[models.eval_name == name][0]
                if models.at[i, "status"] == "ok":
                    models.at[i, "status"] = f"itemset_{b}"
                if models.at[i, "status"].startswith("itemset_"):
                    models.at[i, "itemset_failures"] = ";".join([x for x in (models.at[i, "itemset_failures"], b) if x])
    ok = models[models.status == "ok"].sort_values("eval_name")
    names = ok.eval_name.tolist()
    SNAP.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source": "huggingface.co/datasets/open-llm-leaderboard-old (details_* datasets, pinned per model)",
        "contents_revision": CONTENTS_REV,
        "n_models": len(names),
        "files": {},
        "arrays": {},
    }
    for b in BENCH_ORDER:
        tasks_keys = keysets[b]
        idx = {tk: i for i, tk in enumerate(tasks_keys)}
        X = np.empty((len(names), len(tasks_keys)), dtype=np.float64)
        heads = None
        for j, name in enumerate(names):
            x = frames[name][frames[name].bench == b]
            pos = np.array([idx[(t, k)] for t, k in zip(x.task, x.key, strict=True)])
            X[j, pos] = x.score.to_numpy()
            if heads is None:
                heads = np.empty(len(tasks_keys), dtype=object)
                heads[pos] = x.example_head.to_numpy()
        tasks = np.array([t for t, _ in tasks_keys])
        keys = np.array([k for _, k in tasks_keys])
        if b == "mmlu":
            clusters = np.array([t.replace("hendrycksTest-", "") for t in tasks])
        elif b == "hellaswag":
            labs = [activity_label(h) for h in heads]
            cover = np.mean([lab is not None for lab in labs])
            manifest["hellaswag_activity_label_coverage"] = float(cover)
            clusters = np.array([lab if lab is not None else "" for lab in labs])
        else:
            clusters = np.array([""] * len(keys))
        binary = bool(np.all((X == 0) | (X == 1)))
        Xs = X.astype(np.uint8) if binary else X.astype(np.float64)
        path = SNAP / f"{b}.npz"
        np.savez_compressed(path, X=Xs, keys=keys, tasks=tasks, clusters=clusters, models=np.array(names))
        manifest["files"][path.name] = sha256_bytes(path.read_bytes())
        manifest["arrays"][b] = {
            "shape": list(Xs.shape),
            "dtype": str(Xs.dtype),
            "X_sha256": sha256_bytes(np.ascontiguousarray(Xs).tobytes()),
            "keys_sha256": sha256_bytes("\n".join(keys).encode()),
        }
    models.to_csv(SNAP / "models.csv", index=False, float_format="%.6f")
    manifest["files"]["models.csv"] = sha256_bytes((SNAP / "models.csv").read_bytes())
    manifest["status_counts"] = models.status.value_counts().to_dict()
    manifest["status_counts_random"] = models[models.in_random].status.value_counts().to_dict()
    manifest["status_counts_top"] = models[models.in_top].status.value_counts().to_dict()
    (SNAP / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    print(
        json.dumps(
            {k: manifest[k] for k in ("n_models", "status_counts", "status_counts_random", "status_counts_top")},
            indent=1,
        )
    )
    print("hellaswag label coverage", manifest.get("hellaswag_activity_label_coverage"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
