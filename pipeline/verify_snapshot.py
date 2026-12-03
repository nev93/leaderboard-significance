"""S8: check the committed snapshot.

1. The SHA-256 of every snapshot file and array matches data/snapshot/manifest.json.
2. ``--refetch F``: re-download a random fraction F of models from Hugging Face at their pinned commits and
   check that their per-item content hash matches models.csv.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_oll_v1 as fetch  # noqa: E402
from build_matrices import content_hash  # noqa: E402
from common import BENCH_ORDER, SNAP  # noqa: E402


def check_hashes() -> bool:
    man = json.loads((SNAP / "manifest.json").read_text())
    ok = True
    for name, h in man["files"].items():
        got = hashlib.sha256((SNAP / name).read_bytes()).hexdigest()
        if got != h:
            print(f"MISMATCH {name}: {got} != {h}")
            ok = False
    for b in BENCH_ORDER:
        z = np.load(SNAP / f"{b}.npz", allow_pickle=False)
        got = hashlib.sha256(np.ascontiguousarray(z["X"]).tobytes()).hexdigest()
        if got != man["arrays"][b]["X_sha256"]:
            print(f"MISMATCH array {b}")
            ok = False
    print(f"snapshot hashes: {'OK' if ok else 'FAILED'} ({len(man['files'])} files, {len(BENCH_ORDER)} arrays)")
    return ok


def refetch(frac: float, seed: int) -> bool:
    models = pd.read_csv(SNAP / "models.csv")
    ok_models = models[models.status == "ok"].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    k = max(1, int(round(frac * len(ok_models))))
    pick = ok_models.iloc[np.sort(rng.choice(len(ok_models), k, replace=False))]
    tmp = Path(tempfile.mkdtemp())
    good = 0
    try:
        for _, r in pick.iterrows():
            row = pd.Series(
                {
                    "eval_name": r.eval_name,
                    "fullname": r.fullname,
                    "details_repo": fetch.ORG + "/details_" + r.fullname.replace("/", "__"),
                }
            )
            meta = fetch.fetch_model(row, tmp)
            if meta["status"] != "ok":
                print(f"  {r.eval_name}: refetch status {meta['status']}")
                continue
            if meta["revision"] != r.revision:
                print(f"  {r.eval_name}: repository moved ({r.revision[:8]} -> {meta['revision'][:8]})")
            h = content_hash(pd.read_parquet(tmp / f"{r.eval_name}.parquet"))
            same = h == r.content_sha256
            good += same
            print(f"  {r.eval_name}: {'match' if same else 'DIFFERENT'}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"refetch: {good}/{k} models reproduce their content hash")
    return good == k


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refetch", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args(argv)
    ok = check_hashes()
    if a.refetch > 0:
        ok = refetch(a.refetch, a.seed) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
