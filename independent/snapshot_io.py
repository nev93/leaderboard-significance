"""Minimal reader for data/snapshot (no dependency on src/evalstats or pipeline/)."""
from pathlib import Path

import numpy as np
import pandas as pd

SNAP = Path(__file__).resolve().parents[1] / "data" / "snapshot"
BENCHES = ["arc", "hellaswag", "mmlu", "truthfulqa", "winogrande", "gsm8k"]
CONTAMINATED = "Contamination/contaminated_proof_7b_v1.0_safetensor"


def load():
    data = {}
    names = None
    for b in BENCHES:
        z = np.load(SNAP / f"{b}.npz")
        data[b] = {"X": z["X"].astype(float), "clusters": z["clusters"]}
        if names is None:
            names = z["models"]
        assert (z["models"] == names).all()
    meta = pd.read_csv(SNAP / "models.csv")
    meta = meta[meta.status == "ok"].set_index("eval_name").loc[names].reset_index()
    return meta, data


def score(data, b, rows):
    """Leaderboard score (proportion): MMLU macro over subjects, others mean over items."""
    X = data[b]["X"][rows]
    if b != "mmlu":
        return X.mean(1)
    c = data[b]["clusters"]
    return np.mean([X[:, c == g].mean(1) for g in np.unique(c)], axis=0)
