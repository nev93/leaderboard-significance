"""Load the frozen snapshot and build the leaderboard designs."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BENCH_ORDER, SNAP  # noqa: E402

from evalstats.design import StratifiedDesign  # noqa: E402


@dataclass
class Bench:
    name: str
    X: np.ndarray  # models x items, float
    clusters: np.ndarray
    tasks: np.ndarray
    binary: bool

    def design(self, rows=None) -> StratifiedDesign:
        X = self.X if rows is None else self.X[rows]
        if self.name == "mmlu":
            return StratifiedDesign.macro(X, self.clusters)
        return StratifiedDesign.mean(X)


def load_snapshot(snap: Path = SNAP) -> tuple[pd.DataFrame, dict[str, Bench]]:
    models = pd.read_csv(snap / "models.csv")
    benches = {}
    names = None
    for b in BENCH_ORDER:
        z = np.load(snap / f"{b}.npz", allow_pickle=False)
        X = z["X"].astype(float)
        if names is None:
            names = z["models"].tolist()
        elif z["models"].tolist() != names:
            raise ValueError("model order differs between benchmark files")
        benches[b] = Bench(b, X, z["clusters"], z["tasks"], z["X"].dtype == np.uint8)
    ok = models[models.status == "ok"].set_index("eval_name").loc[names].reset_index()
    return ok, benches


def average_design(benches: dict[str, Bench], rows=None) -> StratifiedDesign:
    return StratifiedDesign.combine([benches[b].design(rows) for b in BENCH_ORDER])
