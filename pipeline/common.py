"""Shared constants for the Open LLM Leaderboard v1 pipeline."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SNAP = ROOT / "data" / "snapshot"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

ORG = "open-llm-leaderboard-old"
CONTENTS_REPO = f"{ORG}/contents"
CONTENTS_REV = "791ca1c841030008c6c266562c2b88c9b7196550"
CONTENTS_FILE = "data/train-00000-of-00001-96886cb34a7bc800.parquet"
SEED = 20261204
N_PER_DECILE = 44
N_TOP = 60
PARITY_TOL = 0.05  # points on a 0-100 scale

# benchmark -> (task-name regex inside details_harness|<task>|<shots>, metric column, contents column)
BENCHMARKS = {
    "arc": (r"arc:challenge", 25, "acc_norm", "ARC"),
    "hellaswag": (r"hellaswag", 10, "acc_norm", "HellaSwag"),
    "mmlu": (r"hendrycksTest-[a-z_]+", 5, "acc", "MMLU"),
    "truthfulqa": (r"truthfulqa:mc", 0, "mc2", "TruthfulQA"),
    "winogrande": (r"winogrande", 5, "acc", "Winogrande"),
    "gsm8k": (r"gsm8k", 5, "acc", "GSM8K"),
}
BENCH_ORDER = list(BENCHMARKS)
LABELS = {
    "arc": "ARC",
    "hellaswag": "HellaSwag",
    "mmlu": "MMLU",
    "truthfulqa": "TruthfulQA",
    "winogrande": "Winogrande",
    "gsm8k": "GSM8K",
    "average": "Average",
}
