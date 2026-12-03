import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))

import fetch_oll_v1 as fetch  # noqa: E402
from build_matrices import activity_label, content_hash  # noqa: E402

CARD = """---
pretty_name: Evaluation run of x/y
configs:
- config_name: harness_gsm8k_5
  data_files:
  - split: 2023_10_25T23_48_21.884715
    path:
    - '**/details_harness|gsm8k|5_2023-10-25T23-48-21.884715.parquet'
  - split: latest
    path:
    - '**/details_harness|gsm8k|5_2023-12-02T13-02-14.153054.parquet'
- config_name: harness_hendrycksTest_anatomy_5
  data_files:
  - split: latest
    path:
    - '**/details_harness|hendrycksTest-anatomy|5_2023-09-27T15-30-59.039834.parquet'
- config_name: results
  data_files:
  - split: latest
    path:
    - results_2023-12-02T13-02-14.153054.parquet
---
# card
"""


def test_latest_split_is_parsed_from_the_card():
    latest = fetch.latest_from_readme(CARD)
    assert latest["gsm8k|5"].endswith("gsm8k|5_2023-12-02T13-02-14.153054.parquet")
    chosen = fetch.chosen_from_latest(latest)
    assert [t for t, _ in chosen["mmlu"]] == ["hendrycksTest-anatomy"]
    assert chosen["arc"] == []


def test_candidate_paths_cover_both_folder_styles():
    c = fetch._candidates("**/details_harness|arc:challenge|25_2023-08-19T16-35-46.942696.parquet")
    assert c[0].startswith("2023-08-19T16-35-46.942696/")
    assert c[1].startswith("2023-08-19T16:35:46.942696/")


def test_sample_is_deterministic_and_stratified():
    rng = np.random.default_rng(0)
    n = 2000
    df = pd.DataFrame(
        {
            "eval_name": [f"m{i}" for i in range(n)],
            "fullname": [f"o/m{i}" for i in range(n)],
            "Average ⬆️": rng.random(n) * 80,
        }
    )
    for col in ("ARC", "HellaSwag", "MMLU", "TruthfulQA", "Winogrande", "GSM8K"):
        df[col] = 50.0
    a, b = fetch.draw_sample(df), fetch.draw_sample(df.sample(frac=1, random_state=1))
    assert sorted(a.eval_name) == sorted(b.eval_name)
    assert a.in_random.sum() == 440 and a.in_top.sum() == 60
    assert a[a.in_random].groupby("decile").size().eq(44).all()


def test_content_hash_ignores_row_order_and_activity_label():
    df = pd.DataFrame({"bench": ["arc", "arc"], "task": ["t", "t"], "key": ["a:0", "b:0"], "score": [1.0, 0.0]})
    assert content_hash(df) == content_hash(df.iloc[::-1])
    assert activity_label("Washing face: A girl stands") == "Washing face"
    assert activity_label("no label here") is None
