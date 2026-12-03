"""Gemma slice with an allowance for run-to-run noise (post-hoc, DEVIATIONS.md entry 12).

google/gemma-7b has two leaderboard rows, 63.75 and 64.29 (APPENDIX-GEMMA.md). Treating their 0.54-point
difference as one observation of run-to-run variation (per-model run SD = 0.54/sqrt(2)), a gap between two
models carries run noise with SD 0.54, added in quadrature to the item-level SE.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RUN_SD_GAP = 0.54
fam = json.load(open(ROOT / "results" / "gemma_slice.json"))["models"][:9]
d = pd.read_csv(ROOT / "results" / "gemma_slice_pairs.csv")
d = d[(d.target == "average") & d.model_1.isin(fam) & d.model_2.isin(fam)].copy()
d["se_with_run_noise"] = np.sqrt(d.se_pts**2 + RUN_SD_GAP**2)
d["p_with_run_noise"] = 2 * stats.norm.sf(np.abs(d.gap_pts) / d.se_with_run_noise)
out = {
    "run_sd_of_a_gap_pts": RUN_SD_GAP,
    "n_family_pairs": int(len(d)),
    "resolved_item_level": int((d.p < 0.05).sum()),
    "resolved_with_run_noise": int((d.p_with_run_noise < 0.05).sum()),
    "unresolved_with_run_noise": d.loc[d.p_with_run_noise >= 0.05,
                                       ["model_1", "model_2", "gap_pts", "se_pts", "se_with_run_noise",
                                        "p_with_run_noise"]].to_dict("records"),
}
(ROOT / "results" / "gemma_run_noise.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
