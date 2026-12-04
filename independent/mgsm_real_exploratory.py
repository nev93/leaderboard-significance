"""E2/E3/E4 on the three real pairs (DEVIATIONS 16, declared exploratory before running). Uses the matrices built by
mgsm_real.py; no other analysis. Writes aggregates only to results/mgsm_real_exploratory.json."""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import mgsm_real as mr  # noqa: E402
import smallcluster as sc  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "mgsm_real_exploratory.json"


def main():
    mats, langs, _ = mr.build_matrices(mr.read_frames())
    out = {"note": "exploratory, DEVIATIONS 16 (E2, E3, E4); aggregates only", "languages": langs, "pairs": {}, "within_model_vs_english": {}}
    for x, y in combinations(["405B", "70B", "8B"], 2):
        D = (mats[x] - mats[y])[None]
        _, V, vr, vc, ve, flag = sc.twoway_cgm(D, return_flag=True)
        sd_n, sd_a = float(sc.naive_between_sd(D)[0] * 100), float(sc.anova_between_sd(D)[0] * 100)
        out["pairs"][f"{x}-{y}"] = {"naive_between_language_sd_pts": sd_n, "anova_between_language_sd_pts": sd_a,
                                   "twoway_fallback_used": bool(flag[0])}
    ie = langs.index("en")
    for t, M in mats.items():
        rows = {}
        for j, lang in enumerate(langs):
            if j == ie:
                continue
            b = int(((M[:, ie] == 1) & (M[:, j] == 0)).sum())
            c = int(((M[:, ie] == 0) & (M[:, j] == 1)).sum())
            rows[lang] = {"en_minus_lang_pts": float(100 * (M[:, ie].mean() - M[:, j].mean())), "en_only": b, "lang_only": c,
                          "exact_mcnemar_p": float(stats.binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0}
        out["within_model_vs_english"][t] = rows
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps(out["pairs"], indent=1))
    for t, r in out["within_model_vs_english"].items():
        print(t, {l: (round(v["en_minus_lang_pts"], 1), v["en_only"], v["lang_only"], round(v["exact_mcnemar_p"], 4)) for l, v in r.items() if l in ("fr", "de", "es", "zh")})


if __name__ == "__main__":
    main()
