"""E1/E2/E4 (DEVIATIONS 16, declared exploratory before running): sensitivity of the MGSM crossed simulation to the
real between-language SDs, with a restricted wild cluster bootstrap along languages and the bias of the
between-language SD estimators. No Llama data. Same generator as mgsm_crossed.py.
Run: python independent/mgsm_sensitivity.py   (several minutes)"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).parent))
import smallcluster as sc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "mgsm_sensitivity.json"
P, L = 250, 11
SEED, REPS, CHUNK, B = 20261206, 1000, 100, 199
BETA, DELTA, SD_U, SD_W = 0.5, 0.2, 1.5, 0.5
SB_GRID = [0.0, 0.077, 0.2, 0.31, 0.38]   # true per-language gap SD of about 0, 1.7, 4.4, 6.8, 8.3 points
T10, Z = stats.t.ppf(0.975, L - 1), stats.norm.ppf(0.975)


def main():
    rng = np.random.default_rng(SEED)
    zu, za, zb = rng.normal(size=(3, 20000))
    res = []
    for sa in (0.5, 1.0):
        for sb in SB_GRID:
            g = rng.normal(size=(5, 2_000_000))
            lin = BETA + SD_U * g[0] + SD_W * g[1]
            truth_pop = float(np.mean(expit(lin + DELTA + sa * g[2] + sb * g[3])
                                      - expit(lin + sa * g[4] + sb * rng.normal(size=g.shape[1]))))
            names = ("iid_z", "problem_cluster_z", "language_cluster_t10", "two_way_cgm_t10", "two_way_wild_webb")
            hit = {k: [] for k in names}
            true_sd, naive, anova, fb = [], [], [], []
            for _ in range(REPS // CHUNK):
                R = CHUNK
                u = rng.normal(0, SD_U, (R, P, 1))
                w = rng.normal(0, SD_W, (R, 1, L))
                aA, aB = rng.normal(0, sa, (2, R, P, 1))
                bA, bB = rng.normal(0, sb, (2, R, 1, L)) if sb > 0 else (np.zeros((R, 1, L)),) * 2
                pA, pB = expit(BETA + DELTA + u + w + aA + bA), expit(BETA + u + w + aB + bB)
                D = (rng.random(pA.shape) < pA).astype(float) - (rng.random(pB.shape) < pB)
                base = BETA + SD_U * zu[None, :, None] + w
                gl = (expit(base + DELTA + sa * za[None, :, None] + bA).mean(1)
                      - expit(base + sa * zb[None, :, None] + bB).mean(1))          # (R, L) true language gaps
                true_sd.append(gl.std(1, ddof=1) * 100)
                naive.append(sc.naive_between_sd(D) * 100)
                anova.append(sc.anova_between_sd(D) * 100)
                m, V2, vr, vc, ve, flag = sc.twoway_cgm(D, return_flag=True)
                fb.append(flag)
                E = D - m[:, None, None]
                v_iid = np.sum(E**2, (1, 2)) / (P * L - 1) / (P * L)
                for k, v, c in (("iid_z", v_iid, Z), ("problem_cluster_z", vr, Z), ("language_cluster_t10", vc, T10),
                                ("two_way_cgm_t10", V2, T10)):
                    hit[k].append(np.abs(m - truth_pop) <= c * np.sqrt(v))
                W = sc.wild_weights(rng, B, L, "webb")
                hit["two_way_wild_webb"].append(
                    np.array([sc.wild_twoway_p(D[i], truth_pop, W) >= 0.05 for i in range(R)]))
            cov = {k: {"coverage": float(np.concatenate(v).mean()),
                       "mc_se": float(np.concatenate(v).std(ddof=1) / np.sqrt(REPS))} for k, v in hit.items()}
            ts, nv, an = (np.concatenate(x) for x in (true_sd, naive, anova))
            r = {"sd_model_x_problem": sa, "sd_model_x_language": sb, "true_gap_new_languages": truth_pop,
                 "coverage_95_new_languages": cov,
                 "between_language_sd_pts": {"true_realised_mean": float(ts.mean()), "naive_mean": float(nv.mean()),
                                             "anova_mean": float(an.mean()),
                                             "naive_bias_pts": float((nv - ts).mean()), "anova_bias_pts": float((an - ts).mean())},
                 "twoway_fallback_share": float(np.concatenate(fb).mean())}
            res.append(r)
            print(sa, sb, {k: round(v["coverage"], 3) for k, v in cov.items()}, r["between_language_sd_pts"],
                  r["twoway_fallback_share"], flush=True)
    OUT.write_text(json.dumps({"design": {"reps": REPS, "seed": SEED, "wild_draws": B, "weights": "webb",
                                          "note": "exploratory, DEVIATIONS 16 (E1, E2, E4)"}, "settings": res}, indent=2))


if __name__ == "__main__":
    main()
