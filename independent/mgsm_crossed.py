"""Crossed problems x languages uncertainty on MGSM's design (PREREG-ADDENDUM-2-MGSM.md, stated before this code).

No real MGSM model outputs are used (none ungated were found; see the addendum). Part A is exact arithmetic;
part B is a Monte Carlo on MGSM's dimensions. `analyse_long_table` runs the same estimators on a real long table
(model, problem, language, correct) when one is available.
Run: python independent/mgsm_crossed.py   (about 2 minutes)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).parent))
import smallcluster as sc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "mgsm_crossed.json"
P, L = 250, 11
SEED = 20261205
REPS = 2000
BETA, DELTA, SD_U, SD_W = 0.5, 0.2, 1.5, 0.5
T10 = stats.t.ppf(0.975, L - 1)
Z = stats.norm.ppf(0.975)


def interval_se(D):
    """SEs of the grand mean of a (reps, P, L) table of paired differences."""
    n = P * L
    m, V2, vr, vc, ve = sc.twoway_cgm(D)
    E = D - m[:, None, None]
    v_iid = np.sum(E**2, (1, 2)) / (n - 1) / n
    return m, {"iid_z": (v_iid, Z), "problem_cluster_z": (vr, Z), "language_cluster_t10": (vc, T10),
               "two_way_cgm_t10": (V2, T10)}


def analyse_long_table(df, model_a, model_b):
    """Real-data entry point: df has columns model, problem, language, correct (0/1)."""
    piv = {m: df[df.model == m].pivot(index="problem", columns="language", values="correct") for m in (model_a, model_b)}
    D = (piv[model_a] - piv[model_b]).to_numpy(float)[None]
    m, se = interval_se(D)
    return {"gap": float(m[0]), **{k: float(np.sqrt(v[0])) for k, (v, _) in se.items()}}


def part_a():
    k = np.arange(1, 11)
    min_p = np.minimum(1, 2 * 0.5**k)
    mde = {f"{int(r * 100)}%": 2.80 * np.sqrt(r / P) * 100 for r in (0.05, 0.10, 0.20, 0.30)}
    return {"min_exact_mcnemar_p_for_gap_of_k_problems": {int(a): float(b) for a, b in zip(k, min_p)},
            "mde_pts_one_language_pair_250_problems_by_discordance": {a: round(float(b), 2) for a, b in mde.items()}}


def part_b():
    rng = np.random.default_rng(SEED)
    # common random numbers for the problem population (used to integrate the estimands)
    zu, za, zb = rng.normal(size=(3, 20000))
    res = []
    for sa in (0.5, 1.0):
        for sb in (0.0, 0.1, 0.2, 0.4):
            # (ii) super-population truth: new problems and new languages
            g = rng.normal(size=(5, 2_000_000))
            lin = BETA + SD_U * g[0] + SD_W * g[1]
            truth_pop = float(np.mean(expit(lin + DELTA + sa * g[2] + sb * g[3]) - expit(lin + sa * g[4] + sb * rng.normal(size=g.shape[1]))))
            cover = {"these_languages": {}, "new_languages": {}}
            hits = {e: {k: [] for k in ("iid_z", "problem_cluster_z", "language_cluster_t10", "two_way_cgm_t10")}
                    for e in cover}
            for chunk in range(REPS // 100):
                R = 100
                u = rng.normal(0, SD_U, (R, P, 1))
                w = rng.normal(0, SD_W, (R, 1, L))
                aA, aB = rng.normal(0, sa, (2, R, P, 1))
                bA, bB = rng.normal(0, sb, (2, R, 1, L)) if sb > 0 else (np.zeros((R, 1, L)),) * 2
                pA = expit(BETA + DELTA + u + w + aA + bA)
                pB = expit(BETA + u + w + aB + bB)
                D = (rng.random(pA.shape) < pA).astype(float) - (rng.random(pB.shape) < pB)
                # (i) truth with these languages fixed: integrate over new problems
                base = BETA + SD_U * zu[None, :, None] + w
                tA = expit(base + DELTA + sa * za[None, :, None] + bA).mean(1)
                tB = expit(base + sa * zb[None, :, None] + bB).mean(1)
                truth_fixed = (tA - tB).mean(1)
                m, se = interval_se(D)
                for k, (v, crit) in se.items():
                    hw = crit * np.sqrt(v)
                    hits["these_languages"][k].append(np.abs(m - truth_fixed) <= hw)
                    hits["new_languages"][k].append(np.abs(m - truth_pop) <= hw)
            for e in cover:
                for k, hl in hits[e].items():
                    h = np.concatenate(hl)
                    cover[e][k] = {"coverage": float(h.mean()), "mc_se": float(h.std(ddof=1) / np.sqrt(h.size))}
            res.append({"sd_model_x_problem": sa, "sd_model_x_language": sb, "true_gap_new_languages": truth_pop,
                        "coverage_95": cover})
            print(sa, sb, {e: {k: round(v["coverage"], 3) for k, v in c.items()} for e, c in cover.items()}, flush=True)
    return res


def implied_language_gap_sd():
    """SD across languages of the true per-language gap (points), by sd_model_x_language; separate generator."""
    rng = np.random.default_rng(SEED + 1)
    out = {}
    zu, za, zb = rng.normal(size=(3, 20000))
    for sa in (0.5, 1.0):
        for sb in (0.1, 0.2, 0.4):
            w = rng.normal(0, SD_W, (1000, 1))
            bA, bB = rng.normal(0, sb, (2, 1000, 1))
            base = BETA + SD_U * zu[None, :] + w
            g = expit(base + DELTA + sa * za[None, :] + bA).mean(1) - expit(base + sa * zb[None, :] + bB).mean(1)
            out[f"sa={sa},sb={sb}"] = round(float(g.std() * 100), 2)
    return out


if __name__ == "__main__":
    out = {"design": {"problems": P, "languages": L, "reps": REPS, "seed": SEED, "beta": BETA, "delta": DELTA,
                      "sd_problem": SD_U, "sd_language": SD_W},
           "A_exact": part_a(), "B_monte_carlo": part_b(),
           "implied_sd_of_true_per_language_gap_pts": implied_language_gap_sd()}
    OUT.write_text(json.dumps(out, indent=2))
