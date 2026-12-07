# Case study: is the public PLE dev leaderboard distinguishable, and how much does the harness matter?

Physical-Engineering's Last Exam (PLE, Google; [Hub card](https://huggingface.co/datasets/google/physical-engineerings-last-exam), [official boards](https://ple-bench.com/leaderboard)) lists open models on its 29 public dev tasks. This case study applies the repository's methods to public tables only: no model was run, the gated dataset was not requested. Predictions and the decision rule were fixed and OpenTimestamps-stamped before any statistic was computed ([`PREREG-ADDENDUM-4-PLE.md`](../../PREREG-ADDENDUM-4-PLE.md), proof pending Bitcoin confirmation; DEVIATIONS.md entry 15). **The code (`ple_significance.py`, `extract_*.py`, tests) was written by an AI coding agent**, like the rest of this repository. `python case-studies/ple/ple_significance.py` → `results.json` (seeded, 7 s).

[New runnable follow-up](HARNESS-MIX.md): on the published grid, 15 model pairs exhibit the same harness reversal on dev and test; eight of those still look stable under equal harness averages.

## Data
- **Per-task × attempt rewards** (9 runs × 29 tasks × 3 attempts): tables in `docs/HANDOFF.md` of [NielsRogge/harbor-hf-jobs](https://github.com/NielsRogge/harbor-hf-jobs) at commit `a484dbca6879751d9f4075395ec19df3b9077561` → `data/ple_dev_per_task_attempts.csv`. Task means reproduce the published scores. Attempt order inside a task is the table's listing order, so attempts are not paired across runs; the unit is the task.
- **Official grids** (22 models × 7 harnesses + extras; dev 29, hidden test 56, all 85 tasks; overall and by discipline; with the page's "± across runs"): `data/ple_bench_grids.csv`, parsed from ple-bench.com on 4 Dec 2026 (saved pages' SHA-256 `528748b1…` dev, `916cee07…` test, `65effb31…` all). Per-task scores of the official boards are not public: (d) is grid-level only.

## Method
Per task, d = mean of A's 3 attempts − mean of B's. With one difference per task (29 clusters), CR2 with Bell–McCaffrey df equals the paired t(28) (checked against `independent/smallcluster.py`), so the table reports the t interval, a restricted wild cluster bootstrap-t (Webb, 99,999), sign-flip, exact sign and Wilcoxon tests, leave-one-task-out (LOCO) and a task bootstrap. **Rule (fixed beforehand):** "distinguishable" only if wild p and t p are both < 0.05 after Holm over the stated family and all 29 LOCO gaps keep the sign with p < 0.05 in at least 90% of them.

## Results (all gaps in points of the 0–100 score; 95% t-interval)
**(a) Hy4 (34.9) vs the next entries.** Holm over the 8 comparisons with Hy4:

| Hy4 minus | Gap [CI] | p t / wild | Holm t / wild | LOCO: p<.05 (max p) | Rule |
|---|---|---|---|---|---|
| #2 Inkling-2-Small, Codex (27.8) | +7.1 [0.8, 13.5] | .029 / .019 | .058 / .038 | 97% (.055) | **no** |
| #3 GLM-5.3-Flash, terminus-2 (27.3) | +7.6 [0.2, 15.1] | .044 / .042 | .058 / .042 | 45% (.084) | **no** |
| GLM-5.3, terminus-2 (26.6) | +8.3 [1.6, 15.1] | .018 / .012 | .053 / .034 | 100% (.034) | no (knife-edge) |
| Inkling-2-Small, terminus-2 (23.1) | +11.8 [4.7, 19.0] | .002 / .001 | .008 / .005 | 100% | yes |
| the four runs at 21.2 or below | +13.7 … +19.7 | ≤ .0005 | ≤ .003 | 100% | yes |

With only the two Hub-#2/#3 tests in the family, the wild bootstrap passes Holm (.038, .041) and the t does not (.058, .058). Hy4 ranks first in 97.9% of task-bootstrap resamples (95% rank interval {1}); that percentile bootstrap is anti-conservative at 29 clusters, so the table's tests govern. Dropping the two zero-for-all tasks changes nothing (gaps +7.7, +8.2, +9.0; same p). Attempt noise is 54% of the squared SE for Hy4 vs #2 (median over all pairs: 28%): three attempts do not average it away.

**(b) Adjacent ranks (nine runs).** Gaps 7.1, 0.5, 0.7, 3.5, 1.9, 4.0, 1.5, 0.5; p (t) .029, .90, .63, .42, .48, .080, .50, .82. **None** is distinguishable under Holm; five gaps are under 2 points. Of all 36 pairs, 22 have an uncorrected t p < .05 and 6 pass the rule. The minimum detectable gap (80% power, median SE 3.5) is about 10 points. On the official boards (aggregate only; SE of a difference imputed from these tables, 3.5 points at 29 tasks, 2.5 at 56): 18 of 21 adjacent pairs by best harness are within 1.96 SE on both dev and test.

**(c) Harness effect (Codex minus terminus-2, same model, same 29 tasks).** The Hub board mixes harnesses, and Hy4 was run on terminus-2 only.

| Model | Codex / terminus-2 | Effect [CI] | p t / wild | Rule |
|---|---|---|---|---|
| Inkling-2-Small | 27.8 / 23.1 | +4.7 [1.0, 8.4] | .015 / .014 | yes |
| Inkling-2-Mini | 21.2 / 15.7 | +5.5 [1.2, 9.7] | .014 / .011 | yes |
| GLM-5.3-Flash | 15.2 / 27.3 | **−12.1** [−19.5, −4.6] | .0025 / <.0001 | yes |

The sign of the effect depends on the model: Inkling-2-Small minus GLM-5.3-Flash is +12.6 on Codex (p .002) and −4.2 on terminus-2 (p .33), difference of differences **+16.8 [9.2, 24.3], p = .0001**; for Inkling-2-Mini it is +17.5, p = .0014. On the mixed board Inkling-2-Small (Codex) is #2; on terminus-2 only it would be 4th of 6, and GLM-5.3-Flash would be 2nd. Every adjacent gap on the board (0.5–7.1 points) is smaller than the largest harness effect (12.1). Hy4 has no Codex run, so its lead on the leaderboard harness is untested.

**(d) Official 56-task test board, harness spread vs model spread** (complete 21 × 7 grid, one cell per pair, so interaction and noise are one residual): model main effect 97.1% of the sum of squares, harness main effect 0.3%, model × harness residual 2.6% (SD 3.1 points per cell against a between-model SD of 17.4). So the harness is almost irrelevant on average and decisive for particular models: ranges of 23.0 (Gemini 4 Carbon), 14.6 (Gemini 4 Hydrogen), 18.4 (DeepSeek-V4.1-Flash, 0.041 Codex to 0.225 opencode/pi). The residual is 5–16 times the variance expected from the published run noise (5.3 / 15.8 under the SE / SD reading of "±"), and it **replicates on disjoint tasks**: the interaction of the 29 dev tasks correlates with that of the 56 test tasks at r = 0.82 (permutation p = 5e-5; 0.76–0.84 dropping any one model; the same executions are graded on both task sets, so this is replication across tasks, not across re-runs). Among the top ten models by best harness the median harness range is 4.5 points against a median gap to the next model of 1.75 (dev: 8.1 vs 2.1); the range exceeds the gap for 9 of 10. "Best harness" is optimistic: the harness chosen on dev scores 0.76 points [0.33, 1.33] below the test maximum on average, and equals the test-best harness for 6 of 21 models. On the official boards ranks by best harness, by mean over harnesses and by native harness agree well (Kendall τ 0.92 / 0.87) but 10 of 21 models change rank between best and mean.

## Predictions that failed
P5: Inkling-2-Small and Inkling-2-Mini harness effects were predicted indistinguishable; both are distinguishable (p .014–.015). P8: interaction + noise predicted at 5–15% of the variance; it is 2.6%. P9: the dev-test interaction correlation was predicted at 0.3–0.7; it is 0.82. P7's wording ("last of five") miscounted: there are six terminus-2 runs and Inkling-2-Mini is last of six. Everything else came out as predicted ([PREREG-ADDENDUM-4-PLE.md](../../PREREG-ADDENDUM-4-PLE.md)).

## Limitations
- Three attempts per task; attempt noise is a large part of the SE (above), and a task-level CI describes these 29 tasks as a sample of PLE-like tasks, not the 56 hidden ones.
- Rubric tasks are judged by one LLM pass (Claude Opus 5.5) per attempt; judge noise is inside the attempt noise, and judge bias common to all runs cancels in gaps but not in absolute scores.
- Two tasks (`data-hall-mep-routing`, `-offset`) are 0 for every run. GLM-5.3-Flash ran on dataset revision `e0c21fa`, the others on `9ca4de8`; these two tasks differ between them, and the 27-task sensitivity does not move the result. The other 27 tasks are unchanged by the digests HANDOFF reports.
- The nine runs differ in provider (deepinfra, primeintellect, fireworks-ai), dates and harness version, and Hy4's runs use terminus-2 with a 150-turn cap and no image input. A gap mixes model, provider and harness. Several one-task effects are large (`data-center-site-model` is 0 or 1 depending on the run).
- The official boards give means only; the "±" is read both ways, and the aggregate-only comparisons use an imputed SE and are indicative. GPT 6 Astra (Codex only) and the extra native harnesses (grok-build, dsh) are outside the 21 × 7 grid. The grid has one observation per cell, so model and harness effects are not separated from run noise beyond the "±" comparison.
- The dev tasks are public (gated), so a dev-board lead may reflect exposure; that is not testable here. "Not distinguishable" is not "equal", and the rule is deliberately conservative: a plain t-test at 0.05 would call 22 of 36 pairs.
