# Addendum 1 to the pre-registered plan: positioning against prior work

**Written:** 3 Dec 2026, evening (Europe/Warsaw), **after** most of the per-item data had been downloaded and **before** any analysis had been run on the full snapshot (only a debugging run on 14 models, whose output was used to fix code, not to choose analyses). This addendum changes no test, estimand, sample, threshold or seed in [PREREG.md](PREREG.md) (stamped separately, unchanged). It only states how the study relates to prior work, after reading three papers I had not cited in the plan.

## What is already known (not claimed as new)

- Paired per-question comparison, clustered standard errors and power analysis for evals: Miller (2024).
- Measuring noise across **all pairs of models**, with the split of paired variance into *data noise* (sampling questions) and *prediction noise* (sampling answers), on millions of question-level predictions, and the rule of thumb SE[A−B] ≈ SE[A] for many evals: **Wang (2025), "Measuring all the noises of LLM Evals" (arXiv:2512.21326)**. Wang's measurements are of noise levels, on evals such as SWE-bench Verified and MATH500; he notes that paired comparison "cannot be directly adopted on leaderboards" and that guessable evals such as MMLU near chance deviate from the pattern. This audit uses the same paired, all-pairs logic and does not claim to have invented it.
- Which benchmarks separate models at all (signal-to-noise): Heineman et al. (2025).
- Rank confidence sets from pairwise tests: Mogstad et al. (2024); applied to MMLU subjects by Neuhof & Benjamini (2026).
- Paired-resolution audits of public leaderboards, including the archived Open LLM Leaderboard: Kotawala (2026), Väätäinen (2026), Kankaraš (2026). These overlap with parts of P1–P3 on this leaderboard.
- CollabEval (Fisch et al., Google DeepMind, 2026) uses the same kind of models × items score matrix to *reduce* evaluation cost with prediction-powered control variates. It addresses a different question (cheaper, tighter estimates for new models); the snapshot built here is exactly such a matrix, which makes a CollabEval-style follow-up possible. It is not part of this study.

## What this audit adds, and how a reader can check each claim

1. **A count on the leaderboard's own ranking.** Wang measures noise; this study asks how many of the *rank orderings actually displayed* on a leaderboard are statistically supported: adjacent-rank census with FDR control (P1), the share of all pairs resolved as a function of the gap (P2), and simultaneous rank confidence sets for the 60 top-ranked models (P4). Numbers, not trends.
2. **The leaderboard's real aggregate.** The leaderboard score is an unweighted mean of six benchmarks, one of which (MMLU) is itself a macro-mean over 57 subjects. The study derives the paired standard error of that composite from the item-level data, per benchmark and for the Average (§2), instead of treating each benchmark as a separate eval.
3. **Whether error bars are calibrated, tested on held-out items (P6, P7).** Gaps and their standard errors are computed on two disjoint halves of the items (random items, whole MMLU subjects, whole HellaSwag activities) and the replication z-score is compared with its nominal distribution. This tests the *standard error*, not just its formula, and measures how much a fixed-subjects error bar overstates confidence about unseen subjects (P5).
4. **Pre-registration with a public timestamp, and an open library** with two independent implementations of each core statistic (`evalstats`), usable on other per-item results, including the `ados-benchmark` outputs.

## What this audit does not add

- It does not separate prediction noise from data noise: the archived leaderboard runs are one pass per item. All intervals are item-sampling (data-noise) intervals; run-to-run noise appears only through the optional re-run check in PREREG §4.
- It does not claim that the paired-test machinery, rank sets or MMLU clustering are new methods. The contribution is the audit, the calibration test and the tool.
- It covers the archived v1 leaderboard (2023–2024), not current frontier models.
