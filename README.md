# leaderboard-significance

A pre-registered **replication** of paired-resolution audits of the archived Open LLM Leaderboard v1 (Kotawala 2026, Kankaraš 2026, Väätäinen 2026), with a held-out check of how well item-level standard errors describe variation across MMLU subjects. This is a technical report and a reproducible codebase; it claims no new method.

**Report:** [`report/report.pdf`](report/report.pdf) (technical report, 8 pages). The analysis plan is [PREREG.md](PREREG.md), submitted to OpenTimestamps, Bitcoin confirmation pending ([TIMESTAMPS.md](TIMESTAMPS.md) says what the stamps do and do not show); every deviation is in [DEVIATIONS.md](DEVIATIONS.md).

## Held-out decisions and small-cluster intervals (added 3 Dec 2026, post-hoc: DEVIATIONS.md entry 12)

`python independent/heldout.py` → `results/heldout_decisions_smallcluster.json`. Random sample (335 models, all 55,945 pairs), 100 random splits, code independent of `src/evalstats`.

**Does the winner hold on held-out subjects?** MMLU subjects split 28 / 29. Among pairs significant on half 1, the share whose half-2 gap has the same sign:

| Half-1 gap (points) | Item-level SE, subjects fixed: significant pairs per split / same sign / opposite sign and significant | Subject-cluster SE (t, G−1 df): same columns |
|---|---|---|
| all | 48,938 / **99.26%** / 0.060% | 47,578 / **99.55%** / 0.008% |
| < 1 | 179 / 81.1% / 0.62% | 170 / 82.6% / 0.49% |
| 1–2 | 2,871 / 92.6% / 0.53% | 1,880 / 94.3% / 0.10% |
| 2–5 | 7,983 / 98.6% / 0.16% | 7,625 / 99.0% / 0.015% |
| ≥ 5 | 37,904 / 99.995% / 0.0007% | 37,904 / 99.995% / 0.00005% |

Item-level significance decides almost every pair correctly on new subjects. The difference is concentrated in gaps under 2 points: there the item-level test declares about 1,000 more winners per split, and its significant reversals are five times as frequent (0.53% vs 0.10% for 1–2 points). Over all pairs, 1.7% are significant under the item-level SE but not under the cluster SE (`results.json` → `P5_mmlu_clustering`).

**An interval that holds with 4–16 effective clusters.** Pooled (item-weighted) mean of paired differences, clusters split in halves; exceedance of the half-to-half test at nominal 5% (mean over 100 splits; 2.5–97.5 percentile range in the JSON):

| Split (clusters per half; effective clusters per half, median) | iid | CR1, z | CR1, t (G−1) | Leave-one-cluster-out jackknife, z | **CR2 + Bell–McCaffrey df** |
|---|---|---|---|---|---|
| HellaSwag activities (96; 6.9) | 31.0% | 12.4% | 12.1% | 6.0% | **6.1%** (gaps < 5 pts: 5.1%) |
| MMLU subjects, all 57 (28.5; 15.7) | 45.2% | 7.0% | 6.3% | 5.5% | **5.0%** |
| MMLU, 20 random subjects (10; 6.8) | 41.0% | 12.4% | 9.7% | 9.2% | **6.9%** |
| MMLU, 10 random subjects (5; 4.2) | 34.7% | 13.9% | 7.6% | 9.9% | **4.9%** |

CR2 with Bell–McCaffrey degrees of freedom (Bell & McCaffrey 2002; Imbens & Kolesár 2016) stays within 4.9–6.9% across these designs, where CR1 with a normal critical value reaches 12–14%. Per-split spread is wide for every method (CR2: 0.7–27% at 10 subjects), because all pairs in a split share one partition. These HellaSwag splits are random halves of the 192 activities drawn by this script; the pre-registered P6(c) splits (CR1 15.7%, leave-one-out 9.0%, below) come from the pipeline's own split routine.

## Replication: our numbers against theirs

| Quantity | Published | This repository |
|---|---|---|
| Kotawala: pairs unresolved at (0.05, 0.8) on five 7–8B models × four tasks | 11 of 40 | **11 of 40** (same models, same criterion, `results/replication_kotawala_pairs.csv`) |
| Kotawala: HellaSwag, Gemma-7B vs Llama-3-8B | δ = 0.46 pp, p = 0.049 (asymptotic) | 0.46 pp, p = 0.049 (asymptotic); exact McNemar p = 0.054 |
| Kankaraš: OLL v1 MMLU, pairs distinguishable | 93.5% (6,721 models) | 92.5% (335 sampled models; 92.4% with BH) |
| Kankaraš: error on a score | 0.39 pts | 0.41 pts (binomial, median) |
| Kankaraš: top-five pairs real | 9 of 10 | 7 of 10 (five highest-MMLU models of our top set) |
| Väätäinen: pairs at or above the resolution bound that are significant | zero false positives on 12,739 pairs (other boards) | 99.85% of 239,123 pairs on OLL v1 |

Two rows match (Kotawala's 11 of 40 exactly; Kankaraš's 93.5% within one point); two do not (Kankaraš's top five: 7 of 10 here vs 9 of 10; his error 0.39 vs 0.41). Differences (different model sets and samples, item counts 14,042 vs 13,937, pair definitions) are discussed in the report. Väätäinen's boards are not the Open LLM Leaderboard: that row is a different-board comparison of his resolution bound, not a replication.

## Results on our sample (335 random-sample + 37 top-set models, six benchmarks)

- **Far-apart pairs are resolved; close ones are not.** 95.9% of 55,945 pairs in the random sample differ significantly on the Average, but only 5.1% of pairs have a gap under one point. Half of pairs are resolved from a gap of about 0.75 points, 80% from 1.0 point (2–3 points on the 800–1,300-item benchmarks). Using the cluster standard error for MMLU: 95.9% (95.85%).
- **Top of the table.** Among the 37 highest-Average models with public per-item data (board positions 5–60; positions 1–4 have no per-item data and the reason is unknown), 1 of 36 adjacent orderings is supported on the Average (median gap 0.03 points, median SE 0.38); 9 models cannot be excluded from first place; median rank set 26 of 37 positions. One contaminated demonstration model (position 7) is excluded; with it, 1 of 37 and 10 models. Restricting to the 20 models still available on the hub: 2 of 19, 2 could be first.
- **Minimum detectable gap (80% power) between adjacent top models:** 1.07 points on the Average; 0.47 HellaSwag; 0.55 MMLU; 2.0–3.0 on ARC, TruthfulQA, Winogrande, GSM8K. (Normal approximation; Monte Carlo power at this MDE is about 0.78.)
- **Item-level error bars and held-out subjects.** The standard error that treats MMLU subjects as fixed is a median 1.50 times (IQR 1.24–2.46) smaller than the one that treats them as a sample. In a held-out-subject split it is exceeded 25.9% of the time at a nominal 5%: 8.5–12.4% for gaps under 5 points and 33.3% for gaps of 5 points or more (which are most pairs, and are significant either way). This follows largely from the definitions (a fixed-subjects SE claims nothing about unseen subjects); random item splits hold at about 5% by construction. For HellaSwag activities the CR1 standard error is exceeded 15.7% of the time; an exploratory leave-one-cluster-out SE gives 9.0% (the clusters are very unequal, effective number 11.1).
- **Re-run variation:** among 23 random-sample models with two runs of a small benchmark, most re-runs reproduce every item; where they differ the score moves by a median 0.2–2 points.
- Verified: a second, separately coded implementation of each core statistic agrees with the pipeline (`results/crosscheck.json`). A third implementation, `independent/core_check.py`, was written later on 3 Dec 2026 by a separate AI agent session from the formulas in `PREREG.md` without reading `src/evalstats/` or the pipeline's statistics code. It reproduces the exact McNemar p-values of the Kotawala table, the 37-model adjacent census (1 of 36; gaps and SEs agree to 1e-9 points), the rank sets (9 models could be first; its own bootstrap seed gives critical value 3.65) and P5 exactly (`results/independent_core_check.json`). 18 of 18 re-downloaded models reproduce their content hashes (`results/refetch_check.log`). A clean install needs `pyyaml` (now declared).

Limitations are in the report (single pass per item, v1 archive only, missing top models, stratified sample, near-duplicate models).

## Gemma slice (exploratory)

[`APPENDIX-GEMMA.md`](APPENDIX-GEMMA.md) re-uses the same tests on the two official Google checkpoints (`google/gemma-7b`, `-it`), seven Gemma fine-tunes from the snapshot and three reference models. 35 of 36 Gemma-family pairs are resolved on the Average (median gap 15.6 points, median SE 0.50); the one unresolved pair is two near-identical fine-tunes (gap 0.21). The nearest fine-tunes to Gemma-7B and Gemma-7B-it are 0.90 and 1.11 points away and are resolved (p = 0.0009, 0.0096). Not pre-registered and chosen after the main results were seen (DEVIATIONS.md, entry 11). These intervals cover item sampling only. `google/gemma-7b` has two leaderboard rows 0.54 points apart. Taking that difference as run-to-run noise (one observation), 33 of 36 family pairs stay resolved, but the two near-official gaps do not (0.90 points: SE 0.60, p = 0.14; 1.11 points: SE 0.69, p = 0.11; `independent/gemma_run_noise.py`). `python pipeline/gemma_slice.py`.

## Authorship

Michał Łacina specified the research question and the pre-registered analysis plan, and reviewed the results. AI coding agents wrote the code, the tests and the first draft of the report in a single working session on 3 December 2026 (the original commits fall between about 19:05 and 20:50, Europe/Warsaw); the revision after a referee-style review followed the same day. The second implementation of the core statistics (`src/evalstats/reference.py`) was separately coded by an AI agent in that session; it is not independent in the sense of a different author or different assumptions. `independent/` (core check, held-out decisions, small-cluster intervals) was written later the same evening by a separate AI agent session that had not read `src/evalstats/`. The git history is the record.

## What is new here, and what is not

- **Not new.** Paired per-question tests, clustered standard errors and power (Miller 2024). Paired resolution on the archived Open LLM Leaderboard (Kotawala 2026: 11 of 40; Kankaraš 2026). Subject-level variation in MMLU rankings and rank confidence intervals (Neuhof & Benjamini 2026). Prediction vs data noise (Wang 2025). CR2 with Bell–McCaffrey degrees of freedom (Bell & McCaffrey 2002; Imbens & Kolesár 2016). The held-out-subject exceedance of the item-level SE (25.9%) follows from the definitions of the two standard errors.
- **What this repository adds.** (1) Decision-level replication on held-out subjects across all 55,945 pairs of a 335-model sample: item-level verdicts keep their sign 99.26% of the time (cluster 99.55%), and the difference sits in gaps under 2 points. (2) A validation, on real held-out splits of LLM benchmarks, of which small-sample cluster interval holds at 4–16 effective clusters: CR2 with Bell–McCaffrey df at 4.9–6.9% vs CR1 at 12–14%. (3) The six-benchmark Average treated as a stratified estimand. (4) An open pipeline whose core numbers have been reproduced by a separately written implementation.

## Relation to prior work

Paired per-question comparison, clustered standard errors and power: Miller (2024, arXiv:2411.00640). Paired noise over all model pairs, split into data and prediction noise: Wang (2025, arXiv:2512.21326). Which benchmarks separate models at all: Heineman et al. (2025, arXiv:2508.13144). Rank confidence sets: Mogstad et al. (2024); applied to MMLU subjects by Neuhof & Benjamini (2026, arXiv:2607.16259). Paired-resolution audits that include the archived Open LLM Leaderboard and that this repository replicates: Kotawala (2026, arXiv:2605.30315), Kankaraš (2026, doi:10.5281/zenodo.23007588), Väätäinen (2026, doi:10.5281/zenodo.22839458). CollabEval (Fisch et al., 2026, arXiv:2607.05046) uses a models × items score matrix to cut evaluation cost; this repository builds such a matrix but does not use that method.

This repository makes no novelty claim. Its additions are modest: the six-benchmark Average treated as a stratified estimand (with the cluster alternative for MMLU), a held-out check of standard errors whose main results follow from definitions, and an open pipeline with a second implementation of each statistic. It cannot separate prediction noise from data noise (one pass per item) and covers the archived 2023–2024 v1 leaderboard, not current frontier models.

## Layout

| Path | Role |
|---|---|
| `PREREG.md`, `PREREG-ADDENDUM-1.md`, `DEVIATIONS.md` | the plan, a positioning addendum (no analysis changes), and every deviation |
| `src/evalstats/` | the library: paired tests, stratified and cluster SEs, MDE, rank sets, calibration; `reference.py` holds second, separately coded implementations |
| `pipeline/` | fetch, snapshot, analysis, replication of prior numbers, re-run noise, cross-check, figures |
| `data/snapshot/` | frozen per-item matrices with SHA-256 manifest |
| `tests/` | known-answer, property and cross-implementation tests |

```
pip install -e ".[dev,pipeline]"
make verify analysis crosscheck figures      # from the committed snapshot
make replicate rerun                         # prior-work comparison, re-run noise (needs network)
evalstats compare a.jsonl b.jsonl            # any two per-item result files
```

## Licence

MIT. The leaderboard data belong to their publishers and are used under their terms.
