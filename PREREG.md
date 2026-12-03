# Pre-registered analysis plan

**Study:** How many Open LLM Leaderboard differences are statistically real, and which error bars predict replication?
**Author of the plan:** Michał Łacina. Code written by AI coding agents under this plan (see README, *Authorship*).
**Version:** 1.0, written 3 Dec 2026 (Europe/Warsaw). The SHA-256 of this file is stamped with OpenTimestamps (`PREREG.md.ots`) and the file is committed to the public repository **before the full data pull**. Any later change is logged in `DEVIATIONS.md`; this file is not edited after the stamp.

## 0. What has been looked at before this plan

- The leaderboard's aggregate table `open-llm-leaderboard-old/contents` (revision `791ca1c841030008c6c266562c2b88c9b7196550`, 7,260 rows), to define the sampling frame.
- The parquet schema (column names, row counts) of the six task files of one model (`mistralai/Mistral-7B-v0.1`), to write the parser.
- No per-item comparison, test statistic, standard error or rank set had been computed on any leaderboard data when this plan was written.

## 1. Data

**Source.** The archived Open LLM Leaderboard v1 (Hugging Face organisation `open-llm-leaderboard-old`), per-sample `details_<org>__<model>` datasets. These are ungated. (The v2 details datasets are gated behind a Hugging Face login; v2 is supported by the loader but is out of scope for this pre-registration.)

**Benchmarks and metrics, as the leaderboard scored them.**

| Benchmark | Task file | Per-item score | Leaderboard aggregate |
|---|---|---|---|
| ARC-Challenge (25-shot) | `harness|arc:challenge|25` | `acc_norm` (0/1) | mean over items |
| HellaSwag (10-shot) | `harness|hellaswag|10` | `acc_norm` (0/1) | mean over items |
| MMLU (5-shot) | `harness|hendrycksTest-<subject>|5`, 57 subjects | `acc` (0/1) | **mean of the 57 subject means** (macro) |
| TruthfulQA-MC (0-shot) | `harness|truthfulqa:mc|0` | `mc2` (continuous in [0,1]) | mean over items |
| Winogrande (5-shot) | `harness|winogrande|5` | `acc` (0/1) | mean over items |
| GSM8K (5-shot) | `harness|gsm8k|5` | `acc` (0/1) | mean over items |
| **Average** | | | unweighted mean of the six benchmark scores |

For each model and task the **latest** run in the details repository is used (what the leaderboard displayed). Items are aligned across models by SHA-256 of the per-item `example` text (with an occurrence index for duplicates). The Hugging Face commit of every details repository read is recorded, and every derived file is listed with its SHA-256 in `data/snapshot/manifest.json`.

**Sampling frame.** Rows of the contents table with all six scores present and whose `fullname` appears exactly once (models evaluated in more than one precision are excluded because their details repository mixes runs).

**Samples** (seed `20261204`, NumPy `default_rng`):
- **Random sample R:** 440 models, 44 drawn without replacement from each decile of the leaderboard Average within the frame.
- **Top sample T:** the 60 highest-Average models in the frame. (These are adjacent on the real board, so T measures adjacent-rank resolution; R measures resolution as a function of the gap.)
- Models in both are fetched once.

**Parity gate.** A model is kept only if, for every benchmark, the score recomputed from its per-item details matches the contents table within **0.05 points** (scores on a 0–100 scale), and all items of the modal item set for that benchmark are present. Failures are counted and reported by reason. There is no replacement for excluded models. If fewer than 300 models in R pass, the analysis is still run and the shortfall is reported.

## 2. Estimands and tests

All tests are two-sided at α = 0.05. "Gap" means the paired difference of leaderboard scores, in points (0–100).

- **Binary benchmarks (ARC, HellaSwag, Winogrande, GSM8K):** exact McNemar test (binomial test of b vs c discordant items, p = ½). SE for intervals and z-scores: iid paired SE, `sd(d_i)/sqrt(n)`.
- **TruthfulQA (continuous):** paired t-test on per-item differences.
- **MMLU (macro over subjects), two inferential targets:**
  - *Fixed subjects (stratified):* SE² = Σ_g (1/G²)·s²_g/n_g, where s²_g is the within-subject variance of paired differences. Test: z.
  - *Subjects as a sample (cluster):* the macro difference is a mean of G = 57 subject-level differences; SE = sd(subject differences)/sqrt(G). Test: t with G−1 df.
- **Average:** benchmarks are strata with weight 1/6; SE² = Σ_b SE_b²/36, using the stratified SE for MMLU (primary) and the cluster SE (secondary). Test: z.

## 3. Pre-specified analyses

**P1. Adjacent-rank census (sample T).** For the Average and each benchmark, rank the T models by their recomputed score and test each of the 59 adjacent pairs. Report the number significant (unadjusted) and after Benjamini–Hochberg at q = 0.05 over the 59 pairs.

**P2. Resolution curve (sample R).** Over all model pairs in R, the share significant at α = 0.05 by gap bin: [0, 0.5), [0.5, 1), [1, 2), [2, 3), [3, 5), ≥ 5 points, per benchmark and for the Average; and the smallest gap at which ≥ 50% and ≥ 80% of pairs are significant.

**P3. Minimum detectable effect.** MDE at α = 0.05 and 80% power, `(z₀.₉₇₅ + z₀.₈)·σ_D/sqrt(n)`, per benchmark, using the median σ_D over the T adjacent pairs; plus the number of items needed to detect a 1-point gap at that σ_D. The analytic MDE is checked against Monte Carlo power (10,000 simulated datasets).

**P4. Simultaneous rank confidence sets (sample T).** 95% simultaneous intervals for all pairwise gaps by a max-|t| bootstrap (B = 2,000, item resampling stratified by benchmark and, for MMLU, by subject; scale fixed at the full-sample SE), following the projection construction of Mogstad, Romano, Shaikh & Wilhelm (2024). Model j's rank set is [1 + #{k significantly above j}, m − #{k significantly below j}]. Report, for the Average and each benchmark: the number of models whose rank set contains rank 1, the median rank-set width, and the size of the set of models that could be top-5.

**P5. How much clustering inflates MMLU error bars (sample R).** Distribution over pairs (median, IQR) of SE_cluster / SE_stratified for the macro MMLU gap; and the share of pairs significant under the stratified test but not under the cluster test.

**P6. Do error bars predict held-out replication? (primary new analysis, sample R).** For every pair in R and each of 100 random splits (seeded) of the items into two halves:
- compute the gap on each half (d₁, d₂) and its SE (s₁, s₂) under a given SE method, and the replication z-score `z = (d₁ − d₂)/sqrt(s₁² + s₂²)`;
- if the SE method is calibrated for the way the halves differ, |z| > 1.96 occurs about 5% of the time (exactly-derived: under a random half-split without replacement, Var(d₁ − d₂) = 2S²/n_half, which the sum of the two half-sample SE² estimates).

Splits and SE methods:
- **(a) Random item split, all six benchmarks, iid / stratified SE** (MMLU split within subjects). Pre-registered prediction: exceedance ≈ 5% (an implementation control).
- **(b) MMLU subject split** (28 vs 29 subjects): stratified SE vs cluster SE. Prediction: the stratified SE over-rejects (exceedance well above 5%); the cluster SE is close to 5%.
- **(c) HellaSwag source-activity split**, only if the activity label can be parsed from the item text for ≥ 95% of items: iid SE vs activity-cluster SE (CR1). Same prediction as (b).

Reported: the mean exceedance rate over splits with its 2.5–97.5 percentile range over splits, overall and by gap bin. Pairs share models, so no p-value is attached to the exceedance rate; it is descriptive.

**P7. Sign replication (secondary).** In split (b), among pairs significant on half 1 under each SE method, the share whose half-2 gap has the same sign and the share also significant on half 2.

## 4. Robustness and exploratory (labelled as such in the report)

- P1 and P4 on the 60 highest-Average models after removing answer-identical duplicates (pairs with zero discordant items on every benchmark).
- Re-run noise: models whose details hold more than one run of the same task with an identical item set; share of items that flip between runs, compared with the item-sampling SE.
- Any other analysis, marked "exploratory".

## 5. Verification

- Every core statistic (McNemar p, paired SE, stratified and cluster SE, bootstrap rank sets, MDE) has a second, independently written implementation (`evalstats.reference`), and the pipeline's numbers are cross-checked against it (`make crosscheck`).
- Known-answer tests on synthetic data: identical models are never separated; a planted difference is detected; simulated coverage of the rank sets is at least nominal.
- The full pipeline is rerun from a clean clone against the committed snapshot, and the snapshot is re-fetched for a 5% sample of models and its hashes compared.

## 6. What this study cannot show

Item-sampling inference treats the benchmark's items as a sample from a larger population of similar items. It says nothing about prompt-format sensitivity, contamination, or whether a benchmark measures what it claims. Run-to-run noise is only examined where the archive happens to contain re-runs.
