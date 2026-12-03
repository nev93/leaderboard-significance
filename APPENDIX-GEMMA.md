# Appendix: Gemma-family slice (exploratory, 3 Dec 2026)

**Status.** Not pre-registered (DEVIATIONS.md, entry 11). The pre-registered tests are reused unchanged on a subset of already-downloaded per-item data; no new model runs. Reproduce with `python pipeline/gemma_slice.py` (about 5 s); outputs are `results/gemma_slice.json` and `results/gemma_slice_pairs.csv`.

**Models (12).** Two official Google checkpoints, `google/gemma-7b` and `google/gemma-7b-it` (per-item data fetched for the Kotawala replication, aligned to the snapshot's item set; recomputed Averages 64.29 and 53.56 match the contents table). Seven Gemma fine-tunes with per-item data in the frozen snapshot. Three non-Gemma references from the same fetch: Llama-3-8B, Llama-3-8B-Instruct, Mistral-7B-Instruct-v0.2. `google/gemma-7b` has two rows in the contents table (63.75 and 64.29); the per-item run used reproduces the 64.29 row.

**Method.** Six-benchmark Average as a stratified estimand (MMLU macro-averaged over subjects), paired item-level z-test, as in the main analysis; simultaneous rank confidence sets (2,000 bootstrap draws, seed 20261204) for the nine Gemma-family models.

## Results

| Quantity | Value |
|---|---|
| Gemma-family pairs (9 models) significantly different on the Average | **35 of 36** (35 of 36 with the cluster MMLU SE) |
| Median absolute gap / median SE over those pairs | 15.6 points / 0.50 points |
| Adjacent orderings in the family ranking supported | 7 of 8 |
| Unresolved pair | `juhwanlee/gemma-7B-alpaca-case-0-3` vs `-case-2-3`: gap 0.21, SE 0.51, p = 0.68 |
| Rank confidence sets | every model has a unique rank except the two models in the unresolved pair (ranks 8-9) and `google/gemma-7b-it` with `yys/gemma-7B-it-firefly` (ranks 5-6); 1 model could be first |
| `google/gemma-7b` vs `google/gemma-7b-it` | gap 10.7 points on the Average (p < 1e-100); the largest per-benchmark gaps are GSM8K 23.6, MMLU 12.5, HellaSwag 10.5; TruthfulQA is the exception: 2.4 points in favour of `-it`, p = 0.085 |
| Nearest fine-tune to `google/gemma-7b` (above it) | `csujeong/Gemma-7B-Finetuning-JCS-Ko-Ins`: +0.90 points, SE 0.27, p = 0.0009 |
| Nearest fine-tune to `google/gemma-7b-it` (below it) | `yys/gemma-7B-it-firefly`: -1.11 points, SE 0.43, p = 0.0096 |
| `google/gemma-7b` vs references | +1.93 vs Llama-3-8B (p = 2e-6); -2.58 vs Llama-3-8B-Instruct (p = 2e-9); -1.43 vs Mistral-7B-Instruct-v0.2 (p = 0.002) |
| Minimum detectable gap (80% power) at the median pair SE | 1.40 points on the Average |

## Precision sensitivity (one observation; corrected 3 Dec 2026, DEVIATIONS.md entry 13)

An earlier version of this section treated the two `google/gemma-7b` rows as two runs and used their difference as a run-to-run allowance. That was wrong and is withdrawn. The rows are `google_gemma-7b_bfloat16` (revision `1685d3c3…`, Average 63.75) and `google_gemma-7b_float16` (revision `7646584e…`, Average 64.29): different precisions and different model revisions. Their 0.53-point difference is one observation of how much the Average moves with precision and revision together; it is not an estimate of run-to-run noise and is not used in any test. For scale, it is about twice the 0.27 SE of the 0.90-point gap above, so the 0.90- and 1.11-point gaps next to the official checkpoints are of the same order as a precision change. Genuine re-run variation is measured separately on 23 random-sample models with two runs of the same benchmark (README, "Re-run variation").

## Reading

A family whose checkpoints span about 40 Average points (median gap 15.6) is expected to be almost fully resolved, and is: only a pair of near-identical fine-tunes is not. The 35 of 36 is therefore not informative on its own. The resolution limit appears in the neighbourhood of an official checkpoint: the two nearest fine-tunes to Gemma-7B and Gemma-7B-it are 0.9 and 1.1 points away, resolved here with SEs of 0.27 and 0.43, but within a margin that a single-number table would not convey. The slice says nothing about current Gemma generations: all data are the archived 2023-2024 v1 leaderboard runs, one pass per item.
