# Addendum 3: crossed problems × languages on real MGSM outputs (predictions stated before any data were read, 4 Dec 2026)

Written 4 Dec 2026, about 06:20 Europe/Warsaw, before any Meta data file was downloaded or opened. Post-hoc relative to `PREREG.md`; DEVIATIONS.md entry 14. It follows `PREREG-ADDENDUM-2-MGSM.md`, whose simulation it tests against real outputs.

## Data and licence
Per-item MGSM details from Meta's `meta-llama/Llama-3.1-{405B,70B,8B}-Instruct-evals` datasets on Hugging Face (gated; the author accepted Meta's licence on 4 Dec 2026). Meta's data is **not** committed to this repository: only code and aggregate results are. The repository's outputs carry the attribution Meta's licence requires ("Built with Llama"; the datasets are Meta's, used under their licence); the exact licence text is read from each dataset's `LICENSE.txt` after access and the attribution line below is adjusted if it asks for more.

What I have seen so far: the file names of the *Llama-3.2-1B-Instruct-evals* dataset (one `Details_mgsm_<timestamp>.parquet.gzip`, no content), which suggests the 3.1 datasets follow the same layout. From memory (unverified), Meta reported MGSM 0-shot CoT of about 91.6 (405B), 86.9 (70B) and 68.9 (8B) for these instruct models. No cell of any MGSM output has been looked at.

## What is fixed now
1. **Schema step (no outcomes).** The first run only prints column names, the number of rows, and the distinct values of the language column. Column mapping (language, correct, expected answer) is chosen from the candidates in `independent/mgsm_real.py` and logged. If the mapping is ambiguous the script stops; no outcome statistics are looked at to resolve it.
2. **Correctness** is Meta's own per-item correctness field if there is one; otherwise exact numeric equality of the parsed answer with the expected answer. No re-grading afterwards.
3. **Problem identity.** Row order within a language, accepted only if the expected answers of that language equal those of every other language at every index (MGSM translations share answers). A language that fails is dropped and logged. Languages: all that remain (L ≥ 2 required); df of t is L − 1. A language with fewer than 250 rows is dropped.
4. **Estimators** are those of `mgsm_crossed.py`: iid z; problem-clustered CR1 z; language-clustered CR1 t(L−1); two-way Cameron–Gelbach–Miller t(L−1). Pairs: 405B−70B, 405B−8B, 70B−8B (paired on the same problems and languages). Outputs per pair: overall gap, SE and 95% interval per estimator, per-language gap with exact McNemar p, number of languages with |gap| ≤ 5 problems of 250, observed SD of per-language gaps, a noise-corrected between-language SD (observed variance minus mean sampling variance, floored at 0), and the leave-one-language-out range of the overall gap.
5. The ≤5-of-250 fact is restated on the real data (how many per-language gaps are of at most 5 problems and so cannot be significant).

## Predictions (made now, falsifiable)
- **P0.** Mean accuracy over the languages in the files: 405B 88–94%, 70B 83–90%, 8B 60–74%.
- **P1.** 70B−8B and 405B−8B: gaps above 12 points, and the interval excludes 0 under all four estimators.
- **P2.** 405B−70B: gap between 2 and 6 points; excludes 0 under the problem-clustered interval.
- **P3.** For 405B−70B the two-way t(L−1) interval is at least 1.2× as wide as the problem-clustered one, and (about 50% confidence) it includes 0 while the problem-clustered one does not.
- **P4.** For 70B−8B the observed SD of per-language gaps is at least 5 points and the noise-corrected between-language SD at least 3 points; two-way SE ≥ 1.2 × problem-clustered SE.
- **P5.** For 405B−70B fewer than half of the languages have an individually significant exact McNemar gap, and at least one language has |gap| ≤ 5 problems.
- **P6.** iid SE < problem-clustered SE for every pair (positive correlation across languages within a problem).
- **P7.** Language-clustered t(L−1) is the widest of the four for no pair (because the languages share problems); the two-way interval is the widest for at least two of three pairs.

## Reading rules (fixed now)
A prediction that fails is reported as failed. Same-family instruct models share training, so the model × language variance found here describes Llama models under one prompt and one parser, one sample per item, on a public benchmark that may be contaminated; it is not an estimate for unrelated models or other prompts. L is whatever the files contain (likely well below 11). No further analysis is run on these data.
