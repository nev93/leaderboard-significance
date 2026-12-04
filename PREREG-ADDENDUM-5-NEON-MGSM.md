# Addendum 5: a competent model on the hardest MGSM problems, then (only if aced) the full 250 × 11 (stated before any output, 4 Dec 2026)

Post-hoc relative to `PREREG.md`; DEVIATIONS.md entry 17. Written before any call to the model and before the pilot problems were selected. It extends addendum 3: the Llama results fix the "hardest problems" and are the comparison. Nothing here is a test of the system-prompt layer; there is no control condition and no claim about it.

## Setup
- **Model and condition.** One condition: `gemini-4-neon` with the author's default system-prompt layer ("ADOS"). The prompt text and its hash are not published in this repository. Thinking High, search grounding off, no tools, one fresh conversation per cell, one call per cell. A transport failure is retried once; a wrong or unparseable answer is never retried.
- **Cells.** A problem × language cell: the problem text in the language's public MGSM file (google-research/url-nlp), followed by one fixed suffix asking for a final line `Answer: <number>`. The same suffix for every cell.
- **Execution method** is reported as run (API or by hand in the AI Studio web chat, as for the ADOS tier runs); it does not change the analysis.
- **Scoring.** The response's last non-empty line must match `^Answer:\s*(-?[0-9][0-9,]*\.?[0-9]*)\.?\s*$`; that is a *clean parse*. Thousands separators are removed; the number is correct if it equals a numeric value among the dataset's accepted answers for that problem. A response without a clean parse counts as incorrect and as an unclean parse. No re-grading afterwards.

## Pilot (the ~20 hardest problems)
- **Selection rule.** For each problem, count correct cells over 3 Llama models × 11 languages = 33 cells (from `results` built by `mgsm_real.py`); take the 20 problems with the lowest count; ties are broken by the lower index in the public English file. The list (indices only, no data) is committed to `results/neon_pilot_problems.json` before the first call. The selection uses the Llama data once, declared here.
- **Pilot cells:** 20 × 11 = 220 calls.
- **Go/no-go.** The full run proceeds only if the pilot is ~aced: at least 90% of the 220 cells correct (≥ 198) **and** at least 98% clean parses. Otherwise the full run is not made and the pilot is the result. The pilot result is reported before any full-run call.
- **Cost in calls:** 220 for the pilot; 2,530 further calls for the full run (the 220 pilot cells are reused). Usage limits are checked before the full run and the number of calls is reported; limits are not discussed in public text.

## Predictions (made now; informative ones marked)
- **N1.** Pilot: at least 198 of 220 cells correct (confidence about 60%).
- **N2.** Pilot: at least 98% clean parses.
- **N3.** Pilot: no language below 80% correct.
- **N4 (informative).** At least 2 of the 20 pilot problems are wrong in at least 6 of 11 languages: the hardest problems for Llama are partly defective or ambiguous items rather than hard reasoning.
- **If the full run is made:**
- **N5.** Mean accuracy over the 11 languages ≥ 96%.
- **N6.** For the pair (this model) − 405B, the noise-corrected between-language SD of the gap (naive estimator of addendum 3, and the exploratory ANOVA component of DEVIATIONS 16) is at most 3 points; the two-way SE is less than 1.5 × the problem-clustered SE.
- **N7.** English − French accuracy gap of this model at most 2.0 points on the 250 problems.

## Reading rules
Failed predictions are reported as failed. Analysis if the full run is made: the estimators of `mgsm_real.py` for this model against each Llama model, plus per-language accuracy, nothing else. Published: aggregate results and a per-item 0/1 correctness matrix with a clean-parse flag; not the responses and not the prompt layer. MGSM is public and the model may have seen it; the model's results describe one model, one prompt layer and one sample per item, original MGSM, not MGSM-Rev2.
