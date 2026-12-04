# Deviations from the pre-registered plan

Every change to what [PREREG.md](PREREG.md) specifies is listed here with its date and reason. PREREG.md itself is not edited after it was stamped.

## 1. How "the latest run" is found (3 Dec 2026, before the full pull)

PREREG §1 says the latest run per model and task is used, i.e. what the leaderboard displayed. The fetcher takes it from the `latest` split declared in each details dataset's card (README YAML), at a pinned commit (`X-Repo-Commit`). A first version listed files through the Hub API and took the newest timestamp; listing files through the Hub API was impractical at this volume, and the card's `latest` split is the more faithful definition. The 55 models fetched by the first version were deleted and re-fetched, so every model uses the same rule.

## 2. Operational definition of the P2 thresholds (3 Dec 2026, before the full analysis)

PREREG P2 asks for "the smallest gap at which ≥ 50% and ≥ 80% of pairs are significant". Operationalised as: split gaps into 0.25-point bins; report the lower edge of the first bin from which every later bin (with ≥ 20 pairs) has at least that share of significant pairs.

## 3. Tolerance for the independent-bootstrap cross-check (3 Dec 2026, before the full analysis)

PREREG §5 asks for a second implementation of the rank sets. Two checks are run: (i) the same bootstrap draws through a loop-based reference must give identical rank sets and critical values; (ii) an independently drawn bootstrap (index resampling, separate random stream) must give a critical value within 7.5% and identical rank sets for at least 80% of models. Tolerance (ii) allows for Monte Carlo error at B = 2,000 and was set after a debugging run on 14 models, before the full analysis.

## 4. Positioning addendum (3 Dec 2026, before the full analysis)

[PREREG-ADDENDUM-1.md](PREREG-ADDENDUM-1.md) cites Wang (2025) (arXiv:2512.21326), CollabEval (arXiv:2607.05046) and other prior work and states what this audit adds. It changes no analysis. It is stamped with OpenTimestamps separately; PREREG.md is untouched.

## 5. Realised sample sizes (3 Dec 2026, reported, no analysis change)

PREREG §1 says shortfalls are reported, not replaced. Of the 60 top-Average models, 22 have no accessible per-item details dataset (18 return "not found", 4 are gated or restricted), leaving **T = 38**. Of the 440 random-sample models, 335 pass all checks (**R = 335**): 55 have no details dataset, 26 lack an ARC run in the card's `latest` split, 19 have a different ARC item set from the modal one, 5 fail the 0.05-point parity gate on ARC. (Exact counts per reason are in `data/snapshot/manifest.json`.) All P1/P3/P4 statements about "the top models" therefore refer to the 38 highest-Average models that have per-item data, not to the leaderboard's top 60.

The entries below were added on 3 Dec 2026 after a referee-style review of the repository (commit `5048a43` and earlier). `PREREG.md` and `PREREG-ADDENDUM-1.md` are stamped and are not edited.

## 6. Contaminated demonstration model removed from the top set (3 Dec 2026, after the results were seen)

`Contamination/contaminated_proof_7b_v1.0_safetensor` (frame position 7, Average 81.14) is a demonstration of a deliberately contaminated model. It is removed from `T`, giving **T = 37**; all headline numbers use this set. The version with the model (T = 38) is kept as a sensitivity result (`results.json` → `sensitivity_T.with_contaminated_model`, `results/sens_with_contaminated_model_*`). This decision was made after seeing results with it included; the effect on the headline numbers is small (1 of 37 vs 1 of 36 adjacent pairs; 10 vs 9 models that could be first).

## 7. Description of the top set, board positions and sensitivity analysis (3 Dec 2026, no analysis change)

`T` is the set of models with per-item data among the 60 highest-Average entries of the frame (6,463 rows: the 7,260-row contents table restricted to rows with all six scores and a unique `fullname`). Frame positions 1–4 have no per-item dataset, so `T` starts at position 5 and spans positions 5–60 (`results.json` → `T_frame_ranks`). The reason a details dataset is missing is unknown. `data/snapshot/models.csv` now records `frame_rank`, `available_on_hub`, and all failing checks (`parity_failures`, `itemset_failures`); the per-item matrices are unchanged (same SHA-256). A sensitivity analysis keeps only models marked `Available on the hub = True` (20 models). The contents file's `Flagged` column is True for all 7,260 rows and `MoE` is True for 6,689, so these columns look broken and are not used.

## 8. Pre-registered secondary analyses that were omitted from the first results (3 Dec 2026)

PREREG §2 specified the Average with the cluster MMLU standard error as a secondary analysis, and §4 the re-run noise check; both were omitted from the first results commit. They are now reported: `average_cmmlu` in P1–P3 (`results.json`) and `pipeline/rerun_noise.py` → `results/rerun_noise.*`. The re-run check compares, for random-sample models whose dataset card lists at least two runs of ARC, TruthfulQA, Winogrande or GSM8K, the latest run with the previous one on the same items (23 models; HellaSwag and MMLU were not checked). Differences between runs include any change of environment, not only sampling noise. The pre-registered by-gap-bin breakdowns of P6 (and P7) are also reported now.

## 9. Additional analyses not in the plan (3 Dec 2026, exploratory or descriptive)

Added after seeing the results and labelled as such in the report: (a) HellaSwag held-out-activity splits with a leave-one-cluster-out (jackknife, CR3-type) standard error and with CR1 after dropping the largest cluster of each half (**exploratory**; same splits as the pre-registered ones); effective number of clusters and cluster-size skew for MMLU and HellaSwag; (b) resolution shares weighted by the inverse survival rate of each decile (44 drawn per decile; 22–39 survive); (c) GSM8K resolution excluding pairs where both models are below 1% accuracy; (d) sign replication by gap bin; (e) `pipeline/replicate_prior.py`: Kotawala's criterion on his five models and on our sample, a Kankaraš-style MMLU summary, and a check of Väätäinen's resolution bound.

## 10. Wording of stamped files that this revision supersedes (3 Dec 2026)

Stamped files keep their original wording, which the report corrects: `PREREG.md` §5 says the second implementation is "independently written" (it is separately coded, in the same session, by an AI agent, not a different author); it describes the random-item split as exactly derived and an implementation control, and the report treats it as holding by construction and not as a finding; `PREREG-ADDENDUM-1.md` contains the phrase "Numbers, not trends" and a mention of another benchmark tool that is not part of the study; it also lists novelty items that the report no longer claims. `PREREG.md`'s statement "committed before the full data pull" is accurate for the per-item data (the contents table and one model's schema had been seen earlier, §0).

## 11. Gemma-family slice (3 Dec 2026, exploratory, not pre-registered)

`pipeline/gemma_slice.py` applies the pre-registered pairwise test and rank confidence sets, unchanged, to the official `google/gemma-7b` and `google/gemma-7b-it` (per-item data from the Kotawala replication fetch, aligned to the snapshot item set), the seven Gemma fine-tunes with per-item data in the snapshot, and three reference models. The subset was chosen after the main results were seen. Results: `APPENDIX-GEMMA.md`, `results/gemma_slice.json`, `results/gemma_slice_pairs.csv`. No headline number elsewhere changes.

## 12. Held-out decisions, small-cluster intervals, independent check, Gemma run noise (3 Dec 2026, late evening, post-hoc)

Added after external reviews of the results, and labelled post-hoc everywhere. None was in `PREREG.md`; no pre-registered number changes.
(a) `independent/heldout.py`: decision-level replication on held-out MMLU subjects (pre-registered P7 reports the same quantity binned by the full-sample gap; this version bins by the half-1 gap, which is the gap a reader sees when making the claim). The script also evaluates small-cluster intervals for a pooled mean (iid, CR1 with z and t, leave-one-cluster-out jackknife, CR2 with Bell–McCaffrey df) on HellaSwag activity splits and on MMLU subject splits using all 57, 20 or 10 random subjects. Its own seed (20261203) and split routine mean its HellaSwag numbers differ from P6(c).
(b) `independent/core_check.py`: a separately written implementation of the core statistics (exact McNemar, stratified and cluster SEs, adjacent census, max-|t| rank sets, P5), written by a separate AI agent session from `PREREG.md` without reading `src/evalstats/`.
(c) Withdrawn in entry 13: `independent/gemma_run_noise.py` added a run-to-run allowance taken from the two leaderboard rows of `google/gemma-7b`; those rows are different precisions and revisions, not two runs. The script and its output were removed.
(d) `pyyaml` declared in `pyproject.toml` and `requirements.lock` (a clean install failed one test without it).

## 13. Crossed problems × languages (MGSM) addendum; second round of post-hoc checks (3 Dec 2026, about 23:20, post-hoc)

`PREREG-ADDENDUM-2-MGSM.md` states a crossed-variance analysis on MGSM's design before any code for it was written. No real MGSM model outputs are analysed (availability is set out in the addendum). In the same round, after a second set of external reviews: the held-out script gains Monte Carlo SEs, CR3 with t, and a restricted wild cluster bootstrap-t (Rademacher and Webb weights) on the same splits, with unit tests against brute-force matrix formulas; the Gemma "run-to-run" allowance is withdrawn (entry 12(c) was wrong: the two `google/gemma-7b` rows are a bfloat16 row and a float16 row with different model revisions, not two runs).

## 14. Real MGSM outputs: addendum 3 (4 Dec 2026, committed 06:16:53, post-hoc)

`PREREG-ADDENDUM-3-MGSM-REAL.md` states predictions and the analysis before any Meta data file was opened; it is stamped with OpenTimestamps (proof pending; `TIMESTAMPS.md`). The addendum's text says "about 06:20"; the commit time 06:16:53 is the record. Its P0–P2 were recalled from Meta's published numbers and are not independent predictions (`TIMESTAMPS.md`). `independent/mgsm_real.py` runs the entry-13 crossed analysis on Meta's Llama-3.1 Instruct per-item MGSM details. Meta's data is not stored in the repository.

### 14b. Alignment of problems in the real-MGSM analysis (4 Dec 2026, about 06:50; written before any outcome was read)

Run 1 of `independent/mgsm_real.py` stopped by its own rule: the pre-registered alignment (row order within a language) failed because the rows of each Meta file are ordered differently. No outcome statistic was computed. The schema step showed an unambiguous column mapping (language = `subtask_name`, correctness = `is_correct`, answers = `input_correct_responses`; 11 languages × 250 rows per model). Before any analysis I checked, using only question text, that every language's 250 questions in every model's file match 250 distinct questions of the public MGSM files (google-research/url-nlp; whitespace-normalised), and that the question-hash sets agree across models. The alignment is therefore: problem = index of the question text in the public file of its language; the cross-language check (identical accepted-answer lists at each index, across languages and models) is kept. The language list is all 11 (English included), so t has 10 df. Also fixed: the file glob picked up Hugging Face lock files. Licence: the datasets are under the Llama 3.1 Community License; we do not distribute them, we display "Built with Llama" in the README and keep a NOTICE file with the required attribution line.

### 14c. Corrections after the third review round (4 Dec 2026, about 07:00)
(i) OpenTimestamps proofs of `PREREG.md` and addendum 1 upgraded and committed (blocks 978684 and 978704); a block after the data pull does not show the plan came first. (ii) The statements "no multi-model per-item MGSM outputs are public" (entry 13, addendum 2) were true of what I had found on 3 Dec and are superseded: Meta's gated Llama 3.1 details, used under their licence, now exist in the analysis; addendum 2 is left as written (it was committed before the real data were used) and README and report say so. (iii) "59% at 1–2 points" was a share of all sign failures, not a rate; the rates are in the README. (iv) The decision table uses the macro MMLU score (mean of subject means), the few-cluster table the pooled item mean; both are now labelled. (v) The MGSM simulation is described as a check of the estimator, whose generator has the variance structure two-way clustering assumes, and the Llama result as the finding.

## 15. PLE dev-leaderboard case study (4 Dec 2026, about 06:40 for the predictions, post-hoc)

`PREREG-ADDENDUM-4-PLE.md` states predictions, estimators and a deny-by-default decision rule before any statistic was computed; it is stamped with OpenTimestamps (proof pending, `TIMESTAMPS.md`). `case-studies/ple/ple_significance.py` applies the paired, small-cluster and wild-bootstrap tools of this repository to public per-task tables (nine runs on 29 dev tasks) and to the official ple-bench.com grids (aggregate only). With one difference per task the CR2 + Bell–McCaffrey interval equals the paired t. Four predictions failed or were mis-worded (listed in `case-studies/ple/README.md`). No pre-registered number of `PREREG.md` changes. The first addendum text said "about 06:45"; the clock read 06:39 when it was stamped, so the stamped file was corrected to "about 06:40" and re-stamped before any computation (the first, discarded proof was never committed).

## 16. Exploratory additions after the host's round-3 review (4 Dec 2026, declared before they were run; all exploratory)

**Licence and access state (correction to addendum 3's wording, which is stamped and not edited).** Addendum 3 says the author "accepted Meta's licence" on 4 Dec. When it was written (06:16) access was *pending*; Meta approved it at about 06:35, and the per-item details were downloaded at about 06:40 on 4 Dec 2026. The data files are not in the repository.

Addendum 3 says no further analysis would be run on the Llama data. The following computations are therefore declared here, **before they are run**, and labelled exploratory everywhere they are reported. None replaces or changes a number already reported.
- **E1. Sensitivity of the simulation to the real between-language SDs** (`independent/mgsm_sensitivity.py`, no Llama data): the entry-13 simulation re-run on a grid whose true per-language gap SD is about 0, 1.7, 4.4, 6.8 and 8.3 points (the range of the real noise-corrected SDs, 0–8.3), with 1,000 replications per setting and seed 20261206. Estimators: iid, problem-clustered, language-clustered t, two-way t(10), and a restricted wild cluster bootstrap-t along the language dimension with the three-term two-way variance (Webb weights, 199 draws; MacKinnon, Nielsen & Webb 2021). This is a sensitivity analysis of the simulation, not an outcome analysis.
- **E2. Bias of the noise-corrected between-language SD.** The estimator in `mgsm_real.py` subtracts the mean per-language sampling variance from the observed variance of language gaps; errors of different languages share the same problems, so that correction is too large and the SD is biased low. E1 reports the bias (estimator mean against the realised true SD). A crossed-ANOVA component, (MS_language − MS_residual)/P, is added as a labelled exploratory alternative, evaluated in E1 and applied once to the three real pairs (`results/mgsm_real_exploratory.json`).
- **E3. Within-model language gaps** (Peter's estimand): for each of the three models, English against each other language on the same 250 problems, gap and exact McNemar p, computed once from the already-loaded correctness matrices (`independent/mgsm_real_exploratory.py`). Not corrected for multiplicity; descriptive.
- **E4. The `max(V_problem, V_language)` fallback of the two-way variance** (used when V_problem + V_language − V_cell ≤ 0): documented in `smallcluster.twoway_cgm`, unit-tested, and its firing frequency reported in E1 and for the real pairs in E2/E3's output. Result: it fired in 0 of 10,000 simulated tables and in 0 of the 3 real pairs.
Nothing else is computed on the Llama data.

## 17. Neon pilot on the hardest MGSM problems (4 Dec 2026, addendum written before any call to the model)

`PREREG-ADDENDUM-5-NEON-MGSM.md` fixes the selection rule (20 problems with the fewest correct Llama cells), the scoring rule, a go/no-go for the full run (≥ 90% of the pilot's 220 cells correct and ≥ 98% clean parses) and predictions N1–N7; it is stamped with OpenTimestamps (pending). The selection computes one aggregate per problem from the Llama data, declared there. The prompt layer's text and hash stay out of the repository; only aggregates and per-item correctness are published.

## 18. Neon pilot reduced to five cells (4 Dec 2026, declared before any call to the model)

Hand runs in a web interface make 220 cells impractical. The pilot is reduced to the **5 hardest problems** of addendum 5's list (public English indices 87, 119, 12, 162, 236), **English only**, one fresh chat per cell, the prompt layer as system instruction and the cell's prompt file as the user turn, one sample each, scored with addendum 5's rule. The go/no-go becomes **5 of 5 correct with clean parses**; anything less means no full run. With five cells the pilot only checks that the model understands the task; it says nothing about language effects, and addendum 5's predictions N1–N7 are not evaluated on it.
