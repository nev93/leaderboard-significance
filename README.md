# leaderboard-significance

## How much evidence does it take to verify a leaderboard?

Two frozen HELM MMLU replays reproduced all **132 Holm-adjusted decisions** with **85 yes/no answers**, versus **446 in the declared fixed order** and **117 for the best additional adaptive policy tested afterward**.

[Run the replay](case-studies/targeted-disclosure/threshold-bits/helm-mmlu/) · [See exactly where the method fails](case-studies/targeted-disclosure/threshold-bits/adaptive-redteam/)

The 85 counts answers, not total communication or model compute. On the adjacent-rank families, the policy tied the best sampled fixed order. In a synthetic score table, reversing the input order changed the same 40 decisions from 820 answers to 40.

## Audit a leaderboard without publishing every prediction

Starting from exact score totals, an adaptive audit recovered the same Holm-adjusted decisions as full disclosure across **320 archived comparisons**, after requesting **33 paired disagreement summaries**. A fixed-order baseline with the same stopping rule needed **149**. A separate exact-arithmetic replay checked the decisions and stopping certificates.

[Start with the metadata-only check that rejected an initial HELM cohort](case-studies/targeted-disclosure/helm-lite-replay/ELIGIBILITY.md), or [run the matched-cohort replay](case-studies/targeted-disclosure/helm-lite-replay/README.md).

[Read the case study and run the replay](case-studies/targeted-disclosure/README.md).
[Clean-checkout replay on GitHub Actions](https://github.com/nev93/leaderboard-significance/actions/workflows/targeted-disclosure.yml). This is an exploratory archive simulation: it certifies decisions for the specified comparison families, not every p-value, future accuracy, or the original rankings.

A **replication**, pre-registered for its core analyses, of paired-resolution audits of the archived Open LLM Leaderboard v1 (Kotawala 2026, Kankaraš 2026, Väätäinen 2026), with post-hoc checks of how well item-level and cluster standard errors describe variation across halves of MMLU's subjects. This is a technical report and a reproducible codebase; it claims no new method.

**Report:** [`report/report.pdf`](report/report.pdf) (technical report, 10 pages). The analysis plan is [PREREG.md](PREREG.md), anchored in Bitcoin block 978684 on 4 Dec 2026, 01:14 UTC (a block time after the data pull proves existence by then, not that the plan came first; [TIMESTAMPS.md](TIMESTAMPS.md) says what the stamps do and do not show); every deviation is in [DEVIATIONS.md](DEVIATIONS.md).

## Swedish benchmark: which rows can actually be compared?

A [read-only SuperLim coverage check](case-studies/superlim-coverage/) shows how to distinguish missing scores from valid zero scores, and why two published averages need not measure the same tasks.

A [speech translation evidence check](case-studies/speech-evaluation/) matches **322 test sentence IDs** across English, Polish and Swedish, then replays a decision rule that does not let faster startup hide slower ongoing translation or missing attempts. It does not measure live product quality.

## Start here: how much of the ranking is resolved?

Among 37 high-ranked models with public per-item scores, **1 of 36 adjacent pairs** passed an unadjusted 5% test on the six-benchmark average. Nine models could not be excluded from first place by the rank-set procedure. This describes the archived sample, not all models, and failure to resolve a pair is not evidence of a tie.

**Why paired counts matter:** On one 10,042-item HellaSwag comparison, 249 vs. 295 discordant outcomes give unadjusted two-sided McNemar p = .049 (asymptotic, no continuity correction) vs. .054 (exact). Neither value establishes a tie. [Paired result table](results/replication_kotawala_pairs.csv).

**Inspect:** [adjacent-pair table](results/p1_adjacent_top.csv) · [independent check](results/independent_core_check.json) · [technical report](report/report.pdf).

**Reproduce from the committed snapshot** (Python 3.10+):

```sh
python -m pip install -e '.[pipeline]'
python independent/core_check.py
```

Look for `n_top: 37`, `adjacent_supported_unadjusted: 1`, and `could_be_first: 9`. The check requires no API key and does not run inference. Read the report for sampling and analysis limits; the separately written check is not an external review.

## Case study: the public PLE dev leaderboard and the harness effect (post-hoc, DEVIATIONS.md entry 15)

[`case-studies/ple/`](case-studies/ple/README.md) applies the paired, small-cluster and wild-bootstrap tools to the 29-task dev board of Physical-Engineering's Last Exam, from public per-task tables (predictions stamped first: [`PREREG-ADDENDUM-4-PLE.md`](PREREG-ADDENDUM-4-PLE.md)). Hy4 (34.9) leads the next two entries by 7.1 and 7.6 points (95% intervals [0.8, 13.5] and [0.2, 15.1]), but the gaps are fragile and do not pass the pre-stated deny-by-default rule; no adjacent rank below it is distinguishable. The published runs differ by −12.1 to +5.5 points between harness configurations and reverse the order of two models. The model-by-harness interaction correlates across the disjoint dev and test tasks (r = 0.82); provider and run configuration also vary, so the comparison does not isolate the harness. Code AI-written, as everywhere here.

## Held-out decisions, small-cluster intervals and a crossed-design check (post-hoc: DEVIATIONS.md entries 12–13)

`python independent/heldout.py` → `results/heldout_decisions_smallcluster.json`. Random sample (335 models, all 55,945 pairs), 100 random splits. Every rate below is a mean over splits ± its Monte Carlo SE (sd over splits / √100); 2.5–97.5 percentiles per split are in the JSON. This script and its estimators (`independent/smallcluster.py`, unit-tested against brute-force matrix formulas in `tests/test_smallcluster_bruteforce.py`) have one implementation, written by an AI coding agent, like the rest of the code.

**Does a significant verdict hold on the other half of MMLU's subjects?** MMLU's own 57 subjects split 28 / 29 (both halves are subjects the benchmark sampled; this is not a test on unseen subjects). This re-bins pre-registered P7 by the half-1 gap and adds two columns; it is not a new analysis. The score here is the leaderboard's *macro* MMLU mean (mean of 57 subject means); the few-cluster table below uses the *pooled* item mean, a different estimand. Among pairs significant on half 1:

| Half-1 gap (points) | Significant pairs per split, item-level / cluster | Same sign | **Same sign and significant on half 2** | Predicted same sign from the method's own SEs (normal theory) | Opposite sign and significant, pairs per split |
|---|---|---|---|---|---|
| < 1 | 179 / 170 | 81.1 / 82.6% | 18.1 / 20.9% | 93.9 / 93.7% | 1.1 / 0.8 |
| **1–2** | 2,871 / 1,880 | 92.6 / 94.3% | **58.9 / 53.9%** | 96.1 / 95.7% | **15.3 / 1.8** |
| 2–5 | 7,983 / 7,625 | 98.6 / 99.0% | 90.6 / 86.9% | 99.7 / 99.1% | 12.8 / 1.1 |
| ≥ 5 | 37,904 / 37,904 | 99.99 / 99.99% | 99.96 / 99.83% | 100 / 100% | 0.3 / 0.0 |
| all | 48,938 / 47,578 | 99.26 / 99.55% | 95.71 / 95.65% | 99.69 / 99.65% | 29.5 / 3.8 |

Item-level / subject-cluster SE (t, G−1 df). Monte Carlo SEs: ≤ 0.8 points for every cell of the first three rows (JSON). Reading: the cluster SE is closer to the replication rate (1–2 points: 95.7% predicted, 94.3% observed, a 1.4-point miss) than the item-level SE (96.1% vs 92.6%, a 3.5-point miss; 2–5 points: 99.7% vs 98.6%). Both observed rates sit below the prediction because conditioning on a significant half-1 gap selects extreme draws. The cluster test does not pick better winners at a given gap; it declares fewer of them. As a verdict it is *less* often re-confirmed (same sign **and** significant at 1–2 points: 53.9% vs 58.9% for the item-level test). Sign-failure rates, item-level (cluster): 18.9% (17.5%) under 1 point, **7.4% (5.7%)** at 1–2 points, 1.4% (1.0%) at 2–5, 0.01% at 5 or more; 59% of all item-level sign failures fall in the 1–2-point bin and 31% in 2–5 (shares, not rates). The "all" row is dominated by the 68% of pairs with gaps of 5 points or more. On the 37-model top set (666 pairs), the pairs a leaderboard reader cares about, there is no difference: same sign 97.45% item-level vs 97.58% cluster; 1–2-point bin 90.6% vs 92.4% (64 and 48 verdicts per split).

**Which interval holds with few clusters?** Pooled (item-weighted, "micro") mean of paired differences, clusters split in halves; exceedance of the half-to-half test at a nominal 5%:

| Split (clusters per half; effective) | iid | CR1, z | CR1, t | Jackknife, t | CR3, t | **CR2 + Bell–McCaffrey df** | Wild cluster bootstrap-t, Rademacher / Webb | Macro mean, cluster t |
|---|---|---|---|---|---|---|---|---|
| HellaSwag activities (96; 6.9) | 31.0 ± 1.2 | 12.4 ± 0.9 | 12.1 ± 0.9 | 5.8 ± 0.5 | 5.6 ± 0.5 | **6.1 ± 0.6** | 5.4 / 5.6 ± 0.5 | — |
| MMLU subjects, all 57 (28.5; 15.7) | 45.2 ± 1.1 | 7.0 ± 0.8 | 6.3 ± 0.7 | 4.9 ± 0.7 | 4.5 ± 0.6 | **5.0 ± 0.7** | 4.9 / 5.0 ± 0.6 | 4.5 ± 0.5 |
| MMLU, 20 random subjects (10; 6.8) | 41.0 ± 1.6 | 12.4 ± 1.2 | 9.7 ± 1.1 | 7.0 ± 0.9 | 5.8 ± 0.8 | **6.9 ± 0.9** | 7.1 / 7.2 ± 0.9 | 5.1 ± 0.7 |
| MMLU, 10 random subjects (5; 4.2) | 34.7 ± 1.5 | 13.9 ± 1.2 | 7.6 ± 0.9 | 5.4 ± 0.7 | 3.6 ± 0.6 | **4.9 ± 0.7** | 6.4 / 6.9 ± 0.7 | 4.7 ± 0.6 |

All in %, ± Monte Carlo SE. Wild bootstrap: restricted (null imposed), CR1 t statistic, 399 draws, on a random 10,000 of the pairs per split (CR2 on the same subsample gives the same means to 0.1 point). Reading: CR1 over-rejects at every design (6.3–12.1% with t, 7.0–13.9% with z), but the gap to the other methods is clearly outside the Monte Carlo error only for HellaSwag (12.1 vs 5.6–6.1) and 20 subjects (9.7 vs 5.8–7.2); at 57 and 10 subjects it is within about 1–2 SEs. CR2 + Bell–McCaffrey df, CR3 with t, the jackknife with t and the wild cluster bootstrap all land within about 2 points of nominal, and at 20 subjects all but CR3 sit near 7%; no single small-sample method dominates, which is what the econometrics literature reports (Bell & McCaffrey 2002; Cameron, Gelbach & Miller 2008; Imbens & Kolesár 2016; Pustejovsky & Tipton 2018). Every method's per-split rate is wide (CR2: 0.7–27% at 10 subjects) because all pairs in a split share one partition, and a reader has one partition. The micro mean is not the leaderboard's MMLU score (a macro mean over subjects); the macro column, the estimand of P6, holds at 4.5–5.1%. The HellaSwag splits are this script's own; the pre-registered P6(c) splits come from the pipeline.

**Crossed problems × languages (MGSM's design): a simulation that checks the estimators; the real-data result follows below and is the finding.** Stated in [`PREREG-ADDENDUM-2-MGSM.md`](PREREG-ADDENDUM-2-MGSM.md) before the code was written; `python independent/mgsm_crossed.py` → `results/mgsm_crossed.json`. The generator has exactly the variance structure two-way clustering assumes (independent problem, language, model × problem and model × language effects), so its coverage results restate Cameron–Gelbach–Miller (2011) theory and show that the code implements it; the per-language-gap SDs (about 2–9 points) are assumed inputs, and "languages in general" has no sampling frame beyond MGSM's chosen languages. A Monte Carlo on MGSM's 250 problems × 11 languages with two models, plus exact arithmetic. Coverage of 95% intervals for a gap claim about *languages in general* (2,000 replications, MC SE ≤ 1.1 points), model × problem SD 0.5 / 1.0 logits:

| SD of the true per-language gap | iid | Problem-clustered (250) | Language-clustered (11, t) | **Two-way, t(10)** |
|---|---|---|---|---|
| none (model × language SD 0) | 89.8 / 79.8 | 95.1 / 94.8 | 90.1 / 78.7 | **96.2 / 96.5** |
| about 2.4 / 2.2 points | 84.6 / 76.8 | 91.3 / 93.5 | 91.6 / 83.2 | **95.5 / 96.4** |
| about 4.5 / 4.3 points | 73.7 / 69.0 | 82.7 / 88.8 | 93.8 / 87.8 | **96.4 / 96.4** |
| about 9.0 / 8.7 points | 52.5 / 52.2 | 60.1 / 72.5 | 93.7 / 92.2 | **94.8 / 96.0** |

For a claim about *these 11 languages*, problem clustering covers 94–95% in every setting, and two-way clustering is conservative (up to 99.8%). So the unit depends on the claim: a gap "on MGSM" is a problem-level quantity; a gap "across languages" needs both units, and the usual problem-clustered interval under-covers as soon as models differ by language. One pre-stated prediction failed: language clustering alone is not close to nominal (79–94%), because the languages share the same problems. Exact facts on the design: a paired gap of k problems out of 250 cannot reach p < 0.05 under any discordance for k ≤ 5 (smallest exact McNemar p: 0.25 at k = 3, 0.0625 at k = 5); the minimum detectable gap for one language pair is 4.0–9.7 points at 5–30% discordance (80% power). How large the model × language variance is in real MGSM outputs is the open question; the code runs unchanged on a long table of real outputs.

**Real MGSM outputs (Llama 3.1 Instruct 405B / 70B / 8B; Built with Llama).** **Scope: original MGSM (not MGSM-Rev2), Meta's prompt and answer parser, the Llama family only.** Predictions were fixed in [`PREREG-ADDENDUM-3-MGSM-REAL.md`](PREREG-ADDENDUM-3-MGSM-REAL.md) (OpenTimestamps-stamped, pending) before any data file was opened; that stamped text says the licence was accepted, but when it was written (06:16, 4 Dec) access was still pending: Meta approved it at about 06:35 and the data were downloaded at about 06:40 (DEVIATIONS 16); alignment of problems was fixed in DEVIATIONS.md 14b before any outcome was read. `python independent/mgsm_real.py` → `results/mgsm_real.json` (aggregates only; Meta's per-item details are not in this repository; see `NOTICE`). Meta's published MGSM scores are reproduced (91.6, 86.9, 68.9%). All 11 languages (English included) × 250 problems, paired on the same cells; intervals in points:

| Pair | Gap | iid | Problem-clustered (z) | Language-clustered (t10) | Two-way (t10) | Two-way SE / problem SE | Between-language SD of the gap (observed / noise-corrected) | Languages with \|gap\| ≤ 5 of 250 problems |
|---|---|---|---|---|---|---|---|---|
| 405B − 70B | 4.76 | [3.62, 5.91] | [3.34, 6.19] | [3.65, 5.88] | [3.29, 6.23] | 0.91 | 1.66 / 0.0 | 1 (French, exactly 5) |
| 405B − 8B | 22.69 | [21.02, 24.36] | [19.92, 25.46] | [16.84, 28.55] | [16.32, 29.06] | 2.03 | 8.71 / 8.26 | 0 |
| 70B − 8B | 17.93 | [16.25, 19.61] | [15.43, 20.43] | [12.99, 22.86] | [12.57, 23.29] | 1.89 | 7.34 / 6.78 | 0 |

Reading: whether one-way problem clustering is enough depends on the pair. When the gap is about the same in every language (405B − 70B), problem and two-way intervals agree. When the gap varies by language (pairs with the 8B model, where per-language gaps run from 9 to 34 points), the problem-clustered interval is about half as wide as the two-way one, which is what the simulation above predicts for a between-language SD of 4–9 points. No overall verdict flips here, because the gaps are large; the unit matters for the width of the claim and for claims that sit near it. Of 11 languages, 7 have an individually significant 405B − 70B gap (exact McNemar, 5%). This is one model family, one prompt and one parser, one sample per item, on a public benchmark that may be contaminated; it does not estimate the model × language variance for unrelated models. Following the addendum, no further analysis was run on these data except the exploratory items declared in DEVIATIONS 16 before they were run (below).

**Pre-stated predictions, outcome.** P0–P2 were recalled from Meta's published numbers, and P6 is near-certain from the design (errors on the same problems are positively correlated, so an iid SE is smaller than a problem-clustered one), so none of the four carries information; P3, P4, P5 and P7 do, and were written after the simulation above was known (P1's "both 8B pairs exceed 12 points" was also close to certain from the published scores). Held: P0 (accuracies 91.6 / 86.9 / 68.9% within the stated ranges), P1 (both 8B pairs exceed 12 points and exclude 0 under all four estimators), P2 (405B − 70B gap 4.76, problem-clustered interval excludes 0), P4 (70B − 8B: observed between-language SD 7.34 ≥ 5, noise-corrected 6.78 ≥ 3, SE ratio 1.89 ≥ 1.2), P6 (iid SE below problem-clustered SE for every pair: ratios 0.81, 0.60, 0.67), P7 (the language-clustered interval is never the widest; the two-way interval is the widest in 3 of 3 pairs). **Failed:** **P3**, both parts (for 405B − 70B the two-way / problem SE ratio is 0.91, not at least 1.2, and the two-way interval excludes 0 like the problem-clustered one); **P5** (7 of 11 languages have an individually significant 405B − 70B gap, not fewer than half; its second part held: one language has a gap of at most 5 problems).

**Exploratory additions (declared in DEVIATIONS 16 before they were run; sensitivity analysis and descriptive checks, not new outcome claims).**

*(E1) Simulation anchored to the real between-language SDs.* The real noise-corrected SDs are 0, 6.8 and 8.3 points, so the earlier grid is re-run at true per-language gap SDs of about 0, 1.7, 4.4, 6.8 and 8.3 points (`python independent/mgsm_sensitivity.py` → `results/mgsm_sensitivity.json`; 1,000 replications, MC SE 0.6–0.8 points). It adds a restricted wild cluster bootstrap-t over languages with the two-way variance (Webb weights, 199 draws). Coverage of the 95% interval for a gap across languages, model × problem SD 0.5 / 1.0 logits:

| True per-language gap SD | iid | Problem-clustered | Language-clustered | Two-way t(10) | Two-way wild bootstrap |
|---|---|---|---|---|---|
| ≈ 0 | 90.3 / 79.7 | 94.9 / 95.0 | 90.1 / 77.9 | 96.2 / 96.6 | 95.7 / 95.6 |
| ≈ 1.7 | 87.3 / 77.9 | 92.6 / 93.6 | 90.8 / 80.3 | 96.2 / 95.6 | 95.9 / 94.5 |
| ≈ 4.4 | 74.6 / 69.4 | 81.8 / 88.9 | 92.0 / 86.1 | 94.4 / 96.5 | 94.4 / 95.5 |
| ≈ 6.8 | 62.7 / 64.0 | 70.4 / 82.3 | 92.7 / 92.3 | 93.8 / 96.1 | 93.6 / 96.0 |
| ≈ 8.3 | 55.0 / 52.1 | 63.6 / 73.4 | 93.0 / 92.4 | 94.4 / 96.1 | 94.6 / 95.2 |

Problem clustering is adequate at a gap SD of about 2 points or less (92.6–95.0%); the under-coverage that matters starts at about 4 points. Two of the three real pairs sit at the top of this range (6.8 and 8.3), the third at 0. The wild bootstrap agrees with the closed-form two-way t to within about 1 point in every setting. This restates the theory in the generator's own terms; it does not show the problem exists in any other data.

*(E2) The noise-corrected SD is biased low, and by how much.* Language errors share the same problems, so subtracting the mean per-language sampling variance over-corrects. In the simulation the naive estimator is 0.2–0.6 points below the realised true SD (e.g. 4.12 against 4.44 at SD 0.5 logits, and 3.56 against 4.20 when the model × problem SD rises to 1.0: a fall of the size an outside reviewer's own simulation also found, 4.4 → 3.6). A crossed-ANOVA component, (MS_language − MS_residual)/P, is closer (4.20, 3.88) and is added only as an exploratory alternative; both are biased up when the truth is 0 (0.58–0.96 against 0.14–0.18, because of the floor at zero). On the real pairs the two agree: 8.26 vs 8.34 (405B − 8B), 6.78 vs 6.85 (70B − 8B), 0.0 vs 0.0 (405B − 70B). Pre-registered numbers are unchanged.

*(E3) Within-model English-versus-language gaps* (`python independent/mgsm_real_exploratory.py` → `results/mgsm_real_exploratory.json`; exact McNemar on the same 250 problems; descriptive, no multiplicity control beyond a Holm count). For all three Llama models English is above every one of the ten other languages on the original data: 405B by 3.2–12.8 points (French 8.4: 22 problems English-only, 1 French-only; 8 of 10 significant after Holm), 70B 4.8–15.6 (French 7.2; 10 of 10), 8B 8.4–30.8 (French 10.0; 10 of 10). For comparison, after correcting translation errors and answer extraction, Peter et al. (arXiv:2511.05162, Table 3) report maximum differences across languages of 1.2 to 2.0 points for three strong models, with English top in none. These Llama gaps are therefore in the regime that paper attributes largely to data and extraction; this analysis cannot say how much of them it is, because it uses Meta's graded outputs on the original questions and I have no Llama outputs on the Rev2 questions.

*(E4) The `max(V_problem, V_language)` fallback* of the two-way variance (used when V_problem + V_language − V_cell ≤ 0) is documented in `smallcluster.twoway_cgm` and unit-tested. It fired in 0 of 10,000 simulated tables and in 0 of the 3 real pairs.

**Neon pilot (pre-registered, not run).** [`PREREG-ADDENDUM-5-NEON-MGSM.md`](PREREG-ADDENDUM-5-NEON-MGSM.md) (stamped; pending) fixes, before any model output, a pilot of one model with the author's default prompt layer on the 20 problems on which Llama is worst across languages (`results/neon_pilot_problems.json`: 1–16 of 33 Llama cells correct), a go/no-go rule for the full 250 × 11 (at least 90% of the 220 pilot cells correct and at least 98% clean parses), and seven predictions. The prompt layer's text and hash are not in this repository. No call has been made yet.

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
- **Top of the table.** Among the 37 highest-Average models with public per-item data (board positions 5–60; positions 1–4 have no per-item data and the reason is unknown), 1 of 36 adjacent orderings is supported on the Average (the 37 models span 4.1 points; median adjacent gap 0.03 points, median SE 0.38); 9 models cannot be excluded from first place; median rank set 26 of 37 positions. One contaminated demonstration model (position 7) is excluded; with it, 1 of 37 and 10 models. Restricting to the 20 models still available on the hub: 2 of 19, 2 could be first.
- **Minimum detectable gap (80% power) between adjacent top models:** 1.07 points on the Average; 0.47 HellaSwag; 0.55 MMLU; 2.0–3.0 on ARC, TruthfulQA, Winogrande, GSM8K. (Normal approximation; Monte Carlo power at this MDE is about 0.78.)
- **Item-level error bars across subject halves.** The standard error that treats MMLU subjects as fixed is a median 1.50 times (IQR 1.24–2.46) smaller than the one that treats them as a sample. In a held-out-subject split it is exceeded 25.9% of the time at a nominal 5%: 8.5–12.4% for gaps under 5 points and 33.3% for gaps of 5 points or more (which are most pairs, and are significant either way). This follows largely from the definitions (a fixed-subjects SE claims nothing about unseen subjects); random item splits hold at about 5% by construction. For HellaSwag activities the CR1 standard error is exceeded 15.7% of the time; an exploratory leave-one-cluster-out SE gives 9.0% (the clusters are very unequal, effective number 11.1).
- **Re-run variation:** among 23 random-sample models with two runs of a small benchmark, most re-runs reproduce every item; where they differ the score moves by a median 0.2–2 points.
- Verified: a second, separately coded implementation of each core statistic agrees with the pipeline (`results/crosscheck.json`). A third implementation, `independent/core_check.py`, was written later on 3 Dec 2026 by a separate AI agent session from the formulas in `PREREG.md` without reading `src/evalstats/` or the pipeline's statistics code. It reproduces the exact McNemar p-values of the Kotawala table, the 37-model adjacent census (1 of 36; gaps and SEs agree to 1e-9 points), the rank sets (9 models could be first; its own bootstrap seed gives critical value 3.65) and P5 exactly (`results/independent_core_check.json`). 18 of 18 re-downloaded models reproduce their content hashes (`results/refetch_check.log`). A clean install needs `pyyaml` (now declared).

Limitations are in the report (single pass per item, v1 archive only, missing top models, stratified sample, near-duplicate models).

## Gemma slice (exploratory)

[`APPENDIX-GEMMA.md`](APPENDIX-GEMMA.md) re-uses the same tests on the two official Google checkpoints (`google/gemma-7b`, `-it`), seven Gemma fine-tunes from the snapshot and three reference models. 35 of 36 Gemma-family pairs are resolved on the Average (median gap 15.6 points, median SE 0.50); the one unresolved pair is two near-identical fine-tunes (gap 0.21). The nearest fine-tunes to Gemma-7B and Gemma-7B-it are 0.90 and 1.11 points away and are resolved (p = 0.0009, 0.0096). Not pre-registered and chosen after the main results were seen (DEVIATIONS.md, entry 11). With a family spread of about 40 points, near-complete resolution is expected. These intervals cover item sampling only. The two leaderboard rows of `google/gemma-7b` are a bfloat16 row and a float16 row of different revisions, 0.53 points apart: one observation of precision sensitivity, of the same order as the two near-official gaps (not a run-to-run estimate; DEVIATIONS.md, entry 13). `python pipeline/gemma_slice.py`.

## Authorship

Michał Łacina specified the research question and the pre-registered analysis plan, and reviewed the results. AI coding agents wrote the code, the tests and the first draft of the report in a single working session on 3 December 2026 (the original commits fall between about 19:05 and 20:50, Europe/Warsaw); the revision after a referee-style review followed the same day. The second implementation of the core statistics (`src/evalstats/reference.py`) was separately coded by an AI agent in that session; it is not independent in the sense of a different author or different assumptions. `independent/` (core check, held-out decisions, small-cluster intervals) was written later the same evening by a separate AI agent session that had not read `src/evalstats/`. The git history is the record.

## What is new here, and what is not

- **Not new.** Paired per-question tests, clustered standard errors and power (Miller 2024). Paired resolution on the archived Open LLM Leaderboard (Kotawala 2026: 11 of 40; Kankaraš 2026). Subject-level variation in MMLU rankings and rank confidence intervals, and the point that an item-level test supports no inference to new subjects (Neuhof & Benjamini 2026). Prediction vs data noise (Wang 2025). Small-sample cluster corrections and the wild cluster bootstrap (Bell & McCaffrey 2002; Cameron, Gelbach & Miller 2008; Imbens & Kolesár 2016; Pustejovsky & Tipton 2018); multiway clustering (Cameron, Gelbach & Miller 2011). The held-out-subject exceedance of the item-level SE (25.9%) follows from the definitions of the two standard errors, and decision replication within a gap bin follows from gap/SE.
- **What this repository adds.** Applied checks, not methods: (1) the decision table above (re-binned P7, post-hoc), showing by gap how far item-level SEs over-promise replication on the other half of the subjects and that cluster SEs predict it; (2) the same small-sample ordering as the econometrics literature on binary paired LLM-benchmark differences with very unequal clusters; (3) the finding on crossed variance: on real Llama 3.1 MGSM outputs (original MGSM, Meta's prompt and parser, one model family), one-way problem clustering is adequate for 405B − 70B (between-language SD of the gap 0) and about half as wide as the two-way interval for pairs that involve the 8B model (SD 6.8–8.3 points); two of eight pre-stated predictions failed (reported above). The MGSM simulation only checks that the estimators behave as the theory says. None of this covers MGSM-Rev2, whose outputs were not analysed. (4) the six-benchmark Average as a stratified estimand; (5) an open pipeline whose core numbers a separately written implementation reproduces (`independent/core_check.py`; it does not re-derive the held-out tables, which have one implementation plus unit tests).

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
