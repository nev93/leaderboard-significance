# Addendum 2: crossed problems × languages uncertainty on MGSM (stated before analysis, 3 Dec 2026)

Committed before any code for this analysis was written or run. Post-hoc relative to `PREREG.md`; DEVIATIONS.md entry 13.

## Question
For a cross-language gap claim on MGSM (250 grade-school problems, each translated into 10 languages; with English, 11 languages), what is the right unit of uncertainty, and how do conclusions change between one-way clustering (by problem, or by language) and a crossed problems × languages model?

## Data availability (checked 3 Dec 2026, about 23:15 CET)
- MGSM and MGSM-Rev2 problems are public; per-item model outputs are not part of either release.
- A Hugging Face dataset search for MGSM found no ungated per-item outputs for several models. The only multi-model source found is Meta's Llama 3.x `*-evals` datasets (per-item MGSM details), which are gated behind Meta's licence. That licence has not been accepted for this project; it is the author's decision.
- Generating outputs for several models on 2,750 items is not feasible on the CPU-only machine used here within this revision.

Therefore no real MGSM model outputs are analysed in this addendum. The substitute is stated in full below and labelled as a simulation and an exact calculation everywhere it is reported.

## Analysis (fixed now)
**A. Exact facts on MGSM's design, no model outputs needed.**
1. Smallest two-sided exact McNemar p-value for a paired gap of k problems out of 250, over all discordance patterns, for k = 1…10.
2. Minimum detectable gap (80% power, 5% two-sided) for one language pair over 250 problems, as a function of the discordance rate (5%, 10%, 20%, 30%).

**B. Monte Carlo on MGSM's design (two models, 250 problems × 11 languages).**
Generator: logit P(correct) = β + u_p + w_l + δ·[model A] + a_{m,p} + b_{m,l}, with u_p ~ N(0, 1.5²), w_l ~ N(0, 0.5²), model × problem a ~ N(0, σ_a²), model × language b ~ N(0, σ_b²); β = 0.5, δ = 0.2; σ_a ∈ {0.5, 1.0}; σ_b ∈ {0, 0.1, 0.2, 0.4}; 2,000 replications per setting; seed 20261205. Outcome per cell: the paired difference d_{pl} ∈ {−1, 0, 1}.

Two estimands, both reported: (i) the gap averaged over these 250 problems and these 11 languages' populations of problem draws with languages held fixed ("these languages"); (ii) the super-population gap over new problems and new languages ("languages in general"), computed by numerical integration (2,000,000 draws).

Estimators of the SE of the mean gap, 95% intervals: iid over 2,750 cells (z); one-way by problem (CR1, 250 clusters, z); one-way by language (CR1 and CR2, 11 clusters, t with 10 df; for balanced clusters CR2 with Bell–McCaffrey df reduces to this); two-way Cameron–Gelbach–Miller V_problem + V_language − V_cell (t with 10 df).

Reported: coverage of each interval for each estimand, each with its Monte Carlo SE.

**Predictions stated now.** For estimand (i), problem clustering covers near 95% at every σ_b. For estimand (ii), problem clustering under-covers once σ_b > 0, increasingly with σ_b; language clustering and two-way clustering with t(10) are close to nominal; iid is anti-conservative whenever σ_a > 0.

## What it can and cannot show
It shows which unit governs a cross-language claim under a crossed model with MGSM's dimensions. It cannot say how large the model × language variance is in real MGSM outputs; that needs per-item outputs. The code reads a long table (model, problem, language, correct) so it runs unchanged on real outputs when they are available.

## Update, 4 Dec 2026
The availability statement above describes what was found on 3 Dec. On 4 Dec Meta approved access to its gated Llama 3.1 per-item details, which include MGSM for three models; they are analysed in `PREREG-ADDENDUM-3-MGSM-REAL.md`. The simulation here checks the estimators; the real-data result is the finding.
