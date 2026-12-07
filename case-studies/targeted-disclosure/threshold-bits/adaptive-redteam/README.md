# Where the yes/no audit fails, and how to cap the damage

The frontier policy matched the full-information verdict on both [frozen HELM MMLU panels](../helm-mmlu/) with **85 answers**. The strongest of the additional same-interface adaptive policies tested here needed **117** across the two full pair families. This is a retrospective comparator check; the policies were not preregistered for that test. Every adaptive policy tested used one answer on each adjacent-rank panel. The audit is not uniformly better.

| Rule | Abstract algebra, 66 pairs | Econometrics, 66 pairs |
|---|---:|---:|
| First unresolved cutoff | 52 | 33 |
| First cutoff, prefer wider upper endpoint on ties | 67 | 50 |
| Adaptive midpoint | 53 | 71 |
| Maximize guaranteed immediate decision-set shrinkage | 99 | 105 |
| Last possible cutoff | 379 | 298 |
| Guarded first cutoff | 52 | 33 |

Always asking at the first unresolved cutoff can nonetheless be **quadratically bad**. This is an exact rectangular-interval construction, not a real benchmark result or a claim that these intervals come directly from binary score totals.

Let there be m comparisons, d distractors where 2 ≤ d < m, and r = m−d. Use the cutoff-index representation of the [original method](../). Each distractor has feasible bins [1,m] and true bin m. For j=1,…,r, comparison B_j has feasible bins [j,m+1] and true bin j. The first-cutoff rule's tie break examines all d distractors before B_j at each rank j. It receives d negative answers, then one positive answer. At rank r+1 it checks the distractors again and stops, giving exactly **r(d+1)+d** questions. With m=40 and d=20 that is **440 answers**.

A certificate needs only **40 answers**: one no at cutoff r+1 for every distractor, and one yes at j for each B_j. No smaller certificate is possible on this instance: changing any single unqueried distractor to bin 1 or any unqueried B_j to bin m+1 changes the verdict while preserving all other answers. The minimum of 40 is a retrospective certificate size, not a claim an arbitrary online policy would find it.

**Guard.** Spend at most m answers on the original frontier rule, then switch to interval-halving on unresolved pairs. The declared bound is m + Σ ceil(log₂(w_i)), where w_i is the number of initially feasible cutoff bins for pair i. A half split always reduces the remaining width to at most the rounded-up half, so the bound is O(m log m). On the constructed 40-pair case the guard used **163** answers; unguarded midpoint used **149**. The guard gave the same trace as the original across all 20 tested archive settings, including both HELM full families. That is a worst-case protection at no observed cost here, not pointwise superiority or a claim of general optimality.

## Binary score table: same evidence, 820 or 40 answers

A separate construction makes the order effect realizable with item-level data. On 5,000 shared binary items, an anchor scores 2,550 and 40 other columns each score 2,450. Using only those totals, every anchor comparison initially spans all 41 cutoff bins. Their true bins in input order are 40 down to 1. All 40 comparisons reject after Holm adjustment, regardless of input order.

| Policy | Descending true bins | Reversed input |
|---|---:|---:|
| First unresolved cutoff | 820 | 40 |
| Adaptive midpoint | 218 | |
| Guarded first cutoff | 251 | |

At cutoff k, every unresolved pair has the same interval and exactly one answers yes. The tie break reaches that pair last, after m−k negatives, so first cutoff uses m(m+1)/2 questions. Reversing the order finds that pair first at every step. One yes at each true bin is also a minimum retrospective certificate: for any unqueried comparison, changing only that column's overlap with the anchor can preserve every total and supplied answer yet change the verdict.

[The standalone replay](anchor_table.py) reconstructs all 41 score columns, derives the bins with exact binomial tails, and uses the same independent verdict checker for each trace. This is a synthetic family of anchor comparisons, not a benchmark estimate or a claim about all-pairs families.

## Replay

```sh
python case-studies/targeted-disclosure/threshold-bits/adaptive-redteam/guard.py
python case-studies/targeted-disclosure/threshold-bits/adaptive-redteam/anchor_table.py
```

To reproduce the [archive comparison](comparison.json), install the original archive dependencies and run the [HELM replay](../helm-mmlu/) first to populate its pinned local cache, then:

```sh
python case-studies/targeted-disclosure/threshold-bits/adaptive-redteam/compare.py
```

All counts are answer bits, not transport costs. Every policy is checked against the same exact outcomes and stopping certificate. The guard is tested against 450 small fixtures with exhaustive retained completions. Implementation used AI assistance.
