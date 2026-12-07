# Do all model totals need to be exact?

A separate, exploratory replay on the same ProEval cohorts. Start with each target model's accuracy rounded to the nearest whole percentage point. At a frozen row budget, request some exact total counts. The primary row budget is the midpoint between the earlier source-order certificate using exact totals and its certificate using only rounded totals, rounded down. Report all five sampled row budgets; do not add item queries while counting total requests.

| Dataset | Target-panel rows available | Exact totals: adaptive | Exact totals: hindsight minimum | Lexicographic | Median of 32 seeded fixed orders |
|---|---:|---:|---:|---:|---:|
| SVAMP | 485 of 700 | 3 of 8 | 3 of 8 | 8 | 7 |
| StrategyQA | 1,437 of 1,603 | 8 of 8 | 8 of 8 | 8 | 8 |

The adaptive policy asks for the total that minimizes the worst number of unresolved Holm decisions after one reveal, then the mean under equal weighting of compatible totals and then model index. Compatible totals are evaluated using only the rounded scores, the already disclosed item rows, and earlier exact reveals. Equal weighting is a tie-break, not a model of the archive-generating process. The hindsight comparator exhausts compatible release **subsets** using the actual totals, but the adaptive policy does not know a total before requesting it.

**Why those totals are genuinely necessary at the midpoint.** For each required model separately, the replay constructs another feasible completion changing only that model's unseen binary item labels. It preserves every rounded score, every other model's exact total, and every disclosed item label, but changes at least one full-data Holm decision. Omitting that exact total cannot certify all decisions in the specified query interface. Together with the observed sufficient subset, these are matching necessity and sufficiency witnesses, not just a lower bound from the rectangular relaxation. They are counterfactuals, not allegations of incorrect benchmark labels. The witness generator does not claim minimum edits.

This is a disclosure experiment with already-computed target results. It gives neither a guarantee for future model panels nor a bound on privacy, inference calls or wall-clock cost. For example, other kinds of evidence, such as exact paired records, are outside the midpoint lower bound.

Run after `python download.py`:

```sh
python selective.py
python joint_witness.py
```
