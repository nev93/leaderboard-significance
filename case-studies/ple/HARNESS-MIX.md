# Can a stable model average hide a real reversal?

This follow-up audits descriptive orderings in the archive's [PLE dev and test leaderboards](https://ple-bench.com/leaderboard), using the same 21 models and seven harnesses on both task splits. It doesn't re-run models and uses no per-item test data. The compared models always receive the **same harness weights**.

Of 210 model pairs, 200 have the same direction under equal harness weights on both task splits. For **15 pairs**, the **same two harnesses** reverse the ordering on both splits, in the same directions and by at least one score point in all four cells after a display-rounding allowance. For **8 of those 15**, the equal-weight average still agrees across splits. An average can therefore look stable on disjoint tasks and still hide dependence on the deployment harness.

For example, DeepSeek-V4.1-Flash minus Gemini 3.1 Pro on **Hermes** versus **OpenCode**:

| Split | Hermes gap | OpenCode gap |
|---|---:|---:|
| 29 dev tasks | −8.4 points | +10.3 points |
| 56 test tasks | −9.5 points | +8.4 points |

Not every ordering is fragile: on the test split, **177 of 210** directions survive *any* common mixture after display rounding, and **204** survive reassigning up to 10% of the weight from a uniform mixture. These are observed-score sensitivity bounds, not statistical significance. The archive's run dispersion, model×harness effects and indistinguishable gaps do not go away; the check only accounts for display rounding, not sampling or run uncertainty. Disjoint tasks need not mean independent executions.

## Exact check

For per-harness score differences (d_h), every common-weight gap is a convex combination. The sharp range is ([min_h d_h,max_h d_h]). To minimize the gap within a budget of reassigned weight, send mass from the largest differences to the smallest. Moving any unit elsewhere reduces the gap by no more, and the receiving coordinate has capacity for the full mass removed from donors. The replay verifies the minimizer against an exhaustive small rational-grid oracle. A three-decimal published model score can move by up to one half-unit in its final decimal under ordinary rounding; each subtraction is therefore allowed one whole final-decimal unit.

From the repository root (standard-library Python; no credentials):

```sh
python case-studies/ple/harness_mix.py
```

The [protocol](HARNESS-MIX-PLAN.txt) was fixed before this follow-up's calculations but after earlier inspection of this same archive. The script matches [the recorded results](expected-harness-mix.json) and prints the exact harness witnesses. This is an independent, AI-assisted case study and not an official submission to PLE.
