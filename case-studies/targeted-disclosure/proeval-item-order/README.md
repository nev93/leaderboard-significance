# Can past models tell us which item records to request first?

An exploratory replay on two datasets released with [Google DeepMind's ProEval paper](https://proceedings.mlr.press/v306/huang26bw.html). It asks a different question from ProEval: which archived target-panel records to reveal first to certify **the exact, full-panel Holm decisions**, not how to estimate scores from live model calls.

| Dataset | Total rows | Unknown totals: source order / random median | Exact totals supplied: source order / random median |
|---|---:|---:|---:|
| StrategyQA | 1,603 | 1,601 / 1,601 | 1,274 / 1,479.5 |
| SVAMP | 700 | 699 / 699 | 272 / 553.5 |

The primary result is negative: without target totals, both orderings required nearly all items. In the separate exact-totals simulation, source disagreement beat all 32 seeded random orders on both panels. Those totals already summarize all target outcomes. This result concerns disclosure of existing item records, not a reduction in inference or data collection. Two selected panels, no claim of statistical significance against random ordering or a winning policy on other archives.

[Selective-precision follow-up](SELECTIVE.md): on SVAMP the adaptive verifier needed only 3 of 8 exact model totals, while StrategyQA needed all 8 at the specified row budget. Feasible counterfactual completions show which totals are necessary.

## Protocol

One query reveals binary outcomes of eight target models on one item. The ordering rule was fixed before inspecting the target outcomes. It computes the item order using only disagreement of eight disjoint source models on those items. Source and target rosters were set by the documented model names, splitting the list after sorting lexicographically. The protocol reports all 28 target-pair decisions per panel. It uses the archived binary labels as provided, not raw responses, model reasoning, or a re-evaluation of ProEval's estimator.

The reported stopping prefix is the earliest prefix for which **the rectangular p-value certificate** resolves every decision. Pairwise p-value intervals enclose all compatible completions; the low and high endpoint Holm decisions must agree. This certificate is sufficient, not a claim of the information-theoretically shortest prefix when full cross-pair constraints are used. At each reported stop the decision matches the independently computed full-data endpoint, and the previous prefix does not certify it.

For a pair with seen counts `b >= c` and `r` unseen items, the smallest two-sided exact McNemar value is obtained by giving all `r` discordances to the larger count. The largest is obtained by increasing the smaller count up to equality or until all items are used. At any fixed number of additional discordances the tail moves monotonically with the minority count. Giving more discordances to the larger count decreases the lower tail; giving them to the smaller count increases it until the cap at one. With exact target totals the residual overlap can range between its Fréchet endpoints. At fixed imbalance, adding one discordance in each direction cannot lower the two-sided binomial p-value: for a symmetric walk at the same parity, the change in the upper tail at positive cutoff `D>=2` is `[Pr(S=D-2)-Pr(S=D)]/4 >= 0`. The bounds were tested against 10,388 exhaustive small completion checks.

## Replay

Python 3.10+, standard library, approximately 22 MB. Run here:

```sh
python download.py
python certify_rows.py
```

The script compares against [the expected result](expected.json). Data stay upstream. Dataset attribution: Yizheng Huang, Wenjun Zeng, Aditi Kumaresan and Zi Wang, ProEval (ICML 2026), [pinned upstream repository and data license](https://github.com/google-deepmind/proeval/blob/2b8fbcfb1a8262c1acccb10fa1f2d4707a2d2296/data/README.md). This independent, AI-assisted case study is not affiliated with or endorsed by Google or the paper authors.
