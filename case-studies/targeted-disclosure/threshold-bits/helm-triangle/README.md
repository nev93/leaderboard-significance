# Reusing answers across HELM model pairs

On college chemistry, the same audit question rule needed **21 yes/no answers instead of 34**. All 66 Holm decisions matched the full-data analysis. The audit can sometimes narrow a third pair's possible disagreement count using what it already knows about two pairs that share a model.

| Archived panel | Decisions | Baseline | With triangle bounds | Fewer answers |
|---|---:|---:|---:|---:|
| Abstract algebra | 66 | 52 | 34 | 18 |
| Econometrics | 66 | 33 | 33 | 0 |
| College chemistry | 66 | 34 | 21 | 13 |
| Computer security | 66 | 5 | 5 | 0 |
| **Four MMLU panels** | **264** | **124** | **93** | **31** |
| OpenBookQA (separate) | 28 | 4 | 4 | 0 |

Both policies start with the same exact model totals and ask whether a pair's exact McNemar p-value clears a selected Holm cutoff. They use the same cutoff and tie-breaking rules. The OpenBookQA row uses this yes/no interface for both policies; it is not comparable to the [3 exact-count requests on the other interface](../../helm-lite-replay/).

If A and B disagree on at most 5 items, and B and C on at most 7, then A and C disagree on at most 12. The reverse triangle inequality also gives lower bounds. For three binary score vectors, their three pair distances sum to at most twice the item count: each item contributes zero or two. The candidate repeatedly intersects these bounds with each pair's remaining distance interval and known parity; every update is necessary for aligned binary score vectors. The intervals can still contain combinations that no common score table realizes. Equal pessimistic and optimistic Holm decisions certify the verdict without assuming all combinations are feasible.

## Reproduce

From this directory, with Python 3.10+ and network access to the pinned public HELM files:

```sh
python check_small.py
python replay.py --cache /tmp/helm-mmlu-cache
```

The first command checks all 4,096 binary response tables for four models on three items. The second verifies input provenance and recomputes all five panels and the committed summary. It checks each decision vector with a separate exact full-disclosure calculation. No API keys or inference. OpenBookQA inputs are downloaded and realigned locally using the existing case study. Neither raw inputs nor item-level outcomes are included here.

This is a retrospective, same-interface comparison on frozen panels, not a prospective replication. The two unchanged transfer panels are reported alongside the chemistry gain. The counts measure answers requested, not CPU time, privacy, or total communication. The rule depends on all compared pairs sharing the same item-keyed vector for each model; do not apply it across different cohorts or scoring regimes. Analysis and implementation were AI-assisted.
