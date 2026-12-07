# A coverage check for Sweden's SuperLim leaderboard

On the public test board, **69 of 153 model pairs had no scored task in common**, and 109 had different task coverage. The highest displayed average used two tasks; the highest model among the ten-task entries used ten different tasks. Those averages summarize different workloads. They don't, on their own, say which model is better at the same workload.

This is not a claim of a fault in the benchmark design. [The SuperLim paper](https://aclanthology.org/2023.emnlp-main.506/) explicitly rejects the idea of a single best model and lets users filter the task set. This check makes the comparison denominator visible and easy to verify. A possible display improvement is a visible `scored tasks / selected tasks` badge and a prompt to pick a shared workload before comparing rows.

A second check isolates the frontend helper's use of truthiness when reading a numeric task score. In a toy row with scores 0.5, 0, and one missing cell, its rule averages to 0.5; counting zero as observed gives 0.25. **No affected alpha-score rows were found in either split of this snapshot.** This is a regression fixture, not evidence that any current leaderboard row is wrong.

## Replay

```sh
python case-studies/superlim-coverage/superlim_coverage.py
```

The script downloads only the exact pinned public [SuperLim results frontend](https://lab.kb.se/leaderboard/results), validates the SHA-256, and parses its numeric data without executing the frontend or running models. It checks [expected counts](zero-results.json). Alternatively, pass a local copy of that exact JavaScript file as the sole argument. Different upstream bytes fail the pin. [Scope note](superlim-audit-plan.txt) was written after reading the schema and the frontend rule but before measuring coverage and any affected rows.

SuperLim is a collaboration of Språkbanken Text, AI Sweden and KBLab at the National Library of Sweden. This is an independent, AI-assisted read-only audit. No maintainer was contacted.
