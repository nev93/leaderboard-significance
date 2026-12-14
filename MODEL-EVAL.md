# Verifying model comparisons with fewer answers

Michał Łacina built an audit that reproduced 264 model-comparison decisions on archived HELM runs with 93 instead of 124 yes/no answers, and can test when it saves checks on a new benchmark while keeping item-level scores with the data owner.

## What I tested

Can answers about two model pairs tell us enough about a third to stop asking questions? I compared two audit policies on the same four archived HELM MMLU panels. Both started with exact model totals and asked the same kind of yes/no question. The policy that reused information across pairs took 93 answers instead of 124. All 264 Holm-adjusted decisions agreed with the full-data analysis. Algebra and chemistry needed fewer answers; econometrics and computer security needed the same number.

I designed the audit and its checks; I used AI coding tools to implement them. This is a retrospective result. The counts measure answers requested, not runtime or total information disclosed.

[Run the archived replay and see the expected counts](case-studies/targeted-disclosure/threshold-bits/helm-triangle/#reproduce) · [See the chemistry decision that closed 20 open comparisons](case-studies/targeted-disclosure/threshold-bits/helm-four-panel/#one-answer-settled-20-open-decisions)

## Check the idea in a minute

Suppose model A gets 60 out of 100 right and model B gets 50 right on the same items. Is the difference significant at 5%? The totals do not tell you. Before checking, try two cases: B got five items right that A missed; then B got six right that A missed. A must then have 15 or 16 items right that B missed, respectively.

```sh
python3 - <<'PY'
from math import comb

for b_only in (5, 6):
    a_only = b_only + 10
    n = a_only + b_only
    p = min(1, 2 * sum(comb(n, k) for k in range(b_only + 1)) / 2**n)
    print(f"B-only={b_only}  p={p:.5f}  {'reject' if p <= .05 else 'do not reject'}")
PY
```

This example is synthetic and compares only one pair. The two exact McNemar p-values are **0.04139** and **0.05248**. [Try the local planner on exact totals from a matched panel](case-studies/targeted-disclosure/threshold-bits/own-panel/). It keeps the comparison family fixed and binds any question to the exact panel and runs; it cannot verify from totals alone that the runs used the same items, prompts and scoring.

## A follow-up I can own

Pick one previously unaudited benchmark panel with a decision the team actually needs to make. Before seeing its paired outcomes, freeze the item manifest, run IDs, scorer, model roster and family of comparisons, the baseline and candidate query policies, and the stopping rule. The data owner runs the two policies and the full-data check locally. I would report the decisions, the question counts for both policies, and any reason the panel could not be compared. One decision that disagrees with full data fails the correctness test. Equal or higher question counts are reported as such. This is a proposed test, not a result.
