# Verifying model comparisons with fewer answers

Can answers about two model pairs tell us enough about a third to stop asking questions? I compared two audit policies on the same four archived HELM MMLU panels. Both started with exact model totals and asked the same kind of yes/no question. The policy that reused information across pairs took 93 answers instead of 124. All 264 Holm-adjusted decisions agreed with the full-data analysis. Algebra and chemistry needed fewer answers; econometrics and computer security needed the same number.

I designed the audit and its checks; I used AI coding tools to implement them. This is a retrospective result. The counts measure answers requested, not runtime or total information disclosed.

[Run the archived replay and see the expected counts](case-studies/targeted-disclosure/threshold-bits/helm-triangle/#reproduce) · [See the chemistry decision that closed 20 open comparisons](case-studies/targeted-disclosure/threshold-bits/helm-four-panel/#one-answer-settled-20-open-decisions)

## The question the audit can skip

In this 22-item example, A outscores C by 12. That gap alone leaves one question open: **does A versus C clear the first Holm cutoff?**

Two answers settle it indirectly. A and B disagree on six items, and B and C disagree on six. Wherever A and C differ, at least one of those other pairs must differ too. So A and C disagree on at most 12 items. The score gap already requires at least 12, which fixes the exact test result without asking about A versus C.

| Same panel and first two questions | Answers requested | Full-data decision |
| --- | ---: | --- |
| Treat each pair separately | 3 | Reject A versus C only |
| Reuse disagreement bounds across pairs | 2 | Reject A versus C only |

<details>
<summary>Run the 22-item example (Python 3, no downloads)</summary>

```sh
python3 - <<'PY'
from fractions import Fraction
from itertools import combinations
from math import comb

rows = ["111"] * 5 + ["110"] * 6 + ["100"] * 6 + ["000"] * 5
vectors = dict(zip("ABC", zip(*rows)))
totals = {name: v.count("1") for name, v in vectors.items()}
first_cut = Fraction(1, 60)

def gap(pair):
    return abs(totals[pair[0]] - totals[pair[1]])

def p(pair, d):
    tail = sum(comb(d, k) for k in range((d - gap(pair)) // 2 + 1))
    return min(Fraction(1), Fraction(2 * tail, 2 ** d))

def possible(pair):
    a, b = (totals[name] for name in pair)
    return list(range(gap(pair), min(a + b, 2 * len(rows) - a - b) + 1, 2))

def full_distance(pair):
    a, b = (vectors[name] for name in pair)
    return sum(x != y for x, y in zip(a, b))

def holm(ps):
    rejected = []
    for rank, (pair, value) in enumerate(sorted(ps.items(), key=lambda x: x[1])):
        if value > Fraction(1, 20 * (len(ps) - rank)):
            break
        rejected.append(pair)
    return rejected

# Ask about these pairs first; only the oracle sees the item-level outcomes.
known = {}
for pair in ("AB", "BC"):
    yes = p(pair, full_distance(pair)) <= Fraction(1, 20)
    remaining = [v for v in possible(pair) if (p(pair, v) <= Fraction(1, 20)) == yes]
    assert len(remaining) == 1
    known[pair] = remaining[0]

plain = possible("AC")
triangle = [d for d in plain if d <= known["AB"] + known["BC"]]
assert any(p("AC", d) <= first_cut for d in plain)
assert any(p("AC", d) > first_cut for d in plain)
assert triangle == [12]
before = {pair: p(pair, d) for pair, d in known.items()}
without = holm({**before, "AC": p("AC", full_distance("AC"))})
with_triangle = holm({**before, "AC": p("AC", triangle[0])})
all_pairs = ["".join(pair) for pair in combinations("ABC", 2)]
full = holm({pair: p(pair, full_distance(pair)) for pair in all_pairs})
assert without == with_triangle == full == ["AC"]
print("Pairwise bounds: 3 answers; reject AC only.")
print("Triangle bound:  2 answers; reject AC only.")
print("Skipped: Does AC clear 1/60?  d(AC) <= 6 + 6, and the score gap is 12.")
PY
```

This is a synthetic example with a fixed question order. It isolates the shortcut; the archived HELM replay above tests the adaptive policy.

</details>

## Why the totals alone are not enough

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
