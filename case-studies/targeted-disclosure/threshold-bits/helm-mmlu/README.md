# Frozen audit on two new HELM MMLU subjects

The experiment asked whether the original [yes/no audit](../) could recover every Holm reject/hold decision on newly acquired tables, using the same policy and without receiving exact p-values or paired counts.

The two full comparison panels matched all **132 Holm decisions** with **85 yes/no answers**, versus **446** in the declared fixed order. An alternative adaptive policy tested afterward took **117**; see the [benchmark overview](../../../../README.md) for scope. These counts are answer bits, not model calls.

The four-subject extension includes these two panels. Its college chemistry replay shows [how one answer settled 20 open decisions](../helm-four-panel/#one-answer-settled-20-open-decisions).

## Archived results

| Subject and comparison family | Exact decisions matched | Adaptive answers | Fixed order answers | 257 seeded fixed orders, min / median / max |
|---|---:|---:|---:|---:|
| Abstract algebra, all pairs | 66/66 | 52 | 217 | 210 / 217 / 222 |
| Econometrics, all pairs | 66/66 | 33 | 229 | 221 / 233 / 234 |
| Abstract algebra, adjacent ranks | 11/11 | 1 | 5 | 1 / 4 / 7 |
| Econometrics, adjacent ranks | 11/11 | 1 | 1 | 1 / 1 / 1 |

The same 12 models were compared on 100 abstract algebra and 114 econometrics test items. All decisions, including holds, matched a separate exact, full-information computation. Starting with scores rounded to 0.1 percentage point made no difference: at these item counts each exact total has a distinct rounded score. The adjacent families overlap the full families and are not independent. There were no adjacent-rank rejections. The adaptive policy **tied the best sampled fixed order on both adjacent-rank panels**. With full paired records instead of yes/no answers, the decision-directed comparator requested 32 and 33 records on the two full families, and one each on adjacent ranks; these are different units.

## Illustration: one answer resolves the last open decision

This is a small illustrative example, not a row from HELM. Suppose comparison A's p-value is between .005 and .012, B's between .020 and .030, and C's between .060 and .200. Their order cannot change. With Holm at 5%, the three cutoffs in order are .05/3, .025, and .05.

| What the auditor knows | Decisions |
|---|---|
| Before asking anything | A is significant, C is not, and B is unresolved. |
| Ask: **Is B's p-value at most .025?** Answer: yes | A and B are significant; C is not. |
| The same question, answer: no | A is significant; B and C are not. |

Either answer fixes all three decisions. There is no reason to request A's or C's exact p-value. The HELM replay below checks the same stopping principle against the full archived results.

## What was locked

The first [IFEval design](../ifeval/protocol-lock.json) returned authentication errors for every pinned item-level file. No IFEval result or model substitution was reported. A separate [HELM lock](protocol-lock.json) froze the roster, object generations, alignment gates, and baselines before the outcome files were acquired. Model eligibility was based on run metadata, not scores. The policy was not tuned on these subjects. The input parser was corrected to ignore the archive's validation split, as the lock had specified test only; all expected test cases were retained. The worker saw interval bins implied by score totals and then one Boolean per threshold request; it did not receive the source files over its interface. This is process separation, not an OS sandbox.

## Replay

Run from a checkout with Python 3.10+ and internet access:

```sh
python case-studies/targeted-disclosure/threshold-bits/helm-mmlu/run.py
```

The runner downloads the pinned public [HELM Lite objects](https://storage.googleapis.com/crfm-helm-public/lite/benchmark_output/releases/v1.13.0/runs_to_run_suites.json) into its local `raw/` cache, verifies the alignment, and writes `result.json`. No credentials or model runs are required. Raw rows are not committed. The committed result records object hashes and exact answer traces. Implementation used AI assistance.

These are matched archive replays, not a prospective experiment, a claim of privacy or total communication savings, or a comparison against all adaptive strategies. Counts are response bits only; model totals, request identities, cutoffs, and overhead are excluded. The fixed-order baseline completes one pair's cutoff bin before advancing, except when the shared stop check fires.
