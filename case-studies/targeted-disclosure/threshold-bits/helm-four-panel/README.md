# Auditing four HELM MMLU subjects

I tried asking for just the answers needed to settle a whole panel. On four subjects, the audit recovered **all 264 reject/retain decisions with 124 yes/no answers**. Another adaptive rule took **160** answers on the same interface; querying pairs in a fixed order took **698**. All three reproduced the full-data decisions. These counts are archive answers, not model calls or total communication.

## One answer settled 20 open decisions

In college chemistry, the audit had confirmed four rejections after 33 answers. It still had 20 decisions open. Of those 20, only the pair scoring 42 and 56 out of 100 could still clear the fifth Holm cutoff. The audit asked if it did. The archive answered **no**. Holm stops at the first missed cutoff, so none of the 20 open comparisons could be rejected. All 66 decisions now matched the full-data analysis.

**Check that step offline:** run `python verify.py` from this case-study directory. The receiver reconstructs the last question from the released totals and answer bits, and the check prints the cutoff, the pair’s totals, and the drop from 20 unresolved comparisons to zero. This replays the archive’s answer; to recompute the answer from upstream item scores, use `archive.py` below.

| Subject | Items | Reject / tested | Audit | Other adaptive | Fixed pair order |
|---|---:|---:|---:|---:|---:|
| Abstract algebra | 100 | 31 / 66 | 52 | 67 | 217 |
| Econometrics | 114 | 16 / 66 | 33 | 50 | 229 |
| College chemistry | 100 | 4 / 66 | 34 | 38 | 175 |
| Computer security | 100 | 0 / 66 | 5 | 5 | 77 |
| US foreign policy | 100 rows, 99 distinct | excluded | — | — | — |
| **Four scored** | | **51 / 264** | **124** | **160** | **698** |

The 12 models are the same in each subject. Within each subject, I tested all 66 pairs with exact two-sided McNemar tests and Holm correction at 5%; these are not 264 hypotheses corrected together. The receiver knows the item count, each model’s total in roster order and the protocol. At each step the archive supplies one bit: did this pair’s p-value clear the chosen cutoff?

**How much is the order doing?** The two adaptive rules differ only in which pair they ask about when tied: narrower or wider upper bound first. The wider-upper rule was the strongest alternative tried on the [original subjects](../helm-mmlu/), not a prospectively selected overall best. Of the 36 answers separating them here, **32 came from those original two subjects and four from the later two**. Both needed five on computer security. The fixed pair order does choose later *cutoffs* from earlier answers. The counts exclude totals, setup, and outgoing questions; they measure neither runtime nor total communication.

The two adaptive rules began with the same totals. When candidate pairs tied on the lowest possible cutoff index, my rule chose the one with the smaller upper cutoff index. It asked about 42 versus 67, got **yes**, and settled one rejection. Reversing the tie-break picked 55 versus 42 at the same cutoff; its **no** settled nothing at that step. The two rules finished in 34 and 38 answers. Their first questions show what the ordering changes, not why the full four-answer gap arose.

**Why totals are not enough.** A model that gets 60 of 100 questions right can disagree with a model that gets 50 right on 14 items or on 16. The exact paired p-value is .01294 in the first case and .02127 in the second. If the cutoff is .05/3, one yes/no answer distinguishes them. The model totals cannot.

**Why only four?** The release had five matching subjects. US foreign policy had the same item twice under different IDs in every run. The input rule required unique questions; I left it out rather than choosing a copy after seeing the answers. The duplicate [had already been reported in MMLU](https://huggingface.co/datasets/cais/mmlu/discussions/35). In a **separate diagnostic**, all 12 models got both copies right. Counting either copy once or both together changed none of the 66 p-values or decisions. Those cases each took 21 adaptive and 106 fixed-order answers; neither is included above.

## Reproduce

From this directory, Python 3.10+ (standard library):

```sh
python verify.py
python archive.py --cache /tmp/helm-mmlu-cache
```

The first command runs offline. [The receiver](receiver.py) reads only the public totals and framed answer bits from standard input. It reconstructs the pair/cutoff addresses and final decision set. The test harness compares those against saved reference values and rejects truncated and overlong streams on each subject. The receiver and selector are inspectable code, not an operating-system sandbox; this does not prove secrecy or that a sender answered truthfully.

The second command downloads the specified generations of 180 public archive files for the five subjects, verifies their SHA-256 digests, checks exact binary scores and matching items, recomputes each result, and checks that *the specified duplicate* is what excluded the fifth. It also repeats the fifth-panel diagnostic. No credentials or model inference. See [source manifest](sources.json), [frozen outputs](reference.json) and [HELM Lite release index](https://storage.googleapis.com/crfm-helm-public/lite/benchmark_output/releases/v1.13.0/runs_to_run_suites.json). The manifest includes hash pins, not raw model predictions. Subject acquisition was staged, not publicly preregistered. Implementation and checking used AI assistance.
