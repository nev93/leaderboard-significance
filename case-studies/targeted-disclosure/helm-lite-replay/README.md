# HELM Lite replay: 3 exact requests for 28 model comparisons

Across eight model runs on the same 500 OpenBookQA items, the adaptive policy reproduced all **28** decisions of full-data Holm at 0.05, with **3** requests for exact paired discordance counts. Fixed lexicographic order needed **28** with the same stopping rule. Among 1,000 seeded random fixed orders the median was **23**; one order also stopped at 3. The full-data procedure rejected 24 comparisons.

This is a retrospective replay of a single archived family. The policies start with exact correct totals and request only records for the prespecified hypotheses. It measures record requests, not inference, latency, privacy, or savings on other benchmarks. The policy subprocess receives only declared initial inputs and requested counts; this tests the data interface, not an OS security boundary.

[Re-run the original cohort's rejection using only nine run specifications](ELIGIBILITY.md). No item-level scores, prompts or model responses are needed for that comparison.

## Why these runs

The first eight runs in lexicographic order mixed different prompts and metric implementations. That original roster failed its predeclared consistency gate, and no paired test was run. This separate follow-up froze the first eight runs matching the earliest run's scenario, adapter and metric specifications, excluding only model/deployment from the equality check. Roster selection used metadata, not paired results. The selected runs also matched all 500 canonical questions, references and rendered prompt hashes per item. No intersection or post-lock substitutions were used. This is not a claim that other archived runs are invalid or that this is a random or representative model sample.

The [roster and plan](protocol-lock.json), [upstream generations and hashes](objects.json), and [expected result](expected.json) are committed. No item-level results are redistributed. The input files come from the [Stanford CRFM public HELM bucket](https://crfm-helm.readthedocs.io/en/latest/downloading_raw_results/).

## Reproduce

Python 3.10+; no packages or credentials. Approximately 43 MB input download. Run here:

```sh
python download.py
python verify_inputs.py
python replay.py
```

The last command checks both policy stop states against an independently implemented exact full-information Holm decision vector and reproduces the query counts and the random-order histogram. Adapter and case-study code are AI-assisted.
