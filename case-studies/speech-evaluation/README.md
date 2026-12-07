# When can a speech-translation evaluation support a rollout claim?
Public evidence audit and runnable decision rule • December 2026

**Decision:** The public December Live Translate report does not establish comparative performance for English↔Swedish or English↔Polish. It reports 1,500 segments across 12 directions; none of those four is among them. Meet lists Swedish and Polish as supported languages. A support listing is not comparative evidence, and a public omission is not an internal testing gap, a product failure, or a reason by itself to delay an actual rollout.

## A common-input test set is feasible

The replay joins the English, Polish and Swedish test metadata from Google's FLEURS dataset on the stable parallel-sentence ID, without downloading recordings or accessing any model output.

| Test metadata | Recording entries | Distinct sentence IDs | IDs recorded more than once |
|---|---:|---:|---:|
| English (US) | 647 | 350 | 297 |
| Polish | 758 | 330 | 273 |
| Swedish | 759 | 341 | 285 |

The exact joins give **330 English–Polish IDs**, **341 English–Swedish IDs**, and **322 IDs shared across all three**. Repeated recordings can be useful stress inputs but do not provide new independent text. In this source, a matched ID means common underlying content, not identical source audio across directions. These are read-speech recording metadata and parallel text, **not** bilingual review of outputs, live meeting sessions, user latency, or any estimate of quality. There is no model inference in this work sample.

## What would change the decision

1. **Prespecify the claim:** four directions separately in a named population of meetings. Freeze representative conditions, including expected network, noise, turn length and overlap. For a claim about any named condition separately, make that condition a separate evaluation cell; the sample counts below are for four direction-level populations, not direction-by-condition cells. Use FLEURS to smoke-test the harness, not to substitute for the meeting population.
2. **Keep attempts joinable:** before running, freeze the session manifest and input hashes. Bind source and segment, direction, recording and session/speaker, reference version and provenance, baseline/candidate run versions, and network/harness trace. Blind bilingual judgment to system identity; protect material negation, numbers and named entities. If two models output nothing, that is not two successes.
3. **Keep mistakes and latency separate:** retain every attempted session. Known candidate timeout is an adverse event; lost telemetry is insufficient evidence, not zero latency. Score initial wait and ongoing lag separately, report their denominators, and preregister distinct absolute ceilings and allowable regressions. Treat any material candidate meaning error, timeout, or threshold breach as a bad session. Measure new-only harm as a diagnostic as well, not a substitute for absolute quality.
4. **Report what passed:** distinguish not evaluable, observed failure/insufficient precision, and a passed gate for the specified population only. No model-run records were available for this work sample; the public verdict remains insufficient evidence for those four directions.

**Real control.** The public pooled comparison moves initial delay from **3.20 s to 1.83 s** but ongoing lag from **4.00 s to 4.81 s** (Gemini 3.5 → 4). The two measures move in opposite directions. Averaging them says “faster” while hiding slower ongoing translation. These figures are not Swedish- or Polish-specific.

**Adversarial controls.** Both systems can have two failures in ten, but there are zero newly harmed sessions if the failures coincide and two if disjoint. A dropped recording must not improve the apparent latency of the system that dropped it. A pseudo-reference that turns “Do not approve the payment before Friday” into “Approve the payment before Friday” can reward the wrong output. All examples except the pooled metrics are authored test controls, not vendor results.

## Evidence budget: specify the decision before counting

Illustration only, not Google's policy: accept the single all-or-nothing claim “the bad-session rate is below 2% in **every** direction” if all four directions have zero bad sessions in 149 independent, representative sessions **each**. If any direction's true rate is at least 2%, the probability of erroneously clearing all four is at most 0.98^149 ≈ 4.93%. At 148 it is above 5%. There is no cross-direction independence assumption for this error bound, but the per-direction sampling assumption is essential. This is an intersection–union test, not four reportable confidence intervals. If we instead want simultaneous, separately reportable one-sided bounds using Bonferroni, the zero-event design needs 217 per direction. These are enough for the specified false-clear rate, not necessarily enough power: under an illustrative independently sampled true 0.5% bad-session rate in each direction, the zero-event global rule would clear only about 5% of time. A real study should size power and tolerable counts before collecting data, and preserve rejected as well as approved outcomes.

## Replay

No dependencies beyond Python 3. From the repository root:

```sh
python3 case-studies/speech-evaluation/verify.py --fetch-metadata
```

This retrieves only metadata (~65 MB, with checksum verification and no audio). Omit the flag for instant, offline synthetic controls. To work from an offline copy, download the [64.8 MB version-pinned metadata archive](https://huggingface.co/datasets/google/fleurs/resolve/ab9a4b3b06dd4c34e86e048ad3ad84f7b149af5e/data/metadata.zip), then run `python3 case-studies/speech-evaluation/verify.py --metadata metadata.zip`. The archive must match SHA-256 `aca40140670aeb810b5b0963b0a6c573e9bd5206c66e2fbab6ff2571f0f3d1b7`. It does not contain model outputs used here; only the three test TSVs are read. The code checks metadata integrity, real joins, and adversarial synthetic decision cases. Expected combined output is in [results.json](results.json). This is a reference implementation for an illustrative gate, not a production evaluation harness.

Sources: [Gemini 4 Live Translate evaluation, methodology and results](https://deepmind.google/models/evals-methodology/gemini-4-live-translate/), [Meet supported languages](https://support.google.com/meet/answer/16221730?hl=en), [FLEURS data card (CC BY 4.0)](https://huggingface.co/datasets/google/fleurs), [Conneau et al., FLEURS](https://arxiv.org/abs/2205.12446). Portfolio work sample prepared with AI assistance; no affiliation, independent candidate implementation, or product authorization claimed.
