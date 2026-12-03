# leaderboard-significance

How many model-vs-model differences on the Open LLM Leaderboard are statistically real, and do the error bars predict whether a gap replicates on held-out items?

**Report:** [`report/report.pdf`](report/report.pdf) (7 pages). The analysis plan is [PREREG.md](PREREG.md), stamped with OpenTimestamps before the data pull ([TIMESTAMPS.md](TIMESTAMPS.md)); deviations are in [DEVIATIONS.md](DEVIATIONS.md).

## Results (archived Open LLM Leaderboard v1, 335 random-sample + 38 top-sample models, six benchmarks)

- **Most far-apart pairs are real; close ones are not.** 95.9% of 55,945 model pairs in the random sample differ significantly on the leaderboard Average. Pairs are resolved reliably from a gap of about 0.75 points (50%) to 1.0 point (80%) on the Average, and 2-3 points on the 800-1,300-item benchmarks (ARC, TruthfulQA, Winogrande, GSM8K).
- **The top of the table is mostly ties.** Among the 38 highest-ranked models with per-item data, 1 of 37 adjacent orderings is supported on the Average (median gap 0.03 points, median SE 0.39). 10 models cannot be excluded from first place; the median 95% rank set spans 26 of 38 positions.
- **Minimum detectable gap (80% power) between adjacent top models:** 1.10 points on the Average; 0.56 on HellaSwag; 0.57 on MMLU; 2.3-3.0 on ARC, TruthfulQA, Winogrande and GSM8K.
- **Error bars hold for held-out items, not for held-out subjects.** On random item splits the share of pairs with |replication z| > 1.96 is 4.6-5.2% (nominal 5%). Holding out whole MMLU subjects, the fixed-subjects SE is exceeded 25.9% of the time and the subjects-as-sample SE 4.5%. For HellaSwag activities: 34.4% (iid) and 15.7% (cluster-robust), which is better but not calibrated, and unexplained.
- Verified: independent re-implementations agree with the pipeline (`results/crosscheck.json`, all checks pass); a clean clone reproduces `results/` byte for byte; 18 of 18 re-downloaded models (5%) reproduce their content hashes.

Limitations (single pass per item, v1 archive only, 22 of the top 60 have no accessible per-item data, overlapping prior audits) are in the report.

## Authorship

Michał Łacina designed the study, wrote the research questions and the acceptance tests, and reviews every result. The code is written by AI coding agents working to that plan, with each core statistic implemented twice, independently, and cross-checked (`src/evalstats/reference.py`, `pipeline/crosscheck.py`).

## Relation to prior work

This is an audit built on known methods, not a new method. Paired per-question comparison, clustered standard errors and power: Miller (2024, arXiv:2411.00640). Measuring paired noise across **all model pairs**, and splitting it into data noise and prediction noise: **Wang (2025), *Measuring all the noises of LLM Evals*, arXiv:2512.21326**. Which benchmarks separate models at all: Heineman et al. (2025, arXiv:2508.13144). Rank confidence sets: Mogstad et al. (2024); applied to MMLU subjects by Neuhof & Benjamini (2026, arXiv:2607.16259). Paired-resolution audits of public leaderboards, partly overlapping this one on the archived Open LLM Leaderboard: Kotawala (2026, arXiv:2605.30315), Väätäinen (2026), Kankaraš (2026). CollabEval (Fisch et al., Google DeepMind, 2026, arXiv:2607.05046) uses a models × items score matrix to cut evaluation cost; this repository builds such a matrix but does not use that method.

What this audit adds beyond Wang (2025) and the others, each checkable in the pre-registered plan ([PREREG.md](PREREG.md), [PREREG-ADDENDUM-1.md](PREREG-ADDENDUM-1.md)):

1. **A count on a real leaderboard's own ranking**: how many displayed rank orderings are statistically supported (adjacent-rank census with FDR control, share of all pairs resolved by gap size, simultaneous rank confidence sets for the top 60 models), where Wang measures noise levels.
2. **The leaderboard's actual aggregate**: the paired standard error of the six-benchmark Average, including MMLU as a macro-mean over 57 subjects.
3. **A held-out calibration test of the error bars themselves**: split items (randomly, by MMLU subject, by HellaSwag activity), and check whether the replication z-score has its nominal distribution.
4. **Pre-registration with a public timestamp, and an open, twice-implemented library.**

What it does not add: it cannot separate prediction noise from data noise (one pass per item), it does not claim new statistical methods, and it covers the archived 2023–2024 v1 leaderboard, not current frontier models.

## Layout

| Path | Role |
|---|---|
| `PREREG.md`, `PREREG-ADDENDUM-1.md`, `DEVIATIONS.md` | the plan, a positioning addendum (no analysis changes), and every deviation |
| `src/evalstats/` | the library: paired tests, stratified and cluster SEs, MDE, rank sets, calibration; `reference.py` holds independent re-implementations |
| `pipeline/` | fetch, snapshot, analysis, cross-check, figures |
| `data/snapshot/` | frozen per-item matrices with SHA-256 manifest |
| `tests/` | known-answer, property and cross-implementation tests |

```
pip install -e ".[dev,pipeline]"
make verify analysis crosscheck figures      # from the committed snapshot
evalstats compare a.jsonl b.jsonl            # any two per-item result files
evalstats ados path/to/blinded-ab/results/<run>   # ados-benchmark runs
```

## Licence

MIT. The leaderboard data belong to their publishers and are used under their terms.
