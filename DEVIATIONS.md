# Deviations from the pre-registered plan

Every change to what [PREREG.md](PREREG.md) specifies is listed here with its date and reason. PREREG.md itself is not edited after it was stamped.

## 1. How "the latest run" is found (3 Dec 2026, before the full pull)

PREREG §1 says the latest run per model and task is used, i.e. what the leaderboard displayed. The fetcher takes it from the `latest` split declared in each details dataset's card (README YAML), at a pinned commit (`X-Repo-Commit`). A first version listed files through the Hub API and took the newest timestamp; listing files through the Hub API was impractical at this volume, and the card's `latest` split is the more faithful definition. The 55 models fetched by the first version were deleted and re-fetched, so every model uses the same rule.

## 2. Operational definition of the P2 thresholds (3 Dec 2026, before the full analysis)

PREREG P2 asks for "the smallest gap at which ≥ 50% and ≥ 80% of pairs are significant". Operationalised as: split gaps into 0.25-point bins; report the lower edge of the first bin from which every later bin (with ≥ 20 pairs) has at least that share of significant pairs.

## 3. Tolerance for the independent-bootstrap cross-check (3 Dec 2026, before the full analysis)

PREREG §5 asks for a second implementation of the rank sets. Two checks are run: (i) the same bootstrap draws through a loop-based reference must give identical rank sets and critical values; (ii) an independently drawn bootstrap (index resampling, separate random stream) must give a critical value within 7.5% and identical rank sets for at least 80% of models. Tolerance (ii) allows for Monte Carlo error at B = 2,000 and was set after a debugging run on 14 models, before the full analysis.

## 4. Positioning addendum (3 Dec 2026, before the full analysis)

[PREREG-ADDENDUM-1.md](PREREG-ADDENDUM-1.md) cites Wang (2025) (arXiv:2512.21326), CollabEval (arXiv:2607.05046) and other prior work and states what this audit adds. It changes no analysis. It is stamped with OpenTimestamps separately; PREREG.md is untouched.

## 5. Realised sample sizes (3 Dec 2026, reported, no analysis change)

PREREG §1 says shortfalls are reported, not replaced. Of the 60 top-Average models, 22 have no accessible per-item details dataset (18 return "not found", 4 are gated or restricted), leaving **T = 38**. Of the 440 random-sample models, 335 pass all checks (**R = 335**): 55 have no details dataset, 26 lack an ARC run in the card's `latest` split, 19 have a different ARC item set from the modal one, 5 fail the 0.05-point parity gate on ARC. (Exact counts per reason are in `data/snapshot/manifest.json`.) All P1/P3/P4 statements about "the top models" therefore refer to the 38 highest-Average models that have per-item data, not to the leaderboard's top 60.
