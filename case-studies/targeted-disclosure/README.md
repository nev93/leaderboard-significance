# Ask for the comparison that can still change a decision

**Exploratory archive replay. No model inference or new benchmark data.** This case study was implemented with AI coding agents.

## Result
Starting with exact correct totals but no paired discordance counts, an adaptive rule revealed **33 of 320 pair records** and certified the same Holm reject/hold vector as full disclosure. A fixed-order policy with the same stop rule requested 149; ordering solely by the smallest lower-bound p requested 143. The retrospective optimum, which gets to see the true p-values first, is 32. Starting with scores rounded to 0.1 points instead of exact totals: adaptive 46, fixed order 182, smallest-lower-bound 159, retrospective optimum 44.

These are two different information settings replayed on the same eight families of forty comparisons. In the HellaSwag rank-neighbor family, **one** rejection survives Holm; starting from integer totals, the adaptive rule reveals **three** pair records to certify the full forty decisions. From rounded scores it needs 14. This is not a method for reconstructing all individual p-values or certifying all pairwise ranks. Compared with full-disclosure, the cost saved is count-record requests; latency, privacy, and evaluation cost were not measured.

A [separate Stanford HELM Lite replay](helm-lite-replay/) used 3 exact requests versus 28 fixed-order for all 28 decisions (median 23 across 1,000 fixed random orders). This is one additional archived family, with a metadata-matched cohort.

A [replay on two ProEval panels](proeval-item-order/) asks a different question: when can the order of disclosed item records help? Without exact target totals it offered no median savings; with those totals it reduced item requests on both constructed disclosure simulations.

## Decision rule
With each p-value in [L_i, U_i], Holm is coordinatewise monotone: decisions at the upper endpoints are guaranteed rejections and decisions absent even at the lower endpoints cannot become rejections. If the endpoint rejection sets agree, no possible p-vector inside the box changes the answer. Otherwise, ask for directional discordance counts on a pair whose membership differs at the two endpoints, preferring the lowest current lower bound. In this simulation the custodian returns the counts and the oracle-equivalent p is computed from them. The code has a defensive fallback to prevent an accidental infinite loop.

For the retrospective lower benchmark, take the true rejection set R, size r, of n. Any nonmember whose lower endpoint is at or below alpha/(n-r) must be revealed. Among the members, Holm requires at least k p-values at or below alpha/(n-k+1) for each k≤r. Disclosing a member helps cover consecutive positions where its true p crosses the threshold but its upper endpoint does not. Sweep the threshold positions and fill each deficit with the active intervals that extend farthest right. This interval-cover rule gives the minimum number of extra member disclosures within this rectangular certificate model. Small-case brute force is included to test it (500 generated cases through n=7). Retrospective minima are verification and a comparator, not an online operating rule.

[An exact stress test](witness-search.mjs) separates finding a certificate from having one. In a constructed 40-comparison family, one exact record can certify all rejections, yet the best always-correct randomized policy needs 20.5 queries in worst-case expectation on one-witness inputs. Allowing extra leaf–leaf directional counts drops that figure to 10.5 on the same inputs; returning only p-values does not. The all-high input still requires 40. These are exact query-model results, not archive or latency measurements. Run with `node case-studies/targeted-disclosure/witness-search.mjs`.

## Replay from this repository

Requires Python 3.10+, NumPy and SciPy. From the repository root:

```sh
python -m pip install -e .
sh case-studies/targeted-disclosure/run.sh
```

The script uses the committed public archive, checks the headline HellaSwag paired bounds, then checks all 320 full-information decisions and all 16 stopping certificates with a separate exact-arithmetic implementation. It compares the result to [the committed summary](expected-summary.json) and leaves tracked files unchanged. No API key or model inference is required.

An additional [process-separated replay](sealed_replay.py) gives the policy only the initial intervals and requested answers, not the archive input. It checks that all 16 request sequences and final decisions match the ordinary replay, including 33 requests from exact totals and 46 from rounded scores. This checks the information passed through the policy interface; it is not an OS sandbox, a prospective replication, or a privacy claim.

Two [synthetic checks](synthetic_limits.py) run alongside the archive replay. The first constructs a false inferred rejection by mixing model runs with identical item IDs and correct totals; it shows why a shared-model inference needs the same item-keyed score vector, not just matching aggregates. This is an illustrative check, not a production provenance verifier. The second exhausts a toy interval fixture: the unique one-record certificate costs 10 units, while a two-record certificate costs 2. These are arbitrary fixture costs, not measured archive or inference costs.

[Snapshot manifest](../../data/snapshot/manifest.json) · [Audit source](audit.py) · [Online and retrospective policies](holm_disclosure.py) · [Exact replay](verify_full.py) · [Holm’s original paper](https://www.ime.usp.br/~abe/lista/pdf4R8xPVzCnX.pdf)

## Limits and next useful test
The comparison families and reported scores are fixed before simulated requests, but rank-neighbor families were selected using observed scores. This is an archive-based disclosure simulation, not a prospective claim of family-wise error control after adaptive pair selection. Separate families use some of the same models; no independent-sample inference is made. The interval model is sufficient for sound certification; extra cross-pair structure could improve its retrospective minimum. The online rule is not proved globally optimal. A new test would use a prospectively fixed, held-out family and a custodian who only releases requested records, with a cost for each release and prespecified misuse cases. Report incorrect decisions and issues with item alignment before savings.
