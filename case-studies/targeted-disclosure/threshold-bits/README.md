# Auditing a leaderboard with yes/no answers

**New frozen test:** [Two fresh HELM MMLU panels](helm-mmlu/) reproduced all 132 full-family decisions with 85 yes/no answers versus 446 for the declared fixed order. On adjacent ranks the method tied the best sampled fixed order.

**Question.** Starting only from public model totals, can an auditor reproduce Holm's complete reject/hold vector without receiving any paired outcome counts or exact p-values?

**Archive result.** On the existing eight families of 40 comparisons, a fixed threshold policy reproduced all 320 decisions with 43 yes/no answers starting from exact totals. On the same archive starting from tenths-of-a-percentage-point scores it took 59. For the four near-rank families alone: 4 and 15. **Separate transfer check:** after selecting the policy on that archive, the unchanged policy matched all 28 decisions (24 rejections) on the repository's Stanford HELM Lite cohort with four yes/no answers, versus 13 for a fixed-order binary-search baseline with the same stop rule. The cohort was already used for the previous full-record study; this is a cross-archive replay, not a prospective or blind replication.

These are exploratory within-archive results; the threshold policy was selected after trying alternatives on these data. No new model inference, transport costs, or privacy guarantee.

**Policy.** Number the cutoffs t_k = alpha/(m-k+1), k=1,...,m. Treat each p-value as the first cutoff index it passes, or m+1 if it passes none. When the optimistic and pessimistic rejection sets disagree, ask about the first rank k the pessimistic completion cannot pass. Among still-uncertain comparisons crossing that cutoff, ask the one with the earliest possible cutoff, with ties broken by latest possible cutoff then index, “Is p_i at most t_k?” A yes lowers its maximum possible cutoff index to k; a no raises its minimum to k+1. These are answer bits; query identities, cutoffs, initial score totals, protocol framing, and answer authenticity are not counted.

When the lower and upper endpoint rejection sets agree, every compatible completion agrees by monotonicity. At a nonterminal first failing rank k, the upper p-bound vector has fewer than k p-values at most t_k, and the lower p-bound vector has at least k. Some comparison necessarily crosses t_k. Each answer strictly shrinks its feasible interval, so the policy stops.

**Retrospective certificate equivalence.** Within the same rectangular interval model, the minimum number of one-bit cutoff answers in a certificate equals the minimum number of full per-comparison records in a certificate. For one direction, full records for every queried comparison can emulate all its bits. For the other, let R be the full-certificate rejection set and r its size. For each disclosed member of R, retain only a yes at the first cutoff its true p-value passes. That gives the same upper cutoff bin needed to certify the first r ranks. For each disclosed nonmember, retain only a no at t_(r+1) (if r=m, none exist). This keeps all nonmembers past that cutoff at the optimistic endpoint, so no later decision can change. This is an offline certificate-size equality, not an online query-count equality.

A reproducibility check reconstructs exact McNemar probabilities and input intervals, verifies all recorded bits, and independently certifies the endpoint vectors via threshold counts. A held-out family should compare the frozen policy with fixed-order binary search and full-record disclosure; report bits, request count, and complete elapsed time separately. This is not a claim of novelty against the literature on multiple testing with p-value intervals. The distinct question is deterministic access to a fixed table via a threshold-answer interface.

## Replay

From the repository root, install the existing audit dependencies and run:

```sh
python -m pip install -e .
sh case-studies/targeted-disclosure/threshold-bits/run.sh
```

For the transfer check, first reconstruct the public-source HELM input following the [HELM Lite replay](../helm-lite-replay/) instructions. Pass the directory containing its protocol lock and reconstructed aligned outcomes as the optional argument to `run.sh`. No personal data or model API keys are needed. This exploratory implementation was prepared with AI assistance.
