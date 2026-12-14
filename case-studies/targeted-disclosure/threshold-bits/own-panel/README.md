# Decide whether to ask for more evidence

Start here if you have exact counts of correct answers for several models, but the paired item scores are held elsewhere. The planner tells you which comparisons are already settled. When you need one more answer, it writes a question that names the exact item manifest, model runs, and scorer, so an answer about a different panel does not slip into your transcript.

The planner runs locally with standard-library Python 3.10+ and no network calls or API key.

## Run on your panel

1. Confirm that these runs evaluated the **same item keys with matching prompts and scoring**, with one binary result per item per model. The script cannot establish that from totals. If those conditions are uncertain, start with [the example cohort check](../../helm-lite-replay/ELIGIBILITY.md), not a significance test.
2. Copy [panel.example.json](panel.example.json) to a local `panel.json`. Set the exact item count, model labels and exact correct totals (not rounded percentages). Set `matched_panel` to true only once the check above passes. Replace the example provenance with your dataset/split, the SHA-256 of your frozen item manifest (the same file identifier for every run), the exact scorer version, and a stable run ID for each model. Do not copy the synthetic hash from the example. This version supports 2–16 models and 1–2,000 items, tests **all** model pairs in one fixed family, and sets Holm familywise alpha to 0.05.
3. In this directory, run `python plan.py panel.json`. You can preview the decision bounds without provenance, but the script will not issue an owner request or accept answers until those references are supplied.
4. Send the full text in `ask_the_data_owner`. Ask the owner to check the item set, scorer and both runs, then echo the panel ID with the yes or no. If any reference differs, they cannot check it, or they do not confirm it, keep the comparison unresolved. After confirmation, append the emitted `next_question` object to the JSON `answers` array with one added field, `"yes": true` or `"yes": false`, and rerun. A reply carrying the identifier of a different panel is refused. Rebuild the transcript if the inputs or run references change.

In the synthetic example, the generated question asks if Model B got at most five right that Model A missed. A verified **yes** yields `reject`; a verified **no** yields `retain`. There are real binary tables with the same 60 and 50 totals that give opposite decisions. To see the test, run `python check.py`.

## What to report

- **Reject:** The pair rejects under exact two-sided McNemar with Holm correction in every completion consistent with the admitted data and answers.
- **Retain:** The pair cannot reject under that same test with the evidence to date. This is not equivalence.
- **Unresolved:** The current bounds do not certify either classification. Their most optimistic combinations need not be jointly realizable. If you can't verify the missing answer, leave the pair unresolved.

The planner bounds disagreement counts with the known totals, then narrows those bounds using pairwise answers and necessary triangle constraints on shared binary vectors. The number of comparisons stays fixed throughout; it does not restart Holm on a smaller leftover set. It reports decisions, not exact p-values, effect sizes, or a full ranking. It rejects detectable inconsistencies, but is not a full shared-panel feasibility checker. The panel ID binds a reply to the references you entered; it does not verify their truth or the owner's answer.

The [archived HELM replay](../helm-triangle/) is a separate check of the underlying idea. This tool is the local entry point for applying it to **your** matched panel.
