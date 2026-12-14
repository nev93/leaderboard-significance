# Decide whether to ask for more evidence

Start here if you have exact counts of correct answers for several models, but the paired item scores are held elsewhere. The planner tells you which comparisons are already settled at the chosen rule and, if any are unresolved, gives you one question to send to the data owner. Example:

> On these same 100 items, did Model B get at most 5 right that Model A missed?

You can use the answer without asking for the item scores. The planner runs on your computer, with standard-library Python 3.10+ and no network calls or API key.

## Run on your panel

1. Confirm that these runs evaluated the **same item keys with matching prompts and scoring**, with one binary result per item per model. The script cannot establish that from totals. If those conditions are uncertain, start with [the example cohort check](../../helm-lite-replay/ELIGIBILITY.md), not a significance test.
2. Copy [panel.example.json](panel.example.json) to a local `panel.json`. Set the exact item count, model labels and exact correct totals (not rounded percentages). Set `matched_panel` to true only once the check above passes. This version supports 2–16 models and 1–2,000 items, tests **all** model pairs in one fixed family, and sets Holm familywise alpha to 0.05.
3. In this directory, run `python plan.py panel.json`. If it asks a question, send just the text in `ask_the_data_owner`. When the reply comes back, append the emitted `next_question` object to the JSON `answers` array with one added field, `"yes": true` or `"yes": false`, and rerun. Keep the roster frozen; do not carry the answers over if the items, scoring, or model runs change.

For the supplied example, a **yes** to the question above yields `reject`; a **no** yields `retain`. There are real binary tables with the same 60 and 50 totals that give opposite decisions. To see the test, run `python check.py`.

## What to report

- **Reject:** The pair rejects under exact two-sided McNemar with Holm correction in every completion consistent with the admitted data and answers.
- **Retain:** The pair cannot reject under that same test with the evidence to date. This is not equivalence.
- **Unresolved:** The current bounds do not certify either classification. Their most optimistic combinations need not be jointly realizable. If you can't verify the missing answer, leave the pair unresolved.

The planner bounds disagreement counts with the known totals, then narrows those bounds using pairwise answers and necessary triangle constraints on shared binary vectors. The number of comparisons stays fixed throughout; it does not restart Holm on a smaller leftover set. It reports decisions, not exact p-values, effect sizes, or a full ranking. It rejects detectable inconsistencies but is not a full shared-panel feasibility checker or a verifier of the owner's answers.

The [archived HELM replay](../helm-triangle/) is a separate check of the underlying idea. This tool is the local entry point for applying it to **your** matched panel.
