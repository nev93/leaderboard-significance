# Timestamps

What each OpenTimestamps proof shows. Verify with `pip install opentimestamps-client`, then `ots verify FILE.ots` (needs a Bitcoin node) or `ots info FILE.ots` plus a block explorer.

## Pre-registration (`PREREG.md`)

- SHA-256 `0dc3aa0ed8bfa64c6aa6822231e2039a35846e8ed9c71fd675c8dabaa97c6687` (also in `PREREG.md.sha256`).
- Submitted to three public OpenTimestamps calendars on **3 Dec 2026 at 18:05 UTC**. **Confirmed on 4 Dec 2026:** the proof (`PREREG.md.ots`, upgraded and committed) is anchored in Bitcoin block 978684, mined 4 Dec 2026 at 01:14:04 UTC (02:14 Europe/Warsaw); the block's merkle root matches. The history below is kept as written. The proof is pending until a Bitcoin block confirms it and was still pending on 3 Dec 2026 (21:12 Europe/Warsaw; `ots upgrade` was attempted and returned "pending"). It will be upgraded in a later commit. Checked again on 3 Dec 2026 at about 23:00 Europe/Warsaw: still pending on every calendar. Until it is upgraded, the accurate description is "submitted to OpenTimestamps (Bitcoin confirmation pending)".
- What it will prove: that this exact plan existed no later than the anchoring block.
- What it does not prove: that no data were looked at before. `PREREG.md` §0 lists what had been looked at; the git history shows the plan was committed (19:05 Europe/Warsaw, 3 Dec 2026) before the per-item data pull, the analysis code and any results (the contents table and one model's schema had been seen earlier; `PREREG.md` §0). Commit timestamps are set by the committer's clock and are not tamper-evident; the GitHub events API returned no push-event times, so the Bitcoin-anchored stamp is the only independent evidence of date once it confirms.

## Addendum 1 (`PREREG-ADDENDUM-1.md`)

- SHA-256 `66ede7245d3c6245ed52f7ca5b1f818f203027ce51936d8aa5ece5e4fe10c8f5` (also in `PREREG-ADDENDUM-1.md.sha256`). Submitted to public OpenTimestamps calendars on 3 Dec 2026 (UTC evening). **Confirmed on 4 Dec 2026:** anchored in Bitcoin block 978704, mined 04:03:54 UTC (05:03 Europe/Warsaw); proof upgraded and committed. (Earlier text:) Pending until Bitcoin confirms it; upgraded in a later commit.
- Written after most of the data had been downloaded and before any full-snapshot analysis; see the addendum's first paragraph.

## Addendum 3 (`PREREG-ADDENDUM-3-MGSM-REAL.md`)

- SHA-256 `32d5c71fe4dffc460c8f489cec2a1fdfafd7d7f491ac16faf81e9c24b5bc14d6` (also in the `.sha256` file). Submitted to public OpenTimestamps calendars on 4 Dec 2026 at 06:16 Europe/Warsaw (the addendum's own text says "about 06:20"; the commit that contains it is 06:16:53, and the commit time is the record); still pending until Bitcoin confirms. Written before any Meta data file was opened (the addendum says what had been seen).

## What a confirmed stamp does and does not prove

A confirmed stamp proves that a file existed no later than the block's time. It does **not** prove that the plan came before the data. The block times (4 Dec 01:14 and 04:03 UTC) are *after* the per-item data pull (3 Dec, about 19:10–20:44 Europe/Warsaw) and after the first analysis, so the order "plan, then data" rests on commit order, which is set by the committer's clock and is not tamper-evident. The same holds for addendum 3: its P0–P2 are published numbers recalled from memory (accuracies; two gaps of at least 12 points follow from them), not independent predictions; only P3–P7 carry information, and they were written after the addendum-2 simulation was known. That the addendum was written before any Meta file was opened is the author's statement, supported by the commit order (addendum 06:16:53, loader 06:16:54, data downloaded at about 06:40 after access was approved) and, once confirmed, a date for the file.

## Addendum 4 (`PREREG-ADDENDUM-4-PLE.md`)

- SHA-256 `163c4ae18617bbb710ceffbc2c15e89c3bf002cbcc548e78c3eb8570acdd39c8` (also in the `.sha256` file). Submitted to public OpenTimestamps calendars on 4 Dec 2026 at about 06:40 Europe/Warsaw; pending until Bitcoin confirms. Written after the public tables had been extracted and before any test statistic was computed; the addendum lists what had been seen.


## Addendum 5 (`PREREG-ADDENDUM-5-NEON-MGSM.md`)

- SHA-256 in `PREREG-ADDENDUM-5-NEON-MGSM.md.sha256`. Submitted to public OpenTimestamps calendars on 4 Dec 2026 (see the commit time for the record); pending. Written before any call to the model.

## Note on addendum 3's licence wording

`PREREG-ADDENDUM-3-MGSM-REAL.md` (stamped, not edited) says the author "accepted Meta's licence". When it was committed (06:16:53, 4 Dec 2026, Europe/Warsaw) access to the gated datasets was still pending. Meta approved it at about 06:35 and the per-item details were downloaded at about 06:40 (DEVIATIONS.md 16). The stamp proves the text existed by its block time; the order relative to the data rests on those commit times and the first file listing, which are not tamper-evident.
