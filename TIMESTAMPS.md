# Timestamps

What each OpenTimestamps proof shows. Verify with `pip install opentimestamps-client`, then `ots verify FILE.ots` (needs a Bitcoin node) or `ots info FILE.ots` plus a block explorer.

## Pre-registration (`PREREG.md`)

- SHA-256 `0dc3aa0ed8bfa64c6aa6822231e2039a35846e8ed9c71fd675c8dabaa97c6687` (also in `PREREG.md.sha256`).
- Submitted to three public OpenTimestamps calendars on **3 Dec 2026 at 18:05 UTC**. The proof is pending until a Bitcoin block confirms it and was still pending on 3 Dec 2026 (21:12 Europe/Warsaw; `ots upgrade` was attempted and returned "pending"). It will be upgraded in a later commit. Checked again on 3 Dec 2026 at about 23:00 Europe/Warsaw: still pending on every calendar. Until it is upgraded, the accurate description is "submitted to OpenTimestamps (Bitcoin confirmation pending)".
- What it will prove: that this exact plan existed no later than the anchoring block.
- What it does not prove: that no data were looked at before. `PREREG.md` §0 lists what had been looked at; the git history shows the plan was committed (19:05 Europe/Warsaw, 3 Dec 2026) before the per-item data pull, the analysis code and any results (the contents table and one model's schema had been seen earlier; `PREREG.md` §0). Commit timestamps are set by the committer's clock and are not tamper-evident; the GitHub events API returned no push-event times, so the Bitcoin-anchored stamp is the only independent evidence of date once it confirms.

## Addendum 1 (`PREREG-ADDENDUM-1.md`)

- SHA-256 `66ede7245d3c6245ed52f7ca5b1f818f203027ce51936d8aa5ece5e4fe10c8f5` (also in `PREREG-ADDENDUM-1.md.sha256`). Submitted to public OpenTimestamps calendars on 3 Dec 2026 (UTC evening). Pending until Bitcoin confirms it; upgraded in a later commit.
- Written after most of the data had been downloaded and before any full-snapshot analysis; see the addendum's first paragraph.

## Addendum 3 (`PREREG-ADDENDUM-3-MGSM-REAL.md`)

- SHA-256 `32d5c71fe4dffc460c8f489cec2a1fdfafd7d7f491ac16faf81e9c24b5bc14d6` (also in the `.sha256` file). Submitted to public OpenTimestamps calendars on 4 Dec 2026 at about 06:20 Europe/Warsaw; pending until Bitcoin confirms. Written before any Meta data file was opened (the addendum says what had been seen).
