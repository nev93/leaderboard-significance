# Timestamps

What each OpenTimestamps proof shows. Verify with `pip install opentimestamps-client`, then `ots verify FILE.ots` (needs a Bitcoin node) or `ots info FILE.ots` plus a block explorer.

## Pre-registration (`PREREG.md`)

- SHA-256 `0dc3aa0ed8bfa64c6aa6822231e2039a35846e8ed9c71fd675c8dabaa97c6687` (also in `PREREG.md.sha256`).
- Submitted to three public OpenTimestamps calendars on **3 Dec 2026 at 18:05 UTC**. The proof is pending until a Bitcoin block confirms it and will be upgraded in a later commit.
- What it will prove: that this exact plan existed no later than the anchoring block.
- What it does not prove: that no data were looked at before. `PREREG.md` §0 lists what had been looked at; the git history shows the plan was committed before any data-pull or analysis code.

## Addendum 1 (`PREREG-ADDENDUM-1.md`)

- SHA-256 `66ede7245d3c6245ed52f7ca5b1f818f203027ce51936d8aa5ece5e4fe10c8f5` (also in `PREREG-ADDENDUM-1.md.sha256`). Submitted to public OpenTimestamps calendars on 3 Dec 2026 (UTC evening). Pending until Bitcoin confirms it; upgraded in a later commit.
- Written after most of the data had been downloaded and before any full-snapshot analysis; see the addendum's first paragraph.
