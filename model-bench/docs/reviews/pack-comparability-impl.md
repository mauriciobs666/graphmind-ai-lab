# Spec check: comparisons across pack content and versions

> **Status:** active · **Owner:** `analyst` · **Tracks:** GAL-I02-K0108, GAL-I02-K0111

## Scope and verdict

The uncommitted edits to `model-bench/docs/DESIGN.md` and `FORMATS.md` against the shipped code of
`8d40b96e` (baseline `1ec8b55b`), and the backlog edits in `model-bench/docs/BACKLOG.md`.

**Verdict: needs changes.** One blocker, a one-sentence fix (B-1). Everything else the update says
matches the code.

CPG: considered, not relevant — one module and one script, read directly.

Checks run, on a scratch copy without `.venv`: `tests/test_report.py`,
`test_consolidate_sweep_reports.py` and `test_hosted_reports.py`, 380 passed; `rank_report` probes
of a split report with and without a current-version run; one mutant (n-3 of the code review). The
full suite was not rerun.

## Findings

### B-1 (blocker): §2.4 still promises one ranked table per pack

Verified by running. §2.4, unchanged: "one ranked table per pack over every in-scope arm (§9.3)".
The shipped `rank` prints one table per metric and, when the runs span versions, one per version,
which §9.3 now says. The two sections contradict each other on a contract this change made
(root `REVIEW.md`: a blocker in a spec check).

Fix: "The N-arm sibling of `compare`: every in-scope arm ranked, one section per metric (§9.3)."

### m-1 (minor): the two delivered items are still open in the backlog

`GAL-I02-K0108` and `GAL-I02-K0111` still stand in `BACKLOG.md` with "Owner's decision pending"
and "Both are the owner's to decide". Both were decided and shipped. Remove them when the
`HISTORY.md` entry is written.

### N-1 (nit)

`FORMATS.md` §8.2 uses `<v>` both for the marker's `value=` and for `version=`. Use `<version>`
for the second.

## Backlog claims that hold

- K0106 fold-in: the consolidator reads no content-hash banner, and a mixed-content table is marked.
- D0015 item 2: matches the note's condition in `_render_rank_tables` and `compare_report`.
- D0016: item 1 is `max(ns)` in `_rank_resolving_power_lines`; item 2 verified, the mutant that
  prints the single-comparison line under an older table passes all of `test_report.py`.
- K0112: verified for one older version and for two with no current one.

## What is solid

The comparability rule and its scope (§8.2, §5.1, §9.1, §9.4); `k` over comparable candidates
(§8.3); the hash banner's condition (§9.2); the version tables, both markers, the note rule, the two
withheld-sentence cases and the family's rows and notes (§9.3); the consolidator row (§2.10) and
the marker format (`FORMATS.md` §8.2). No change history, numbering kept.

## Pass 2

**Verdict: approve with suggestions.** No blocker stands. Checked by reading the two edits against
`modelbench/report.py` at `8d40b96e` (`rank_report`, `_render_rank_tables`) and sweeping `DESIGN.md`
and `FORMATS.md` for table and ranking wording. No code run. m-1 was not in this pass's scope.

- B-1: fixed. §2.4 no longer promises one table per pack, and no other line found in either document
  contradicts §9.3 on the table count. `FORMATS.md` §8.2's "the ranked table of each metric" is
  qualified two sentences later (a table per version, only the current one marked), as the code does.
- N-1: not fully fixed. The `no-top` block now reads `version=<version>`, but the sentence above it
  still says "with `<v>` the current version", so it defines a placeholder the block does not use.
  Change it to "with `<version>` the current version".

New:

- N-2 (nit): §2.4's "one section per metric" is my Pass 1 wording and is loose. A pack with a
  headline metric gets a section for that metric only (`members` in `rank_report`; §9.3 says so).
  "one section per ranked metric (§9.3)" is exact.
