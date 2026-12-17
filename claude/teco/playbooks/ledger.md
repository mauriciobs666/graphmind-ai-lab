# Coordination ledger

## The ledger table and its columns

Event: ledger write (`*-coordination.md`).

The coordination doc carries this table, `Edit`ed as the work moves:

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| U1 | `coder` | `ab9f4ba6b58e3f682` | in-flight | `docs/…` | `analyst` → — | — |
| U3 | `coder` | `7f3ac91b2e4d8` | paused | ⏸ "does the migration backfill NULLs to 0 or error the row?" — relayed 2026-08-22 | — → — | — |

`Status` is one of `queued` · `in-flight` · `delivered` · `gated` · `accepted` · `abandoned` ·
`paused` (a unit whose delegate stopped mid-run with an open question, now relayed to the
stakeholder). For a `paused` row the **Deliverable** column carries the open question and the date it
was relayed instead of a deliverable path, the only status that repurposes that column; `Gate →
verdict` and `Cost` stay `—`, as on any not-yet-gated row (the `U3` row). `Cost` records the
completion notification's tokens / tool uses when supplied, so the dispatch-sizing rule is judged on
numbers. Optional columns `Item` (task ID) and `Needs` (IDs, `<ledger-slug>:<unit>`, a unit label,
or `none`) are allowed; `Status` stays one of the seven words.

## Editing the coordination ledger: assert the match, and anchor on a row, not a header

Event: ledger write (`*-coordination.md`).

A scripted string replace that asserts nothing no-ops silently and leaves a `Status` cell stale —
the exact field a resumed or post-compaction session reads first to decide what is still queued.
Asserting the count is necessary and **not sufficient**: a document holding two tables makes a
*header* unique text, so a matched, asserted insertion lands in the wrong table. **Anchor a row
insertion on the last data row of the intended table**; a cell-count check validates shape and is
blind to location. Confirm placement afterwards by **line number** — `grep -n '^| U'` and look for
the gap — which is the only check that can see it.

That fix has its own way to fail: anchoring on the row's **prefix** rather than its full text. A
ledger row's cell content routinely runs to hundreds of words and can contain a substring matching
another row's opening text, so a prefix-only anchor can match *inside* the wrong row, splicing the
new row into the middle of it and orphaning the rest of that row onto the end of the inserted line.
An occurrence-count assertion does not catch this (the match is unique, just in the wrong place); a
pipe-per-row count does (`tr -cd '|' | wc -c` — every row should carry the same cell count).
**Anchor on the full text of the row you're inserting after, or a trailing-newline-bounded marker —
a prefix is never a safe anchor, even when it names the right row.**

## A checkpoint for a dying session carries a cold-start fallback per unit

Event: ledger write (`*-coordination.md`).

A checkpoint written *because* the session is dying is exactly the one whose recorded `agentId`s will
not resolve on pickup. Give every in-flight unit in it an explicit cold-start fallback — which
upstream artifact paths and section anchors a **fresh** agent needs, plus what is already done and
must not be redone — never just "resume `<agentId>`".
