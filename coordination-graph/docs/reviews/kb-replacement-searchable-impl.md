# Review: live-spec update for KB replacement (GAL-F0078)

> **Status:** active · **Owner:** `analyst` · **Tracks:** GAL-F0078

## Scope and verdict

Reviewed: the uncommitted edits to `coordination-graph/docs/DESIGN.md` and `FORMATS.md`, with their unchanged
lines, against the shipped code (`git diff e6fce613 791c3233 -- coordination-graph`); backlog item GAL-F0084;
and one behaviour the writer read but did not reproduce. The code itself was gated in
`coordination-graph/docs/reviews/kb-replacement-searchable.md`.

**Verdict: needs changes.** One major (M1) and two smaller false statements (m1, m2). All are text edits. The
rest of the update matches the code.

CPG: considered, not relevant — a documentation check against one module, read directly.

Run: offline suite on the real tree, 1602 passed, 1 failed
(`tests/test_migrate.py` on `dashboard/docs/BACKLOG.md`, the failure the implementation review already
recorded), 117 live tests deselected and not run. Probes over `tests/kbfakes.py` on scratch copies of the
shipped code and of `e6fce613`. No `kb-*` command was run.

## Findings

### M1 (major, reproduced): "Waiting" is not true in two states

`DESIGN.md` §9 *Waiting* says the outcome is `pending: waits for § ...`, then the counts, and that the waiting
section has no `sectionHash`, so it reads `stale`. `FORMATS.md` §9 lists "it is waiting" under rows with no
`sectionHash`.

- **Its own submission is still embedding.** `_sync_locked` returns at `if wait == "embedding"` before the
  `waits` detail and before the swap. The line reads `submitted, not yet searchable; old version served and
  flagged`, the row keeps its old `sectionHash`, and `kb-status` reads `pending`. The hook then gives the §8.3
  clause for "a pending KB section that waits for no other", about a section that does wait.
- **A removed section that is awaited.** `remove_section` returns without writing the row. It keeps its
  `sectionHash`, and `kb-status` reads it `unregistered`, not `stale`.

Improve: scope the sentences to the swapped case. For example: "While its own submission is still embedding,
the outcome is the ordinary `pending` one and the row is unchanged; the wait is reported once it swaps. A
removed section that is awaited keeps its record unchanged (`sectionHash` included) and reads `unregistered`."
In `FORMATS.md`, write "it swapped in while waiting". In the §8.3 table, say "whose line does not say it
waits" instead of "that waits for no other".

### m1 (minor, reproduced): a move can drop the donor's `pendingSectionHash`

`MOVE` sets `src.pendingSectionHash = null` on every move out of a row, including when only a **mapped**
document moved. Probe: A waits with a new bullet still embedding; B's refusal is fixed; `kb-sync` moves A's
mapped document to B, then **deletes A's pending document and posts the same text again**.

- `DESIGN.md` §9 "the same text already in flight is left to `kb-finish`" is false here.
- `FORMATS.md` §9 "A row whose pending document was moved away keeps the others without a
  `pendingSectionHash`" is too narrow.

Improve: write "A row that gave a document away, mapped or pending, loses `pendingSectionHash`", and in
`DESIGN.md` except that case from "left to `kb-finish`". The re-post itself is waste, not a loss (the deleted
document was not searchable); add it to GAL-F0084 with fix or accept.

### m2 (minor, checked): one clause of GAL-F0084 is false

Bullet 2 says that after a **heading rename** or a move to another family file, the sibling lookup by title
prefix misses the document. The prefix is the file stem (`claim_title`), so a heading rename within a file does
not change it, and a `whole` title has no prefix at all. Improve: "After a heading rename its title is out of
date; after a move to another family file, the sibling lookup by title prefix also misses it."

The other bullets hold:

| Bullet | Check |
|---|---|
| Waiting section does not repair a deleted document | Reproduced: 0 searchable after `kb-sync` and `kb-reconcile`. With the m5 fix pointer on a copy: 1. The `failed`-document remark stays inferred, as written |
| Failed submission loses embedded documents | Read (`_abort`, `_finish_one`). The `kb-finish` hand-over exception is in §9 |
| Unmapped document can be superseded | Read (`_check_receipt`, `_adopt`, `reconcile`) |
| No "add first, then remove" in the maintainer's procedure | Grep of `skills/agent-maintenance/SKILL.md`: absent |

### n1 (nit, read): `kb-status` after a move

§9 *Moved* says both sections read `stale`, or `unmirrored`. A donor that keeps pending documents reads
`pending`, and a renamed heading's old row reads `unregistered`. Add both, or drop the status words.

## The unreproduced case: a claim moving while its first submission is not embedded

**Real. Not a regression from `791c3233`. File it.**

- **Reproduced** in two orders: the receiving section before the old one in the same file, and a `kb-sync` (or
  hook run) of the receiving file only. B reports `failed: POST superseded document dN, which this section does
  not own: report, never guess`.
- **Not affected:** old section first in the file, and a renamed heading (the old section's documents count as
  vanished).
- **Same output at `e6fce613`** for both failing orders: `released_ids` covers mapped ids only, before and
  after.
- **Effect.** No searchable copy exists when the POST is made. But the POST retires A's pending document, and
  the abort deletes B's. If the embeds then land, `kb-finish` maps the superseded document to A, and the claim
  has no searchable document until the next sync. In the probe the next `kb-sync` posted it and recovered.
- **Spec.** The *Receipt check* bullet states the rule correctly, so §9 needs no new rule.
- **File it** as one bullet in GAL-F0084 (same subject), minor. It costs a `failed` outcome with a message that
  names no action, and one attempt of B's retry budget. No fix was prototyped. A test should cover both orders
  above.

## What is solid

Checked against the code and matching it: the move, keep-on-cancel and refusal rules, the lost-copy cases, the
receipt check's victim list, removed sections, `kb-sync`'s stderr clauses, `kb-finish`'s swap and give-up
paths, `kb-reconcile`'s order, the document title rule, and the other `sectionHash` cases in `FORMATS.md`.

GAL-F0078 is still in `BACKLOG.md` and has no `HISTORY.md` entry. Both belong to the later close steps.

## Proposed REVIEW.md lines

Target: root `REVIEW.md`, `## Always check`. Source: M1.

- In a spec-update check, a sentence about a record's state during a wait is probed in each phase the record
  can be in (its own write still in progress, its subject removed), not only the settled one.

## Pass 2

**Verdict: approve.** Pass 1's "needs changes" is lifted. No new blocker or major.

Checked: the revised sentences of `DESIGN.md`, `FORMATS.md` and GAL-F0084 against `kbsync.py` (`MOVE`,
`_sync_locked`, `remove_section`, `_finish_one`, `status`) and the pass 1 probe results. Code is unchanged since
pass 1, so the probes and the full suite were not rerun.

- M1: fixed. The wait is scoped to the swapped case, the still-embedding and removed-section states are
  described, and the §8.3 row and `FORMATS.md` wording match.
- m1: fixed. `DESIGN.md` carries the exception, `FORMATS.md` says mapped or pending, and the re-post is in
  GAL-F0084.
- m2: fixed. A heading rename now costs only the title; the prefix lookup is tied to a family-file move.
- n1: fixed. `pending` and `unregistered` are named.
- Unreproduced case: filed in GAL-F0084; the bullet matches what was reproduced.

Nit, take or leave: GAL-F0084 cites only `docs/reviews/kb-replacement-searchable.md` as evidence; its two new
bullets come from this document.
