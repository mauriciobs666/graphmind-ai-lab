# Review: KB replacement keeps a searchable document (GAL-F0078)

> **Status:** active · **Owner:** `analyst` · **Tracks:** GAL-F0078

## Scope and verdict

Reviewed: the uncommitted diff `git diff e6fce613 -- coordination-graph` (`coordgraph/kbsync.py`,
`coordgraph/commands_kb.py`, tests), against the GAL-F0078 body in `coordination-graph/docs/BACKLOG.md`.
`docs/DESIGN.md` §9 is updated at feature close and was not judged.

**Verdict: needs changes.** One major (M1), small to fix. The three cases of the item are closed.

**Damage to existing mirrored documents in normal use: none found.** On rows where every section
already maps its own claims, `_rehome` and `_take_over` move nothing (traced). The only new delete is
`_cancel` removing a mapped document that a held, searchable pending copy of the same text has
replaced. `MOVE` is one statement fenced on both tokens, so I found no path that leaves two sections
mapping one document, or deletes a document another section maps. `ws:agent-team` was not queried, so
this rests on code, tests and fakes, not on the real rows.

CPG: considered, not relevant — a two-file diff, read directly.

Run:

- Offline suite, real tree: 1584 passed, 1 failed (`tests/test_migrate.py` on
  `dashboard/docs/BACKLOG.md`, unrelated), 116 deselected.
- `-m live tests/test_kb_live.py`, real tree (ephemeral FalkorDB, scratch falkor-chat, fake
  embedder): 17 passed. In a scratch copy, `MOVE` with a non-empty pending list on the source also
  worked against real FalkorDB.
- Probes and mutants on a scratch copy, over `tests/kbfakes.py`.

## Findings

### M1 (major, verified): a section that waits mirrors nothing, and may be told no way out

`_sync_locked` returns at `if blocked:` (`kbsync.py:582-584`) before `MARK` and any POST, so the whole
donor section freezes, not only the delete. If the receiving section can never take over, this lasts
for good.

Probe: `A=[x,y]`, `B=[b]`, `C=[dup]`, then `A=[y, new fact]`, `B=[b, x, dup]`. Over three runs a day
apart, B is `refused` (duplicate of C) and A is `pending`. `new fact` is never mirrored. Before this
change A would have synced.

A's line is `keeps the document of a claim now under § B, which has not taken it over yet`. It gives no
reason and no action. The footer says `kb-finish` or the next `kb-sync` completes it, which is false
here: A's row is `synced`, so `kb-finish` never looks at it. B's own line does explain the duplicate,
and fixing it releases A. But B's line appears only in a run that syncs B's file. `kb-status` shows A
only as `stale`.

Improve:

1. Required: when the owner is refused, `_awaited` appends `ctx.refusal(owner_key, owner_section)`
   (both are in `ctx.sections`) and says what to do: fix § B, then `kb-sync` its file. In the other
   cases, name `kb-sync`. Assert the text for each cause of waiting: owner refused for an internal
   duplicate, owner refused for a cross-section one, owner with its own pending submission, owner
   lease held.
2. Preferred: let a waiting section still post its new claims, keep only the awaited document mapped,
   leave `sectionHash` unset and report `pending`. I did not prototype this, so the design is the
   implementer's. Test it with "new fact is searchable while B stays refused".

### m1 (minor, verified): a source emptied of its pending documents stays `pending`, and `kb-finish` waits 15 minutes

`MOVE` leaves the source's `state`. With A's first submission still pending and its only claim moved to
B in another file, A ends `state=pending`, `documentIds=[]`, no pending ids. `kb-finish` then looped
900 s of fake time and ended `failed: a submitted document failed or the cap passed; the old claim
stays mapped`, which is false. A similar empty record is left when `_rehome` acquires a new section
and then cannot move into it (the lease case); there the next pass completed it. Improve: in `MOVE`,
set the source `synced` when no pending id is left.

### m2 (minor, verified): two pending sections that exchange claims block each other under `kb-finish`

`kb-finish` reports both `failed` after the cap and leaves both `pending` with their submissions. It
never completes them. Two `kb-sync` runs resolve it (verified). The detail does not name `kb-sync`.
Improve: name it in the blocked message (`kbsync.py:920-921`).

### m3 (minor, verified): a moved document keeps its old title

After a whole-heading rename the document in falkor-chat is still titled `Old name`. Before, it was
re-posted under the new one. A bullet moved to another family file keeps the old `<family> — <lead>`
prefix, which `skills/agent-kb-retrieval/SKILL.md:151-154` names as the only way to recover sibling
claims of a split heading. This follows from keeping the document with no falkor-chat change. Accept it
and state it in §9 at close, or file it.

### m4 (minor, verified by mutant): some new conditions have no test

Each mutant below passes `test_kbsync.py` and `test_kb_cli.py` (369 passed):

| Mutant | What no test pins |
|---|---|
| drop `or row.get("pendingDocumentIds")` in `_take_over` | nothing moves into a section with a pending submission |
| `t[1] in ctx.owners` → `True` in `_cancel` | a pending document of a claim removed from every file is deleted, not held |
| drop `_rehome` in `reconcile` | `kb-reconcile` alone performs a move |
| drop `o.current is not False` in `_searchable` | a superseded document is not moved or held |

The first matters most, because the code comment gives it as a safety guard. My probe of that mutant
lost no document, so I report it as a gap, not a demonstrated loss. Add one case each.

## The implementer's "not closed" list

1. **Move as two edits, removal first.** Verified: the claim ends at zero when the later add fails to
   embed. Inherent: between the edits no file holds the claim, and the file is the truth. Acceptable for
   this item. Adding first is safe (verified: B is `refused` while A still holds the claim, then both
   sync and the count never drops below 1). The post-edit hook runs after each edit, and a move between
   files is always two, so put "add first, then remove" in §9 and in the KB maintainer's procedure.
2. **Text changed along with the move.** Inherent: identity is the text hash, and the new text never had
   a document. The item's rename case is about unchanged text. Acceptable.
3. **A searchable document no section maps** (lost POST answer). Not one of the three cases. A later
   POST of the same text can still supersede it before the new copy embeds. Acceptable, existing
   behaviour. `kb-reconcile` adopts or reports it.
4. **Partly failed first submission.** Nothing is being replaced. `_abort` and the `kb-finish` give-up
   still delete the embedded siblings. Acceptable for this item. It is a separate item if wanted.

The item's "one way" wording is met: a bullet moved in one edit, in either direction and across files,
leaves A and B `synced` with one document and no POST.

## What is solid

- Moving the document instead of re-posting answers the real cause, the supersede inside the POST.
- Source leases are taken without blocking, so there is no lock-order deadlock.
- Crash and lost-lease cases around `MOVE`, `HOLD`, `MARK` and `SWAP` are tested with a count watcher.
- The waiting guard is applied on all three delete paths (sync, removal, finish), and removing any one
  of them reddens a test.
- Size is proportionate: about 146 added non-comment product lines, inside the item's limits, with no
  falkor-chat change and no row migration.

## Open question

- M1 item 2: should a waiting section keep mirroring its other claims (preferred), or is a clear
  message enough for a medium-priority item?

### Proposed REVIEW.md lines

Target: root `REVIEW.md`, `## Always check`. Source: M1 of this review.

- A change that makes one record wait for another is run with each reason the other can never proceed,
  and the waiting side's message names that reason and the action that ends the wait.

## Pass 2

**Verdict: approve with suggestions.** Pass 1's "needs changes" is lifted. One new minor (m5). Still no
path found that damages existing mirrored documents.

Run on the reworked diff:

- Offline suite, real tree: 1602 passed, 1 failed (the same `test_migrate.py` case), 117 deselected.
  Live `test_kb_live.py`, real tree: 18 passed.
- 18 mutants of the new conditions, the `waits` footer included: every one reddens
  `test_kbsync.py` or `test_kb_cli.py`.
- Random edit, move, rename, duplicate, over-budget, failed-embed, held-lease and finish sequences over
  four sections in two files, on the fakes, thousands of seeds, checked after every mirror write.
  Without injected faults: no claim lost its last searchable document, no id was mapped twice, nothing
  stayed stuck, and no wait outlived two `kb-sync` runs. With injected crashes and stolen leases: every
  loss traced was a POST never recorded in the mirror (implementer's item 3), and no mirror write
  unmapped an existing document.

Prior findings:

- M1: fixed. In the pass 1 probe `new fact` is mirrored while B stays refused. The line gives the
  refusal and the action; fixing the duplicate and one `kb-sync` releases A.
- m1: fixed. The source ends `synced`, and `kb-finish` returns at once.
- m2: fixed. `kb-finish` leaves neither section `pending`; one `kb-sync` settles both.
- m3: not changed. State it in `docs/DESIGN.md` §9 at close.
- m4: fixed. All four mutants now fail a test.
- Open question (should a waiting section keep mirroring): answered by the rework, it does.
- Printed commands: run for a refused owner, a held lease and the pending exchange; each did what its
  line says.

### m5 (minor, verified): a waiting section does not repair a missing document

A waiting section has no `sectionHash`, so `kb-reconcile` skips it and `kb-sync` keeps documents by
claim hash without looking at them. Probe: A waits for a refused B, then another of A's documents is
deleted. `kb-sync` reports `0 new, 2 kept`, `kb-reconcile` prints nothing, and the claim stays out of
search for as long as the wait lasts. It needs an outside deletion, so it is rare.

Improve, in `_sync_locked` before `make_plan`:

```python
if row.get("sectionHash") is None and row.get("documentIds"):
    bad_ids = bad_ids | self._to_reingest(row, self.observer.observe(row["documentIds"]))
```

Tried on a copy: 387 passed, and the probe's claim is searchable again. It does not cover a `failed`,
unembedded document, whose retry is also skipped while waiting (inferred). Add the probe as a test.

### Size

Proportionate. 206 added and 31 removed product lines, comments and docstrings included. By code lines
alone, 175 added and 30 removed, so about 145 net against a bound of roughly 150. The growth since pass
1 pays for M1 (the waiting section keeps mirroring) and for messages that name the way out. There is
still no falkor-chat change or row migration. I would not cut it.
