# Review: `unit --needs` (GAL-F0036, U1)

> **Status:** active · **Owner:** `analyst` · **Tracks:** GAL-F0036

## Scope & verdict

Reviewed: uncommitted `coordgraph/needs_view.py` (new), the `views.py` diff, `tests/test_needs_view.py` and the live `tests/test_needs_view_live.py` that landed during the review. Against `claude/docs/plans/coordination-graph3.md` §3.4, `docs/requirements/cross-initiative-coordination.md` AC-3/AC-4, `docs/plans/cross-initiative-coordination.md` §3.4, `coordination-graph/AGENTS.md`, root `REVIEW.md`. KB files and docs ignored as briefed.

**Verdict: approve with suggestions.** No blocker. The plumbing is correct and executed against a real engine. The one decision to settle before U3 pins the contract is F1.

CPG: considered, not relevant — a small Python read-side module in a component with no loaded `cpg_*` graph; grounded by direct reads and execution.

Checks run:
- Offline suite `.venv/bin/python -m pytest -m 'not live' -q` from `coordination-graph/`: **1284 passed, 96 deselected**.
- `-m live tests/test_needs_view_live.py` on the ephemeral container (never `falkordb-dev`): **9 passed**.
- Four mutants on a scratchpad copy with bytecode cleared and `-B`; baseline 27 passed. Each went red on its own named test:
  - component scope dropped → `test_the_referring_ledger_scope_is_its_component…`
  - path anchor replaced by basename → `test_a_local_label_is_looked_up_in_the_referring_ledger_by_path`
  - candidates truncated to one → both `…reads_every_candidate` tests
  - `if needs is not None` → `if True` → `test_without_the_flag…` and `test_the_command_asks_for_needs_only_with_the_flag`
- Default output byte-identical: `render_unit` driven with and without hits, one drift flag, using `HEAD:…/views.py` in a scratch tree against the working tree. `cmp` was identical. The first attempt loaded the live tree twice, so I fixed `sys.path` order and re-ran; the printed module paths confirm the old and new copies.
- Sync path never imports `identity`/`needs_view`: the new subprocess test passes. The existing guards also pass (`test_sync.py:413`, `test_hook_sync.py:456`, `test_identity.py:648`, `test_views.py:379`). `views.py` has no top-level import of either module.
- Real corpus: ephemeral graph, `sync --all` of the real repo, then `unit <slug> --needs` for four real ledgers. Exit 0 for three; exit 1 for `connected-code-graph-p1`, which I did not investigate. No real ledger carries a `Needs` column, so every unit read `not-recorded`. The real corpus therefore proves only the all-absent path, not met/unmet.

## Findings

### F1 (major) — the aggregate precedence contradicts the ready-now plan, and this unit pins it

`needs_status` (`identity.py`, unchanged here) makes `unmet` outrank `unresolvable`: a unit with `y:U9` (no such unit) and `y:U1` (queued) is `blocked`. `test_an_unmet_need_outranks_an_unresolvable_one` pins that. `docs/plans/cross-initiative-coordination.md` §3.4 steps 2–3, which `Extends` plan3, says the opposite for the same unit: any `unresolvable` need puts it under *unresolvable*, "wins over unmet". The two views would label one unit differently once `ready` lands. U3 is about to write the unit view's state words into `DESIGN.md`.

Fix: the owner (`architect`, or the stakeholder) picks one precedence before U3. Then change `needs_status` or the ready-now plan accordingly, and keep the test's expected value independent of `needs_status`. If the unit view stays as is, U3 must say that `blocked` here is not `ready`'s *waiting*/*unresolvable* partition. Evidence: `identity.py` `needs_status` last line; cross-initiative plan §3.4 lines 55–57. I read both. Which plan controls is a design call, not mine.

### F2 (major, scope claim) — AC-3/AC-4's ready-now list and overlap flag are not delivered, and they do not belong to `propose`

The brief says the delegate attributes them to `propose`. They belong to `coordgraph ready`, `docs/plans/cross-initiative-coordination.md` §3.4 (FR-5, `Item: GAL-F0003`): "ready-now view stays with the cross-initiative plan" (`claude/docs/plans/coordination-graph3.md` lines 21, 269 and Q1 at 295). `propose` is the milestone proposal. There is no `ready.py` or `overlap.py` in `coordgraph/`, and `grep -rn "coordgraph ready"` over `coordination-graph/docs/{BACKLOG,HISTORY,DESIGN}.md` and `docs/BACKLOG.md` finds nothing.

AC-3, sentence by sentence:
- "the unit appears … and is listed with what is missing" is covered (`not-recorded`, with the parser error). It is tested offline and live (P8).
- "absent from the ready-now view" is not covered.

AC-4, sentence by sentence:
- The per-need classification is covered: accepted unit in another ledger, unknown unit → unresolvable, unmet, and an archived accepted unit as met, live (P6). The archived unknown-status cell is covered live (P7).
- The "view lists A, B, D / flags A against R / does not list C" clauses, and the repeats with R `delivered`/`gated`/`paused`, are not covered.
- A feature need met through archived or fully-accepted ledgers is covered only at the SQL level (live aggregate test) and by a stubbed offline test. No CLI-level run exists, because the registry needed to resolve a feature ID is absent in the live fixture.

Fix: the U3 `HISTORY.md`/backlog text must not claim AC-3/AC-4 closed. State that the per-unit status is delivered and that `ready` remains under GAL-F0003. Fix the misattribution wherever it was written.

### F3 (minor) — `file_cell_reader` has no path containment

Reproduced in the scratchpad with root `R`: `ledger_path` `../outside/l.md`, a symlink `link.md`, and an absolute path all returned the cell text (`**secret cell**`). `(root / u.ledger_path)` follows `..`, absolute paths (which replace root) and symlinks.

Impact is low:
- `ledger_path` comes from the graph, which `sync` populates from discovered repo-relative files.
- The reader returns only one status cell, or None.
- It is reached only for `unknown`-status units whose cell the graph lacks.
- A graph writer could point it at any ledger-shaped file the process can read.

It does not read a file the graph does not know: the path always comes from a fetched `:Unit` row. It re-reads the current file, so after drift the cell can differ from what was synced; the row-key match bounds that.

Fix: resolve and require `Path.resolve().is_relative_to(root.resolve())` before reading. Add a planted `..` and a planted symlink case to the test, expecting None. The current test plants only a missing file.

### F4 (minor) — three of the five statements have no `ORDER BY`, so "ambiguous" reasons are unstable

`Q_NEED_UNITS_SLUG` and `Q_NEED_UNITS_PATH` are the §7.3 shapes minus `ORDER BY … u.tableIdx, u.rowIdx`. `Q_NEED_UNITS_ITEM` has none either. `identity._unit_need` prints `"ambiguous: " + ", ".join(keys)` in row order, which the engine does not define. The reason text can reorder between runs, and plan3 §3.4 says the list is "repeated, never a guess".

Fix: add the ORDER BY and `RETURN … u.tableIdx AS tableIdx, u.rowIdx AS rowIdx` as §7.3 does, or sort keys in the view. Pin it with a two-row ambiguous case.

### F5 (minor) — live coverage reaches four of the five statements through the CLI

`Q_UNIT_NEEDS`, `_SLUG` and `_PATH` run through the CLI (P1–P9). `Q_NEED_LEDGERS` is run directly through `NeedReads` only (the aggregate test). `Q_NEED_UNITS_ITEM` has no live run at all. I ran it myself in a deleted scratch probe against the ephemeral engine, and it returned both units of a shared `Item` correctly. Dialect check, by reading plus execution: `IN $param` on indexed `Unit.itemId`, aggregation with implicit grouping keys beside `count()`/`sum(CASE…)`, `OPTIONAL MATCH`, no APOC/GDS. I found no dialect problem. Not profiled for plans: the §7.6 note's live plan evidence covers (b) and (c), but `Q_UNIT_NEEDS`'s `u.key IN $keys` (unique-indexed) and the slug/path anchors were not `PROFILE`d by me. `Q_NEED_LEDGERS` also adds `l.component`/`l.itemId` to the note's projection; it ran fine.

Fix: add one live case with an `Item` column whose need resolves through a task ID, calling `units_with_item` and `ledgers_carrying`. A registry-free fixture is enough because the reads are `NeedReads`.

### F6 (nit)

- `render_needs` repeats the token inside the reason: `y:U1<TAB>unmet<TAB>y:U1: queued`. The offline test pins `"y:U1: y:U1: queued"` in `status.reasons`. The prefix comes from `identity._unit_need` (`f"{token}: {u.status}"`), and the line printed is already per token.
- An archived ledger's units print `needs: not-recorded / needs not recorded`. That is true to the data, since archived rows keep no `Needs`. Wording such as "archived: needs not kept" would stop it reading as an author omission.
- `tests/test_needs_view.py` has a dead `calls.clear()` in `test_the_command_asks_for_needs_only_with_the_flag`.
- `LedgerRef.slug` is filled from `f.get("slug")`, but `resolve_need` never reads it, so the fetched `slug` column is unused.

## What's solid

- Lazy import discipline: `needs_view` and `identity` load only in `unit_cmd`/`render_unit` under the flag. The default path is byte-identical, and the sync-path guards are red-capable.
- Reads go through `RO_QUERY` only. The scope (`Unit.component`) and path anchor are correctly separated, and each has a killing mutant.
- The five statements execute on a real engine and match the live tests. A failing read becomes one `unit: …` line and exit 1, tested.
- `unit` tests assert the flag-off output and the flag-on lines independently of the code under test. A malformed or absent `Needs` is never `ready`.

## Open questions

1. F1: which precedence is canonical, unmet-over-unresolvable (`needs_status`, plan3) or unresolvable-over-unmet (cross-initiative §3.4)?
2. F2: should GAL-F0003's `ready` get its own backlog item so it does not read as completed by GAL-F0036?
3. I did not investigate why `unit connected-code-graph-p1 --needs` exited 1 on the real corpus. It was probably no matching slug, but I did not verify it.
