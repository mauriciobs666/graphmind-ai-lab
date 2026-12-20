# Connected code graph P3, increment B (change preview) — implementation review

> **Status:** archived · **Owner:** `analyst` · **Tracks:** C-1001 (P3 B6, review half)

## Scope & verdict

Diff-scoped review of B1 `a49ba13b`, B2 `2425b6b0`, B3b `ae17e15e`, B4 `bc9d5b95`, B5 `886f6e09` + `db53ed00` against `docs/plans/connected-code-graph-p3.md` §3.2, §4.2, §5 (AC-19, AC-17 branch, AC-9a) and `docs/requirements/connected-code-graph.md` (FR-7, FR-17, FR-19, FR-23, AC-9a, AC-17, AC-19). B3a (`gitscratch.py`) is not redone: `docs/reviews/connected-code-graph-p3-b3a-security.md`. Root `REVIEW.md` applied; `cpg/REVIEW.md` does not exist. Not run: any store, port or container (my probes were pure Python and temp-dir git; the offline suites below). Working tree carries other uncommitted units (C5a); I read committed files.

**Verdict: needs changes** (1 blocker, 6 majors). The pieces are mostly sound; the blocker is that the B6 gate row for AC-19 cannot be reached by any path B built.

CPG: considered, not relevant — the review is of recently committed files and a diff; I read them directly, and `cpg_*` graphs index other components, not `cpg/ccg`.

Evidence run: `pytest` on `test_change`, `test_engine_change_anchors`, `test_clients_change`, `test_loader_overlay_unit`, `test_overlay_preview`, `test_preview_access`, `test_refresh_triggers`, `test_answer_merge` = 213 passed; `infra/tests/test-ccg-refresh.sh` = 35 passed. Live tests (`test_preview_access_live`, `test_overlay_live`) not run (they need a throwaway store; none of the findings below needed one).

## Findings

### Blocker

**B-1. AC-19 cannot be answered by any built path.** (traced end to end)
AC-19 (§5): "planted change in `fx-svc` ... with the live snapshot at another commit", every expected item in `fx-web`/`fx-job` listed.
- Live path (B1): the snapshot is not at base, so `resolve_change` raises `BaseNotBuilt` (`ccg/engine/anchors.py:464`, `base-not-built`) by design.
- Preview path: `Client.ask` and `ask_change` return `NotBuilt` for a change anchor with `overlay` (`clients/common.py` ask branch and `ask_change`, "a change ask on a preview is not built yet").
- `preview create` returns only `changedUnits` and counts (`clients/common.py:664`): no changed symbol, no deleted symbol, no "not mapped". `PreviewResult.base` (the only holder of the base side) is dropped when `preview_create` returns.
- Plan §3.2 "With preview: changed lines map to old regions in `base` and new regions in `head`" is built by no row: B3b builds both sides, B4 only selects, D1 compares contract points, D2's row (`ccg/engine/review.py`, "review document ... validates") names neither the change-plus-overlay `ask` nor the report. The ledger's "left for D2" (B4 line) is therefore unowned in the plan.
A QA run at B6 can only ask a preview by symbol name (head side only, so deleted symbols and old-side callers are invisible) or run B1 with the live snapshot at base (which is not the AC-19 condition).
Done when: either (a) a unit before the B6 gate (owner `tdd-engineer`, row added to plan §4.2) makes `ask` accept `{change anchor, overlay}` and answers it from base and head (anchors from changed lines in both sides, deleted symbols from the base side, which must be persisted in the overlay graph or recomputed at create, since the engine reads only the overlay), returning the consumers and the change report; test: planted fx-svc change, live snapshot at a third commit, expected cross-repository items listed, live graph's node/edge counts equal before and after, and a mutant that reads the live key instead fails; or (b) plan §5 moves the AC-19 row to D5 with D2's row stating the same done-condition, and B6's gate runs AC-17 branch and AC-9a only, with AC-19 recorded "open, live snapshot at base only". `teco` picks; (a) is what the requirement asks.

### Major

**M-1. The change report (new, deleted, not mapped, "no preview used") is unreachable from both clients.** (verified: `Client.ask` takes `self.ask_change(request)["answer"]`, `clients/common.py` `ask`, change branch; `grep ask_change clients/cli clients/mcp` has no hit)
The requirement "deleted/new/not-mapped reported" is therefore met only for a Python caller of `ask_change`. `NoChangedSymbols` tells the user "`ask_change` reports what it found" (`clients/common.py:462`), a method neither client exposes; a change that touches only non-symbol lines gives an error and no report. The ledger's "D2 folds it into schema 1.4" does not cover the interim, and D2's done-condition does not test it.
Done when: an MCP `ask` and `ccg ask` of a change anchor return the report (a sibling `change` field or a separate tool/verb, then D2 folds it) and `NoChangedSymbols` carries it in `detail`; test via the CLI and MCP entry points on a planted change with one deleted symbol, one new file and one skipped file, each listed under its own heading; mutant: return `answer` only, test red.

**M-2. Patch input: the stale-snapshot check can be vacuous, and a pure rename is silently dropped.** (both reproduced with `ccg.change` in a temp repo)
- A `-U0` patch that only inserts has `old_lines == ()`; `patch_matches` is then `all([])`, `True` (`ccg/change.py` last line), against a blob that shares nothing with the patch. Insert positions are then trusted as line numbers into a file that may have moved. Only `-U3` patches are protected (reproduced: `U0 matches vacuously: True`, `U3 matches: False`).
- A patch entry `rename from a / rename to b` with no hunk yields `FileChange(old, new, removed=(), inserts=())`; `resolve_change` hits `if not (f.removed or f.inserts): continue` (`anchors.py:454`) and reports nothing, so the moved file's symbols and their consumers are lost. The range path is safe (`--no-renames`); the patch path has no test for it (`tests/test_change.py` pins renames for ranges only).
Done when: (1) a mapped file whose entry carries no verifiable old line is refused `base-not-built` (or the verdict says "unverifiable") and a test plants a blob that differs at the insertion point with a `-U0` patch (red) next to the same patch with context (green); mutant `patch_matches` returning `True` turns the first red; (2) a patch rename of a mapped file lists the old path's symbols as deleted anchors and the new path as new, test with a `similarity index 100%` patch.

**M-3. Preview lifecycle: the record is written after the build, so the cap is soft and a crash leaks.** (traced; the crash window is inferred from the call order, not run)
`preview_create` runs `build(...)` and `load_overlay` first, then `register` (`clients/common.py:651-652`). Consequences: (a) a kill after the load and before `register` leaves a live key and an area with no record: the cap never counts it and nothing retires it until the 24 h `EXPIRE`; (b) two creators at the cap each load before either registers: three or four overlay graphs coexist, the memory the cap exists to bound (§6.1 "`raw_query` has no memory cap; previews add graphs; cap stays 2"); (c) a corrupt or deleted `state.json` is "empty" (`previews.py` `_locked`), so every older overlay is invisible to the cap; (d) nothing sweeps `<work>/previews/tmp*` (a killed build leaves a copy of the source's objects) or `previews/<id>` areas without a record, and `refresh`'s sweep covers only the bundle directory (`atrest.sweep_stale_tmp`); (e) a second `preview create` of the same id deletes the existing key first (`_run_load`: `store.delete(target)`) and loads in place, so a reader sees an absent or half-loaded graph, and the answer carries no completeness mark; a same-id create also rebuilds an overlay that already exists and is current.
Done when: the id is recorded (state `building`) before the first write to the store, the cap is applied before the load, and finalized after; tests: a planted raise after `load_overlay` leaves a recorded entry the next create retires; two threads at the cap never exceed `cap` keys in the fake store at any step; a deleted `state.json` plus an area on disk is reconciled (area removed) at the next create; same-id create with a current overlay returns it without deleting. A mutant that records after the load turns the first red.

**M-4. `--if-stale` measures the work directory, not the graph, and a new unit overrides the threshold.** (code traced; second point reproduced on this machine)
`check_stale` reads "the newest stored build" of each unit from `<work>/bundles` (`refresh.py` `check_stale`, `_stored_builds`), not the live graph. (a) The `ccg-falkordb` store has no persistence ("a restart means a rebuild", root `AGENTS.md`): after a restart the graph is gone, bundles are at HEAD, `--if-stale` answers `refreshed: false` and the cron never rebuilds. The same holds after a refresh that built and failed before the swap. (b) A unit with no stored bundle counts as `None`, "stale whatever the threshold": a repository where one markdown file was added since the last refresh refreshes in full at the next tick. On this machine `check_stale('graphmind-ai-lab', 10)` returns `{'graphmind-ai-lab': None}` with 35 of 1382 units unbuilt (new `*.md`), i.e. threshold 10 behaves as 1 (a full build can take 29.5 min). `test_never_built_is_stale_whatever_the_threshold` pins it as intended, but it also kills AC-9a's "code has moved on too far" meaning for the staleness trigger.
Done when: stale is decided against the live graph's built commits (a read as a role that needs no credential beyond the engine's, or a recorded marker the swap writes) with the work directory only as a cache, and a repository with some stored unit bundles measures behind-ness from them (an unbuilt unit alone does not trip the threshold; a repository with no stored bundle at all does). Tests: planted wiped graph with current bundles gives stale; one added `.md` at threshold 10 gives not stale; mutant ignoring the graph turns the first red.

**M-5. The single-flight lock covers only the two scripts.** (traced; same-snapshot collision inferred from `drop_stale=True` and the content-derived build key)
`ccg-refresh-common.sh` takes `flock` on a state-dir file; `ccg refresh` (demand, staleness, MCP `refresh`) takes none, and `refresh.py` has no lock (only the swap's verdict lock). A cron tick during a person's or `teco`'s refresh runs two builds in one work directory, and both `load(..., drop_stale=True)` the same `build_key` when the snapshot id is the same, deleting the other's partial load (`pipeline.assemble_and_load`, `loader._run_load`). Root `REVIEW.md` names this class ("a control command that shares a lock ...").
Done when: the lock is taken inside `Client.refresh`/`ccg.refresh` (flock on a work-root file; a held lock is a typed `refresh-running` error, exit 75 mapped in the scripts) and the scripts' own flock is dropped or kept as the same file; test: two concurrent `Client.refresh` calls, the second typed and no build key deleted; the script test of "locked" runs the real CLI path, not only the stub.

**M-6. `merge_answers` ignores item status when the same subject is reached by two walks.** (reproduced with `tests/test_answer_merge.py`'s world)
`best[sid]` keys on `(rank, distance, chain[0].id)` (`ccg/answer.py:1063-1070`). With C1 reached `confirmed` by walk A1 and `possible` by walk A2 at the same distance, the merged status is `possible` when A2's chain id sorts lower and `confirmed` otherwise (output: `possible in walk 0 -> confirmed`, `possible in walk 1 -> possible`). A confirmed fact is downgraded by an id, against FR-19 ("the same facts") and the group order rule "confirmed before possible" (`engine/group.py`).
Done when: the key is `(rank, distance, status != "confirmed", chain id)` and a test builds both orders, expected status computed from the two inputs (not from the function), plus a mutant dropping the status term.

**M-7. `previewCap` of the manifest is ignored.** (verified: `grep preview_cap` in non-test code)
`manifest.Policy.preview_cap` (`ccg/manifest.py:50,325`, default 2) exists since P1; `Client` takes `preview_cap=previews.DEFAULT_CAP` and neither client passes the manifest's value. FR-23 says "configurable". A manifest with `previewCap: 3` still retires at 2.
Done when: `Client` reads the system manifest's policy (default 2 if absent) and a test with `previewCap: 3` keeps three previews; mutant: hard-code 2.

### Minor (one line each)

- `infra/ccg-refresh-common.sh`: the child inherits fd 9, so a descendant that outlives the refresh keeps the lock and later runs exit 75 "skipped" forever; run the command with `9>&-`.
- `CCG_REFRESH_CMD` is word-split from the environment (a test seam); document that CI must not take it from untrusted input. No other injection: every other expansion is quoted and `N` is digits-checked.
- The guard checks env values only; the shell tests drive the stub, never the real CLI (`python -m clients.cli.main refresh --trigger ci`): the AC-9a gate must run the real CLI once (offline `--if-stale` skip path needs no credential).
- `preview_create`: `register` raising `OSError` (state file unwritable) after the load reports `preview-failed` and leaves the key until `EXPIRE`.
- `preview create --patch` is not run through `parse_diff`; a patch without `a/`/`b/` prefixes is refused on the live path but goes to `git apply -p1` on the preview path and loses its first path component (inferred from `gitscratch.py:250`, not run).
- `preview create` builds the base side and discards it until D1; B6 must record `seconds.base`/`seconds.head` (plan B6 "build time recorded").
- AC-17 branch: the structured anchor needs `repo` and the trunk as `base`; QA should state whether naming a repository counts as "naming a component".
- Any client may `preview drop` or read any overlay of a system (ACL is per system); fine until P4 access (FR-24), worth one README line.

## What's solid

- Isolation: overlay keys come only from `sysname.overlay_key`; `owned_overlay_key` refuses live and build keys; the raw/engine roles hold `+graph.ro_query` on `~ccg_<s>__ov_*` (ACL since P1); `EXPIRE` is set after the first index and before any row (`loader._load_build`), so a killed load still expires.
- Base-match rule for ranges is sound (`unit_matches`: tree equality, a missing tree is a mismatch), and tests plant a stale snapshot. Branch with no merge base, bad revisions, leading `-`, `--no-renames`, fixed prefixes: typed `ChangeError`.
- Cap arithmetic in `Previews.register` (`len(live) + 1 - cap`, expired first, new id never a victim) and the `flock` + `os.replace` write; concurrent registration test passes.
- B2: refresh tests unedited and green; `assemble`/`assemble_and_load` leave connections, swap and unit-state to the caller.
- B3b: both sides built at their own commits with the live snapshot at neither; reuse only on equal `builtTree`; the live bundle store is never written by a preview.
- B4 recipe replay test has a negative control (the same recipe on the live graph raises `Underivable`, and the live recipe fails on the overlay).
- B5: four triggers recorded in the report; arithmetic `n >= threshold` and exact-threshold tests; guards refuse 6379, other ports and hosts; lock exit 75 and refusal 64 tested.

## Test quality (item 6)

The ledger gives mutant counts only (17, 4, 9, 8), not the mutants, so I could not re-run them; I read the tests behind the findings instead. Gaps that let the above through: no `-U0`/rename patch case (M-2), no status tie case in merge (M-6), no crash-window or state-loss case in previews (M-3), no wiped-graph case for `check_stale` (M-4), and the shell lock test uses a stub, never the Python path (M-5). The live replay test hand-loads a preview world (a stub builder); the one live test that runs the real `build_preview` asserts only the Unit count and stamp, never an `ask` or a replay on a really built preview. Nothing therefore exercises git change, real build, load, ask and replay together; B6's QA must, and it cannot for AC-19 until B-1 closes.

## Deferred items check (item 5)

D2's row (plan §4.3) owns "schema 1.4" and the review document; it does not name "change-anchor ask with an overlay" or "fold the change report" (B-1, M-1). Schema 1.3's optional `recipe.overlay` is accepted and leaves 1.4 free, as the ledger says.

## Growth-stops check

First pass of a new review document; no prior findings to dispose of. The reviewed plan and ledger were not edited by this review. Proposed REVIEW.md lines:

### Proposed REVIEW.md lines

Target `REVIEW.md`, heading "Always check" (source: B-1, M-4):
- A gate row's starting state ("live snapshot at another commit", "store restarted") is traced through every built path to the answer; a path that refuses or returns `not-built` for that state means the row cannot pass. A freshness or staleness check is run against a planted wipe of the thing it claims to measure (the graph, not its cache).

## Open questions

1. B-1 (a) or (b)? (a) adds a unit before B6's gate; (b) narrows what B6 gates. Needs `teco`/stakeholder.
2. M-4: may the staleness check read the live graph (engine credential), or must it stay credential-free (the B5 code half chose the latter)? If credential-free is required, a marker file written by the swap is the alternative. (Pass 2: B8 chose the engine read; accepted, see M-4.)

## Pass 2

Fixes `d8502e87` (B7), `7c9541dc` (B8), `439f5f11` (B9), read against the tree. Run: 283 passed on the 13 B test files (change, anchors, sides, clients_change(+preview), report surfaces, merge, preview_access, preview_lifecycle, refresh_lock, refresh_triggers, overlay_preview, loader_overlay_unit); `infra/tests/test-ccg-refresh.sh` 42 passed. Mutants I ran by monkeypatching, each turning a named test red: `_single_flight` as a no-op (`test_a_refresh_while_another_holds_the_lock_is_typed_and_does_nothing`); `Previews` cap + 1 (`test_the_cap_is_applied_before_the_new_preview_loads_anything`); `_retire` without the `-base` key (`test_a_failure_after_the_head_load_retires_both_keys_area_and_record`); `_reconcile` as a no-op (`test_a_lost_record_with_an_area_and_keys_is_reconciled_at_the_next_create`). No live store used.

**Verdict: needs changes** (0 blockers, 2 majors, 2 minors, all produced by the fixes).

Dispositions:
- B-1: fixed for ranges (head and base graphs each matched; planted change answered with the live snapshot at a third commit; live key never opened, `test_a_planted_change_is_answered_from_both_sides...`). Open for patches and for recipe replay: N-1, N-2.
- M-1: fixed (CLI and MCP print `{"answer","change"}`; `NoChangedSymbols.detail.change`). Output shape for a change request differs from an answer: accepted, pinned by `test_change_report_surfaces.py`; D2 changes it again (1.4), one line in the README.
- M-2: fixed (`-U0` insert matches only an empty file; rename-only entry deletes the old path's symbols, lists the new path). Pure rename verified by old-path existence only: acceptable, since a moved file changes every symbol of it whatever its content.
- M-3: fixed (recorded `building` before the first write, cap before load, orphan areas and scratch reconciled, `current` reuse, `abandon`); one new defect, N-3.
- M-4: fixed and accepted (graph read through the engine role, a wiped or unreadable graph is stale, an unbuilt unit alone does not trip the threshold; tests plant each). A new code unit alone stays unbuilt until some built unit lags by the threshold: acceptable, state it in the README.
- M-5: fixed (`flock` inside `refresh`, close-on-exec, per system; `RefreshRunning` to the typed `refresh-running`, CLI exit 75, scripts map it). Checked against B9: the client branch for `RefreshRunning` precedes the `RefreshFailed` mapping and the lock-held test passes. Minor: the script greps stderr for `refresh-running` on any non-zero exit.
- M-6: fixed (status in the key; tests in both orders).
- M-7: fixed, minimum over repositories accepted (the cap bounds memory; the strictest wins).
- Known limits judged: (i) cap 2 now bounds four graphs: acceptable only if recorded; owner = plan §6.1 risk row and the B6 QA gate, which records `used_memory` with two previews on a real-size system next to the build seconds. (ii) A lost `state.json` with no area left: the keys wait for the 24 h `EXPIRE`: acceptable, README line. (iii) A patch preview's head side is not matchable: not acceptable as it stands, N-1.

New findings:

**N-1. A patch is answered against a preview of a different change on the same base.** (executed)
`_change_input` returns `head_matches = lambda root, built, fs: True` for a patch, so only the base graph is checked. With the planted world of `tests/test_clients_change_preview.py` (preview for `c1..c2`, which removes `D`), a patch cut from `c1..c3` (a different edit of the same file) asked with `overlay=<that preview>` was answered (`anchors: [m.A/head]`, `preview` named), while the range `c1..c3` on the same overlay raised `BaseNotBuiltError`. The head symbols and lines come from a graph that does not contain the patch; nothing says so.
Done when: the preview's stamp carries what identifies its head (the head tree id, or the sha256 of the patch it was built from) and a patch ask compares it (computing the tree from the patch needs the scratch path, so the digest is simpler), refusing `base-not-built` on mismatch. Test: the case above red-to-green; mutant `head_matches = True` turns it red.

**N-2. A merged preview answer cannot be replayed: its recipe names one of the two graphs.** (executed)
`merge_answers(docs, sides=True)` keeps `docs[0]`'s recipe; on the planted change the answer lists `job.CD` (reached from the deleted `D`, only in the `-base` graph) and `recipe.overlay` is the head id alone. Replaying `CD`'s chain with `raw_query(overlay=<head id>)` cannot derive it, which is FR-19 and the B4 replay claim, broken for exactly the deleted-symbol case B-1 asked for.
Done when: the recipe names every graph its queries ran on (an `overlays` list, or the base id beside the head's, in the answer schema, which then belongs with D2's 1.4 if 1.3 cannot take it), or each item states its graph; test: a planted change with one head-side and one base-side item, replayed with `replay_chains`, both derive, each only on its own graph.

**N-3 (minor). `sweep_scratch` is blind to a live build.** (executed)
`Previews.sweep_scratch` removes any `tmp*` directory older than 3600 s by mtime with a `building` entry of a live pid recorded and no check against it (probe: recorded alive build, directory aged 2 h: swept). A patch preview builds base then head (about 30 min each at full size), and the head side reads the scratch repository, so another client's `create` after the first hour deletes it under the build. It also uses `time.time()`, not the injected clock.
Done when: the sweep skips scratch directories while any `building` entry with a live pid exists, or the build touches its scratch directory; test with a recorded alive build and an aged directory.

**N-4 (minor).** `check_overlay` accepts `<id>-base`; `preview drop <id>-base` deletes the base key of `<id>` and leaves its head key and record (the next `create` rebuilds it, an ask in between gets `preview-expired`). Refuse an id ending in `-base` in `check_overlay` for `drop`. The base key's `EXPIRE` is set before the head load, so it expires minutes before the head key: a change ask fails in the last minutes of a preview; set both from the same instant.

**Stopping condition.** No Pass 3 is needed if N-1 and N-2 have the tests above (red under their stated mutants) and N-3 its test, and the targeted files of this pass still pass; I will check only those and `git diff` of the files each touches. If that diff shows a change outside `change.py`/`common.py` (`_change_input`, `ask_change`), `answer.py` recipe/schema, `previews.py`, then a defect is new and a Pass 3 reads that file; otherwise stop. The fixes so far produced four defects across three commits, all in the seams between B7, B9 and the patch path; none in B8.

## Pass 3

Fix `df2f8a8e` (B10). Run: 141 passed on the 8 touched or neighbouring files (clients_change(+preview), preview_lifecycle, preview_access, change_report_surfaces, answer_merge, overlay_preview, refresh_lock), plus `test_answer.py` and `test_engine_flow.py` (schema users) 811 passed. Live test for N-2 not run by me (it ran on the builder's throwaway).

- N-1: fixed. The digest is recorded at `finish` and a patch ask refuses on a missing or different one (`BaseNotBuiltError`). My mutant (digest and recorded value both forced to a constant, so the check compares nothing) turned 3 tests red, including `test_a_different_patch_of_the_same_base_is_not_answered_against_the_preview_of_another_patch`.
- N-2: fixed. `merge_answers` writes `recipe.overlay` and `recipe.baseOverlay` when its docs ran on two graphs; the schema takes the optional field. My mutant (drop `baseOverlay` after the merge) turned `test_a_mixed_change_answer_names_both_graphs_in_its_recipe` red. The per-item replay on its own graph is asserted only by the live test (`job.CD` derives on the base graph and not on the head), which I did not re-run.
- N-3: fixed. The sweep returns nothing while another live build is recorded, and takes the caller's clock. Mutant (`building_elsewhere` always false) turned `test_a_scratch_directory_is_not_swept_while_another_live_build_is_recorded` red. Residual, minor: the check is on pid liveness only, so a reused pid on a dead build's entry defers the sweep until that entry goes.
- N-4: fixed. Dropping `<id>-base` drops the preview; both keys are re-expired from one instant after the head load (`overlay.py`), and the record's expiry restarts at `finish`.

Stopping-condition check. The diff touches `change`-path code in `common.py`, `previews.py` and `answer.py` plus the schema, all named in the condition; `answer.py` and the schema are named there as "answer.py recipe/schema", and the change is an optional `baseOverlay` string with the same pattern as `overlay`, merged only when two graphs ran, so I judge it inside the condition and acceptable: additive, same 1.3 label as B4's `overlay`, and D2's 1.4 inherits it (the README should say so). One file the condition did not name changed: `overlay.py` (two `store.expire` calls after both loads); I read it: a failure there goes through the caller's retire path and a crash before it leaves the earlier expiry from the load start, so no defect. No new defect found; the condition holds and I stop here.

**Verdict: approve with suggestions.** The blocker and all majors are closed and verified by execution; the open items are the two I listed as acceptable-with-a-line (cap 2 bounds four graphs; a lost `state.json` with no area waits for the 24 h expiry), the pid-reuse residual of N-3, and the B6 QA gate's memory and build-time record. The live tests (`test_preview_access_live.py`, `test_overlay_live.py`) are the builders' own evidence; the B6 QA gate should run them once on its own store.
