# ccg P3 D2b (the review engine, `useCase: "review"`, schema 1.4): implementation review

> **Status:** archived · **Owner:** `analyst` · **Tracks:** C-1001 (P3 D2b)

## Scope & verdict

Scope: the uncommitted `cpg/` diff (`ccg/engine/review.py` new; `ccg/engine/reader.py` `_REVIEW` reads; `ccg/answer.py` V22 finite lists and public `DYNAMIC_*`; `clients/common.py` `USE_CASES`, `ask_change`; tests `review_helpers.py`, `test_review.py`, `test_clients_review.py`, `test_review_live.py` and three edited test files) against `docs/plans/connected-code-graph-p3.md` §3.4 and row D2 of §4.4, the committed contract `79e24e1a` and `docs/reviews/connected-code-graph-p3-d2a.md` ("For D2b"), and `ccg/delta.py`. Root `REVIEW.md` applied; no `cpg/REVIEW.md` exists.

**Verdict: approve with suggestions.** No blocker: the stopping condition holds, every recipe read is read-only and runs by name, the replay recomputes the sections, and the 1.3 answers do not change. Two majors (F1, F2) should be closed before D3 renders the sections, because D3 would render what F1 gets wrong and F2 is a field no test pins.

CPG: considered, not relevant — the questions are about one new module's behavior against a plan and a validator, read and executed directly; no cross-component impact question.

Ran (cwd `cpg/`, one pytest process at a time, `.venv/bin/python`): the five targeted files, 278 passed (the builder's count). Front, client, answer and engine-answer files, 1609 passed. A full `-m "not live"` run stopped at `tests/test_atrest.py::test_guard_real_allow_lists_stay_inside_the_kit_root`, which fails on `server.py:line 1 (bundle store)` allow-list sources outside this diff (not triaged; the repository has uncommitted edits under `claude/`); I then killed the full re-run at about 18% and did not complete it, so the whole offline suite is **not** verified green here. `tests/test_review_live.py`: 5 passed on my own throwaway (`ccg-falkordb-tw-16391`, own `CCG_CONFIG_DIR`), stopped by name afterwards; the other throwaway (`ccg-falkordb-tw-16390`) is not mine and was not touched.

## Findings

### F1. major: a patch preview reports runtime-tested code as newly untested

`split_existing` (`ccg/engine/review.py`) decides new against existing from `coverageState` alone. On a patch preview the head's coverage run is `stale` and `ccg/assemble/rows.py:942-947` (`_coverage`) writes the node and **no `RAN` edge**; the base keeps its `merged` run and its edges (`docs/plans/connected-code-graph-p3-test-map-rework.md` §2.4). So code that only a runtime run covered (`coverageState: runtime`) is `neither` in the head and is classified new. Verified by running it: on the planted world I added one `RAN` edge in the base from `t_a` to `U` (head unchanged). Before: `existingCount 1`, `U` hidden. After: `existingCount 0`, `U` in `testImpact.code` as `neither`, `runtimeData: false`. AC-13 asks for a pre-existing issue to be left out; this reports a pre-existing coverage as a regression, on every patch preview, with the head's own entry saying it was not measured.

Fix (design call for the architect or the implementer; I cannot name an assertion that proves one choice right): when the head entry has `runtimeData: false`, a base state of `runtime` is not evidence of a regression. Either keep it out of the new group (count it `existing`), or give it its own marker (a 1.4 field is free now, costly after D3). The test: base `RAN` edge, head stale run, plus the same with a `--head` preview (a merged run at the head commit) where the same input must be new. No test covers the runtime half either way (`grep` for `stale|merged|run_node|runtimeData|CoverageRun` over the three new test files: no hit).

### F2. major: the link status and reason of a `bound` wiring row are pinned by no test

`config_wiring` passes the base link's `status` and `reason` through (`review.py`, `add(row, "bound", 9, row[7], row[8])`). I mutated it on the scratch copy: `row[7]` replaced by `"confirmed"`, and separately `row[8]` by `"binding-confirmed"`: both survive the offline suite (101 tests) and the live suite (`l.status, l.reason` replaced by `'confirmed', l.reason` survives 5/5). Every planted link is `confirmed`/`binding-confirmed`. The plan makes the base link's status and reason the field's content, and root `REVIEW.md` asks each record field be mutated at its write site. Fix: plant a base link that is `possible` (`port-shared` or `example-config`) in `review_world("base")` and in the live test, assert it on the row, and assert it for a `via: bound` row beside the existing one.

### F3. minor: V22 does not require the reads that decide `existing`

The builder's narrowing (conditional twins) is sound for `via_in`, `owner_of:CallSite` and `provides_out`, which depend on the data. But a built review also records `base_symbol_by_qname` (it picks the base anchors, so it is the matching key of `existing`), `base_snapshot`, `base_units` and the base walk reads (`base_data_in:CallSite`, `base_writer_sites`, `base_writes_out:CallSite`), and V22 requires none. Verified: I removed all eight from a built document and `answer.validate` passed. A document without them cannot be replayed (the test replay's `Recorded` refuses a read the recipe does not name), but nothing says so at validation. Suggested: add `snapshot` and `units` (always read) to the always-twinned list; state in the V22 docstring that the replay, not V22, is what proves the base side complete, and that `base_symbol_by_qname` is read whenever the request has a head anchor.

### F4. minor: `stillWired` is "the entry still exists", not "still points at the removed target"

`review_wiring_head` matches `entryId`, which `ids.config_entry_id` derives from `(repoId, path, keyPath)` and no value (`ccg/ids.py:133`). An entry whose URL the change repointed elsewhere is `stillWired: true`; one whose key path or file was renamed is `false` though still configured. The plan chose the id deliberately; the field name and the plan sentence ("a head entry still configured for a target the change removed") promise more than the read can know. Fix: say it in the §3.4 text (and the live spec at close) and make D3's renderer say "entry still present in the head", not "still points at". No code change.

### F5. minor: the impact walks of `gone` anchors are not replayable

Known limit, confirmed: walk reads for a symbol the head lost run on the base reader and are recorded under head names, so `recipe_graph` replays them on `overlay`. The test replay (`replay_review`) rebuilds only the four sections, never `items`/`groups`. Same collapse as the shipped `merge_answers(sides=True)` for impact previews, so not new, but the plan's "rows equal to the section's facts" is true of the sections only. State it in the docstring of `build_review_answer`.

### F6. nit: the four Cypher texts are pinned offline only by literal copies

`test_engine_reader.py` `EXPECTED` repeats the four texts, and `ReviewReads` re-implements their meaning in Python; neither can tell a wrong text from a right one. The live file is the only semantic guard and is outside the default suite. My live mutants: dropped `w.status = 'confirmed'`, dropped `cp.kind` match, `coalesce` removed, head entry matched by `keyPath`, `r.dynamicOnly` replaced by `false`: all killed. Survivors: `e.launchKind IS NULL` removed (equivalent, since a launch fact carries no `keyPath` and the other clause still excludes it; harmless redundancy) and F2. `review_delta` and the wiring reads have no `ORDER BY`/limit: a removal with `RESULTSET_SIZE` consumers makes `ResultTooLarge` fail the whole review as `StoreError`; acceptable, but say so in the docs.

## Checks you asked for

1. **Stopping condition.** `tests/test_review.py::test_a_compose_entry_that_stays_in_the_head_is_still_wired...` builds both sides through the real `link()` and `build_rows`, with a head delta from `delta.attach`, and asserts `stillWired: true` for `ce1`, `false` for `ce2` and no launch fact. It can fail: my mutants `held` read on the base, the `bound` read on the head, `$pairs` swapped, `$ids` capped all die. `FakeBindings` supplies the binder's chain (`ce1`, `ce2`, one launch fact) and so hides only the binder's chain computation, which `tests/test_linker_bind*.py` pin (e.g. `("m1", 0, "CE"), ("m1", 1, "P-job8300"), ("m1", 2, "M-job")`), and the seam to `BOUND_BY` rows (`rows.py:1115`) is run for real. It does not repeat P8-1: the wiring is read from the base, where the link exists. Real chains are an environment entry plus launch facts; `ce2` as a second keyed entry is a plausible, not an observed, shape. Residual (open question 1): a provider wired only by launch facts yields no row.
2. **Recipe reads.** Every text passes `assert_read_only` and equals `QUERIES[name]` (replay asserts it for every recorded name); the four run by name through `CypherReader.read` on a fake client and live (chunking of `ids`/`pairs` is the reader's own, `reader.py:356`). The base overlay answers `review_delta` with zero rows live. Replay validity: a validator-accepted document cannot be replayed to different rows for the sections (the replay is deterministic, `canonicalize` sorts consumers and rows); a document **can** skip the conditional twins and the F3 reads and still validate, which only a replayer notices.
3. **`existing`.** Matched by `(repoId, path, qname)`, only for `impacted` untested code, `existingCount` always stated, `existing` only with `showExisting`: matches AC-13 and the D2a open questions. Gaps: F1 (unmeasured head), and no D-9-style notice: a `neither` entry in both graphs carries `runtimeData` per entry and the head's stale run in `testImpact.runs`, but nothing in the review says "untested" is unproven where out-of-process tests are unmeasured. That is D3's rendering job (see list).
4. **`ask_change` lift.** Test use cases with `overlay` answer on the head graph; a symbol the head lost is under `deleted`; no head symbol gives `answer: None`; they stay 1.3 with no `baseOverlay`; `showExisting` is refused for any other use case (`parse_request`); review without overlay or without a `change` anchor is `BadRequest`. Mutants (test case on the base graph, `showExisting` not passed, overlay guard off) die. Runtime half: no code distinguishes patch from `--head`; it falls out of the data, hence F1 and the missing test.
5. **My own mutants** (scratch copy `scratchpad/m2`, about 50 in all). Killed: `$pairs` order and kind/key swap, `$ids` only from bound rows or capped, `held` from the base, three reads on the wrong graph, `existingCount`, `showExisting` echo, `dynamicOnly`/dynamic pair override, `base_` rename, existing's head state, role and base state, `base_anchors` path/gone/head parts, delta read from base, walk order and `sides`, relabel, `securityNotAnalysed`, overlay swap, unit merge, reason/unresolved drop, consumer dedupe, V22 requirements and twin text equality. Survived: F2 only (and the equivalent `launchKind`).
6. **Passing for the wrong reason.** `ReviewReader` sets `self.g` through its bases (checked: `RowsReader` and `ReviewReader` both do); `Recorded` fails a read the recipe did not name, so the replay is not self-fulfilling; the AST pin of `tests_map.py` read names sees only constant first arguments, and all of them are (`tests_map.py:81-206`). Weak spots: F2, F6, and `review_world` ids identical on both sides by fixture, so `entryId` value-independence is a property of the extractor (`ids.py:133`), not of these tests.

## What's solid

- The base-wiring design and its false-control (`ce2`, `false`); the head-first walk order; one label (`1.4`) set only in `review.py`, with the spy test proving the walk documents stay untouched.
- Rows are untrusted and checked against the shape each query promises; reads with nothing to ask are not run and not named.
- The live file runs the three wiring reads, the delta on both graphs, a status-less edge and a full recipe replay with `base_*` on `baseOverlay`.
- `canonicalize` makes the section bytes independent of row order.

## Open questions

1. A compose chain with no keyed entry (URL given directly, wired by port and mount launch facts only) gives an empty `configWiring` for a removed provider, although compose still launches the service. Intended (a launch fact is no entry)? Say so in §3.4.
2. The base test map of a deleted symbol decides `existing` and is not shown, so tests that exercised a deleted symbol (they will now fail) appear nowhere in `testImpact.tests`. AC-13 asks for "the tests that exercise the changed code". Architect's call.
3. `unmeasuredAnchors` now also lists symbols the head lost (`lost`); they have no test map at all. Confirm that conflation is intended.

## For D3

- Render `existingCount` when `existing` is hidden, and the head's stale run (`testImpact.runs`, `runtimeData: false`) beside any "untested" entry: say "not measured", never plain "untested".
- Word `stillWired` as "entry still present" (F4); draw the `dynamicOnly` group apart from direct consumers; a `bound` row's status and reason come from the base link.
- A review has no free-text route: `review`, `review branch X`, `range a..b`, `code-review` stay typed `not-built`; the near-miss `review_handler` is impact (rows in plan D3).
- D3's use-case constants flip with `USE_CASES` now carrying `review`: the front tests named in plan row D3 (`test_front_prompt.py:215`, `test_front_interpret.py:413-427`, `test_front_parsers.py`, `test_front_documents.py:132`, `test_front_resolve.py`) all passed in my 1609-test run, so the flip is not yet forced: D3 must still add the refusing tests the row lists.
- MCP and CLI bytes equal for `ask` with a `change` anchor, `overlay` and `showExisting`; refuse `showExisting` outside a review at both.

### Proposed REVIEW.md lines

None.
