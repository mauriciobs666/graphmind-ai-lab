# Review: ccg P3 increment C, C5b test-map operators (implementation)

> **Status:** active · **Owner:** `analyst` · **Tracks:** C-1001 (P3 C5b)

## Scope and verdict

Commit `3517843d` ("ccg P3 C5b", 27 files, `cpg/`), read against `docs/plans/connected-code-graph-p3.md` §3.3, §3.5 and row C5b (§4.3), the ledger `docs/plans/connected-code-graph-p3-coordination.md` (C5b paragraph), `docs/requirements/connected-code-graph.md` AC-14 and AC-11, and the ml note §8.4 (score). `HEAD` has since moved to an unrelated falkor-chat commit, so the C5b sha is cited. Root `REVIEW.md` applied; there is no `cpg/REVIEW.md`. Not run: any live tier (needs a throwaway store; no ports touched), the full suite.

**Verdict: approve with suggestions.** Behaviour is correct as read and as run; no blocker. One live-tier test is red because of this commit (F1) and one scored-output mutant survives (F2); both are small fixes.

CPG: considered, not relevant — the change is new Python in `cpg/ccg/` and no `cpg_ccg` graph is loaded for it; the reads were checked against the writer (`ccg/assemble/rows.py`) and `ddl_v1.cypher` directly.

Checks run (all from `cpg/`, one pytest process at a time):
- the five new test files: 107 passed;
- `test_engine_reader`, `test_answer`, `test_render`, `test_snapshot_export`, `test_front_interpret`, `test_front_resolve`: 1214 passed, 6 deselected (live);
- `test_gate_content_snapshot_id{,_real}`: 47 passed. No file under the A8 `ASSEMBLY_CODE` set is in the commit (`git show --name-only` has nothing under `ccg/assemble`, `linker`, `packrt`, `ids`, `bundle`, `store`), so the snapshot id cannot have moved. Their hashes are not recomputed here;
- `-m live tests/test_engine_reader_live.py -k plans_section_5`: **red** (F1);
- mutation, on a scratch copy of `ccg/` + `tests/`, restored by copy: see F2 and the table in the Appendix.

## Findings

### F1 (major): the commit reddens a live test that needs no store

`tests/test_engine_reader_live.py:106-110` (`test_the_texts_are_the_plans_section_5_read_from_the_document`) walks every `reader.QUERIES` entry and skips only `reader._DATA`. C5b adds `_TESTS` (`symbol_facts`, `ran_in`, `coverage_runs`) to `QUERIES` but not to that skip, and those texts are not in P1-graph §5. I ran it: `AssertionError: symbol_facts`. It is marked `live` but touches only the plan file, so it fails whenever the live tier is selected, throwaway or not. The commit's "suite green" claim is the offline tier (`live` is deselected).

Fix: skip `reader._TESTS` there, as `_DATA` is skipped, naming where its rows are pinned. The same module's per-name parametrisation over `EXPECTED` (it now carries the three names via `test_engine_reader.py`) will run them on a throwaway, but the planted `mini_rows` has no `Test`, `RAN` or `CoverageRun`, so that proves syntax and tuple shape only. Question 6: they are valid FalkorDB Cypher by inspection. The labels, properties and edge match what the writer emits (`Symbol` props `repoId unitId qname path lineStart testKind changeCount complexity`, `rows.py:92-93,739-742`; `Symbol -RAN-> Symbol {runId}`, `rows.py:996`; `CoverageRun` props `runId repoId commit collectedAt tool status builtCommit`, `rows.py:972-975`; the `symbolId` and `runId` indexes exist in `ddl_v1.cypher`). The reads take their column positions from the existing `calls_in`, `to_in`, `via_in` and `name_in` widths (9, 6, 10, 8), which I checked against `reader.py:91-95`. What is still unchecked is a row-level read of `ran_in` and `symbol_facts` on a store holding a merged run. C3's live tests or the C6 gate should assert that; say which.

### F2 (major, test gap; code correct): a possible entry point can inflate the score and nothing notices

`tests_map.py:_code_entries`: `cross = any(facts[o].repo_id != f.repo_id for o in confirmed)`. Mutating it to `confirmed | possible` survives both new suites (`M9`, Appendix). With confirmed same-repo entry points plus one possible cross-repo one, the mutant adds the +1 cross-component point from reach that is "shown but never scored" (ml §8.4). V21 catches it only when `reachEntryPoints == 0`. This is the silent-corruption argument you asked for: a score factor that is wrong by one point, valid against the schema and V21, reordering the ranked list.

Fix (tests, `tests/test_engine_tests_map.py`): plant an untested function with one confirmed same-repo entry point and one possible cross-repo one; assert `crossComponent is False` and `score.reach == 1`. Expected values from §8.4 bands, not from `reach_points`.

### F3 (minor): the schema label stays 1.3 while its shape grew

`answer-v1.schema.json` gains a top-level `testMap`, three `TestEntry`, `CodeEntry`, `CoverageRunEntry` defs, and widens `useCase` and `algorithm.id` to enums. Old 1.3 documents still validate (a superset), but a 1.3 document no longer has one shape, and a 1.3 consumer rejects a test answer. Question 2: the plan assigns 1.4 to "change, sections, overlay stamp" (§3.5), and `testMap` is not in §3.5 at all. B4 set the precedent of adding an optional `recipe.overlay` under 1.3 (ledger, B4). A bump now would force D2's rework, so not bumping is defensible, but it should be a stated decision, not a side effect. Ask `architect` or `teco` for one line in plan §3.5 ("test map: additive, optional, under 1.3; D2's 1.4 folds the version"). Also note the schema does not tie `testMap` to the test use cases (only V21 in code does), so an external validator cannot check it.

### F4 (minor): the plan text and the build disagree on the reach; disclosed in code, not in the plan

Question 1. §3.5 says "Walk: ... unbounded test column" and §3.3 says "reverse reach ... without the default depth bound"; the build uses a separate call-level BFS (`tests_map.reverse_reach`, no flow gate) and says so in its docstring, README row and ledger. Where it differs from the impact walk, from reading `bfs.py` rows and `tests_map.Callers`: (a) it follows every call, name and link hop regardless of `flowAvailable`, so a Python test that reaches `f` through a wrapper at distance 2 is `confirmed` here while the walk demotes that hop to `possible` (A8, `flow-unavailable:<lang>`); (b) it does not follow DATA or contract-read hops (a test that reads what `f` writes, or receives `f` as a callback value, is not a test of `f` here, but is an impact item). For AC-14 ("every test that exercises the changed functions"; `possible` = "unproven links") (a) is the more correct reading and (b) is the right exclusion. This is an improvement, not drift. Not run: a head-to-head over a real graph. Action: replace the §3.5 wording with the call-level reach (one line), so the plan is not the stale party. The `distance` of a `confirmed` hit is the shortest *confirmed* path, which can exceed the shortest path (documented in the docstring); say so in the answer notes or leave it.

### F5 (minor): scope cuts and aliasing, mostly fine

- Question 3: neither AC-11 nor AC-14 requires a preview test map, and row C5b does not mention overlay. `NotBuilt` for a `change` plus `overlay` (`common.py`, `ask_change`) is disclosed (ledger, README row). Inconsistency: a symbol anchor with `overlay` is answered on the preview graph (`test_a_preview_overlay_reads_that_preview_graph`). That is coherent (the preview shares `assemble_and_load`) but means only the change form is refused; the refusal message and README cover it. Fine.
- Question 4: `--fail-on` for a test answer raises `BadRequest` (`cli/main.py:44`), loud rather than a silent exit 0. It is raised after the answer is written (`run`, lines 147-152), so the caller gets output then an error. Move the check before the ask, or accept.
- Question 5: aliasing `test-coverage` to `test-map` (`draft.py:18`, `resolve._canonical`) is §3.4's D routing pulled forward, not in the ledger's C5b paragraph. Consequences: the interpreter prompt (`prompts/interpret.txt:4`) still tells the model the use case is "not built yet" and the grammar enum is untouched, so the model can never emit `tests-for-change` (the parser words "tests for X" can). Untouching prompt and grammar keeps the provenance hashes; that is a reasonable cost. Add the alias to the ledger so D2 does not rediscover it.
- `clients/common.py:8` docstring still lists `"impact" | "depends-on"` only (nit).

### F6 (nit): determinism, question 7

No finding. Every set is iterated through `sorted(...)` before it drives order or reads (`reverse_reach`, `Callers.of`, `read_*`), dict order only feeds `canonicalize` (`tests`, `code`, `runs`, `anchors` all sorted by a total key ending in a unique id), the cap cut is on a deterministic order, and there is no float or clock in the path. `impacted` merging across anchors picks by `(status != confirmed, distance)` with equal keys giving equal output. One dependency: the cap cut keeps `symbol_anchors` in the caller's order, so with more than 200 anchors the cut set depends on `res.anchors` order; that list comes from the change resolver, which I did not trace.

## What is solid

- `reverse_reach` is level-synchronous, terminates on cycles, errors (never truncates) past `LEVEL_GUARD`, drops mention edges, and excludes self-calls and the start. Its callers read is memoised, and the tests pin that.
- V21 checks the parts a schema cannot say (score sum, bands, tier rule, disagreement rule, merged/stale vs built commit, role = anchor), and each fact row is shape-checked as untrusted store input.
- Score bands, ordering and the "possible reach shown, never scored" tier match ml §8.4 (read against the doc).
- The change under `ccg/assemble` etc. is nil, so the A8 snapshot id is untouched.
- README rows match the code (the tests row, the `change` anchor and `--fail-on` clauses of the clients row; the front row is unchanged and still true).

## Open questions

1. F3: is "additive under 1.3" the intended contract, and where is it recorded (plan §3.5 or the ledger)?
2. F1: who adds the live row-level check of `ran_in` and `symbol_facts` against a store with a merged run: C3's live tier or the C6 gate?

## Appendix: mutants run by me

Scratch copy (`ccg/`, `clients/`, `packs/`, the five test files and helpers), original restored by `cp` after each; the files were diffed equal to the repo afterwards. Suite: `test_engine_tests_map.py` + `test_answer_testmap.py` (61 tests).

| Mutant | Result |
|---|---|
| M1 `_recent_change` cap 2 to 1 | killed (2 tests) |
| M2 drop `sure and` in the confirmed search | killed (5) |
| M3 `distance` min to max over anchors | killed (1) |
| M4 mention edges followed | killed (1) |
| M5 `merged_repos` counts stale runs | killed (1) |
| M6 self-call kept as a caller | survives; equivalent, `reverse_reach` already drops the start (`anyd[start]=0`) |
| M7 reach band edge 9 to 10 (`answer.py`) | killed (2) |
| M8 complexity band 15 to 14 | killed (1) |
| M9 `cross` over confirmed or possible entry points | **survives (F2)** |
| M10 code scope: anchors last | killed (1) |

The "31 mutants killed" claim is plausible for this suite (8 of the 9 non-equivalent mutants I tried died, each on a named test); I did not see the implementer's table, so I did not count 31.
