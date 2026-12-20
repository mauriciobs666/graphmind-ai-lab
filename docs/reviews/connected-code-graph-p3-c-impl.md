# Review: ccg P3 increment C, C5b test-map operators (implementation)

> **Status:** archived · **Owner:** `analyst` · **Tracks:** C-1001 (P3 C5b)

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

## Rework implementation

> Pass 2, 2026-12-19. Commits `6e2b8506` (T1), `ef49f9f0` (T5), `e45dc90d` (T2), `fbb18a39` (T3), `0a7d0576` (T7), `671d4599` (T4), `403146eb` (T6), against `docs/plans/connected-code-graph-p3-test-map-rework.md` and its review `docs/reviews/connected-code-graph-p3-test-map-rework.md`. T0 (`9cbbb3fa`) is the pre-code expected set; `git log` shows `tests/fixtures/ac14_planted/` touched only by that commit, so no step edited its own expectations. The C5b findings F1 (live section-5 test, now green: run) and F2 (M9) were fixed in `441046da`, outside this pass. Root `REVIEW.md` applied; there is no `cpg/REVIEW.md`.

**Verdict: needs changes.** No blocker; three majors (R1, R2, R3), each a few lines to fix, and each bites at T8 (a live refresh and a user-facing answer). **Stopping condition** (falsifiable, re-gate of R1-R3 only): (a) no string in `cpg/ccg` or `cpg/clients` says the unlisted possible tests are in the recipe, unless an answer field, request flag or query returns them, and a test pins the new wording or mechanism; (b) a set-but-empty `CCG_MANIFEST`, `CCG_WORK_ROOT` or `CCG_REPO_ROOT` (and an empty `--work-root` etc.) raises `BadRequest` in `clients/common.py`, with the inverted `test_unset_and_empty_overrides_are_the_defaults`; (c) `check_coverage_files` raises `CoverageInputError`, before any scratch or build, for a report that is not JSON and for a `measuredRoots` entry no report file lies under, each with a test that goes red when the new check is removed.

CPG: considered, not relevant — new Python in `cpg/ccg` and `cpg/clients`, no `cpg_ccg` graph is loaded for it; every claim was read in source or run.

Checks run (from `cpg/`, one pytest process at a time, targeted): the T1-T5 coverage, planted, scope and cap files plus `test_coverage_*` 221 passed; clients, overrides and previews 214; `test_normalize_jsx`, `_name_linked`, `test_self_audit_draw` and the slice equivalence file 95 passed (1 deselected); test-map, render, reader, overlay, snapshot-id 291; TS fixture and contact files 299. `-m live ... plans_section_5` green. Not run: the live tier (no throwaway store), `tests/test_no_network.py`, the full suite, any Joern parse (so the T7 restamp is not re-derived, see R4).

### Findings

**R1 (major, verified by reading and by a repo-wide grep): the cap sentence's second half is false.** `render/common.py:415` says "N further possible tests not listed (nearest at distance d); the recipe lists them." The recipe of a test answer is `{"algorithm", "queries": reader.recipe_queries(), "guards"}` (`engine/tests_map.py:431`): the Cypher texts that were run (`symbol_facts`, `ran_in`, the call-level reads), not a list of tests. No document field, request flag or query returns the cut tests; the plan's own line 123 carries "a request flag to lift the possible-test cap" as unbuilt. The only test (`test_possible_cap.py`, renderer row) asserts the string itself. A reader who follows the sentence finds nothing to follow, and the disclosure that the stakeholder's cap approval rests on is then half untrue. Fix: say what is true ("...not listed; this build has no way to list them" or, if the stakeholder wants them reachable, build the flag or an `unlistedPossibleTests` count by repository now); one of the two before T8 writes the AC-14 report. See Open question 1.

**R2 (major, verified: ran it): an empty override silently selects the live defaults.** `work_root_path`, `manifest_path` and `repo_root_path` use `if not value`, so `CCG_WORK_ROOT=""` (an unset shell variable in a gate launcher: `CCG_WORK_ROOT=$GATE_WORK`) returns `cpg/.ccg-work`, `CCG_MANIFEST=""` the live `system.yaml`, and `--work-root ""` goes through `_overrides_env` as `""` to the same fall-through. `test_client_overrides.py:60` pins that as intended. The plan's reason for T6 is gate isolation (§2.5: "the work-root half must be real"); a launcher typo then refreshes into the live bundle store and takes the live lock, with no error. Fix: distinguish unset from empty (`value is None` unset; empty raises `BadRequest("CCG_WORK_ROOT is set but empty")`), invert that test's second row, add the CLI flag row. Minor companion: a work root named `.ccg-work` skips every mode and owner check (`work_root_path`; `atrest._is_work`), and I probed that a symlink named `.ccg-work` is accepted; the plan chose that rule and the variable is launcher-trusted, so it is stated, not asked. Nothing stops `CCG_WORK_ROOT` from naming the live `.ccg-work` with a manifest copy of the same system name; also launcher trust.

**R3 (major, verified: ran it): `check_coverage_files` refuses less than its docstring says.** It checks that both files exist, are regular and inside the checkout, and that the sidecar parses (`pipeline.py:check_coverage_files`, via the importer's private `coveragepy._sidecar`). I fed it a report containing `{not json` and, separately, a sidecar whose `measuredRoots` has no report file under it: both pass; `coveragepy.read_run` then refuses them in `assemble`'s first statement, after the build (the D-5 shape the step exists to remove: about 35 minutes into a refresh, 3 units in a preview). The docstring claims "a coverage input that `read_coverage` would refuse for a reason of the files themselves". Fix: call the public `coveragepy.read_run(report, sidecar, repo_id=..., fmt=...)` in the check (a few MB; one extra parse), which also removes the cross-package use of the private `_sidecar` (my answer to question 2: not acceptable as a long-term name; if the cost of parsing twice matters, publish `read_sidecar` instead, but then the root-versus-report refusal needs the report anyway). Test: a malformed report and a root with no file, each refused before `scratch_commit`; mutant: revert to the sidecar-only check.

**R4 (minor): T7 evidence gaps.** (a) The plan's done-condition "every TS impact answer that changed is reported" has no report in the commit, tests or ledger; I ran the TS fixture and contact files (299 green) but that shows they did not break, not that none changed: owed to T8's report. (b) "E2's three-way record exists": the only record is one README sentence (`extractors/joern/README.md`, "a call argument is `TEMPLATE_DOM`"); no probe is stored, and the label collides with the ledger's unrelated E2 unit. (c) The restamp's `method` says container-sandbox parse, the plan said "the draw's existing parse method (local joern-parse)": a stated deviation with the same populations (379, same ids hash). I did not re-run a Joern parse. The check values equal the draw's by construction (Python is untouched at 0.8), and `test_a_restamp_records_a_check...` compares them to the draw, so it cannot tell a real parse from a copy; this property predates T7. Say so rather than treat the restamp as independent evidence.

**R5 (minor): V21 is looser than the answer's rules in three places (read, not run).** (a) `_check_possible_cap` does not require exactly the cap many `possible` tests when `possibleTestsNotListed` is present, nor `nearestUnlistedDistance` at or above the largest listed possible distance (the sort puts distance first, so both always hold for a real answer); (b) `_check_unmeasured` for `tests-for-change` accepts an anchor that is listed unmeasured while a `runtime`/`both` test names it, and `with_edge` is built from `t["anchors"]`, which over-approximates (a `both` test may have its edge to another anchor); (c) the schema marks `possibleTestsCap` optional while V21 requires it, so an external validator cannot reject its absence. Each is a one-line V21 add with a mutant; none is wrong output today.

**R6 (minor): T5's second done-condition has no test.** `grep -rl run_coverage cpg/tests` is empty: nothing ties the script's emitted `measuredRoots` to its emitted report paths (the script prefixes paths with the component dir and writes `comp_root`; the importer refuses a mismatch). `bash -n` and `--help` (both options present) pass. The first real run is T8; a synthetic-report test of the script's python block would catch a typo in `comp_root` offline. Also: `--out` default creates `cpg/.ccg-work/coverage` with `mkdir -p`, which may create `.ccg-work` at umask mode when absent, and a `.ccg-work` root is accepted unchecked (R2); not run. `measuredRoots` cannot name the repository root (`.` refused), so a single-package repository root cannot be a root: acceptable, state it in the README row (T9).

**R7 (nit):** `MEASURED_SUFFIXES` is in `ccg/answer.py`, the plan says `importers.coveragepy`; the importer filters nothing by suffix, so the constant has one home but a comment pointing at the importer. The ledger's "E2" and the plan's "E2" are two things.

### The ten questions

1. **Done-conditions.** T1 yes (refusals, two entries, stale roots; M1, M12, M14 killed). T2 yes (planted rows, null roots, edge clause, `unmeasuredAnchors`; M2, M11 killed). T3 yes (1000-hub, exactly 200, confirmed beyond, V21; M13, M3 killed). T4 yes (E1 patch red/control green in `test_coverage_pipeline.py`; `PreviewFailed` message test); R3 limits its reach. T5 partly (R6). T6 yes (paths asserted; M6, M7, M8 killed); the README config row is in T9. T7 partly (R4a,b). T0 sets untouched.
2. **Cross-step.** T1 refusal (root needs a report file under it, `.py` or not) and T5 output (one package root per component, paths prefixed) agree for the three components; every directory under the three package roots has `__init__.py` and none is named `tests`, so T2's root-prefix rule does not hand a coverage-omitted file `runtimeData: true`. T2's V21 rule and T3's additions read independent fields and compose. Width 8: `reader.py:140`, `test_engine_reader.py:92`, `tests_map.py:read_runs` and the live row (`coverage_runs` is in the by-design label-scan set; live tier not run) are consistent, and the live test reads a list as a tuple, so `read_runs` accepts list or tuple. Schema 1.3: every new field is optional and `additionalProperties` is false, so old documents validate and a C5b-era 1.3 consumer rejects any new test answer (it always carries `possibleTestsCap`); the decision is recorded at parent plan line 237 and D2's 1.4 owns the fold. V21 now rejects a pre-rework test answer (no cap); none is stored.
3. **"The recipe lists them":** false, R1.
4. **T2 scope rule.** No silent false positive found: a symbol in a measured root with no test ran is `static-only` (intended); a `.js`/`.ts` path under a root is excluded by suffix; stale and other-repository runs measure nothing; null roots give data only by edge. Separators and case: paths are `/`-normalised by the extractors and the rule is case-sensitive; neither differs on Linux, and nothing converts a Windows path. A false negative remains by design for a measured package file that coverage omits (none exists now).
5. **T3.** Key `(distance, repo not an anchor's, repoId, path, symbolId)` is total; a shuffled input gives identical output (run); the cap is global across anchors, not per anchor (distance orders them); `nearestUnlistedDistance = cut[0].distance` is right when ties straddle the cut (probe: 150 at distance 3 + 100 at 4, cap 200 gives 50 not listed, nearest 4; 250 at 3 gives 3). `anchor_repos` plumbing killed (M3).
6. **T4.** Refresh: the check is the first statement of `_run`, after the lock and broker grant (closed in `finally`) and before the sweep; preview: after manifest load, before `scratch_commit` and `_previews_dir`. Nothing is built or written before it. Check-then-read is a TOCTOU, acceptable: `read_coverage` re-runs the escape check (`coverage_path`) at read time, and a swap after the check fails loudly, not silently. Messages carry `repoId` and the manifest-relative `rel!r` only (probe: the temp directory path is absent from the text; importer messages are code plus fixed phrases). The Client maps `CoverageInputError` ahead of the generic branch (`common.py:819`).
7. **T6.** Checked above (R2). Symlink or wrong mode under another name is refused by `lstat` at construct time, and `atrest` re-checks the root of a non-`.ccg-work` area on each use, so a swap after construct fails; `CCG_REPO_ROOT` must be a directory, paths are manifest-normalised relative, and the coverage escape check is under test with overrides (`test_..._symlinked_coverage_file_outside_the_checkout_is_refused_under_the_overrides`); `check_stale` does not read the work root. The MCP server calls `Client()` at start, so a bad override stops it (exit 2); clients built later read the same process environment.
8. **T7.** Line from `name.start` via the newline-offset index is right (`bisect_left` over `\n` offsets counts earlier newlines); I compared it with `name.loc.start.line` on 221 tags of the stored `salesperson` astgen output: 0 differences, 0 omitted `loc`. Across 1465 opening tags in the local astgen outputs `name.start` is always present and the 12 member tags always carry `property.name`, so the direct indexing does not crash. A multi-line tag is placed on its name's line (inside the function's span in practice); a template literal holds no JSX node; `.js` files go through the same path; a tag whose name a local variable shadows is a `possible` name-match to every same-named symbol (accepted; the cap bounds the effect); `<_Foo>`/`<$X>` are treated as components, as React does. Restamp: R4c.
9. **Snapshot id.** Only `rows.py` and `manifest.py` are in `ASSEMBLY_CODE`, so the id moves once (T1); no test in `cpg/tests` pins a literal current id (grep: `test_gate_live.py:90` compares against a store-written one; the two pin tests compare two builds). In `cpg/eval`, `preregistration.jsonl` ids are historical records of earlier commits and `data_score.require_dev_result` refuses a held-out run on another id, moot while the list is spent; nothing in `cpg/eval/` changes behaviour.
10. **Mutants, run by me on copies** (scratch copy of `ccg/`, `clients/`, `importers/`, `extractors/`, `tests/`, `-B`, original restored by `cp` and `cmp`; the repo tree was never written): see the table.

| Mutant | Step | Result |
|---|---|---|
| M1 importer root prefix without the `/` boundary | T1 | killed (`..._refused_on_a_path_boundary`) |
| M12 `read_coverage` reads only the first entry | T1 | killed (`two_entries_..._in_entry_order`) |
| M14 stale run rows lose `measuredRoots` | T1/T2 | killed (`stale_run_node_carries_its_measured_roots`) |
| M2 `.py` suffix rule dropped | T2 | killed (`only_a_py_file_under_a_root_is_measured`) |
| M11 V21 ignores the edge clause for an unlisted anchor | T2 | killed |
| M13 V21 cap `>` to `>=` | T3 | killed |
| M3 `anchor_repos` emptied (silent plumbing) | T3 | killed (planted `HUB1-0`) |
| M4 head side reads coverage from the scratch repository again | T4 | killed (E1 control) |
| M5 refresh check removed | T4 | killed (`..._stops_before_the_sweep`) |
| M6 refresh drops `work_root`; M7 preview drops `repo_root` | T6 | killed, killed |
| M8 `check_stale` drops `repo_root` (silent argument of my choice) | T6 | killed (`..._reads_the_same_manifest_and_repo_root`) |
| M10 JSX owner is the outermost function | T7 | killed (`..._innermost_one`) |
| M9 JSX line via `bisect_right` | T7 | survives; equivalent (differs only if a name starts on a `\n`) |

Thirteen of fourteen distinct non-equivalent mutants died, each on a named, relevant test. An early run of M8 reported a different failing test than a re-run; I cleared bytecode, ran with `-B`, and re-ran M1, M2 and M4-M8 with the same results (M10-M14 were run after the switch to `-B`; M3 was run once before it and killed by the planted hub case, which has no reason to be a stale-bytecode artifact); the repo tree stayed unmodified (`git status`). I did not recount the implementers' tables (14, 19, 18/19, 12, 9, 17). None of my mutants probes R2 or R3: no existing test constrains either.

### What is solid

- T0-before-code is real, and the planted hub, exact-200, straddling-tie and null-roots cases pass without any step editing its expectations.
- The `runtimeData` rule (root prefix on a `/` boundary, `.py`, merged runs of the same repository, or an edge) is stated once in `answer.runtime_data` and used by both the builder and V21, so they cannot drift; null roots degrade to unknown, not to an error.
- The cap is applied after status is decided, with a total sort key, and V21 reads the constant, not the document.
- The shared escape helper is one function used by `read_coverage` and the pre-check; the typed error is value-free (checked).
- Overrides reach every call site the plan names, and the CLI flags go through the same validation as the environment.

### Open questions

1. R1: the stakeholder approved the cap on the premise that the cut tests stay reachable. Is a truthful sentence enough, or must the cut tests be obtainable now (a request flag, or a per-repository count)? Scope is `teco`'s and the stakeholder's; I decided the wording must change either way.
2. R2: is a set-but-empty override an error everywhere (my reading of the plan's isolation purpose), or only for `CCG_WORK_ROOT`? I decided all three, as the cheapest consistent rule.

## Pass 3 (2026-12-19): re-check of R1-R3

Commits `a58a6e03` (R1), `5e834b2c` (plan carried item), `6d199829` (R2), `90b9bbea` (R3). Every line below was executed, not read; targeted pytest only, mutants on a fresh scratch copy restored by `cp` and `cmp`.

**Verdict: approve with suggestions.** The stopping condition (a)-(c) holds. Teco's decisions are taken as given: R1 a truthful sentence suffices; R2 empty is an error for all three variables and flags.

- **R1: fixed.** Unfiltered `grep -rn "recipe lists them\|lists them today"` over `docs`, `cpg/README.md`, `cpg/ccg`, `cpg/clients`, `cpg/tests` finds only this review's own quotations; `render/common.py:415` now reads "N further possible tests not listed (nearest at distance d)." with the count and distance both fields carry, and the plan's carried item no longer says the recipe lists them. The two remaining "recipe lists the walk's reads" hits are about `recipe.queries` and are true.
- **R2: fixed.** Run: `work_root_path`, `manifest_path` and `repo_root_path` with `""` and `" "` raise `BadRequest("<VAR> is set but empty; unset it to use the default")`; through `clients.cli.main.main`, `--work-root ""`, `--manifest ""`, `--repo-root ""` and `CCG_WORK_ROOT=""` in the environment each exit 2 with `bad-request` naming the variable. Mutant (`_override` back to `value or None`): 10 tests red in `test_client_overrides.py` (the helper, Client-from-environment and CLI-flag rows); restored, `cmp` equal.
- **R3: fixed.** Through `build_preview` with a patch change (my own probe test, in the scratch copy): a report of `{not json` raises `CoverageInputError: coverage (r2): coverage-report-invalid: not JSON`, and a sidecar whose `measuredRoots` is `["nowhere/pkg"]` raises `coverage-sidecar-invalid: a measuredRoots entry has no report file under it`; in both `scratch_commit` is never called, the build spy saw nothing, the store spy has no calls, and no `previews/` entry exists. The messages hold repository and code only (no filesystem path). Mutant (check reverted to `_sidecar` only): 4 repo tests (`..._refuses_a_report_that_is_not_json`, `..._a_measured_root_with_no_report_file_under_it`, and the two `unreadable_coverage_pair` preview rows) plus my 2 probes red; restored, `cmp` equal. The private `_sidecar` is no longer used by `pipeline.py`.
- **New check, `read_run` at check time.** No side effect: its source has no write, `open`, clock or environment access (grep of `inspect.getsource`); it is pure, reading two files and returning a `Run`. Double parsing at real sizes (C6 reports, `c6/cov/*`, with a `measuredRoots` added to a copied sidecar in the scratchpad): falkor-chat 35 MB 0.49 s, llm-gateway 19 MB 0.28 s, model-bench 59 MB 0.79 s, 1.6 s for the three, peak RSS 308 MB in this process. Not a problem for a 35-minute refresh or a preview. The one 115 MB whole-repository report in `c6/` (`root-cov-fresh`) is the old single-report shape, not the three-entry one. The old C4/C6 sidecars have no `measuredRoots` and are now refused by design, so T8 must run the T5 script anew (not reuse them).

**R4-R7 and T8.** R5, R6 (script output untested offline, so the first real run is T8's: read the three sidecars' `measuredRoots` against their report paths before the refresh), and R7 change nothing for T8. R4 is T8's input: its report must list every TS impact answer that changed under normalizer 0.8 (R4a, owed by the plan's T7 done-condition), and must not cite the restamp as independent evidence (R4c). No open decision remains.

## Pass 4 (2026-12-19): the D-8 fix (uncommitted)

**Verdict: approve with suggestions.** The fix is correct for both callers and its tests fail on the old code. No blocker. Run from `cpg/`, one process:
`tests/test_coverage_rows.py tests/test_coverage_pipeline.py` 70 passed; `tests/test_overlay_preview.py` 21 passed (the caller). No store.

**Scope.** `git diff -- cpg/ccg/assemble/rows.py cpg/ccg/pipeline.py` and the two test files, against `docs/test-reports/connected-code-graph-p3-c2-report.md` D-8.

CPG: considered, not relevant — read directly; no graph was queried.

**Is `commits` the head-side repository head in every caller?** `assemble` has two callers. `refresh`: `report.heads = {rid: local_head(path)}` for every repository
(`refresh.py:539`), passed through `assemble_and_load` (`:580`). `overlay._build_side`: `commits` is the side's map, the live heads plus the base commit (base side) or the
head or scratch commit (head side) of the changed repository (`overlay.py:175,230-241`). In both it is the commit the side is built at. The override applies only to a
repository the snapshot holds a unit of (`rows.py:521`), as the last test pins. `Repo.headCommit` is read nowhere outside `rows.py` (grep of `ccg/` and `clients/`),
so the change reaches only the coverage `fresh`/`stale` decision.

**Empty patch.** `scratch_commit(b"")` is refused with `PatchDoesNotApply` ("the patch does not apply to the base"), run on a scratch repository: the message is
right in effect and misleading in words. A patch that applies and changes nothing (`-a=1 / +a=1`) is not refused: it makes a scratch commit with the base's tree and a
different id (run: same tree, `commit != base`). The head side then reuses every unit (tree-keyed), `headCommit` is the scratch commit, and a run at the base commit is
`stale` though the code is identical: conservative, not wrong, and the same outcome as any patch.

**Tests.** `test_a_run_at_the_base_commit_is_stale_when_...` fails on the old code (the first header, `BUILT`, would give `merged`) and asserts `builtCommit` and
`headCommit`, not only the status; the control with `repo_heads={REPO: BUILT}` stays `merged`; the `"other"` and absent-repository cases pin the fallback and the
snapshot-holds-a-unit guard. No test passes for the wrong reason.

### Findings

**C-D8-1 (minor). `pipeline` test pins the argument only.** `test_assemble_passes_the_commits_...` stubs `build_rows` and gives `commits` equal to the unit's own commit, so
it cannot tell `dict(commits)` from the old first-header value (it fails only if the key is dropped). Add `commits` that differ from the unit's header
commit, or one `build_preview` test of a patch asserting the head side's `Repo.headCommit` is the scratch commit and the base side's is the base: the end-to-end
statement D-8 is about.

**C-D8-2 (minor). Refresh semantics.** For a repository whose every unit is `stale-kept` (a failed rebuild at the newest head), `headCommit` is now the local HEAD,
not the older commit its rows were built at, so a run at HEAD is `merged` against older rows. The docstring ("the commit its side is built at") is untrue for that case.
Either fall back to the first header for a repository with no fresh unit, or state the case in the docstring and the README row.
