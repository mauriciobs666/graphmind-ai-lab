# Connected code graph P3 increment C (test map): C6 acceptance gate, test report

> **Status:** archived · **Owner:** `qa-engineer` · **Tracks:** C-1001 (P3 C6, QA half)

## Summary

Plan: `docs/test-plans/connected-code-graph-p3-c.md`. Run 2026-12-18/19 at commit **`6551ff1c459a965eb2565f1a9e68701a7c0187a2`** (real repository HEAD for the whole measured run, checked before and after both the coverage run and the build), on a throwaway store `ccg-falkordb-tw-16391` that this run started and stopped by exact name (no other store addressed). Real CLI (`clients.cli.main`), real MCP server (`clients.mcp.server`, stdio client), real Joern build of this repository, real `run_coverage.sh`.

**Verdicts.** AC-14 map / tests-for-change (static and with data) / stale: **partial pass** (core behaviour correct on real rows, three real defects D-1, D-2, D-3 and the unrun sample rows below). AC-14 kinds and the raise-injection recall sample: **not run**. AC-11 test map: **partial** (parser forms, three clients, Markdown pass; free-prose route blocked, no egress broker). No blocker for increment D; D-2 and D-4 should be fixed before AC-14 is closed.

CPG: considered, not relevant — this is an execution gate of a built feature; the evidence is the live ccg store itself, not a `cpg_*` graph.

Deviations from the brief (stated up front):
1. **Clone harness.** The clients take manifest, repository root and work area from fixed in-tree paths and a manifest `coverage:` key names one in-checkout report per repository (B6 report O-1). The gate ran from a scratch `git clone` of the repository at the measured commit (`<scratch>/c6/root`); the only change is a 3-line `coverage:` key in the clone's `cpg/ccg/system.yaml`. The real tree was not edited and nothing was committed anywhere by me. See D-6.
2. The three reports `run_coverage.sh` writes were merged into one (disjoint paths, asserted) because of D-6.
3. **A commit landed mid-run once.** My first coverage run started at `a12967b5`; three commits by others (`90d21dad`, `7b1d4c1b`, `6551ff1c`, 23:16-23:17) landed during it. Per the brief I redid it. The second run (this report) had no commit during or after. The first run's output was kept and used as the genuine "older commit" stale run (TP-020).

## Measurements

| Item | Value |
|---|---|
| `run_coverage.sh` (run 2, valid) | llm-gateway 59 s (1113 passed), model-bench 81 s (3674 passed, 2 xfailed), falkor-chat 111 s (3793 passed, 2 skipped), about 4.5 min wall; exit 0 each |
| Coverage importer | 1 `CoverageRun` `merged`, 105,755 `RAN` edges, `contextsMapped` 4479, `contextsUnmapped` 0, `filesUnmapped` 0 |
| Refresh (merged scenario) | **2148 s** (35.8 min): build 1043 s, resolve 324 s, link 569 s, assemble 20 s, load 13 s; 1395 fresh, 0 stale-kept, 0 not-mapped; peak RSS 2.17 GB |
| Refresh (stale scenario, same units) | 2071 s: no reuse of the first build's bundles |
| Store census | 19,586 `Symbol`; `testKind` unit 8420, integration 200, e2e 26; the `Test` label count is 0 (documented: only `testKind` is loaded) |
| Preview build attempt | failed after 2078 s (D-5) |

## Results

| ID | Result | Evidence |
|---|---|---|
| TP-001 | pass | seven offline test-map files: 190 passed |
| TP-002 | pass | see Measurements; HEAD unchanged during run 2 |
| TP-003 | pass | refresh exit 0, one merged run, zero unmapped contexts |
| TP-010 | **fail (D-4)**, parity pass | `CCG_REQUIRE_LIVE=1 pytest -m live tests/test_engine_reader_live.py`: **85 passed, 1 failed**. Real rows through `CypherReader` as the engine role: `symbol_facts` 4 ids -> 4 rows of width 9 (str x5, int, `None` testKind, int, int), `ran_in` 4 ids -> 1 row of width 2 (anchor `Service._embed`, one test id; the other three anchors have none), `coverage_runs` 1 row of width 7 (merged, `builtCommit` equal to `commit`). Shapes match what `tests_map.py` validates. `tests/test_coverage_live.py`: 1 passed |
| TP-011 | pass | census above |
| TP-012 | pass | `tests-for-change` on `ConfigSource.get`: 7437 tests, 268 `confirmed/both`; the store's own `RAN` truth for the anchor is 268; **0 missing, 0 mismatch**. `_dir_problem`: truth 285, 285 `confirmed/both`, 0 missing. `Service._embed`: 8 tests = 7 `possible/static` (distance 2) + 1 `confirmed/runtime` (no distance, not statically reached) |
| TP-013 | pass with D-2 | `kb_sync_cmd` (no tests, no callers): `neither`, `tier scored`, score 3 = reach 0 + security 0 + recent change 2 (`changeCount` 3) + complexity 1 (complexity 14, band 5-14), matching ml §8.4 bands; security stated 0 "not analysed". `_env_flag` complexity 2 -> 0, `changeCount` 0 -> 0. Reach points above 0 and the possible-only tier could not be produced from real rows (every real, non-test entry point that is reached is `RAN`; the only others are `cypher-mcp`/`mcp-monitor`, whose callees are statically reached by every test): offline only |
| TP-014 | pass for direct tests, **fail for rendered ones (D-1)** | `composerNoticeFor`: 14 tests, all `confirmed/static`, distance 1, all in `composerNotice.test.ts` (the file has 14 `it` blocks) |
| TP-020 | pass | second refresh with the first run's sidecar (commit `a12967b5`, a genuine older-commit run): `CoverageRun` `stale`, `builtCommit` `6551ff1c`, `RAN` count 0; answers carry the run listed `stale`, `runtimeData false`, no disagreements, the runtime-only test gone; Markdown prints "stale, listed and not merged" and "Runtime data unavailable (needs per-test coverage): static reach only" |
| TP-021 | partial | the unavailable text was observed with a stale-only run; a graph with **no** run at all was not built (a third 35 min refresh) |
| TP-030 | pass | MCP `ask` bytes equal CLI bytes for 5 requests/questions (`cmp`); `--question` forms equal the structured request's bytes |
| TP-031 | pass | "tests for X", "tests-for-change X", "untested X", "test map X", "test coverage X" -> the right use case; the last four forms give equal bytes pairwise as expected (`tests-reach-v1`) |
| TP-032 | **blocked** | free prose exits 2 `model-unavailable` / `BrokerUnavailable` (the egress broker is not running; I did not start it). The error is typed and loud. Known from the C5b review: the interpreter prompt still says the use case is "not built yet" and the grammar enum has no `tests-for-change`, so the model route cannot reach it until D2 |
| TP-033 | pass | `--format markdown` and `text` for both use cases: sections Tests, Untested code (riskiest first, score reasons), Code a test reaches, Coverage runs, Runtime data |
| TP-040 | pass | every ask twice (6 question forms, 3 structured, change-by-patch, MCP): identical bytes |
| TP-050 | pass | `change` anchor with `--overlay`: exit 2 `not-built` "tests-for-change of a change is answered on the live snapshot; the test map of a preview is not built in this phase"; without overlay, a `patch` change answered (anchors = `Service._embed`, answer equal to the symbol answer, twice identical). `base-not-built` for `HEAD~1`..`HEAD` as expected |
| TP-051 | **blocked (D-5)** | no preview could be built; a symbol ask with an unknown overlay is `preview-expired` |
| TP-060 | pass, see below | |

### TP-060 mutation

On a scratch copy of the clone's `cpg/`, restored by `cp` and checked by `cmp` against the repository files (equal, both).
- **A**, `ccg/assemble/rows.py:973`, stale check `head == run.commit` -> `head is not None` (every run would merge): the offline suites (11 files, 359 tests) **notice**: 2 fail (`test_a_run_at_another_commit_is_listed_as_stale_and_merges_nothing`, `test_a_fresh_and_a_stale_run_are_both_listed_and_only_the_fresh_one_merges`). The acceptance check that would notice is TP-020 (stale shown as merged with 105k edges); not re-run on the mutant (needs a rebuild).
- **B**, `ccg/engine/tests_map.py:99`, `ran_in` argument `need` -> `need[1:]` (the first anchor loses its runtime tests, schema-valid): **8 offline tests fail** (engine and clients suites). The acceptance check is TP-012's `RAN` truth comparison; it was not re-run on the mutant (the store then held the stale graph).
- The one baseline failure in that scratch run (`test_the_shipped_manifests_are_unchanged_by_the_new_key`) is caused by my clone's added `coverage:` key, not by the source.

## Defects

**D-1 (moderate, AC-14 "none missing"): a test that reaches a function only by rendering a component is not found.** Repro: `ask tests-for-change` symbol `salesperson/src/components/message/composerNotice.ts::composerNoticeFor` lists 14 tests, all direct. `salesperson/src/views/ChatView.test.tsx:426` (`threads t into composerNoticeFor() ...`) renders `<ChatView />`, whose body calls `composerNoticeFor` (`ChatView.tsx:79`, the call site exists with a `CALLS` edge). The test has no edge to `ChatView` because a JSX element is not a call (graph: 0 `CALLS` from the test file to `ChatView.tsx`). Expected: listed `possible` or `confirmed`. Actual: missing. Planted direct cases pass; React component tests are a real class of TS tests.

**D-2 (major, correctness of the disagreement list): runtime data is per repository, not per measured component.** `run_coverage.sh` measures `llm-gateway`, `model-bench`, `falkor-chat/server` only, but the single `CoverageRun` is for repository `graphmind-ai-lab`, so every symbol in the repository gets `runtimeData: true`, and code in components never measured is reported `static-only` (reached by a test, never run). `test-map` of `keyholder.py::write_in_home`: 50 of 58 classified functions are `static-only`, in `claude/`, `coordination-graph/`, `decision-models/`, `salesperson/`, `skills/`; `cypher-mcp/server.py::render_cell` and `_scan_leading_trivia`: all impacted code `static-only`. Expected: runtime half "unavailable" for paths no run covers, or the run scoped to its measured paths. Actual: false coverage-gap claims.

**D-3 (moderate, usability; AC met by the letter): the `possible` set is almost every test.** `ConfigSource.get`, `write_in_home`, `_default_transport`, `render_cell`, `_scan_leading_trivia` each list **7437** tests (all unit and integration tests), 7355 of them `possible` at distances up to 15 (`render_cell`: 82 confirmed, 7355 possible; distance profile 8, 8, 66, 44, 1635, 2125, ...). One ask is 3.09 MB of JSON. Name-matching hops through common names make the reverse reach a hub. The tests list has no cap (only the code list does). The confirmed core is correct and small, so "none missing" holds, but "which tests does this change reach?" is not answerable by reading it.

**D-4 (minor, test): a live test is red.** `tests/test_engine_reader_live.py::test_explain_of_every_text_seeks_an_index_never_scans_a_label_except_the_two_by_design` fails: `coverage_runs` plans `Node By Label Scan | (r:CoverageRun)`. The scan is harmless (one row per run) but the test's `by_design` set (`cp_keys`, `snapshot`, `file_by_suffix`, `skipped_by_suffix`) was not updated; the analyst's F1 fix covered only the section-5 test. Repro: `CCG_REQUIRE_LIVE=1 pytest -m live tests/test_engine_reader_live.py` on a throwaway. `symbol_facts` and `ran_in` do seek indexes.

**D-5 (moderate, unconfirmed cause): a preview of a system whose manifest has a `coverage` key fails after 35 min with a value-free error.** `preview create --repo graphmind-ai-lab --base 6551ff1c --patch planted.patch` -> exit 2 `preview-failed` "the preview failed (RefreshError)" after 2078 s, nothing left in the store. Probable cause by reading (`ccg/overlay.py` assembles with the scratch repository's paths, `ccg/pipeline.py:read_coverage` then needs `<checkout>/.c6cov/coverage.json`, which is untracked and not in the scratch commit): not isolated by experiment (each try is 35 min). Expected: a refusal before the build, naming the coverage file. TP-051 is blocked by it.

**D-6 (moderate, integration gap): the manifest names one report per repository, the script emits three.** `run_coverage.sh` writes `<out>/{llm-gateway,model-bench,falkor-chat}/coverage.json`; `coverage:` takes one `report`/`sidecar` pair, inside the checkout. Loading C4's output into the one repository needs an external merge and an in-tree (or tracked) location. C4's "three files load through C3's importer" holds per file, not for the shipped manifest.

**D-7 (minor): a file-level test map is not askable.** `{"useCase":"test-map","anchor":{"kind":"location","repo","path":"llm-gateway/src/llmgateway/ownercheck.py"}}` -> exit 2 `anchor-unresolved` detail `no-line-or-symbol`. The map works per symbol.

Observations: a confirmed runtime-only test sorts after the 7 statically `possible` tests in the Markdown list (order is by path); `read_runtime_tests` docstring says "merged runs only" but the `ran_in` query does not filter (stale runs have no edges, so it holds); three other-agent commits landed within four minutes of a coverage run despite the quiet-tree request (process risk for every future gate: a coverage run is void at any commit).

## Coverage and gaps

Covered live: reader parity on real rows; merged and stale runs; untested/scored case; direct Python and TS tests; three clients; determinism; Markdown; overlay refusal; two mutants. **Not covered:** AC-14 raise-injection recall sample (20 functions), test-kind confusion matrix (~50 hand labels), planted "expected set exact" fixtures row, score reach points above 0 and the possible-only tier on real data, a graph with no coverage run at all, symbol-anchor with a real overlay (D-5), free-prose routing (no broker), `--fail-on` on a test answer, MCP `refresh`. Scale: one repository, 35 min per build.

## Recommendations

1. Fix D-2 first (scope runtime data to measured paths, or per-component runs); then D-1 (JSX element as a reference edge for TS) and D-3 (cap or rank the `possible` tests; collapse hub hops).
2. `architect`/`devops`: let the manifest take several coverage entries per repository (or have `run_coverage.sh` emit one merged report) and allow a path outside the checkout; make `preview create` check the coverage file before building.
3. Add `coverage_runs` to the live EXPLAIN test's by-design set (D-4).
4. Add a cheap no-op refresh path for gates (a second refresh re-did all 35 min), and a `--manifest`/work-root override so a gate needs no clone.

## Artifacts

Plan `docs/test-plans/connected-code-graph-p3-c.md`; this report. Scratch (outputs, scripts, the clone, both coverage runs) under `/tmp/claude-1000/s/545725601446/scratchpad/c6/`. The throwaway `ccg-falkordb-tw-16391` was stopped and removed by name. Nothing was installed in a component; nothing committed.
