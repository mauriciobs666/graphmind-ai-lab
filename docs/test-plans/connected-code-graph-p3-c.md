# Connected code graph P3 increment C (test map): C6 acceptance gate, test plan

> **Status:** active · **Owner:** `qa-engineer` · **Tracks:** C-1001 (P3 C6, QA half)

## 1. Scope and objective

Verify, by running the real clients against a real build of this repository, the two P3 rows that
increment C owns: **AC-14** (test map: untested set, tests for a change, kinds, risk ranking, stale
runtime data) and the test-map half of **AC-11** (plain-language question, grouped answer, Markdown
report). Sources: `docs/plans/connected-code-graph-p3.md` §3.3, §3.5, rows C1-C6 (§4.3), §5 rows
AC-14 and AC-11; `docs/requirements/connected-code-graph.md` AC-14, AC-11;
`docs/reviews/connected-code-graph-p3-c-impl.md` (open questions 6 and 7: the reader queries
`symbol_facts`, `ran_in`, `coverage_runs` in `cpg/ccg/engine/reader.py` never ran against rows holding
`Test`, `RAN` or `CoverageRun`); ledger `docs/plans/connected-code-graph-p3-coordination.md`
(C1, C2b, C3, C5a, C5b); `cpg/README.md` (build and answer; importer and `run_coverage` rows);
`cpg/importers/coveragepy/run_coverage.sh` header.

Not in scope: the 20-function raise-injection recall sample, the ~50-test kind confusion matrix and
the AC-24 free-prose accuracy (separate plan rows with their own data; reported "not run" below);
the unit/offline suites (the implementers' and the analyst's); increment D.

## 2. Environment and setup (all mine, all torn down by exact name)

- Throwaway store `ccg-falkordb-tw-<port>` from `cpg/infra/ccg-falkordb.sh --throwaway up`, with
  `CCG_CONFIG_DIR` and `CCG_CREDENTIALS_DIR` under `/tmp/claude-1000/s/545725601446/scratchpad/c6/`.
  Store 6390, `falkordb-dev` and every container I did not start are never addressed.
- The clients take the manifest, repository root and work area from fixed in-tree paths
  (`ccg/system.yaml`, `atrest.REPO_ROOT`, `cpg/.ccg-work`; B6 report O-1) and a manifest `coverage` key
  names ONE report per repository, inside the checkout. So the gate runs from a **local `git clone`
  of the real repository at the measured commit** (scratch; the real tree is not edited), whose
  `cpg/ccg/system.yaml` gains only a `coverage:` key. This is a stated deviation. The real
  `run_coverage.sh` runs in the real repository, its three reports are merged into one (disjoint
  component-relative path sets) for the single manifest key.
- Order: baseline (offline test-map suites) -> `run_coverage.sh` once -> merge -> `refresh` at the
  same commit -> probes. Any commit between coverage and refresh voids the run (redo).

## 3. Risk assessment

| Risk | Why | Where covered |
|---|---|---|
| Reader queries wrong on real rows | only planted `mini_rows` without `Test`/`RAN`/`CoverageRun` ever ran | TP-010, TP-011 |
| Stale or missing run hidden or merged | AC-14 "shown as stale, not merged" | TP-020, TP-021 |
| Static/runtime classification wrong on a real run | merge by `ownedRegions` | TP-012, TP-013 |
| Nondeterministic bytes | sets, caps, ordering | TP-040 |
| Client divergence (MCP vs CLI vs front) | three surfaces, one engine | TP-030..TP-034 |
| TS test unreachable | C2b staging | TP-014 |
| Overlay with test use cases | scope cut: change+overlay refused, symbol+overlay answered | TP-050, TP-051 |
| A silent argument corruption not noticed by any check | F2 precedent | TP-060 |

## 4. Test items

Each item: priority (P1 must, P2 should); type in brackets.

| ID | Pri | Title and steps | Expected |
|---|---|---|---|
| TP-001 | P1 | [baseline] Offline test-map suites from `cpg/` (`test_engine_tests_map`, `test_answer_testmap`, `test_clients_testmap`, `test_render_testmap`, `test_front_testmap`, `test_pack_test_frameworks`, `test_assemble_tests`) | green |
| TP-002 | P1 | [integration] `run_coverage.sh --out <scratch>` once; read `summary.txt` | three suites run, sidecars at one commit, seconds recorded |
| TP-003 | P1 | [integration] `refresh` of the clone with the merged `coverage` key | exit 0, seconds recorded, one `CoverageRun` `merged` |
| TP-010 | P1 | [contract] `pytest -m live` reader parity on the store (`CCG_REQUIRE_LIVE=1`), then run `symbol_facts`, `ran_in`, `coverage_runs` by hand through `raw` with real symbol ids | pass; row counts and column shapes recorded; rows hold `Test`/`RAN`/`CoverageRun` |
| TP-011 | P1 | [functional] Store census: `Test` count by `testKind`, `RAN` edges, `CoverageRun` nodes and statuses | non-zero RAN, testKind in unit/integration/e2e |
| TP-012 | P1 | [e2e] `ask` `tests-for-change` on a real changed function (symbol anchor, MCP) | its tests listed, each with evidence confirmed/possible, distance, static/runtime/both |
| TP-013 | P1 | [e2e] `ask` `test-map` on a module path | untested set, coverage state, disagreements, scoring tiers, reasons shown, security factor 0 |
| TP-014 | P1 | [e2e] `tests-for-change` on a function exercised by a TS (vitest) test | a TS test listed |
| TP-020 | P1 | [functional] Stale run: a second sidecar with a different commit imported alongside | run listed `stale`, no edges merged, tests not marked runtime from it |
| TP-021 | P1 | [functional] Missing run: ask a repository with no coverage key | runtime half marked unavailable, not hidden |
| TP-030 | P1 | [e2e] The same request through MCP (stdio client), CLI JSON, CLI `--question` | MCP and CLI bytes equal; front resolves the same anchor/use case |
| TP-031 | P1 | [e2e] Parser forms "tests for X", "tests-for-change X", "test map X", "untested X", "test coverage X" | route to the right use case |
| TP-032 | P2 | [e2e] Free prose through the model route (LM Studio) "which tests cover X" / "what is untested in X" | routed to a test use case, or a typed refusal; reported honestly (accuracy is AC-24's) |
| TP-033 | P1 | [functional] `--format markdown` for both use cases | saved report has the sections |
| TP-040 | P1 | [determinism] Each ask run twice, `cmp` bytes | identical |
| TP-050 | P1 | [contract] `change` anchor with `overlay` | typed `not-built` error, exit 2 |
| TP-051 | P2 | [contract] symbol anchor with `overlay` (preview built from a scratch branch of the clone) | answered on the preview graph |
| TP-060 | P1 | [mutation] Corrupt one silent argument on a scratch copy (stale check run id/commit; anchor set to `ran_in`), restore by copy and `cmp`; run the offline suites and this gate's probes | record whether anything notices |

## 5. Entry and exit criteria

Entry: docker, the indexer image, `cpg/.venv` and the offline baseline green (else the affected
items are blocked and the cause reported). Exit: every P1 item run; verdict per AC: **AC-14 map /
tests-for-change static / stale** and **AC-11 test map** each pass, fail or partial with the
unrun rows named. A coverage run at a commit other than the refresh commit is redone.

## 6. Out of scope and deliberate omissions

Raise-injection recall sample; kind confusion matrix; AC-24 accuracy; lcov/Cobertura (refused by
design, covered offline); performance beyond recording seconds; the A8 held-out gate.
