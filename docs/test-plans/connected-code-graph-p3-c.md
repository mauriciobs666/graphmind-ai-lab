# Connected code graph P3 increment C (test map): C6 acceptance gate, test plan

> **Status:** archived · **Owner:** `qa-engineer` · **Tracks:** C-1001 (P3 C6, QA half)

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

## 7. Rework (T0 and T8 of `docs/plans/connected-code-graph-p3-test-map-rework.md`)

2026-12-19, revised in place by explicit instruction: the successor row set for the re-gate of D-1..D-3, D-5, D-6. Expected sets were written by `qa-engineer` before any of T1-T7, by hand from the AC-14 text, `docs/plans/connected-code-graph-p3-ml.md` section 6, `docs/plans/connected-code-graph-ml.md` section 8.4 and the rework plan; the current implementation was not run to produce them.

**Data.** `cpg/tests/fixtures/ac14_planted/world.json` (the planted graph: 6 repositories, 4 coverage runs, 67 named symbols and 1401 generated tests; loader rules in its `doc`) and `cpg/tests/fixtures/ac14_planted/expected.json` (19 cases, 34 requests, a derivation line per case, 13 stated ambiguities A1-A13). Cases: P01 untested function, P02 boundary reach and its untested twin, P03 injected fixture and a parametrize that shadows a fixture, P04 parametrized test, P05 HTTP client (inline and from a fixture), P06 TS test, P07 stale runs; R1-R6 the T2/T3 rows (measured static-only, helper and script outside the roots, `scripts/` symbol with a `RAN` edge, null-roots run, root-boundary and suffix, possible test with a `RAN` edge); RISK, RISK2 (three untested functions with different known factors, ties, the uncertain tier); HUB1, HUB2 (1000 possible tests, one and two anchors), CAP200, CAP201.

| ID | Pri | Type | Rows | Expected | Satisfied by |
|---|---|---|---|---|---|
| TP-101 | P1 | contract, offline | P01-P07, R6 via the engine and the answer over `world.json` | `expected.json` exact: tests set, evidence, status, distance, kind, `code` fields, untested set | T2 (non-regression plus the new fields) |
| TP-102 | P1 | contract, offline | R1, R2, R3, R5 | runtime data scoped to the roots a merged run measured: static-only only inside them; helper, script and `pkg2`/`.sh` rows `runtimeData: false` with no disagreement; `scripts/` row with a `RAN` edge `true` and `runtime-only`; `unmeasuredAnchors` as listed | T2 |
| TP-103 | P1 | contract, offline | R4 | null roots: `runtimeData` false without an edge, true with one; `unmeasuredAnchors [lg_a]`; Markdown line saying the roots are unknown; the run lists no `measuredRoots` | T2 |
| TP-104 | P1 | contract, offline | RISK, RISK2 | order exactly hot, r1, r2, warm, tie_a, tie_b, r3, cold; then p1, maybe (uncertain tier last); security 0 on every entry | existing code, kept green |
| TP-105 | P1 | contract, offline | HUB1, HUB2 | exactly 200 possible listed in key order (distance, anchor repo first, repoId, path, symbolId); the two confirmed tests listed besides; 800 not listed, nearest unlisted distance 2 (HUB1) and 1 (HUB2); Markdown sentence | T3 |
| TP-106 | P1 | contract, offline | CAP200, CAP201 | 200 listed with the two disclosure fields absent; 201 gives 1 not listed, distance 1 | T3 |
| TP-107 | P1 | contract, offline | R6, `t_hub_ran` | a possible test with a `RAN` edge is confirmed before the cap and always listed | T3 |
| TP-108 | P1 | mutation, offline | edit a valid HUB1 answer | V21 rejects `possibleTestsCap` other than the constant, a listed possible count over it, and either disclosure field alone | T3 |
| TP-109 | P2 | determinism | HUB1, RISK | same snapshot, same bytes whatever order the reader answers in | T2, T3 |
| TP-110 | P1 | contract, live | a synthetic load into a throwaway store: one `CoverageRun` with a list `measuredRoots`, one with none | the reader returns the list and `None`; first run of a list property on FalkorDB | T2; rerun in T8 |
| TP-120 | P1 | e2e, live | T8: refresh with a manifest copy and its own work root; the five C6 anchors | each answer at most 0.6 MB, cap disclosed, confirmed tests uncapped; D-1, D-2, D-3, D-5, D-6 closed or restated | T8 |
| TP-121 | P1 | live | TP-051 on a real overlay (a patch change with coverage files in the live checkout) | answered on the preview graph, the head run `stale` | T4, T8 |
| TP-122 | P1 | live | a planted TS or shell anchor with more than 200 possible tests | cap and disclosure shown | T8 |
| TP-123 | P1 | live | raise-injection sample (20 functions, 7/7/6; seed `"ccg-p3-tests-v1|" + buildCommit`, pipe included; drawn after the T8 build commit is frozen) | none missing with data merged (gated, runtime-dominated); static-only miss rate reported, not gated | T8 |
| TP-124 | P2 | live | test-kind confusion matrix, about 50 tests, same seed, labelled blind by a fresh `analyst` | reported, not gated | T8 |

**Rules for the run.** (1) `teco` commits the sets before T1; T1-T7 implementers do not edit them. A row an implementer disputes goes back to `qa-engineer` with the reading it rests on; a change is one dated line below, never silent. (2) Rows in TP-101..TP-109 are loaded by one offline test over `world.json` (the loader rules are in its `doc`; hexify names to real ids as `tests/engine_answer_helpers.py:hexify` does). Rows that need a field not yet in the answer (`unmeasuredAnchors`, the cap fields, `runs[].measuredRoots`) are red by construction before T2/T3; the rest must stay green. (3) Ambiguities A1-A13 in `expected.json` state the reading each row rests on; A1 (distance-1 callers only), A3 (a link hop is distance 1) and A4 (fixtures are not tests) are the three that would change expected rows if read differently. (4) Not in this plan: assembly-level extraction of fixture requests, `parametrize` shadowing, `TestClient` links and TS test symbols (C1/C5a tests own it; this world states the rows they must emit); JSX references (T7 plants its own TSX rows); the AC-11 free-prose route (D2).

**Executed 2026-12-19 (T8, commit `8d1767cc`), results in `docs/test-reports/connected-code-graph-p3-c2-report.md`:** TP-101..109 pass offline; TP-110 pass (88 live); TP-120 pass; TP-121 partial (real overlay answered, head run `merged` not `stale`, D-8); TP-122 not run; TP-123 **fail** (87 of 1,024 truth tests missing, D-9); TP-124 drawn, not labelled; TP-032 not attempted.
