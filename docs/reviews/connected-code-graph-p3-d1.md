# ccg P3 D1 (change-review delta model): implementation review

> **Status:** archived · **Owner:** `analyst` · **Tracks:** C-1001 (P3 D1)

## Scope & verdict

Scope: the uncommitted `cpg/` diff plus new `cpg/ccg/delta.py` and `cpg/tests/test_delta.py`, against `docs/plans/connected-code-graph-p3.md` §3.4 and row D1 of §4.4. Root `REVIEW.md` applied (no component `REVIEW.md` for `cpg/` read as binding beyond it).

**Verdict: approve with suggestions.** No blocker. D1's done-conditions are met by offline evidence; the live-store half I could not run (stores not to be started).

CPG: considered, not relevant — a new 106-line pure module plus table edits, read directly; no cross-component impact question.

Run (cwd `cpg/`, one process at a time, `-p no:cacheprovider`):
- `tests/test_delta.py tests/test_loader_unit.py tests/test_loader_overlay_unit.py tests/test_overlay_preview.py`: 315 passed.
- `tests/test_gate_content_snapshot_id.py`, `..._real.py`, `test_assemble_rows.py`, `test_fuzz_idhash_live.py`: 493 passed (14 deselected live). No pinned snapshot test reacts.
- Not run: `@pytest.mark.live` tests (`test_overlay_live.py` delta tests) and the builder's 15 mutants (not re-run; I read the tests against the code instead).

## Done-condition check (row D1)

| Condition | Evidence | Result |
|---|---|---|
| each planted kind with old consumers | `test_a_removed_point_of_each_kind_lists_its_old_consumer` (4 kinds, expected ids/edges hand-written); loaded-overlay query only in a live test (not run) | met offline; live unverified by me |
| dynamic reader of a removed label among them | `delta.py:80-91`; test `..._dynamic_reader_...` for `data:unresolved` and `env:unresolved`, status/reason forced `possible`/`runtime-built` | met |
| consumer of a key dangling in base absent | `test_a_consumer_of_a_key_dangling_in_base_...` x4 kinds; `gone = provided(base) - provided(head)` | met |
| loader/rows parity incl. new labels | `test_loader_unit.py` parity by `==` on `ID_PROP`/`NODE_ORDER`/edge order, plus mutants that drop each copy's entry | met; mutant tests only assert `!=` on a locally patched table, so they prove the `==` is sensitive, not the code (acceptable) |
| live load has zero delta nodes | `_preflight(delta=False)` refuses node label and edge group before any store call (`test_a_live_load_refuses_delta_rows_before_any_store_call`); `build_rows` never imports `delta` (an `ASSEMBLY_CODE` import-closure test would redden otherwise) | met |
| preview removing nothing holds none | `attach` pops delta label and group first; `test_attach_of_a_change_that_removes_nothing...`, `test_a_preview_that_removes_nothing...` | met |
| snapshot id moves, no pinned test reacts | `ddl_v1.cypher` and `assemble/**` in `ASSEMBLY_CODE` (`assemble/snapshot.py:30-56`); `loader.py`, `overlay.py`, `delta.py` are not; the 493-test sweep is green | met |

Only `removed` is emitted: `compute` has one status path (the node carries no status; edge `status` is the consumer edge's own, or `possible` for dynamic). No `changed` kind exists. Missed-case probes from the brief: provider moved between symbols (set difference on `cpId`, which is `(kind, key)` only: `ids.py:170`; tested for http and mcp_tool), two providers (set semantics, one surviving provider keeps the point), removed and re-added (a re-added provider is a head provider, so not removed; `test_attach_twice...` and the re-attach test cover stale rows). Real row shapes match the hand-written ones: `key == keyNorm` (`rows.py:1015`), consumer/provider edges are `{"s","t","p"}` (`rows.py:384-393`, 1044, 1059, 1174, 1228).

## Findings

### F1 (minor) — no test feeds `compute` real assembler output
Every `test_delta.py` and `test_overlay_preview.py` input is hand-built rows (the preview test wraps `_build_side` and appends rows). I verified by reading that the shapes match what `rows.py` emits, but a future change of an edge's side (for instance a writer edge moving group) would not redden any delta test. Suggest one offline test that runs `build_rows` on a small bundle with a route and a label read in two commits and asserts the removed point, or at least asserts `delta._PROVIDER_GROUPS`/`_CONSUMER_GROUPS` are all members of `EDGE_GROUPS` (they are today; nothing pins it).

### F2 (minor) — parallel duplicate edges for a site that reads both a key and the unresolved point
Reproduced: a site with a confirmed `READS` of `label:Order` and a possible `READS` of `data:unresolved` yields two `WAS_CONSUMED_BY` edges to the same `(rid, site, access)`, one with `unresolved: true`. The sort key `(s, t, access)` ties, order is deterministic only by input order. D2 and any `count` over edges will double-count that site. Suggest collapsing to the stronger edge (the direct one) per `(rid, site, access)` and a test with that input.

### F3 (minor, plan text) — env keys and dynamic-only removals go beyond the plan's words
Judgment calls, decided: (a) **no index** on `RemovedPoint`: accepted; edge load matches `RemovedPoint {removedId}` by label scan, O(nodes x edge rows), harmless for tens to a few hundreds of removed points; (b) **env keys take `env:unresolved` readers**: accepted, it mirrors `engine/bfs.py:77` and is `possible`; plan §3.4 says "For a table or label" only, so the plan sentence should add env keys; (c) **dynamic-only counts as removal**: accepted, a dynamic reader is a reader, but note its cost: every removed label or env key lists every dynamic reader in head (N removed x M readers edges), unchanged-in-base readers included. D2 must render these under `possible` and not as new certain breakage. The edge name `WAS_CONSUMED_BY` also covers consumers first added in head (any head consumer is listed), which §3.4 phrases as "left in head".

### F4 (D2 risk, not a D1 defect) — config entries are not consumers in the delta
Consumers are `CallSite` only (`_CONSUMER_GROUPS`). §3.4 and row D2 derive `configWiring` ("an entry referencing a removed point") from the `review_delta` read. A `ConfigEntry` references a point through `Link -BOUND_BY-> ConfigEntry` and `Link -ON-> ContractPoint`; a link whose provider is gone is absent in head, and no delta edge reaches a `ConfigEntry`. D2's architect or implementer should decide where that fact comes from before building, else `configWiring` is empty for every removal.

### F5 (nit) — brittle literal counts
`test_loader_unit.py` pins `len(NODE_ORDER) == 18`, `len(ID_PROP) == 17`, `len(EDGE_ORDER) == 40`: each future label edits them; intended as pins, fine.

## Pre-existing red (verified)

`tests/test_superset_dev_tool.py::test_every_cpg_file_the_build_path_imports_or_reads_is_pinned_by_the_record_or_the_tool_line` fails here with the single extra item `cpg/extractors/joern/normalize/launched.py` (run: `-k pinned_by_the_record`). That file is untouched by the diff (`git status` clean for `cpg/extractors`; the diff lists no extractor file) and `delta.py`/`overlay.py` do not appear in the extra set. The failure is a build-path import not pinned by an older record, independent of D1. Claim accepted by reasoning plus the failing set's content; I did not run a clean checkout.

## What's solid

Pure, sorted, order-independent function; delta attached only to head rows after the base side is built and loaded separately, with an in-memory base untouched (test asserts); the live-load refusal sits in `_preflight` before any store call; `attach` clears prior delta rows so a re-attach leaves none; loader tests check node-before-edge order and the edge-count check for the new group; tests write expected values by hand.

## Open questions

None blocking. Confirm F4's intended source for `configWiring` before D2 starts.
