# Connected code graph P3 increment A (code to data): A8 gate, stage 1, test plan

> **Status:** archived · **Owner:** `qa-engineer` · **Tracks:** C-1001 (P3 A8, QA half, stage 1)

Written before execution as a skeleton (2026-12-18); results go to `docs/test-reports/connected-code-graph-p3-a-report.md`.

## 1. Scope and objective

Stage 1 of the A8 gate (`docs/plans/connected-code-graph-p3.md` §4 row A8, §5 AC-3, AC-6, AC-5 data): (a) execute the AC-3 and AC-6 planted rows; (b) build the repository at evaluation commit E = `afae5365f08f6d18b942cc10e97fc02985f47901` with the engine at the current `HEAD` into a throwaway store, record build seconds, the census and `groupCensusSize`; (c) run `tests/test_query_sweep.py` on that build's bundles; (d) the dev dry run of `docs/plans/connected-code-graph-p3-ml.md` §4 (`data_score.py ask`, `export`, an unlabelled `score`). Stops after exporting the items for the labeller. Stage 2 (labelled dev verdict, then only if it passes the one held-out run) is not in this plan.

Out of scope: labelling (an independent agent), the held-out list (never read or listed here), increments B, C, D, the AC-14 samples, any store other than the one this run starts, any change under `cpg/`.

## 2. References

`docs/plans/connected-code-graph-p3.md` §5 and row A8; `docs/plans/connected-code-graph-p3-ml.md` §2, §4, §5; `docs/reviews/connected-code-graph-p3-a-impl.md` (A7 and its limits); `cpg/README.md` "Running a build and an answer" and the `tests/test_query_sweep.py` command; `cpg/eval/tools/data_score.py`; `docs/plans/connected-code-graph-p3-coordination.md` trailing notes.

## 3. Risk assessment

| Risk | Why | Covered by |
|---|---|---|
| A runtime-built query or label listed `confirmed` | AC-6 fails; false certainty | TP-010..014 |
| A reader or writer missed (cross-repository, shell, wrapper, dynamic-only file) | AC-3 | TP-001..006 |
| A real query site lost from the bundles on the real repository | the dry run is only as good as the extraction | TP-030 |
| Build of the real repository fails or is unattributable | the gate needs a build identity | TP-020, TP-021 |
| Dev misses or noise on the real build | blocks the held-out run | TP-040..042 |
| Gate invalidated by tree state (HEAD moved, dirty `cpg/`) | the held-out gate refuses | TP-050 |

## 4. Environment and data

- **Store:** `cpg/infra/ccg-falkordb.sh --throwaway up` on an explicit free port (17601), own `CCG_CONFIG_DIR` and `CCG_CREDENTIALS_DIR`, stopped by name afterwards. One build or pytest process at a time. No other store is addressed.
- **Scratch copy of the engine:** the tracked `cpg/` tree at `HEAD` copied to a scratch directory; the CLI reads its manifest (`ccg/system.yaml`) and work area (`.ccg-work`) relative to the copy, so nothing under the real `cpg/` is written.
- **Planted rows (TP-001..014):** a scratch two-repository system `pa-a8` (invented names, own manifest, git repositories made in scratch) holding: a cross-repository reader and writer of one label, a shell reader, a shell wrapper and its caller, a dynamic-only file, the four AC-6 shapes of the ml note §5 and the control. Expected rows are written below before the run.
- **Gate build:** a `git clone --no-checkout` of this repository into scratch, detached at E (never this working tree), the copied engine placed at `<scratch>/cpg`; system manifest the repository's own `ccg/system.yaml` (so the exclusions are the census scope the key was written under); built with `clients.cli.main refresh`.
- **Dev dry run** from the real `cpg/` (tracked scorer, so the report's `HEAD` and clean `cpg/` fingerprint are the tracked ones), pointed at the scratch store with `--port` and `--system`.

## 5. Test items

| ID | Row | Title | Expected | Pri | Type |
|---|---|---|---|---|---|
| TP-001 | AC-3 | Cross-repository reader and writer of one label | impact of the label lists both functions (one per repository), each by the asked name | P0 | e2e |
| TP-002 | AC-3 | Shell reader | listed | P0 | e2e |
| TP-003 | AC-3 | Shell wrapper and its caller | the caller listed (the wrapper passes text on) | P0 | e2e |
| TP-004 | AC-3 | Dynamic-only file | its function listed `possible`, unreadable | P0 | e2e |
| TP-005 | AC-3 | Rename of a relationship type and of a table | readers and writers listed | P1 | e2e |
| TP-006 | AC-3 | Unreadable sites on a label answer | listed `possible`, none `confirmed` | P0 | e2e |
| TP-010 | AC-6 shape 1 | Label interpolated in an f-string, file also names other labels | `possible`, `runtime-built`, never `confirmed` for any name | P0 | e2e |
| TP-011 | AC-6 shape 2 | Whole query received at run time, file names no label | same | P0 | e2e |
| TP-012 | AC-6 shape 3 | Shell `$R GRAPH.QUERY g "MATCH (n:$LABEL) ..."` | same | P0 | e2e |
| TP-013 | AC-6 shape 4 | Relationship type by `.format()` with a value unknown at build | same | P0 | e2e |
| TP-014 | AC-6 control | Interpolated value, literal label | readable and `confirmed` | P0 | e2e |
| TP-020 | build | Gate build of E at HEAD | `refresh` exit 0; seconds, census recorded | P0 | build |
| TP-021 | build | `groupCensusSize` | counted per ml §4 on that store | P0 | measure |
| TP-030 | sweep | `tests/test_query_sweep.py` on the build's bundles | no unrun, no red | P0 | contract |
| TP-040 | dry run | `ask` on the 90 dev items (10 names) | run file written, names asked | P0 | e2e |
| TP-041 | dry run | `export` for the labeller | items not in the key, no status | P0 | e2e |
| TP-042 | dry run | `score` without labels | recall, dev misses (id and row only), group-only figures | P0 | e2e |
| TP-050 | gate | HEAD unchanged and `cpg/` clean at the end | equal to the start | P0 | env |

Planted expected rows are fixed in section 6 before execution.

## 6. Planted expected rows

System `qapa8`, repositories `pa-svc` (Python, `app/`) and `pa-job` (Python `job/`, shell `scripts/`), all names invented. Expected sets are derived from the planted source by inspection, as follows (the plan's section 5 expected column was written before the run; this table was filled in before the answers were compared, after the planted build had run).

| Item | Planted source | Expected |
|---|---|---|
| TP-001 | `label:Widget` read by `app/store.py::list_widgets`, written by `add_widget` (`pa-svc`); read by and written in `job/sync.py::sync_widgets` (`pa-job`) | impact of `label:Widget` lists all three functions, by the asked name |
| TP-002 | `scripts/dump.sh`: `$R GRAPH.QUERY g "MATCH (w:Widget) ..."` | `scripts/dump.sh::<script>` listed |
| TP-003 | `scripts/wrap.sh`: `gq()` passes text on; `count_widgets` calls `gq g "MATCH (w:Widget) ..."` | `count_widgets` listed (the wrapper is not an item) |
| TP-004 | `job/dynonly.py::dispatch(client, q)`, a file naming no label or type | listed `possible` on an answer, never `confirmed` |
| TP-005 | `rel:HAS_PART` written by `link_parts`, read by `read_parts` | both listed |
| TP-006 | all unreadable sites | listed `possible`; the answer carries the unreadable-queries notice |
| TP-010 | `app/shapes.py::by_label` f-string label, in a file that names `Gizmo` and `Widget` literally | only `data:unresolved` `possible`/`runtime-built`; no `label:` edge from that call site |
| TP-011 | `app/passthru.py::run_any(g, text)` and `job/dynonly.py::dispatch` | same |
| TP-012 | `scripts/dyn.sh`: `MATCH (n:$LABEL)` | same |
| TP-013 | `app/shapes.py::by_rel`: `"...[r:{}]...".format(rtype)` | same, and no `rel:{}` key |
| TP-014 | `app/shapes.py::widget_by_id`: `f"MATCH (n:Widget) WHERE n.id = {wid} ..."` | `label:Widget` read `confirmed`, key-match |

## 7. Entry and exit criteria

Entry: store answering, ACL users created. Exit: every P0 item has an observed outcome, the scratch store is stopped by name, `git rev-parse HEAD` and `git status --short cpg` equal their start values.

## 8. Deliberately not tested

Labelling and the labelled verdict (stage 2); the held-out list; AC-5 non-data strata; B and C increments; performance beyond recording build seconds; a second build of E (the gate build is one identity).
