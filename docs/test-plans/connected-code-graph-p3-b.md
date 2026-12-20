# Connected code graph P3 increment B (change preview): B6 acceptance gate, test plan

> **Status:** archived · **Owner:** `qa-engineer` · **Tracks:** C-1001 (P3 B6, QA half)

Written before execution as a skeleton (2026-12-18), completed with the harness design; results are in `docs/test-reports/connected-code-graph-p3-b-report.md`.

## 1. Scope and objective

Execute (not review) the B6 gate rows of `docs/plans/connected-code-graph-p3.md` §4.2 and §5 for increment B at `cpg/` HEAD `9522ca75`: AC-19, AC-17 (branch), AC-9a, the preview build-time and `used_memory` record, the two live preview test files, and the negatives judged likely. Out of scope: increments C and D, P4 access control, a real-size system (the monorepo build takes about 30 minutes, see `docs/reviews/connected-code-graph-p3-b-impl.md` M-4; the fixtures are the data here), AC-8 sandbox rows, any store other than the one this run starts.

## 2. References

`docs/plans/connected-code-graph-p3.md` §3.2, §4.2, §5, §6.1; `docs/reviews/connected-code-graph-p3-b-impl.md` (Pass 3, approve with suggestions, "What's solid" and the limits it records); `cpg/README.md` "Running a build and an answer"; `cpg/infra/README.md`; `cpg/fixtures/system1/` and `docs/test-plans/connected-code-graph-fixtures.md` §5.8.

## 3. Risk assessment

| Risk | Why | Covered by |
|---|---|---|
| AC-19 unreachable from the clients | the review's blocker B-1 was fixed for ranges and patches; only an executed run through a real build shows both sides, the deleted symbol and the cross-repository walk agree | TP-010..016 |
| Preview answer reads the live key | an isolation failure is silent | TP-014 (counts), recipe names the preview |
| Patch answered against another change's preview | N-1 | TP-015 |
| Cap bounds four graphs, not two | review limit (i) | TP-030, TP-050 |
| Triggers not wired end to end; lock not shared | the shell tests drive a stub | TP-020..025 |

## 4. Environment and data

- **Store:** `cpg/infra/ccg-falkordb.sh --throwaway up` on an explicit free port (17555), own `CCG_CONFIG_DIR` and `CCG_CREDENTIALS_DIR`, stopped by name afterwards. No other store is addressed.
- **Why a copy of `cpg/`:** the CLI and MCP entry points read their manifest from `ccg/system.yaml` and their work area from `cpg/.ccg-work` (no override). To run the real entry points on the fixtures without editing the repository, the run copies the tracked `cpg/` tree (git HEAD, no `spikes/`, `eval/`) to a scratch directory, replaces only `ccg/system.yaml` (system `qab6`, repositories `fx-svc`, `fx-web`, `fx-job`) and runs `python -m clients.cli.main` / `python -m clients.mcp.server` there with the repository's venv. The two live pytest files run from the real `cpg/`.
- **Data:** `fixtures/materialize.py` output (H0..H4 per repository); the live snapshot is built at each repository's HEAD (`fx-svc` H4 `30816bb`). Planted changes are made in the scratch `fx-svc` with git plumbing (no checkout): branch `planted` (child of H2 `0b94a3d`), `planted-other`, `planted4` (child of H4), `nosym` (child of H4); matching patches by `git diff`.
- **Planted change (`planted`, base H2):** edits `api/health.py::build_router.health`; deletes `mcp/server.py::get_item`; edits the module docstring of `mcp/server.py`; adds `api/newfeat.py`; appends two lines to `.env.example` (no symbol).
- **Oracle for expected cross-repository items:** the live graph's impact answer for `health` and `get_item` (the files are byte-identical at H2 and H4), cross-checked with fixture rows LNK-01 and LNK-02. Expected set: 8 items for `health`, 3 for `get_item`, in `fx-web` and `fx-job` (listed in the report).

## 5. Test items

| ID | Row | Title | Steps (summary) | Expected | Pri | Type |
|---|---|---|---|---|---|---|
| TP-001 | env | Throwaway store, users, live build, baseline | start store, create ACL users, `refresh`; offline suites of the review are the builders' (not re-run; targeted live files only, TP-040/041) | live at H4, counts recorded | P0 | env |
| TP-010 | 1 | Starting condition | change ask without preview, base H2, live at H4 | `base-not-built` | P0 | functional |
| TP-011 | 1 | AC-19 commit range, CLI | `preview create`, `ask --overlay` with a change anchor | all 11 expected cross-repository items; deleted, added, notMapped reported | P0 | e2e |
| TP-012 | 1 | AC-19 commit range, MCP | `ask` tool, same request | same answer as CLI | P0 | e2e |
| TP-013 | 1 | AC-19 patch, CLI and MCP | `preview create --patch` / MCP `preview`, then ask with the patch | same items | P0 | e2e |
| TP-014 | 1 | Live graph unchanged | node and edge counts and snapshot id before and after every step | equal | P0 | functional |
| TP-015 | 1 | Different patch refused | ask the preview of patch A with patch B | refused, no answer (CLI and MCP) | P0 | negative |
| TP-016 | 1 | AC-17 branch | `base: main, head: planted, mergeBase` on a preview; and on the live snapshot with a branch off H4 and no preview | answered; what must be named is recorded | P0 | e2e |
| TP-020 | 2 | `staleness` trigger | `refresh --if-stale N` below and at threshold | below: `refreshed:false`, exit 0; at: refresh, trigger `staleness` | P0 | e2e |
| TP-021 | 2 | `schedule` trigger | `infra/ccg-refresh-cron.sh` | refresh, trigger `schedule` | P0 | e2e |
| TP-022 | 2 | `ci` trigger | `infra/ccg-refresh-ci.sh` | refresh, trigger `ci` | P0 | e2e |
| TP-023 | 2 | `demand` trigger | CLI `refresh` default and `--trigger demand` | trigger `demand` | P0 | e2e |
| TP-024 | 2 | Single flight | second CLI, both scripts and MCP `refresh` while one runs | exit 75 / `refresh-running`, nothing run | P0 | negative |
| TP-025 | 2 | Script store guard | unmodified scripts with the throwaway's port | refused 64 (stub command, nothing runs) | P1 | negative |
| TP-030 | 3 | Build seconds and `used_memory` | record `seconds` of each create; `INFO memory` before, with one and two previews | figures observed | P1 | non-functional |
| TP-040 | 4 | `tests/test_preview_access_live.py` | once, `CCG_REQUIRE_LIVE=1`, own store | all pass, 0 skipped | P0 | live |
| TP-041 | 4 | `tests/test_overlay_live.py` | same | all pass | P0 | live |
| TP-050 | 5 | Cap 2 retirement | third preview | oldest idle retired (keys, area, record) | P1 | negative |
| TP-051 | 5 | Drop by either id; idempotent drop | drop `<id>-base`; drop a gone id | whole preview dropped; no error on gone | P1 | negative |
| TP-052 | 5 | Expired preview | `EXPIRE` the head key to 1 s on the throwaway, ask, recreate | typed `preview-expired`; recreate rebuilds | P1 | negative |
| TP-053 | 5 | Change that meets no symbol | `nosym` on the live path and on a preview, CLI and MCP | typed `no-changed-symbols` carrying the report | P1 | negative |
| TP-054 | 5 | Bad input | unknown revision, unknown repo, leading `-`, patch that does not apply, path outside the tree | typed errors, exit 2 | P1 | negative |
| TP-055 | 5 | Same change as range and as patch | create range then patch (and the reverse), ask each way | exploratory: found while running TP-013 | P1 | exploratory |

## 6. Entry and exit criteria

Entry: store up and answering, users created, live build `refreshed:true`. Exit: every P0 item has an observed outcome; defects carry reproduction; the throwaway is stopped.

## 7. Deliberately not tested

A real-size system and its memory; the offline suites (the review ran 283 tests and 42 shell tests; the caller asked for targeted files only); the sandbox/egress rows (AC-8); crash-window and lost-`state.json` recovery (covered by the review's mutants, a kill window cannot be hit deterministically from outside); concurrent `preview create` at the cap; `previewCap` greater than 2 in a manifest.
