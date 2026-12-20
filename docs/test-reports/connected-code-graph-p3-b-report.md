# Connected code graph P3 increment B (change preview): B6 acceptance gate, test report

> **Status:** archived · **Owner:** `qa-engineer` · **Tracks:** C-1001 (P3 B6, QA half)

## Summary

Plan: `docs/test-plans/connected-code-graph-p3-b.md`. Run 2026-12-18 against `cpg/` HEAD `9522ca75` (tracked files only; no uncommitted change under `cpg/`), on a throwaway store `ccg-falkordb-tw-17555` started and stopped by this run (no other store was addressed). The real CLI (`clients.cli.main`) and MCP server (`clients.mcp.server`, driven over stdio with the `mcp` client) ran over a real fixture build (`fx-svc`, `fx-web`, `fx-job`; Joern and the other extractors through the sandbox; no stubs).

**Verdict: all four gate rows pass; 0 blockers.** Two defects (one moderate, one minor testability) and four observations are below. B6 may close with the defects recorded as follow-ups; D-1 is the one a user can hit.

CPG: considered, not relevant — this is an execution gate of a built feature on fixture repositories; no CPG of `cpg/ccg` was needed to choose or judge items.

Deviations from the brief, stated up front:
1. **The entry points were run from a scratch copy of the tracked `cpg/` tree** with only `ccg/system.yaml` replaced (system `qab6`, three fixture repositories). The CLI and MCP read their manifest and work directory from fixed in-tree paths (no override), so the real entry code could not otherwise reach the fixtures without editing the repository. See O-1.
2. **The cron and CI scripts were run from that copy with one constant changed** (`CCG_STORE_PORT=6390` to `17555` in `ccg-refresh-common.sh`; `diff` against the repository shows that single line; the cron and CI scripts are byte-identical). The unmodified scripts refuse any store but port 6390 (D-2), so they cannot be pointed at a throwaway. The unmodified scripts were also run with the throwaway's port and a stub command, to show the guard (TP-025).
3. **Scale:** the fixtures hold 1416 nodes and 2151 edges in the live graph. The memory and seconds figures are fixture-scale, not the "real-size system" the review asked for (a real-size build takes about 30 minutes and was not run).

## Results

| ID | Result | Evidence (observed in this run) |
|---|---|---|
| TP-001 | pass | Store up; ACL users created; `refresh --trigger demand` exit 0, "36 fresh, 0 stale-kept, 0 not-mapped", real 2m31s (stage build 140.98 s). Live graph: nodes 1416, edges 2151, snapshot `d3321d514543208d8ce997c8b1a4bcac`, built from `fx-svc` `30816bb85725` (H4). |
| TP-010 | pass | Change ask `base 0b94a3d` (H2) `head planted`, no overlay: exit 2 `base-not-built`, "the live snapshot was not built from the base of this change; refresh or build a preview (no preview was used)". The AC-19 starting state holds. |
| TP-011 | pass | `preview create --repo fx-svc --base 0b94a3d --head planted` exit 0, overlay `7829b10ff5b17faf137b996966d93242`, `seconds` total 38.077. `ask --overlay` with the change anchor, exit 0: expected 11 cross-repository items, got 11, missing none, extra none (checked by script against the live-graph oracle: 8 for `health`, 3 for `get_item`; `fx-web`: `Health.<anon>#1`, `probeDeep`, `probeEncoded`, `probeUnreserved` confirmed, `dyn.ts::forward`, `dyn.ts::go`, `client.ts::callTool`, `client.ts::connect` possible, `client.ts::loadItem` confirmed; `fx-job`: `run_report.py::preflight`, `settings.py::load_settings` possible). Report: `deleted` `mcp/server.py::get_item` (base side); `added` `api/newfeat.py::<module>`, `api/newfeat.py::newfeat`; `notMapped` `.env.example` lines [2, 3]; changed symbol `api/health.py::build_router.health` anchored on the head side; `preview` names the id. Recipe: `overlay` = the id, `baseOverlay` = `<id>-base`, algorithm 1.4. The oracle is derived from this tool's own live answer (files identical at H2 and H4) and agrees with fixture rows LNK-01 and LNK-02; it is not an independent implementation. |
| TP-012 | pass | MCP `ask` tool, same request with `overlay`: `isError False`; the parsed JSON is equal to the CLI's (`MCP==CLI`); same 11/11. |
| TP-013 | pass with D-1 | Patch `planted.patch` (from `git diff`), CLI `preview create --patch`, then `ask --overlay` with a patch anchor: exit 0, 11/11, same report. MCP `ask` with the patch anchor: `isError False`, 11/11. (First attempt hit D-1: see TP-055.) |
| TP-014 | pass | Counts before the preview: nodes 1416, edges 2151, snapshot `d3321d51...`. Identical after the range preview and ask, after the MCP asks, after the patch preview and asks, after the branch asks, after the live-path branch, after the `nosym` and bad-input probes (each `counts.sh` print: 1416 / 2151 / same snapshot id). |
| TP-015 | pass | Patch preview of `planted.patch` asked with `planted-other.patch` (a different edit of the same base): CLI exit 2, MCP `isError True`, both `base-not-built` "the preview was not built from this patch (a patch is held against the preview it was created from); build a preview of it"; nothing answered. |
| TP-016 | pass | (a) Branch on a preview: `{"base":"main","head":"planted","mergeBase":true}` with `--overlay`, CLI exit 0 and MCP `isError False`, 11/11, same report (merge base resolved to H2). (b) Branch off H4 (`planted4`) with no preview and no overlay: CLI exit 0, MCP `isError False`, 11/11 items, `preview: "none"`, `deleted` `get_item`, `new` `.env.example` (lines) and `api/newfeat.py`, `notMapped` empty. What had to be named: the repository `fx-svc`, the base (`main`) and the head branch; no graph, system (`CCG_SYSTEM` was set only by the harness; the copy's manifest also names it by default), unit or component path. The (b) form is the one that answers AC-17 with nothing but repo and branches; (a) also names a preview id. A requirement owner should say whether `repo` counts as "naming a component" (the structured anchor requires it). |
| TP-020 | pass | `refresh --if-stale 2` with every repository at its built head: exit 0, `refreshed:false`, trigger `staleness`, `behind` fx-job 0, fx-svc 0, fx-web 0. After two commits on `fx-job` main: `--if-stale 3` exit 0 `refreshed:false`, `behind` fx-job 2. `--if-stale 2`: `refreshed:true`, trigger `staleness`, `behind` fx-job 2, snapshot `69df1e6657cb9c8cf3694748f6a07d54`, report line "trigger staleness", real 2m14.481s. |
| TP-021 | pass | One more `fx-job` commit; `infra/ccg-refresh-cron.sh --threshold 1` (copy, port constant changed): exit 0, log `start schedule if-stale=1`, JSON `refreshed:true`, "trigger schedule", `behind` fx-job 1, `end exit=0`, real 2m25.548s. |
| TP-022 | pass | `infra/ccg-refresh-ci.sh` (same copy): exit 0, `refreshed:true`, "trigger ci", snapshot `20b6444a59d4fd14dd0abe3bdec0fbfa`, real 2m14.665s. |
| TP-023 | pass | Initial refresh `--trigger demand`: "trigger demand". CLI `refresh --scope fx-web` (default trigger): `refreshed:true`, trigger `demand`, real 0m55.449s. MCP `refresh` has no trigger argument (documented), so it is `demand` by construction (not separately run to completion). |
| TP-024 | pass | While the TP-020 refresh held the lock (`<work>/refresh-qab6.lock`): a second CLI `refresh`: exit 75 `refresh-running`; `ccg-refresh-ci.sh`: exit 75 "skipped: another refresh is running"; `ccg-refresh-cron.sh --threshold 1`: exit 75, log `end exit=75`; MCP `refresh`: `isError True`, `refresh-running`. All "nothing was run"; the first refresh finished exit 0 with a snapshot id afterwards. |
| TP-025 | pass | Unmodified `ccg-refresh-ci.sh` and `ccg-refresh-cron.sh` with `CCG_FALKORDB_PORT=17555` and `CCG_REFRESH_CMD=false`: both exit 64 "refused: port 17555 is not the configured ccg store (127.0.0.1:6390)". Never run with the default port. |
| TP-030 | pass (figures recorded, fixture scale) | `used_memory` of the throwaway (`INFO memory`): live graph only 7271256; live + 1 preview 15685688; live + 2 previews (2 graphs each, keys `ov_480d...`, `ov_480d...-base`, `ov_7829...`, `ov_7829...-base`) 23975056; after the third create retired the oldest and left two previews 23914968. Build `seconds` as printed by `preview create`: range `planted` total 38.077 (base 19.039, head 18.846, load 0.169, scratch 0.008); patch `planted` total 37.736 (base 17.447, head 20.033, load 0.21); same range rebuilt after drop total 59.143 (base 29.223, head 29.646); `planted-other` total 60.021 (base 29.548, head 30.226, load 0.213); `planted4` total 31.541 (base 1.96, head 29.323); `nosym` total 31.124; an expired id re-created with warm bundles total 5.086. The same operation varied from 37.7 to 59.1 s across runs; the cause was not investigated (other containers were running on the host). Unit counts for the first create: built base 1, head 2; reused base 35, head 34. |
| TP-040 | pass | `CCG_REQUIRE_LIVE=1 pytest -m live tests/test_preview_access_live.py` on port 17555: `8 passed, 1 warning in 8.45s`, exit 0 (warning: a pydantic-settings `IncompleteFieldDefinitionWarning` from the MCP library). |
| TP-041 | pass | Same for `tests/test_overlay_live.py`: `5 passed in 1.72s`, exit 0. |
| TP-050 | pass | With previews `7829...` and `480d...` held, `preview create` of `planted4` (base H4) returned `"retired":["7829b10ff5b17faf137b996966d93242"]` (the one used less recently); store keys afterwards: the two `291e...` and two `480d...` keys only; `previews/` area holds `291e...` and `480d...` only; `state.json` lists both as `ready`. |
| TP-051 | pass | `preview drop 291e...-base` returned `dropped:true` for `291e...`; both its keys, its area and its record are gone (scan and `state.json` checked); `ask --overlay` and `raw --overlay` on either id then give exit 2 `preview-expired`. `preview drop` of an already-retired id: exit 0 `dropped:true`. |
| TP-052 | pass | `EXPIRE` of the head key set to 1 s as admin on the throwaway (TTL before: 86340 on both keys): after 2.5 s head key absent, base key present; `ask --overlay` exit 2 `preview-expired`. `raw --overlay <id>-base` still answers (1415 nodes): the base key expires on its own timer, so it is readable alone, as observed. Re-creating the id rebuilt it (total 5.086 s). |
| TP-053 | pass | `nosym` (only `.env.example` gains a line): live path CLI exit 2 and MCP `isError True`, `no-changed-symbols` with `detail.change` listing `new` `.env.example` `{"kind":"lines","afterLine":1,"count":1}`; on a preview, `no-changed-symbols` with `notMapped` `.env.example` lines [2], `preview` the id. |
| TP-054 | pass | Unknown revision, unknown repo, `-x` revision, patch that does not apply, patch naming `../evil`: each exit 2 `bad-request` with a stated reason ("git could not answer that revision or range", "the repo has no local clone in the system manifest", "a revision is a commit id or a ref name", "the patch does not apply to the base", "the patch names a path outside the tree"). |
| TP-055 | fail (D-1) | See defect D-1. |

## Defects

**D-1 (moderate). The same change given as a range and as a patch yields one preview id, `create` says it is current, and `ask` then refuses it with a message that sends the user back to `create`.**
Reproduction (all from the scratch copy of `cpg/`, store with the live snapshot at H4, `fx-svc` branch `planted` off H2 `0b94a3d`, `planted.patch` = `git diff --no-renames 0b94a3d planted`):
1. `preview create --repo fx-svc --base 0b94a3d --head planted` builds overlay `7829b10f...`.
2. `preview create --repo fx-svc --base 0b94a3d --patch planted.patch` returns `{"current":true,"overlay":"7829b10f...","built":{"base":0,"head":0},...}` (also via the MCP `preview` tool).
3. `ask --overlay 7829b10f... --request <change anchor with that patch>` exits 2 `base-not-built`: "the preview was not built from this patch (a patch is held against the preview it was created from); build a preview of it". Step 2 is that build and it answers `current`. `state.json` holds a `patchSha` only for a patch-built preview, none here.
4. The reverse: drop, create from the patch (builds, 37.736 s), then `preview create --head` returns `current:true` and `ask --overlay` with the range anchor or the branch anchor (`mergeBase`) exits 2 `base-not-built` "the preview was not built from this change (a unit's tree or a patch's old lines differ)" for both units. The README documents that a patch's head cannot be matched by commit; it does not say the id is shared with the equal range preview.
Expected: `create` of the second form rebuilds (or re-labels) so the next ask works; or the ask accepts a preview whose head tree equals. Actual: a dead end until `preview drop` then `create` in the form to be asked. Severity moderate: a person or agent who previews a branch, then pastes the diff (or a CI that creates by patch after a person by range) cannot get an answer and the error points the wrong way. Evidence: `/tmp/claude-1000/s/545725601446/scratchpad/c_patch_on_range.err`, `pv3.out`, state file excerpt in this run's log.

**D-2 (minor, testability, AC-9a). `infra/ccg-refresh-{cron,ci}.sh` cannot target any store but `127.0.0.1:6390`.** `ccg-refresh-common.sh` assigns `CCG_STORE_PORT=6390` unconditionally and `ccg_refresh_guard` exits 64 for any other port (TP-025). The brief's "against your own throwaway store" is therefore impossible for the scripts as shipped, and a gate for them can only be run with a modified copy (as here) or against the shared `ccg-falkordb` store. Expected: an env override such as `CCG_STORE_PORT` that the guard accepts only for a throwaway-labelled container, or a documented test seam. The guard is otherwise sound (6379 and other ports and hosts refused).

## Observations (not defects)

- **O-1 Testability.** The clients take their manifest from `ccg/system.yaml`, repositories relative to the monorepo root, and the work area `cpg/.ccg-work`; there is no `CCG_MANIFEST`/work-root override. Running the real entry points on the fixtures needs a copy of the tree. A key area or credentials directory under the copy's parent is refused ("inside the repository"), which this run hit once and corrected.
- **O-2 Report shape.** A change answer prints `{"answer", "change"}`; on a preview the report has `added`; without a preview the same edit lists the new file and the inserted lines under `new` and `notMapped` is empty (`planted4`: `new` = `.env.example` lines, `api/newfeat.py`). Consistent with README; D2 changes it.
- **O-3 Cap bounds four graphs.** With two previews the store holds four preview keys (observed above); memory figures are in TP-030. This is the limit the review recorded; it is only recorded here at fixture scale.
- **O-4 `current` on a recorded preview** returns `"seconds":{}` and builds nothing (also the case in D-1).

## Coverage and gaps

Covered: AC-19 (range, patch, branch; CLI and MCP; deleted symbol, changed symbol, new file, not-mapped file; counts and snapshot unchanged), AC-17 branch (with and without a preview), AC-9a (four triggers through the scripts and CLI, single-flight exit 75 on CLI, scripts and MCP), cap-2 retirement, drop by either id, expiry, no-symbol change, bad input, both live files.
Not covered: a real-size system's seconds and memory (fixture scale only); `fx-lib` (excluded by the manifest, as the plan's change sets exclude it) and Java; MCP `refresh` run to completion; two `preview create` calls racing at the cap; `previewCap` other than 2; crash windows (not reachable deterministically from outside); the offline suites (not re-run by instruction). Residual risk: D-1 interacts with CI-style patch previews; the expected set is derived from this tool's live answer plus the fixture rows, not from a separate implementation.

## Feedback and recommendations

1. D-1: key the preview record by (id, form) or let `create` rebuild when the requested form differs from the recorded one; at minimum make the refusal say "drop it and create it from the patch".
2. D-2: give the scripts a documented override that still refuses 6379 and 6390 unless explicitly the default.
3. Add `--manifest` / `CCG_WORK_ROOT` style overrides (or a documented fixture harness) so black-box gates need no copied tree.
4. README: one line that a range preview and a patch preview of the same change share an id, and that asks of the other form are refused.
5. The review asked for `used_memory` "on a real-size system"; this run can only offer fixture scale. If that figure gates the cap, run it once on the monorepo system in a separate, scheduled slot.

## Artifacts and cleanup

Plan `docs/test-plans/connected-code-graph-p3-b.md`; this report. Scratch harness and raw outputs under `/tmp/claude-1000/s/545725601446/scratchpad/` (`qa/` copy, `*.json`, `*.out`, driver scripts). The throwaway `ccg-falkordb-tw-17555` was stopped and removed by name (`--throwaway down` reported "stopped and removed"); no other store, port or container was addressed; nothing was installed in cron; nothing was committed; `git status` shows no change under `cpg/`.

## Re-check (D-1 fix `074f2c1d`)

Re-run on a fresh throwaway (`ccg-falkordb-tw-17556`, stopped and removed afterwards; no other store addressed), the scratch copy refreshed from the tracked `cpg/` tree at `074f2c1d` (manifest and port constant as before), live build `refresh` exit 0, real 2m22.773s; live graph nodes 1416, edges 2151, snapshot `20b6444a59d4fd14dd0abe3bdec0fbfa`, unchanged after every step below. Same `planted` change, base H2 `0b94a3d`. "11/11" is the AC-19 expected set of the first run.

| Step (CLI) | Observed |
|---|---|
| A1 `preview create --head planted` | built (base 1, head 2), total 34.326 s, overlay `a4f42042bc2e850fe495a5ea556c41b4` |
| A1 range ask; branch ask (`mergeBase`) | 11/11; 11/11 |
| A1 patch ask on the range-built preview | exit 2 `base-not-built` "the preview was not built from this patch ... build a preview of it" |
| A2 `preview create --patch` (other form) | rebuilt, not `current` (built base 1, head 2, total 34.106 s), same id |
| A2 patch ask | 11/11 |
| A2 range ask and branch ask on the patch-built preview | both exit 2 `base-not-built` "the preview was not built from this change (a unit's tree or a patch's old lines differ)", units `31d8...` and `7b2b...` |
| B1 `preview create --head` on the patch-built preview | rebuilt (total 34.735 s) |
| B1 range ask; branch ask | 11/11; 11/11 |
| B1 patch ask on the range-built preview | exit 2 `base-not-built` (patch form) |
| B2 `preview create --patch` again | rebuilt; patch ask 11/11 |
| Same-form create repeated | `"current":true`, built 0/0 |

Store keys after the sequence: `ccg_qab6`, `ccg_qab6__ov_a4f4...` and its `-base` only (no leftover graphs).

**Verdict: D-1 fixed.** Both directions: a create in the other form rebuilds and the next ask in that form is answered 11/11; no dead end. **The range ask against a patch-built preview is refused** (A2, exit 2 `base-not-built`), reproduced here (the builder could not): a patch's head side is a scratch commit that the range check cannot match. This is the behaviour the README states, not a defect. **README check:** the sentence "a change ask in a form other than the recorded one is `base-not-built` until then" matches all four observed cross-form asks (patch ask on range-built, range and branch ask on patch-built, patch ask after B1); no edit needed. The one-form-at-a-time consequence (a range ask and a patch ask cannot both be served from one id without a create in between) is as documented.
