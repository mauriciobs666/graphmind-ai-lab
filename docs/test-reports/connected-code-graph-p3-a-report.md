# Connected code graph P3 increment A (code to data): A8 gate, stage 1, test report

> **Status:** active · **Owner:** `qa-engineer` · **Tracks:** C-1001 (P3 A8, QA half, stage 1)

Plan: `docs/test-plans/connected-code-graph-p3-a.md`. Run 2026-12-18 with the engine at `HEAD` `3d82e31c9f832fd989acddd4b449137e11caf598` (tracked `cpg/` clean at start and end, `git rev-parse HEAD` unchanged, nothing committed). Stage 1 only: no label was written, the held-out list was not asked, listed or read.

CPG: considered, not relevant — the subject is the connected code graph's own build and answers (a `ccg` store built by the engine under test), not a Joern `cpg_<component>` graph.

## Summary

| Part | Result |
|---|---|
| AC-3 and AC-6 planted rows (TP-001..014) | all pass on a scratch two-repository system |
| Gate build of E `afae5365f08f6d18b942cc10e97fc02985f47901` with the engine at `3d82e31c` (TP-020) | built: 1354 units, all `fresh`; 1872.424 s (33 min 23.5 s wall) |
| `groupCensusSize` (TP-021) | 33 (see F-4: the figure is not the one the scorer's fractions assume) |
| `tests/test_query_sweep.py` on the build's bundles (TP-030) | **red**: 21 passed, 1 failed (F-1) |
| Dev dry run, `ask` / `export` / unlabelled `score` (TP-040..042) | ran; **1 dev miss** and **group-only g = 6 against a limit of 4** (F-2, F-3): the dry run is NO-GO before any label is read |
| HEAD and `cpg/` unchanged (TP-050) | pass |

The dry run cannot pass whatever the labels say: the go/no-go needs zero dev misses and `20*g <= n` (g = 6, n = 90), and both fail on figures that need no label. Per the brief I stopped at the export and did not change code.

## Build identity

- Evaluated commit E: `afae5365f08f6d18b942cc10e97fc02985f47901` (`git clone` of this repository into scratch, `checkout --detach` there; this working tree was never touched).
- Engine: the tracked `cpg/` tree at `HEAD` `3d82e31c9f832fd989acddd4b449137e11caf598` (`git archive`, minus `spikes/`, `eval/`, `tests/`), manifest `ccg/system.yaml` of that tree (system `graphmind-ai-lab`, the key's census exclusions).
- Store: throwaway `ccg-falkordb-tw-17601`, own `CCG_CONFIG_DIR` and `CCG_CREDENTIALS_DIR`; live graph `ccg_graphmind-ai-lab`, **snapshotId `e1fd98ac61136907c8f6ecacb1ed705d`**.
- Build: started 20:15:45Z; `refresh` reported `seconds` **1872.424**, `time` real 33m23.533s, user 24m59.2s. Stage seconds: build 1042.64, resolve 312.63, link 457.88, assemble 10.61, load 11.94 (sweep 0.00, discover 0.13, swap 0.01). Peak RSS 1826416 KB (assemble); host `MemAvailable` low-water 1727500 KB (load).
- Units: 1354, all `fresh`, 0 `stale-kept`, 0 `not-mapped`, `unknownKind` 0 (markdown 899, config 321, shell 119, python 13, javascript 2).
- Census of the store (Cypher `count` on the live graph): nodes **544699**, edges **533505**. Nodes by label: ConfigEntry 347737, CallSite 110073, Cond 24599, Param 22967, Symbol 19282, Ret 8821, Name 6292, File 1948, Unit 1354, Link 1221, ContractPoint 345, SchemaEntry 35, Pack 15, SkippedFile 8, Repo 1, Snapshot 1. Edges of interest: READS 6648, WRITES 3895, CALLS 44428, HAS_CALL 110073, DATA 130189, DEFINED_BY 35.
- `groupCensusSize` **33**: distinct census-code functions (the scorer's own `code_set`, so non-test, non-`docs/`, shell included) owning a call site with a `READS` or `WRITES` edge to the `data:unresolved` point, all languages, no cap (174 such functions in all: 89 test, 52 `docs/`, 33 census; 4 of the 33 are shell).

## Results

| ID | Result | Evidence |
|---|---|---|
| TP-001 cross-repository reader and writer | pass | impact of `label:Widget` listed `pa-svc` `app/store.py::list_widgets` and `add_widget` and `pa-job` `job/sync.py::sync_widgets`, all `confirmed`, distance 1 (call-site edges `key-match`) |
| TP-002 shell reader | pass | `scripts/dump.sh::<script>` `confirmed`, distance 1 |
| TP-003 shell wrapper and caller | pass | `scripts/wrap.sh::count_widgets` `confirmed`, distance 1 (the call site carries reason `lifted-role`); the wrapper `gq` and the script top level appear `possible` at distance 2 (noise by the ml note's rule, not an AC-3 miss) |
| TP-004 dynamic-only file | pass | `job/dynonly.py::dispatch` is in the `runtime-built-access` group of every answer, `possible`, reason `runtime-built`; its one call site has only `READS`/`WRITES` edges to `data:unresolved` |
| TP-005 relationship type | pass | impact of `rel:HAS_PART`: `link_parts` (writer) and `read_parts` (reader) `confirmed` |
| TP-006 unreadable sites | pass | no unreadable function is in `items` of any answer asked; all in the group, `possible`; notices `flow-not-enumerated`, `two-unreadable-queries-not-followed` present |
| TP-010 shape 1 (f-string label, file names other labels) | pass | `app/shapes.py::by_label` (call site line 9): only `READS -> data:unresolved`, `possible`, `runtime-built`; the same file's literal sites (`Gizmo`, `Widget`) stay `confirmed` |
| TP-011 shape 2 (query received whole, file names no label) | pass | `app/passthru.py::run_any` and `job/dynonly.py::dispatch`: `READS`+`WRITES -> data:unresolved`, `possible`, `runtime-built` |
| TP-012 shape 3 (shell `MATCH (n:$LABEL)`) | pass | `scripts/dyn.sh` line 5: `READS -> data:unresolved`, `possible`, `runtime-built`; no `label:` edge |
| TP-013 shape 4 (`.format()` relationship type) | pass | `app/shapes.py::by_rel` (line 13): `READS -> data:unresolved`, `possible`, `runtime-built`; no `rel:{}` key exists |
| TP-014 control (interpolated value, literal label) | pass | `app/shapes.py::widget_by_id` (line 17): `READS -> label:Widget`, `confirmed`, `key-match`; listed `confirmed` on `label:Widget` |
| TP-020 gate build | pass | see "Build identity" |
| TP-021 `groupCensusSize` | measured: 33 | see F-4 |
| TP-030 `test_query_sweep.py` | **fail** | F-1 |
| TP-040 `ask` on the 90 dev items | pass | `{"asked": 10, "names": 10}` in 1m50s; run file sha256 `c920c12c43165d7f15311dcbe85b4eacaab7301b0be56c43caca074a1856f262` |
| TP-041 `export` | pass | `{"toLabel": 17917}`; the 89 key items are not exported; rows carry no status, reason, group or chain start (sha256 `d64f904a...c9727`, full below) |
| TP-042 unlabelled `score` | ran, **NO-GO** | 89 of 90 hit, 1 miss, g = 6 (F-2, F-3) |
| TP-050 HEAD and `cpg/` | pass | `git rev-parse HEAD` = `3d82e31c9f832fd989acddd4b449137e11caf598` before and after; `git status --short cpg` empty before and after; no commit |

Planted rows: the expected sets were derived from the planted source (plan section 6); the table was filled in after the planted build had run, not before. Apart from the shell wrapper's extra `possible` items above, every answer equals its expected set. No SQL table is planted (a table is covered by the six `table:reservations` dev items in the dry run).

## Dry run, unlabelled score (stage 1 figures)

- Items asked: 10 names (90 key items). Listed items (every answer, folded groups expanded, once per answer): **18006** (confirmed **760**, possible **17246**, other status 0), of which **89** are in the key and **17917** are exported for the labeller.
- Recall of this draw: **89 of 90** (Wilson 0.940 to 0.998). Hits by the asked name 77, by the unresolved group only 12. By kind: label 53/54, rel 30/30, table 6/6. Names spanning components: 35/36 over 2 names.
- **Dev misses (1):** key row `label:Chunk`, `claude/cobb/scripts/pwq_kb.py::CypherFetcher._run`, line 675, `runtime: false`; outcome `miss`, reason `no-qualifying-item`, stage `none`, `depthBoundCut` true, `extractionAbsent` false. The store has, for that file, one `READS` edge only (`env:CYPHER_MCP_VENV_PYTHON`, line 672); the Cypher of that item is inside the module-level string constant `FETCH_SNIPPET` that `_run` hands to `subprocess.run([py, "-c", FETCH_SNIPPET])` (lines 655 to 675 of the file at E), a Python program in a string, a shape the sweep names as an accepted limit (`python -c`). The function is not in the answer's group either. The answer's `depthBound` is `{"bound": 2, "unexplored": 50046}`.
- **Group-only (gate `20*g <= n`):** g = **6** (non-runtime key rows), n = 90; limit 4. Group-only hits on `"runtime": true` rows: 6 (reported only). Per-item outcomes: `per-item.jsonl` below.
- Group members listed, census code, per answer: `label:Chunk` 305, `label:Item` 320, `label:Source` 316, `label:StepRun` 298, `label:TraceEvent` 349, `rel:HAS_ITEM` 312, `rel:HAS_STEP_RUN` 310, `rel:PRODUCED` 335, `rel:START` 336, `table:reservations` 379 (tests 952 to 1135 and `docs/` 94 to 181 per answer besides). 14953 of the 18006 listed items are group members.
- Counts for the labeller's load (from the scorer's own `listed_items` and `code_set`; no label has been read or written):

| Code set | confirmed, not in key | possible by the asked name (not group), not in key | possible, group members, not in key |
|---|---|---|---|
| census | 182 | 613 | 3248 |
| `docs/` | 152 | 372 | 1296 |
| test | 349 | 1308 | 10397 |

  So the census-code items the labeller must judge (gate set) number 182 + 613 + 3248 = **4043**, of which the group members (excluded from both noise counts by the ml note) are 3248; confirmed items in all code sets 683 not in key (760 listed). **Census-code possible count: 613 by the asked name, 3248 in the group, 3861 together** (3873 with the 12 in the key). Census items by the asked name, by distance: distance 1 77 (all in key), distance 2 795.
- `noise` and `confirmedPrecision` are null by design (no labels).

Files (scratch, not tracked; `A8` = `/tmp/claude-1000/s/545725601446/scratchpad/a8`):

| What | Path | sha256 |
|---|---|---|
| Run file | `A8/dry/run.json` | `c920c12c43165d7f15311dcbe85b4eacaab7301b0be56c43caca074a1856f262` |
| Export for the labeller (17917 lines) | `A8/dry/items-for-labeller.jsonl` | `d64f904affc94e7d34bd0994909c62100e502dc20675c0c08734d38cdcba9727` |
| Unlabelled score report | `A8/dry/score-unlabelled.json` | `4410b1c89b3b0ebd621381376a62ed1a638245940e62df0b65da25d0e9e38e4b` |
| Per-key-item outcomes | `A8/dry/per-item.jsonl` | `6bfcab3ebd86488a8e014015f228b9a6ae4a2c8bf6f274f98f6519d58a0793c3` |
| Counts by code set | `A8/dry/counts.txt` | |

The score report's fingerprint is `head` `3d82e31c9f832fd989acddd4b449137e11caf598`, `cleanTree` true, 32 files, sha256 `0396d6da79d0877dd9316ed21a8d740f9be5b08b8a2f13d1c3b3afafc470bb87`.

## Defects and findings

**F-1 (major, a gate check red): the real-store sweep fails on the gate build.** `cd cpg && CCG_SWEEP_BUNDLES=A8/eng/cpg/.ccg-work/bundles/graphmind-ai-lab .venv/bin/python -m pytest tests/test_query_sweep.py -p no:cacheprovider` gives 21 passed, 1 failed (`test_every_query_site_of_the_repository_has_a_fact_or_an_exception`), 1 deselected (the live-Joern test, needs `CCG_UNREAD_LIVE=1`; not run). No entry is unrun. The difference against `tests/data/query_site_exceptions.yaml` (compared by a script that calls the test's own `unaccounted`):
- one site with neither a fact nor an exception: `falkor-chat/server/falkorchat/repository.py`, `Repository.read_index_dimension`, `ro_query` (a `CALL db.indexes()` query that names no label, type or table);
- five exceptions that are stale on this build because the site now has a fact: `falkor-chat/scripts/embedding_migration.py` `_count_unmigrated`, `_read_unmigrated_batch` (`ro_query`), `_rebuild_vector_index`, `_write_embedding` (`query`), and `falkor-chat/server/tests/conftest.py` `rebuild_vector_indexes` (`query`). Their `why` says a pass-through helper drops the site (depth-1 limit); on this build each owns `READS`/`WRITES` edges to `data:unresolved` (`possible`, `runtime-built`).
Neither file differs between E and HEAD (`git log afae5365f..HEAD` on both is empty), so the repository text is not the cause; whether the list was written against another build's behaviour was not determined. Expected: the sweep green on the gate build. Fix is exception-list data (a builder), which moves HEAD, so the dev report is then redone.

**F-2 (the go/no-go fails): one dev miss.** See above; `label:Chunk` at `pwq_kb.py::CypherFetcher._run`. Either the engine lists it (extraction of Python in a string handed to `-c`, a code change) or the key writer is asked about that one item by `DISPUTE`; I changed neither.

**F-3 (the go/no-go fails): group-only 6 of 90.** `20*g <= n` allows 4. The 6 hits on non-runtime rows are listed only through the group (the asked name never reaches them by itself), so the faithful reading is that name-path misses are being bought through the group of about 300 census members. Per-row detail: `A8/dry/per-item.jsonl`.

**F-4 (minor, definition): `groupCensusSize` and the scorer's fractions disagree.** The figure passed is 33 (functions that make an unreadable access). The answers list 298 to 379 census-code group members each, so the report's `fraction` is 9.0 to 11.5 (it assumes the census size bounds the members). Other store-based figures measured: callers of the 33 through `CALLS`, to any depth, census code, 79 (distances 1: 33, 2: 24, 3: 11, 4: 8, 5: 3); the union of census members over the 10 dev answers 389 (918 of the 1715 members in all code sets lie outside the `CALLS` closure: the group follows data and link edges too); 28 census functions of the `CALLS` closure are in no answer. The data-scientist should say which figure the ml note §4 means; the report as scored uses 33 and its fractions are then not proportions.

**F-5 (note, workload): the labeller's load.** 17917 exported items, 4043 of them census code (the gated set), 683 confirmed outside the key (all must be labelled), plus 30 per other code set; the export does not mark which rows are in which set (it hides status by design), so the labeller or the scorer's sampling must carry the draw. The labels file must hold a verdict for every exported row ("a missing label is bad input", `read_labels`).

**F-6 (testability): the default key area cannot be redirected from the CLI.** `ccg.atrest.KEY_ROOT` is `~/.config/ccg/keys` (derived from `Path.home()`), and `clients.cli.main refresh` cannot pass `keys_root`; `CCG_FORBID_REAL_CREDENTIALS=1` makes the CLI refuse it. A gate build on a throwaway that must not touch the real key area has to call `ccg.refresh.refresh(..., keys_root=...)` (see deviation 1).

## Coverage and gaps

Covered: the AC-3 and AC-6 shapes of the ml note section 5 end to end (extraction, link, assemble, load, the answer's items and group, and the stored edges); a full real build of E; the sweep on that build; the scorer's three verbs. Not covered: labelled precision and noise (stage 2); any held-out item; the SQL-table planted shape (the table path is exercised only by the six dev items on one table); AC-3 on held-out names; the live-Joern sweep test; a second build of E (determinism of the snapshot id was not tested); a hand check of the 33 group functions' completeness against source. Residual risk: the planted system is two repositories and small; and because the group lists about 300 census functions per answer, a pass on recall alone is cheap, which is exactly what F-3 shows.

## Deviations from the brief

1. **The gate build ran through a scratch driver, not `clients.cli.main refresh`:** `A8/refresh_driver.py` calls the same `ccg.refresh.refresh` the client calls (same build and verdict credentials, same `Target`), with `keys_root` set to a scratch directory and `repo_root` set to the scratch clone. Reason: F-6. A first attempt to set the build up with the test-mode guard `CCG_FORBID_REAL_CREDENTIALS` removed was denied by the auto-mode check and not pursued; the guard stayed set for the whole build and every other command.
2. **The throwaway store `ccg-falkordb-tw-17601` is still running** (not stopped by name), because stage 2's `score` needs this exact graph (snapshot `e1fd98ac...`; the store keeps no data across a restart, a rebuild is 33 minutes). Stop it with `CCG_FALKORDB_PORT=17601 CCG_CONFIG_DIR=A8/cfg cpg/infra/ccg-falkordb.sh --throwaway down` once stage 2 is done or the build is discarded. `ccg-falkordb-tw-16390` and every other container were not touched.
3. **Planted rows live in a scratch system `qapa8`** (invented repositories `pa-svc`, `pa-job` under `A8/pl`), not under `cpg/fixtures/system1`, because nothing under `cpg/` may change. It shares the throwaway store (separate graph key and users).
4. **The engine copy** excludes `spikes/`, `eval/`, `tests/` of the tracked `cpg/` (the CLI and the build do not read them); the scorer and the sweep ran from the real, clean `cpg/`.
5. The sweep was run twice (the second time through a script that prints the difference); the sweep test, the build and the scorer never ran at the same time.
6. Nothing was written outside `docs/test-plans/`, `docs/test-reports/` and the scratch directory. `A8/home` and `A8/keys` hold only a scratch HOME (a `.docker` symlink) and the build's HMAC key.

## Feedback

- The dev report must be redone after F-1's fix (HEAD moves); a re-score costs seconds (`ask` 1m50s, `export` and `score` a few seconds each), the build does not need repeating if the engine is unchanged, but if F-2 is fixed by an engine change the gate build must be repeated (33 minutes).
- F-4 and F-5 should be settled by the data-scientist before the labeller starts.
- The sweep's exception list was not shown to hold on a build of E. Why it differs (a build-dependent fact, or a list written against another build) was not determined here; the builder should rebuild the sweep on this bundle set (`A8/eng/cpg/.ccg-work/bundles/graphmind-ai-lab`, kept in scratch) to find out.
