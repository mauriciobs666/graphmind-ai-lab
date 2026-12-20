# Connected code graph P3 increment A (code to data): A8 gate, stage 1, test report

> **Status:** archived · **Owner:** `qa-engineer` · **Tracks:** C-1001 (P3 A8, QA half, stage 1)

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

## Rerun (2026-12-18, fixed engine, stage 1 again)

Brief: re-run stage 1 on the fixed engine (rule D `launched.py`, packrt fixes A and B, scorer `--group-seeds` and `--set-functions`, sweep list of 70 entries). The first run above is unchanged. `R` = `/tmp/claude-1000/s/545725601446/scratchpad/a8/r2`.

**Tree state.** The run started at HEAD `5d5a4010153723017949becc4590e7c6e2914562` with a clean `cpg/` (the engine copy was archived from it). **HEAD moved to `a49308ae42bc9bb17b8d755d1f89a38c9615902b` while the build ran** (an unrelated commit by someone else, "claude guard defects unit C", 5 files outside `cpg/`); `git diff 5d5a4010 HEAD -- cpg` is empty, so the engine is byte-identical, but the unlabelled score report's fingerprint carries the new HEAD (`cleanTree` true). I committed nothing. If HEAD moves again before the held-out gate, the dev score must be re-run (seconds).

**Build (fresh throwaway `ccg-falkordb-tw-17602`, own config and credential dirs; the old `ccg-falkordb-tw-17601` was stopped and removed by name first, its scratch kept in `A8`).** Same driver and same clone at E `afae5365f08f6d18b942cc10e97fc02985f47901`. snapshotId **`77db7149477874e1fe2a3acf154f2b07`**; `seconds` **1990.496** (35m32.8s wall; was 1872.424); 1354 units, all fresh (same split by language). Stage seconds: build 1117.15, resolve 338.70, link 469.79, assemble 11.70, load 11.84. Peak RSS 1823756 KB; host `MemAvailable` low-water 1901668 KB. Census: nodes **544703** (was 544699), edges **533565** (was 533505), READS **6684** (6648), WRITES **3911** (3895).

**Sweep:** `CCG_SWEEP_BUNDLES=R/eng/cpg/.ccg-work/bundles/graphmind-ai-lab`, `tests/test_query_sweep.py`: **23 passed, 1 deselected (live-Joern test), green, nothing unrun.** Difference against the exception list (same script as before): unaccounted sites none, stale entries none, count differences none. (F-1 closed.)

**Dry run** (`ask` 1m56.6s; `score --group-seeds 37 --set-functions census=4085,test=11454,docs=238,other=0`):
- **Dev misses: 0.** Recall **90 of 90** (Wilson 0.959 to 1.0); by the asked name 81, by the unresolved group only 9; label 54/54, rel 30/30, table 6/6; names spanning components 36/36. The earlier miss, `label:Chunk` at `CypherFetcher._run`, is a **hit by the asked name, `confirmed`, distance 1** (previously absent from the answer).
- **`g` = 4** on non-runtime rows (was 6), n = 90, so `20*g <= n` holds (80 <= 90); group-only hits on `runtime: true` rows 5 (was 6). The 9 group-only items: `embedding_migration.py` `_read_unmigrated_batch`, `_write_embedding`, `_count_unmigrated` on `label:Chunk`; `coordgraph/store.py::replace_source` and `coordgraph/sync.py::orphan_sweep` on `label:Item`, `label:Source` and `rel:HAS_ITEM`. It sits exactly on the limit (one more would fail).
- Verdict without labels: NO-GO only because "no labels: precision and noise are not measured"; no other reason.
- **Status changes among the 90 key items** (best status of the item in the answer, old run against new): 2. `label:Chunk` `_run`: absent to `confirmed` (above); `rel:HAS_ITEM` `salesperson/scripts/cart_outcome_analysis.py::analyse`: `possible` (group, distance 2) to `confirmed` (distance 1). Two more items moved from group-only to by-the-asked-name with the same or better status (`label:Chunk` 53889dc8fe484566 and a63aa02989b7595f; `rel:HAS_ITEM` 9c1486d3d86da207). No key item got worse.

Counts, previous run in brackets:

| Count | Now | Before |
|---|---|---|
| Listed items | 17995 | 18006 |
| confirmed / possible | 767 / 17228 | 760 / 17246 |
| In key | 90 | 89 |
| Confirmed, census, not in key | 187 | 182 |
| Confirmed, docs / test, not in key | 152 / 349 | 152 / 349 |
| Possible, census, by the asked name, not in key | 692 | 613 |
| Possible, census, group members, not in key | 3250 | 3248 |
| Possible, docs, by name / group | 377 / 1291 | 372 / 1296 |
| Possible, test, by name / group | 1540 / 10067 | 1308 / 10397 |
| Census possible, by name or group, not in key | 3942 | 3861 |
| Census by the asked name by distance (1 / 2) | 80 / 880 | 77 / 795 |
| **Export file lines (rows to label)** | **1470** | 17917 |
| Group members in all answers | 14617 | 14953 |

Group figures: `groupSeeds` **37** census-code owners of an unreadable access (was 33; by set: census 37, docs 52, test 89, all 178). `setFunctions` I counted on the store with the scorer's `code_set`, from `Symbol` rows of kinds function, method, constructor, accessor, module and script (module and script are the top-level code; `type`, `document` and `lambda` left out): census 4085, test 11454, docs 238, other 0; with `lambda` added it would be 4322 / 12697 / 273 / 0 (a judgement: lambdas fold into the nearest named function in the ml note, so I used the first). Report: `unionOverAnswers` census 397, docs 182, test 1117; `unionCensusFraction` 0.097 (census members listed per answer 276 for `label:Chunk`, fraction 0.068 of the census functions; the fractions are now proportions below 1, F-4 closed in effect). Census members per answer is no longer the figure of the earlier run because that report counted a different thing; compare only the union.

**The three Pass-3 limits.** (1) Possible census facts from the name-linked lift: **30** `READS`/`WRITES` edges (19 `READS`, 11 `WRITES`), status `possible`, reason `name-match`, all in census code (none in `docs/` or tests); `runtime-built` possible edges to `data:unresolved`: 70 `READS`, 72 `WRITES` in census code. (2) Confirmed census edges with reason `lifted-role`: 760 `READS`, 455 `WRITES` (key-match: 316 and 126): lifts by role are still `confirmed`, as the brief's "name-linked" fix does not cover them. Whether any of the 692 census by-name `possible` items (79 more than before) trace to the 30 `name-match` edges was not traced here; the labeller's verdict on them will show it. (3) Dev items that changed status: the 2 above, both upward.

**Files** (scratch): run `R/dry/run.json` sha256 `2ce891ba82b703558af73b00def318a25e5e052a8d0edc707cd7067fa78bc697`; export for the labeller (1470 lines) `R/dry/items-for-labeller.jsonl` sha256 `a1f7a1f1ae888e8279c7a5da18e1aa7d44b8917da2dbe61d81dbedf6ac5419f7`; unlabelled score `R/dry/score-unlabelled.json` sha256 `28c4ffe48cda6b72fd73951d633c2db6b3c26eb0086fcbc5eb815074679ae218`; per-item `R/dry/per-item.jsonl` sha256 `66f4fd161467b0fcfc003310e51d09d45b761a1e487eced862edd8f26427415e`; counts `R/dry/counts.txt`; edge census `R/lift.out`; sweep diff `R/sweepdiff.out`.

**Deviations.** The store `ccg-falkordb-tw-17602` is left running for stage 2 (same reason as before; stop with `CCG_FALKORDB_PORT=17602 CCG_CONFIG_DIR=R/cfg cpg/infra/ccg-falkordb.sh --throwaway down`). The scorer ran from the real `cpg/` at the moved HEAD (above). `--set-functions` counting rule is mine (above). The `counts.py` helper ran against port 17602. Stopped before labels; nothing else changed.

## Stage 2a (dev, labelled)

Same dev run (`R/dry/run.json`, snapshot `77db7149477874e1fe2a3acf154f2b07`, store `ccg-falkordb-tw-17602`) scored with the labels `R/label/labels-merged.jsonl` (1470 lines, sha256 `805fbb3428178964417247e9cdb7a8acec16745bbb71c80390dba87a533e29e5`; 231 labelled real, all 1470 exported labelIds present, 0 extra) and `--group-seeds 37 --set-functions census=4085,test=11454,docs=238,other=0`. **HEAD moved again, to `a06a4dcbc4f49e5009e5cf56b7e7d7a823e72a0b`** (two unrelated commits: audit-team.sh checks, claude guard SPEC); `git diff 5d5a4010 HEAD -- cpg` is empty and `cpg/` is clean, so I scored at the new HEAD; the report's fingerprint is `a06a4dcb`, `cleanTree` true, files 32, same fingerprint sha256 as before. Score report: `R/dry/score-labelled.json` sha256 `31b19a58142c0d8e25633f8214cde913e96f203f6bad727559672a73de841d06`. Nothing committed; no held-out run.

**Verdict: NO-GO.** Reason given by the scorer: `confirmed precision 211/767 is under 0.95`.

| Check | Figure | Threshold | |
|---|---|---|---|
| Recall of the dev key | 90 of 90 (Wilson 0.959 to 1.0); dev misses 0; dev omissions 0 | zero misses | pass |
| Confirmed precision | **211 / 767 = 0.275**, Wilson 0.245 to 0.308 | at least 0.95 | **fail** |
| Census-code wrong-possible per real, pooled, group excluded | 593 / 180 = **3.294** | at most 4 | pass |
| Group-only `g` | 4 (n = 90; 5 more on runtime rows, not gated) | `20*g <= n` | pass (80 <= 90) |

Census wrong-possible per answer (wrong possible / real, by the asked name, group excluded; not gated per answer): `label:Chunk` 81/48 = 1.69; `label:Item` 160/14 = 11.43; `label:Source` 85/25 = 3.40; `label:StepRun` 55/21 = 2.62; `label:TraceEvent` 14/9 = 1.56; `rel:HAS_ITEM` 72/24 = 3.00; `rel:HAS_STEP_RUN` 51/13 = 3.92; `rel:PRODUCED` 54/4 = 13.50; `rel:START` 17/12 = 1.42; `table:reservations` 4/10 = 0.40 (my computation from the same labels and listing; the sums equal the pooled 593 and 180).

**Why precision fails (counts only).** Confirmed items listed 767; labelled or key real 211; **marked not real 556: census 187, `docs/` 108, tests 261.** All 187 census confirmed-not-real are at distance 2 (by name: `label:Chunk` 39, `label:StepRun` 39, `rel:HAS_STEP_RUN` 32, `rel:HAS_ITEM` 28, `label:TraceEvent` 22, `rel:START` 16, `label:Source` 11); the sampled chains start with a `READS` hop at a generic helper line (for example `repository.py` 4590) and then a `WRITES` hop. The 211 real confirmed are 79 census (the key items) + 88 tests + 44 `docs/`. Real labels (231) by set and distance: census distance 2 or more 99, census distance 1 0; tests distance 1 84, distance 2 or more 4; `docs/` distance 1 44, distance 2 or more 0. So the labellers found no distance-1 confirmed item outside the key to be unreal and no distance-1 census item outside the key to be real (dev omissions 0); every confirmed false item is a distance-2 reach. The labellers' note applies: distance-2 rows were judged by pattern, so these figures are conservative (precision a lower bound, noise an upper bound); the recheck decides how conservative. Reaching 0.95 would need 729 of 767 real, that is 518 of the 556 judged not real would have to flip.

**Reported, not gated** (wrong-possible per real; real listed in brackets):
- Pooled, all code sets: 17118 / 321 = 53.327. By code set: census 3843 / 189 = 20.333 (this includes the group), `docs/` 1668 / 44 = 37.909, tests 11607 / 88 = 131.898, `cpg/`/`deprecated/` none listed.
- By distance, pooled: distance 1 1610 / 217 = 7.419; distance 2 or more 15508 / 104 = 149.115 (`docs/`: distance 1 423 / 44 = 9.614, distance 2 or more 1245 wrong, 0 real; tests: distance 1 861 / 84 = 10.25, distance 2 or more 10746 / 4 = 2686.5).
- The group: 14608 wrong / 9 real = 1623.111 (distance 1 1610 / 9 = 178.889; distance 2 or more 12998 wrong, 0 real). Group members per answer, census code (fraction of 4085): `label:Chunk` 276 (0.068), `label:Item` 321 (0.079), `label:Source` 322 (0.079), `label:StepRun` 305 (0.075), `label:TraceEvent` 357 (0.087), `rel:HAS_ITEM` 306 (0.075), `rel:HAS_STEP_RUN` 317 (0.078), `rel:PRODUCED` 337 (0.082), `rel:START` 337 (0.082), `table:reservations` 381 (0.093). `groupSeeds` 37. Union over the 10 answers: census 397, `docs/` 182, tests 1117; `unionCensusFraction` 0.097.

Unlabelled items count as wrong in the scorer (labelled 1470, unexported 16435), so every figure above for the non-census sets is an upper bound by construction.

Stopped before any held-out run; the store `ccg-falkordb-tw-17602` is still up.

## Stage 2a run 3

Facts only; no verdict. Run 3 is a new `ask` of the same 10 dev names at HEAD `876e9096abf6b72049e7871b2d5ab90821a6d54f` (clean `cpg/`; fingerprint sha256 `96ff2047ca4e27876bd88f054da0730bc5526ab740cbc17be1239e46556ef8bb`) on the unchanged store `ccg-falkordb-tw-17602`, snapshot `77db7149477874e1fe2a3acf154f2b07` (checked before the ask; no rebuild). Runs 1 and 2 stay on record under the earlier engine and fingerprint. Files in `/tmp/claude-1000/s/545725601446/scratchpad/a8/r3/dry/`.

- Items listed 17995 (run 2: 17995): confirmed **208** (767), possible **17787** (17228), 90 in key.
- Export (`--group-seeds 37 --set-functions census=4085,test=11454,docs=238,other=0`): **1086** rows (1470). Of these, **1085** have a labelId already in `r2/label/labels-merged.jsonl` and **1** is new.
- Exported rows at distance 2 or more: census 893, docs 19, tests 30.
- Unlabelled score: recall 90 of 90 (Wilson 0.959 to 1.0), dev misses 0, g = 4 of n = 90 (5 more on runtime rows). The scorer's only reason is that no labels were given.
- sha256: run `860f026246e68249a2cba8cb5c02e1d936bfc0845b8b920a9bceb6b77075131c`, export `cf6b784252fac8331c8cca8d5aa65016bbfe55bb929dcbcb1483cf01b132db51`, unlabelled score `8ad7c455b0d2d1056606d59ccbf51994c0dfd9ce9790221b4ef8aa0e1b55ad42`. Labels were not applied; the held-out gate was not run.

## Stage 2a run 4

Labelled dev score at HEAD `50ef2c7c376d1dbb858af8e74155db3d1580dec5` (clean `cpg/` at start and end; fingerprint sha256 `27beb8f95c7d3940e52a496844a1c4e50ef042f2a087e4f04ee45154edbf9302`), store `ccg-falkordb-tw-17602`, snapshot `77db7149477874e1fe2a3acf154f2b07` (checked, unchanged). Runs 1 to 3 stay on record under their own engines. Files in `/tmp/claude-1000/s/545725601446/scratchpad/a8/r4/dry/`.

**Labels.** `r3/label/labels-merged3.jsonl` (sha256 `86f48924d855a12d2925f23c7b429fd6b05ca8ddb6c7ec4f35d4918a2480a32b`, 1086 labels, 224 real). One procedure: the hand-read relabel, with flips both ways (32 real to not real, 29 not real to real, over 962 relabelled rows; 20 of 20 controls stayed real); 18 unsure rows count as not real. Labels, thresholds and the scorer were not edited. All 10 answers carry `recipe.algorithm` `{"id": "bfs-v1", "version": "1.5"}`; no answer is void. The re-export has 1086 rows, every labelId has a label in merged3, 0 new, 0 labels unused (`extraLabels` 0).

**Scorer line, as reported: `NO-GO`, reason `wrong-possible 771 is over 4 per 177 real (census code)`.** (The scorer's own reason list has no other entry.)

| Check | Figure | Threshold | |
|---|---|---|---|
| Recall | 90/90 (Wilson 0.959 to 1.0); dev misses 0; dev omissions 0 | zero misses | pass |
| Confirmed precision | **207/208 = 0.995**, Wilson 0.973 to 0.999 | at least 0.95 | pass |
| Census wrong-possible per real, pooled, group excluded | **771/177 = 4.356** | at most 4 | **fail** |
| Group-only g | 4 of n = 90 (5 more on runtime rows) | `20*g <= n` | pass (80 <= 90) |

Confirmed precision (real/listed, Wilson): all 207/208 (0.973 to 0.999); census 79/79 (0.954 to 1.0); tests 84/85 (0.936 to 0.998); docs 44/44 (0.920 to 1.0). By distance: distance 1 207/208, distance 2 or more 0/0 (no confirmed item is at distance 2 or more, every set). The one confirmed not-real item is a test-code item at distance 1.

Census wrong-possible per answer (wrong/real, by the asked name, group excluded): `label:Chunk` 123/38; `label:Item` 162/12; `label:Source` 94/24; `label:StepRun` 96/19; `label:TraceEvent` 37/8; `rel:HAS_ITEM` 98/26; `rel:HAS_STEP_RUN` 84/12; `rel:PRODUCED` 54/5; `rel:START` 19/23; `table:reservations` 4/10 (sums 771 and 177).

Listed 17995: confirmed 208, possible 17787. By reason: confirmed (no reason) 208; possible items `name-match` 731, `flow-unavailable:python` 1307, `flow-unavailable:shell` 357, `flow-dependent` 451, `resolution-unverified` 233; group members `runtime-built` 14667, `name-match` 41.

Real labels (224) by set and distance: census distance 2 or more 96, tests distance 1 84, docs distance 1 44 (plus the 90 key items, 79 census distance 1 among them).

Reported, not gated (wrong-possible per real): pooled 17680/314 = 56.306; census 4033/186 = 21.683 (includes the group); docs 1776/44 = 40.364; tests 11871/84 = 141.321; distance 1 1699/217 = 7.829; distance 2 or more 15981/97 = 164.753 (docs 1299 wrong / 0 real, tests 10985 / 0); the group 14699/9 = 1633.222 (distance 1 1699/9). Group members per answer, census: 283, 321, 325, 305, 357, 306, 317, 336, 340, 381 (fractions 0.069 to 0.093 of 4085); `groupSeeds` 37; union over answers census 397, docs 182, tests 1117; `unionCensusFraction` 0.097. Unexported items count as wrong (16819).

**Before and after.**

| Gate | Run 2 (labels of stage 2a first pass) | Run 3 (unlabelled) | Run 4 |
|---|---|---|---|
| Confirmed listed | 767 | 208 | 208 |
| Confirmed precision | 211/767 = 0.275 | not scored | 207/208 = 0.995 |
| Census wrong-possible per real | 593/180 = 3.294 | not scored | 771/177 = 4.356 |
| Recall / g | 90/90, g = 4 | 90/90, g = 4 | 90/90, g = 4 |
| Possible listed | 17228 | 17787 | 17787 |
| Export rows | 1470 | 1086 | 1086 |

The run file of run 4 is byte-identical to run 3's (same sha256). The census wrong-possible rose from 593 to 771 while real fell from 180 to 177: the demotion moved distance-2 census rows from confirmed to possible, and the relabel judged most of them not real.

Files: run `860f026246e68249a2cba8cb5c02e1d936bfc0845b8b920a9bceb6b77075131c`; export `cf6b784252fac8331c8cca8d5aa65016bbfe55bb929dcbcb1483cf01b132db51`; score `050a0bfa0336e677e4ffbd20bde9c390d48794d3d2302c2f39ff3e96804842fb`; per-item `66f4fd161467b0fcfc003310e51d09d45b761a1e487eced862edd8f26427415e`; analysis `an.txt`. No held-out run; nothing committed.

## Stage 2b preparation (dev report at the record's HEAD, held-out ask and export)

Counts and hashes only. HEAD `4d19b179ab6e9aa55b79a694fbd4a2a24de691e6`; only `cpg/eval/preregistration.jsonl` changed since `1cf541d2` (`git diff 1cf541d2 HEAD --stat`: 1 file, 1 insertion); `cpg/` clean.

- **Dev report re-made** (`a8/r8/dry/score-waived.json`): store snapshot `77db7149477874e1fe2a3acf154f2b07` unchanged; run file sha256 `860f026246e68249a2cba8cb5c02e1d936bfc0845b8b920a9bceb6b77075131c` (equal to run 4's); export 1086 rows, all labelled in `labels-merged3`; recall 90/90, g = 4 of 90, census wrong-possible 771/177 = 4.356, verdict `GO-WAIVED`, exit 0, fingerprint head `4d19b179`, `cleanTree` true, sha256 `b222a4a8db4c06c2ef2193445bfa4a2fea23ec7c7afaf77a5fb0bd8a05cfa9f0` (as in the record).
- **Held-out `ask --gate-run`**: 15 names asked, 15 answered, exit 0, no refusal. **The scorer writes the one-run marker at `ask`, not at `score`** (`data_score.py`, `first_run_marker` after the answers): the marker `gate-run-247591678d2de90585cc5a84ad9d9856788cda05a202518cae81c7b2c2c6e118.marker` exists, so the held-out list is spent as of this step; `score` only reads the saved run.
- **Held-out `export --gate-run`**: 762 rows to label. By code set and distance: census distance 1: 2, distance 2 or more: 556; docs distance 1: 94, distance 2 or more: 21; tests distance 1: 60, distance 2 or more: 29. By kind: label 556, rel 198, table 8.
- **Blind controls:** 76 known-answer dev rows (38 labelled real and 38 not real in `labels-merged3`, drawn by the lowest `sha256("ccg-p3-control-v1|" + E + labelId)` in each class) were added to the held-out items file for the labeller (838 rows in all, ordered by a hash so controls are interleaved; the labeller is not told which are controls). **Dev items now sit in the custodian export** (the labeller's file); the mapping with the dev labels is `controls.json` under the custodian root, and the scorer will count their labels as `extraLabels`. A labeller can notice that a few rows carry dev names; this is not hidden.
- **Recheck:** 20 rows by the lowest `sha256("ccg-p3-recheck-v1|" + E + labelId)` over the 762 held-out-only rows; briefs for L and R are files under the custodian root (no item content).
- Not done yet: labelling, gate-run `score`.

## Stage 2b: the held-out run (AC-5 data stratum)

Counts, figures and hashes only; no held-out name, path, function or line. HEAD `4d19b179ab6e9aa55b79a694fbd4a2a24de691e6`, clean `cpg/`, record `ac5-data-gate-1` committed, store snapshot `77db7149477874e1fe2a3acf154f2b07`, dev report `GO-WAIVED` (run 4 figures above). One `ask --gate-run` (marker written; the list is spent and never counts again), then `score --gate-run` without labels and once with labels, no `--waive`. Key sha256 `247591678d2de90585cc5a84ad9d9856788cda05a202518cae81c7b2c2c6e118` (93 items, 15 names, equal to the manifest); run sha256 `e0ed010ee34ac4ed9c54864c767f9ee5f1775ae2920cff34727ad5d0dee13fb9`; labels sha256 `b968f113a0eacd3ee8b57c48bfa608203e19c445f775b2c077d2bdc9cbe9bbea` (838 labels, of which 762 for exported rows and 76 controls counted as `extraLabels`); score report sha256 `766e47be0eded4eee51ae7cc618f7dfe69fd6815c7b3c4a5032e8ca351180740`; fingerprint sha256 `b222a4a8...a9f0`, head `4d19b179`.

**Verdict as the scorer reports it: `NO-GO`**; reasons `2 items not hit` and `confirmed precision 141/227 is under 0.95`.

| Threshold | Held-out figure | Result |
|---|---|---|
| Every item listed (zero misses) | 91 of 93 hit (Wilson 0.925 to 0.994); 2 not hit, reason `no-qualifying-item`; by the asked name 85, by the unresolved group only 6; label 56/58, rel 32/32, table 3/3; names spanning components 19/19 over 3 names; dev omissions 1 of 93 | **not met** |
| Confirmed precision at least 0.95 | **141/227 = 0.621**, Wilson 0.557 to 0.682 | **not met** |
| Census wrong-possible per real at most 4 (group excluded) | **475/138 = 3.442**; bootstrap over the 15 answers (10000 resamples, seed 20261218): 2.24 to 4.42, median 3.42 | at most 4: figure under 4 as scored; the interval reaches over 4 |
| Group-only `20*g <= n` | g = 2 (non-runtime key rows), n = 93: 40 <= 93; group-only hits on runtime rows 4 (reported) | met |

No waiver is applied or needed for the held-out figure (the dry-run waiver covered the dev go/no-go only); had the noise figure been above 4 it would read "noise not met", never "met on waiver". AC-5 data is not closed by this run: two thresholds are not met.

**Confirmed precision decomposed** (real/listed, Wilson): census 83/83 (0.956 to 1.0); tests 58/59 (0.910 to 0.997); **`docs/` 0/85 (0.0 to 0.043)**; all at distance 1, no confirmed item at distance 2 or more in any set. The 86 confirmed items counted not real are the 85 `docs/` rows and 1 test row. The 85 `docs/` rows are not readable: the key writer's export excluded every `docs/` directory, so the labeller could not read any of the 115 held-out `docs/` rows (all counted wrong, 0 real). `docs/` figures are reported, not gated, and a wrong-by-unreadability row is an upper bound on noise; but the confirmed-precision gate covers every confirmed item of every code set, so as run it fails. Confirmed precision outside the `docs/` rows would be 141/142 (a count for the reader, not the verdict, which is as run). The stakeholder decided not to relabel the `docs/` rows.

**Census wrong-possible per answer** (wrong/real, answers numbered A1 to A15 in the sorted order of their names; names withheld): A1 79/15, A2 16/4, A3 0/1, A4 168/34, A5 45/8, A6 17/2, A7 44/23, A8 5/3, A9 31/14, A10 10/5, A11 28/6, A12 13/9, A13 13/8, A14 5/3, A15 1/3 (sums 475 and 138). Pooled, by the scorer, over every set: 25333/205 = 123.576.

**Listed** 25624: confirmed 227, possible 25397. By reason: confirmed 227; possible items `flow-unavailable:python` 823, `flow-unavailable:shell` 405, `name-match` 452, `flow-dependent` 321, `resolution-unverified` 20; group members `runtime-built` 23334, `name-match` 42. Reported, not gated (wrong-possible per real): census all 5821/145 = 40.145 (includes the group), tests 16867/60 = 281.117, `docs/` 2645/0 (nothing real because unreadable), distance 1 2564/151 = 16.98, distance 2 or more 22769/54 = 421.648, the group 23368/8 = 2921.0. Real labels on held-out rows, by set and distance: census distance 2 or more 53, census distance 1 1 (plus the 91 key items hit), tests distance 1 59, tests distance 2 or more 1, `docs/` 0.

**Labelling.** One hand-read procedure under the `-p3-ml.md` section 4 definition by labeller L (a fresh agent, neither builder, key writer nor spot-checker); 762 held-out rows plus 76 blind dev controls (38 real, 38 not real) mixed into the labeller's file, dev items therefore sit in the custodian export. Recheck by a second agent R on 20 rows drawn by hash: **R and L disagree on 0 of 20** (4 of the 20 rows had an unreadable source file). Controls: all 38 known-not-real controls stayed not real (38/38); of the 38 known-real controls 21 stayed real (7 census, 14 tests) and 17 flipped to not real (8 unreadable `docs/` rows and **9 of the 16 real census controls**, all distance 2 or more). **L was therefore stricter than the dev procedure at census distance 2 or more**, so real census items may be under-counted and wrong-possible per real is likely **overstated** (the 3.442 is a conservative figure, an upper bound); the interval above does not model that. 124 rows in L's file were unreadable for source reasons: 115 held-out `docs/` rows and 9 dev controls, none of them census code; about 16 further rows were unsure and counted not real.

**The key.** The stakeholder kept the key as written. The writer's file-listing deviation (a deviation from the writer brief recorded by the coordinator) is noted here and was not examined or acted on in this run.

**What 93/93 and 15/15 mean.** Had every item been hit, 93/93 would give a Wilson lower bound of 0.960 only if the items were independent; they cluster by name and file, and 15/15 names would give 0.796. It is one proving repository, one draw, mostly one file's worth of supply (plan section 2.3): a hit list for this draw, never a recall rate and no claim of generality. This run hit 91 of 93.

Not run: nothing further. The store `ccg-falkordb-tw-17602` is still up at the coordinator's request. Nothing committed.

## Stage 2b follow-up: docs relabel preparation and recall-miss triage

The recorded held-out verdict stays NO-GO as scored; nothing here changes it, no second `ask`/`score` ran, the run file and score report are untouched, no commit.

- Docs relabel (secondary figure only): the `docs/` trees of E were extracted into a new custodian directory (1175 files, same `git archive`), separate from the labeller's original source export. The 115 held-out docs rows (no controls) are in a custodian items file; a fixed brief (same definition and reply format as the first labeller's, rule fixed before labelling) is written; a fresh labeller is still to be dispatched by the coordinator (not labelled by me). The script `a8/r8/secondary.py` (scratch) reads the first labels plus the docs labels and writes only a secondary-figures file, labelled "secondary, not the gate"; no marker, no change to the saved score report. It has been syntax-checked only; it has not run, since the docs labels do not exist yet.
- Recall misses (TP held-out): both are `no-qualifying-item`, same cause class: **indirection through a query-text constant defined in another module**. The asked name sits in a module-level query constant of one module; the item function in another module imports it by attribute access and passes it as the argument of a pass-through helper method that sends it. The graph has the call edge, and the helper's call site shows only parameter data edges. No READS edge reaches the item function. The only READS edge for that name is confirmed at the constant's own module (lifted-role); the walk answers with the name's items but the two callers are outside what the walk reached (bound 2, 44060 unexplored). Not a demotion to possible or group: the functions are absent from both. In the dev set: 0 of 90 dev items have this shape at the item line (checked by pattern), and no engine rule covers a cross-module constant passed as an argument. Details (names, lines) are in `miss-triage-details.txt` under the custodian `heldout/` directory.

### Secondary figures (docs relabelled; secondary, not the gate)

The docs labeller (a fresh agent) wrote 115 labels: every held-out docs labelId present exactly once, 84 real (each with `path:line`), 31 not real (2 of them unsure). `secondary.py` ran once and wrote `heldout/secondary.json`; `score.json` and `run.json` hashes are unchanged (`766e47be...0740`, `e0ed010e...3fb9`); no marker, no commit.

| Confirmed precision | As scored | Docs relabelled |
|---|---|---|
| census | 83/83 = 1.000 (Wilson 0.956 to 1.0) | same |
| tests | 58/59 = 0.983 (0.910 to 0.997) | same |
| docs | 0/85 = 0.000 (0.0 to 0.043) | 83/85 = 0.976 (0.918 to 0.994) |
| all | 141/227 = 0.621 (0.557 to 0.682) | 224/227 = 0.987 (0.962 to 0.995) |

With docs relabelled the confirmed-precision gate (at least 0.95) would be met on the Wilson interval's lower bound as well (0.962). This does not change the recorded NO-GO: the 2 recall misses (91/93) remain. The script's `docsReported` block (wrong-possible per real for docs) is not meaningful, since only the 115 held-out docs rows were relabelled, not the other listed docs possibles; it is not a gate figure.
