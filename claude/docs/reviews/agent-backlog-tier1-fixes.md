# Review: agent backlog tier-1 fixes (U1, U2, U3)

> **Status:** active · **Owner:** `analyst` · **Tracks:** cobb K-020, tico K-015, cobb K-024 (manual half), tdd-engineer K-008, architect K-005

## Scope & verdict

Reviewed against the tree and the live graphs, per `claude/docs/plans/agent-backlog-tier1-fixes-coordination.md`. Root `REVIEW.md` and `falkor-chat/REVIEW.md` read; no rule in either changes a verdict here. Owners' reports were treated as claims. Read-only `mcp__cypher__query` only; nothing was written to any graph, no source edited.

| Unit | Artifact | Verdict |
|---|---|---|
| U1 | `docs/manuals/graph-ontology.md` (uncommitted) | **approve with suggestions** (0 blockers, 0 majors, 3 minors, 3 nits) |
| U2 | `cypher-mcp/server.py` + `tests/test_server.py`, f7b91e3a | **approve** (1 nit-level note) |
| U3 | `falkor-chat/AGENTS.md`, 56d07a7f | **approve with suggestions** (2 minors) |

CPG: considered, not relevant — the three units are a user manual, a one-string error message and two prose clauses; the one code-level fact needed (the `CpgBuildInfo` marker) was read straight from `cpg_falkorchat`.

## U1 — graph-ontology manual

### Claims verified (all by live query or file read)

- **(a) `ws:agent-team`.** Counts re-run with `MATCH (n) RETURN labels(n)[0], count(n)`: Document 580, Chunk 1249, Entity 22099, DocumentDeletion 251, Agent 14, User 1, WorkspaceConfig 1; no `Message` node (the label exists in `db.labels()`, zero nodes). `CALL db.relationshipTypes()` returns exactly INGESTED_BY, HAS_CHUNK, ABOUT, RELATES_TO, SAME_AS, SUPERSEDES. `MATCH (n) WHERE n.author IS NOT NULL` returns 0. `kaizen_team` is absent from the loaded-graph list. Documents by `status`/`sourceKind`: ready/agent 539, failed/agent 38, ready/document 3 (sum 580; "38 failed" correct). `createdAt` ranges 1.789e12 to 1.797e12, i.e. epoch ms. `text STARTS WITH 'Fact:'`: 170 raw, 410 other. Every Document has an `INGESTED_BY` edge (0 orphans). Entity types are the seven listed.
- **(b) §4b / §4d.** §4b checked against `ws:acme` (29 Documents; ABOUT 544, HAS_CHUNK 87, INGESTED_BY 29 all to `User`, SAME_AS 7, RELATES_TO 381) and `falkor-chat/docs/DESIGN.md:236-241`. §4d was "never checked live" per the brief; I checked it on `ws:demo`, which does hold commerce data: Customer 1587, Cart 805, CartItem 919, Order 30, OrderLine 31; edges HAS_CART/PLACED/HAS_LINE/HAS_ITEM with exactly the stated directions; `Customer.customerId` equals a `User.userId`; all 30 orders are `placed` (the four statuses are DESIGN.md:260). `ws:acme` has none of those labels (stated correctly). `Product` on `reference`: 15 nodes, keys exactly as listed; `Entity` on `reference` has no nodes.
- **(c) Removed edges.** `ws:acme` has no `MENTIONS` and no `DERIVED_FROM` (25 live relationship types listed). `MENTIONS_MEMBER` (19) and `PRODUCED` (14, StepRun to Message) are live and correctly kept.
- **(d) CPG marker.** `keys(b)` on `cpg_falkorchat` `:CpgBuildInfo` = BUILT_AT, PARSED_AT, SOURCE_PATH, PROVENANCE, SOURCE_ORIGIN, SOURCE_COMMIT, SOURCE_TREE, SOURCE_DIRTY (eight); `MARKER_ORIGIN` null; `size(SOURCE_COMMIT)`=40, `size(SOURCE_TREE)`=40; tree `078908833aac…` matches the manual's `07890883…`. `skills/joern-cpg/scripts/git-provenance.sh:243-253` is the eight-key stamp and its comment states the whole-property-set replacement. The FAQ's `MARKER_ORIGIN`-before-`PROVENANCE` rule matches `skills/cpg-analysis/references/freshness.md:34`. The 21-label / 19-type claims re-count: `CALL db.labels()` → 21; `CALL db.relationshipTypes()` → 19. "No loaded graph is hand-written / pre-2026-09-07 shape": only one `cpg_*` graph is loaded and it is a pipeline stamp.

### Try-it queries run live

All returned rows. CPG: `post_message` lookup (4 rows), callees (4), callers (29, includes test code). `ws:agent-team`: both raw-note queries (3 rows; 11 agents). `reference`: both `access-request` queries (`submit`/human; 6 transitions). `ws:acme`: thread read and `AT_STEP` query, both only with the `$tid`/`$id` parameter replaced (see N1). None failed or came back empty.

### Mermaid

Six diagrams (§1, §2, §3, §4a, §4b, §4c), all `flowchart`; read for syntax only, not rendered (no Mermaid CLI run). Labels containing `<br/>`, commas or parentheses are quoted; edge labels are well formed; no reserved node id. Valid.

### Remaining-hit rulings (`grep -nE 'kaizen_team|MENTIONS|PRODUCED|DERIVED_FROM|KaizenEntry'`, unfiltered, one file)

| Line | Hit | Ruling |
|---|---|---|
| 272-273 | `kaizen_team`, `KaizenEntry`, `PRODUCED`/`MENTIONS` in a "will not work here" gotcha | keep; correct and useful |
| 375, 391 | `MENTIONS_MEMBER` | keep; live (19) |
| 429 | `MENTIONS`, `DERIVED_FROM` called absent | keep, but see M1 |
| 452, 469 | `PRODUCED` StepRun→Message | keep; live (14); clause on 452 see M2 |

No `kaizen_team` appears anywhere else in the manual, including the H1, §2 and the FAQ.

### Findings

**M1 (minor) · line 429 · verified.** "appear in no current schema" is true of `DESIGN.md` and of `ws:acme`, but `falkor-chat/docs/QUERIES.md:3612` and `falkor-chat/server/tests/test_repository.py:5190` still describe a surviving `Chunk` that `DERIVED_FROM` a deleted `Message` as a "verified boundary edge", and `DESIGN.md:52` names `MENTIONS` as a rejected alternative. A reader who finds those will think the manual is wrong. Suggest "neither edge is in `DESIGN.md`'s schema or in `ws:acme`'s live relationship list; `DERIVED_FROM` survives only in a reset-test fixture (`QUERIES.md` §18), so don't build on it". (The stale QUERIES.md text is falkor-chat's, not this manual's; route separately if wanted.)

**M2 (minor) · line 452 · verified, carried over unchanged.** "reused a `falkor-chat`-wide naming convention for 'who/what created this artifact'" has no support: `DESIGN.md:585-587` says only that `PRODUCED` is a distinct edge from `EMITTED` so the two meanings are not conflated. Delete the clause (it predates this diff, but the rewrite touched the row's neighbours).

**M3 (minor) · line 126 · verified.** The `CpgBuildInfo` row is one table cell of 1,033 characters (919 before), mixing the property list, the closed-by-construction rule, the hand-written-marker rule and a pre-2026-09-07 history note. It reads as a paragraph; end users skim table cells. Keep the eight names and the "closed set" sentence in the cell; the rest already lives in the FAQ.

**N1 (nit).** The thread and workflow-run "Try it" queries use `$tid`/`$id`, but `mcp__cypher__query` takes no parameters; say "replace with a literal id". **N2 (nit).** §4d could name `ws:demo` as the live place to try the commerce nodes (I verified it there) and carries no "Try it". **N3 (nit).** The graph table says `reference` is "one, global" while `reference-test` is also loaded; one half-sentence covers it.

### Additions beyond the two items — judged

- **§4b rewrite:** accurate (see (b)); was stale before ("not implemented" while `ws:acme` holds 29 documents), so in scope in spirit. Keep.
- **§4d:** accurate, one short paragraph, no internals beyond the data model; fits a schema-reference manual aimed at people about to write Cypher. Keep.
- **`reference` `Product`:** accurate and live; Keep.
- Growth: 5,405 → 5,887 words (`wc -w`, HEAD vs working tree); the increase is new scope (§2 replacement, §4d), not restated history. The growth-stops bullet does not cover `manuals/` in any case.

### What's solid

Every number is dated and re-counts; the `kaizen_team`-shape warning is placed where a returning reader would hit it; the FAQ now checks `MARKER_ORIGIN` before `PROVENANCE`, closing the exact gap named in cobb K-024.

## U2 — `cypher-mcp` unreachable message

- `explain_error` now reads "(falkor-chat/scripts/start_falkordb.sh -d)"; `start_falkordb.sh:25-26,43` accepts `-d|--detach`; lines 99-114 use `docker run … --rm -d` / `--rm -it`, so no stopped container survives and `docker start falkordb-dev` could never work. **Verified.**
- Suite: `cd cypher-mcp && .venv/bin/pytest tests -q` → `125 passed, 11 deselected`. 
- Can the test fail? Mutant planted and reverted (file restored, `git status` clean): re-adding ", or docker start falkordb-dev" turns `test_error_falkordb_unreachable` red; the new `"docker start" not in out` and `"start_falkordb.sh -d"` assertions both bind. The test's expected strings are literals, not read from `server.py`.
- Unfiltered sweep, `grep -rnI "docker start" .` excluding `.git`, `node_modules`, `.venv`, `.cpg-artifacts`: no live source still advises it. Hits: `docs/plans/cpg-query-access.md:626` quotes the old message but is `archived` (no change); `claude/teco/hooks/ensure-environment.sh:126`, its test, `mapping.tsv`, `opencode/docs/plans/devops-opencode-headless-coordination.md:229` and `claude/graph-dba/falkordb-quirks.md:270` say it is *not* a recovery path (consistent); the rest are kaizen histories and review records; `cpg/sandbox` hits are unrelated container steps. `cypher-mcp/README.md:690` already says `start_falkordb.sh -d`.

**Verdict: approve.** One note, not a finding against the diff: the running MCP is the containerised image, whose tag is a content hash (`cypher-mcp/README.md:511`, and `:618` "a running session silently keeps talking to a pre-rebuild image"). The new text reaches agents only after `cypher-mcp/build.sh` and a session restart (inferred from the README, not run). Say so when closing cobb K-020.

## U3 — `falkor-chat/AGENTS.md`

- **Defaults.** `seed_workflows.sh:101`, `seed_salesperson.sh:158`, `verify_salesperson.sh:60`, `seed_demo.sh:43` all `WS_ID="${1:-${FALKORCHAT_WS_ID:-acme}}"`; `config.py:16` `WS_ID` default `"acme"`. Verified. `ws:acme` "populated": live 52 Message, 29 Document, 21 WorkflowRun, 544 Entity.
- **"Unguarded".** `bootstrap_schema.sh:111` (`local g="ws:${wid}"`), `seed_demo.sh:53`, `seed_agent_team.sh:47`, `backfill_thread_ids.sh:56`, `backfill_document_current.sh:55`; `seed_workflows.sh`/`seed_salesperson.sh` go through `db.py:84` `f"ws:{ws}"`. A grep for any `ws:`-prefix test or refusal across `falkor-chat/scripts` and `server/falkorchat` found none. Verified statically; not run live, because the demonstration would create a stray `ws:ws:acme` graph on the shared instance.
- **Convention.** Rows are 688 and 506 characters (under 700); the file is 2,928 words (was 2,869; already over ~2,500 before) and has two over-700 lines (89, 90) before and after, none of them these rows. The clauses state a present-tense hazard and no history. 

**M4 (minor) · "so do the seed scripts" / "all target it" · verified.** Both are non-exhaustive but read as exhaustive. The first omits `seed_agent_team.sh`, `backfill_thread_ids.sh`, `backfill_document_current.sh` (also unguarded) and the second omits `verify_workflows.sh:44` and `start_server.sh:109`, which default to `acme` too. Suggest "every script that takes a `<wsId>` builds `ws:${wid}` unguarded" and "the other `acme`-defaulting scripts (`verify_workflows.sh`, `start_server.sh`) too" or drop the enumerations in favour of the rule.

**M5 (minor) · scope vs the backlog item.** K-008 named `seed_catalog.sh` as a bare-id script; it builds no `ws:` key (it writes `reference`), so omitting it is right; when K-008 is closed, record that its premise was narrowed.

**Verdict: approve with suggestions.**

## Open questions

None blocking. Routing: M1–M3 and the nits to `tico`; M4 to whoever owns the `falkor-chat/AGENTS.md` follow-up; closing K-015/K-024/K-020/K-008/K-005 in the kaizen plans is their owners' step. U1 is uncommitted; the writer's `Last updated` and `Tracks` header are fine.

## Pass 2

Round-2 gate over a1355822, a26d266f, 4587e4de, a4bd818b, 12e2adcf, 30c21d13 (CPG: considered, not relevant — docs, shell and a test; code facts read directly). Every claim re-verified against the tree; nothing from a unit report taken on trust.

**Verdicts:** a1355822 **approve with suggestions** · a26d266f **approve** · 4587e4de + a4bd818b **approve with suggestions** · 12e2adcf + 30c21d13 **approve with suggestions** (one major). Pass 1 dispositions: M1 to M3 and N2 (U1) were applied in a2a5201e (checked in the manual: line 429 reworded, the "naming convention" clause gone, no line over 700 characters, `ws:demo` named at line 511; N1 and N3 not applied, nits; committed; the tico K-015 history line's "157+/115-" matches `git show --stat a2a5201e`, `grep -c kaizen_team` = 1); M4 fixed in 9b23f4cb; M5 recorded in the tdd K-008 history line. U2 unchanged, its image-rebuild caveat now appears in the cobb K-020 history line.

### (3) a1355822, SERVER.md §1.7 and example config

- Every new §1.7 bullet checked against code: `executor.py:585` (`tracer or _NULL_TRACER`) and `:720` (tracer used only if `run["trace"]`); `app.py:639` wires `GraphTracer(repo)` and `schemas.py:282` accepts `trace`; `app.py:647-` builds `WorkflowTrigger` with no `trace=`, `trigger.py:44` defaults it `False`, `config.py` has no trace setting; `schemas.py:294-297` `input` defaults `{}`, no `extra=forbid`, `services.py:2532` message verbatim; `test_services.py:74` `FakeRepo`; `test_salesperson_scaffold.py:55,213` `_SCHEMAS`/bare lookup; `seed_nlq_eval_corpus.py:342-350` sequential-by-design and the "Model is unloaded" text; `scripts/test_queries.sh` has no `python`/`pytest`/`falkorchat` invocation (grep empty). All true.
- **Build under `ModelGateway` with `OPENAI_API_KEY` unset: run, not traced.** `env -u OPENAI_API_KEY FALKORCHAT_OPENCODE_CONFIG=falkor-chat/config/opencode.example.json .venv/bin/python -c "ModelGateway.from_env()"` builds; the same with `opencode.cloud.example.json` raises `ModelConfigError ... 'OPENAI_API_KEY' ... is not set`, so the stated reason for the split is real and the control can fail. `pytest -k "opencode or modelconfig or example"` 123 passed.
- **m1 (minor).** `falkor-chat/docs/SERVER.md:596` (the config file tree) still lists only `opencode.example.json`; add `opencode.cloud.example.json`.

### (5) a26d266f

- Strict xfail is genuine: `_chat_content('x({"tool_calls": [{"function": {"name": "y", "arguments": "{}"}}]})')` returns `[('y', {})]` (the inner call; `x` lost) while the control `x({"a": 1})` returns `[('x', {...})]`; `llm.py:322` envelope branch precedes the `_BARE_CALL_OPEN` guard at `:330`. The test reports XFAIL, and being `strict` it goes red when the fix lands, as intended. The reason string does not over-claim.
- model-bench: `(_Z_95 - NormalDist().inv_cdf(0.975)) / math.ulp(...)` = 2.0 (run); `retrieval_baseline.json` `recall_at_10` = 0.9736842105263158 = 37/38; `queries.jsonl` has 38 items and exactly `gr-15`, `gr-34` with more than one relevant doc (run). `model-bench` `tests/test_stats.py` 285 passed.

### (4) start_agent_team.sh install stamp (4587e4de, a4bd818b)

Run: `scripts/test_start_agent_team.sh` PASS (6 cases); `tests/test_opencode_config_resolution.py` 30 passed. I also ran the stamp expression verbatim under `set -euo pipefail` for cases the tests do not cover: empty stamp file, different python version (`-V` output), venv python missing, `pyproject.toml` missing, `sha256sum` absent (PATH stripped; absolute bash). Results: empty stamp file reinstalls; different python reinstalls; python missing yields an empty `want_stamp` and reinstalls; no `sha256sum` yields empty and reinstalls (rc 0, no abort); a stamp match skips. `.install-stamp` sits under the gitignored `.venv/`.
- **m2 (minor).** The a4bd818b comment says an unavailable manifest leaves `want_stamp` empty. It does not: `cat` failing inside the brace group is masked by the group's last-command status, so a hash of the remaining text is produced (probe: manifest missing gives a non-empty stamp). Harmless, because `pip install -e` then fails under `set -e` before the stamp is written, but the comment is wrong; reword or drop "no manifest".
- **m3 (minor).** The repair is not pinned by its own test: a4bd818b touches only the script, and `test_start_agent_team.sh` still has the 6 original cases. The "never aborts under `set -e`" property is exercised only incidentally (the stubbed venv in `test_opencode_config_resolution.py` has no `python`). Add cases for no venv python, empty stamp file and a changed `python -V` (all pass today by my probe). Process note: 4587e4de was committed with a red `test_opencode_config_resolution.py` and repaired by the next commit; the ledger should say the first commit alone is not a valid revert point.
- nit: the stamp keys on manifest, path and `python -V` only, so a package uninstalled by hand with an unchanged `pyproject.toml` is not repaired; `AGENT_TEAM_FORCE_INSTALL=1` is the documented escape hatch.

### (1) and (2) kaizen closures and rewrites

Spot-checked 17 closures/rewrites against the tree; evidence lines that held: analyst K-001 (16 `*-rca.md` in the two dirs, 14 `Owner: analyst`, run); data-scientist K-001 (22 plans and 21 reviews with `Owner: data-scientist`, run; both example files exist); cobb K-030 (13 agent prompts carry `ingest_document` and `produced_by`, run; only `cobb.md` names `kaizen_team`, in retirement prose; commit 209017cf exists); tico K-015 line (above); qa K-007 and tdd K-010 (a1355822 bullets, above); coder K-006 rewrite (all six rows traced: rows 1 to 3 and 7 in SERVER.md §1.7, row 4 in `DESIGN.md:430-431,657-658` plus the K-029 note at `:408-414`, row 5 solved by `test_storefront.py:1893` `catalog_repo`, row 6 kept as the single remaining item; nothing still open was lost); teco K-017 (hook wired at `teco.md:11`, run at `:84`; closure honestly notes the prompt side is not one line); cobb K-020 (`server.py:917`), K-025 (`SKILL.md:508` "retired with `kaizen_team`"), K-052 (`claude-code.md` ~303-315), K-033 (1,990 words, no line over 700, run); cobb K-021/K-024/K-055/K-063 rewrites (K-024's lines 74 and 112 of the archived plan, K-021's `KaizenEntry` shapes still at `server.py:22-146`, K-055(b) no `SessionStart` in `.claude/settings.json`, K-055(c) `freshness.md:5`, K-063 `description` = 973 chars, all re-run). Each rewritten item reads as one present-tense body.

- **M6 (major) · data-scientist K-004 is closed but not done.** The item named three places carrying "one ULP" (`test_stats.py`, `model-bench/docs/HISTORY.md`, and `docs/reviews/small-model-benchmarking-ml.md:247`, finding n-ML-3, a document `data-scientist` owns). a26d266f fixed two; `grep -rn "one ULP"` still hits `docs/reviews/small-model-benchmarking-ml.md:247` (and `model-bench/docs/HISTORY.md:5736`, covered by the dated correction). The history evidence line lists only the two fixed places, so the closure reads complete when it is not. Fix: correct the heading at `:247` (or add the same dated-correction line) and name it in the K-004 history line, or reopen K-004 narrowed to that one file.
- **m4 (minor) · stale line citations in evidence lines** (content true, cites drifted): tdd K-007 cites `SERVER.md:700-704`, the text is at `:715-719`; cobb K-057 cites `claude/AGENTS.md:197`, the sentence is at `:188` (the file is 190 lines).
- **m5 (minor) · tdd-engineer `plan.md` header** still says "K-009, K-010 in `falkor-chat`" and "Last reviewed ... K-007, K-008 closed", though K-010 was closed in round 2 and no heading K-010 remains.
- Two new tdd-engineer `(ID pending)` items make `coordgraph lint` warn (items without work-item IDs); warn only, and their notes say why (`wi` writes outside the unit's scope). Allocate IDs when picked up.

### (6) `claude/AGENTS.md` roster trim

Compared dropped text with `claude/README.md`: every dropped topic phrase (coverage probe, docstring-states-more, degenerate sample, `len()`-derived constant, WSL2 browser fallback, interactive TUI, health-check, TanStack/RTL, review-methodology, small-model realism, BuildKit) is present in the README (grep count 1 each). KB file names kept. Nothing the README lacks was dropped. Approve.

### (7) `claude/scripts/audit-team.sh` (found by `git ls-files | grep audit-team`; the cobb path does not exist)

Run: RESULT FAIL, two failing checks, **neither introduced by these commits**. (a) "home path leaked": 10 files, 12 lines, all in `cpg/eval/results/*`, `cpg/tests/test_eval_tools.py:67` and `claude/docs/reviews/claude-guard-defects-impl.md:125`, none touched here. (b) `coordgraph lint` exit 1: the one error is `falkor-chat/docs/BACKLOG.md:169` (GAL-I01-D0003 from commit bf228330, not these); of the 3 warnings, 2 are the new tdd-engineer ID-pending items (from 12e2adcf/30c21d13, warn-only) and 1 is `docs/plans/cross-initiative-coordination.md`. All other checks PASS, including the two that read these commits (check 8 commit authority, KB mirror).

### Priority review in-place corrections (`claude/docs/reviews/agent-backlog-priority.md`)

All three cobb findings verified, then corrected in place: (1) `docs/reviews/anthropic-api-adoption-ml.md` does not exist, `docs/plans/anthropic-api-adoption-ml.md` does (also qualified the sibling `connected-code-graph-eval-protocol-ml.md`, which is under `docs/plans/`); (2) "16 `*-rca.md`" is 16 in `docs/reviews/` plus `falkor-chat/docs/reviews/` with 14 `Owner: analyst` (one `data-scientist`, one `graph-dba`); (3) cobb K-030 was delivered (history 2026-09-19, 209017cf), now marked delivered and its "confirm" removed. The header verdict line now states the after-Pass-2 verdict and that tier 1 shipped.
