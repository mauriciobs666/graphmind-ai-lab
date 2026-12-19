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
