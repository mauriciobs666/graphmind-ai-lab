# falkor-chat — agent working context

## Project in one sentence

A hybrid chat system (humans + AI) where **FalkorDB is the single store for everything**:
chat history, workspace data, reference data, workflow definitions and execution traces.

---

## Decisions locked in — do not reopen without strong cause

This component's **live spec** (root `AGENTS.md`, live-spec bullet) is `falkor-chat/docs/DESIGN.md`
(graph), `falkor-chat/docs/SERVER.md` (server process) and `falkor-chat/docs/QUERIES.md` (canonical
queries). The single authoritative decision register is `DESIGN.md` §1 (§1.1 top-level axes, §1.2
detailed register, §1.3 M2 stack) — do not reopen any row there without strong cause. This file
carries no copy of it; follow the link.

---

## Live-verified FalkorDB facts

General engine/dialect quirks (vector index DDL, index-before-constraint ordering, the `exists()`
pattern bug, empty-`UNWIND` row collapse, `TIMEOUT` behavior, `OR`-as-scan-anchor, composite
keyset-predicate planning, etc.) live in the `graph-dba` agent's knowledge base,
**`claude/graph-dba/falkordb-quirks.md`**. This project's specific applications of those facts
(member resolution, the mention write-block guard, keyset formulation, TIMEOUT posture) are
annotated inline at the relevant query in `falkor-chat/docs/QUERIES.md` (§2, §4, §9.1) and `falkor-chat/docs/DESIGN.md`
§10 — not restated here.

---

## Graph topology

```
identity          — global user identity, auth (read-mostly, replicated)
reference         — WorkflowDef templates, ontology, tool registry (read-mostly, replicated)
ws:{workspaceId}  — per-workspace hot path: chat, embeddings, workflow runs
```

Edges cannot cross graphs. Cross-graph references use property keys or materialized snapshots.

---

## Schema conventions

- Labels: `PascalCase` — `User`, `Channel`, `Thread`, `Message`, `Agent`, `ReadCursor`,
  `Customer`, `Cart`, `CartItem`, `Order`, `OrderLine` (K-053 M6 — the `salesperson` demo's
  durable cart/order state, `ws:{workspaceId}`-scoped, `docs/QUERIES.md` §16 /
  `docs/plans/workflow-cart-and-totals-graph.md`)
- Relationship types: `UPPER_SNAKE` — `POSTED_BY`, `REPLY_TO`, `HAS_THREAD`, `NEXT`, `MENTIONS_MEMBER`, `HAS_CURSOR`
- Properties: `camelCase` — `userId`, `createdAt`, `embedding`
- Graph keys: `ws:{workspaceId}`, `reference`, `identity`
- Every entity node has a stable `{label}Id` property, a range index, and a uniqueness constraint
- Every `MERGE` must be backed by a uniqueness constraint — no exceptions

---

## Message write paths (two variants — keep them separate)

The exact, verified Cypher lives in **one place — `falkor-chat/docs/QUERIES.md` §4** (single source of
truth); the invariants that govern it live in **`falkor-chat/docs/DESIGN.md` §5.3/§9** and the `services.py`/
`repository.py` docstrings — do not copy either into this file. Two things to hold onto: *first
message in a thread* and *subsequent message* are separate self-guarding write paths, never a
conditional MERGE, and every write returns a status row the service dispatches on (`dupMsg` =
idempotent retry, `hadHead` = lost the first-post race). See DESIGN §5.3 for the rest.

---

## Key scripts

| Script | Purpose |
|---|---|
| `./scripts/start_falkordb.sh` | Starts FalkorDB in Docker (foreground; `-d`/`--detach` for headless). Data lives in the `falkordb-data` volume. For `falkordb-dev` on that volume, `FALKORDB_LOG_DIR` has a default: save rule, ended container kept until the next start, its log then moved there. A throwaway has none of it unless you set the variable. Module args (`GRAPH.CONFIG` load-time values) come from `config/falkordb.env`, replacing the image's own; overrides `FALKORDB_ENV_FILE`/`FALKORDB_THREAD_COUNT`/`FALKORDB_ARGS`/`FALKORDB_VOLUME` (script header). Pass compose `--env-file config/falkordb.env` on every command. |
| `./scripts/start_server.sh` | One-shot: starts FalkorDB, bootstraps schema, seeds the user, the agent and `triage@v1`, starts uvicorn. **Loads no sample data** (`load_sample_data.sh`, by hand). pip runs only when the install stamp is stale (`scripts/shlib/server_venv.sh`, shared with the next row under one lock). Offline test: `./scripts/test_no_sample_data.py` (needs Docker). Runtime env vars are documented in the script's own header comment. |
| `./scripts/start_agent_team.sh` | Brings up the `ws:agent-team` server (`:8200`, no `--reload`). Runs `pip install -e` only when `server/.venv/.install-stamp` (hash of `pyproject.toml` + path + interpreter) is missing or stale, so a warm start fits the MCP client's ~7s connect retry; a cold venv still installs (~16s) and misses it (`/mcp` → Reconnect). `AGENT_TEAM_FORCE_INSTALL=1` forces it. Offline test: `./scripts/test_start_agent_team.sh`. |
| `./scripts/bootstrap_schema.sh <wsId> …` | Creates all indexes + constraints for `reference` + workspace(s). Idempotent. **Always touches `reference` too, even when given only a probe workspace ID** — but DDL only, no `MERGE`/`CREATE (n)`/`DELETE` (`scripts/bootstrap_schema.sh:37-70`), so a probe workspace is safe for `reference`'s *data*. For a real, live-served workspace use `create_workspace.sh` instead (below), which also pins the embedding-model override, FR-2 — this script alone leaves that unset. **Takes bare ids (`acme`), never `GRAPH.LIST`'s `ws:acme`**: it builds `ws:${wid}` unguarded (so do the seed and backfill scripts), so a prefixed id silently creates `ws:ws:acme`, exit 0. |
| `./scripts/create_workspace.sh <wsId> …` | Canonical entry point for a **real** workspace (§3.2 Option B, `docs/plans/embedding-migration.md`): `bootstrap_schema.sh "$@"` then FR-2's pin operation (`pin_workspace_embedding_model.sh`) per given id, so every real workspace gets an explicit `embeddingModelOverride` at birth with no separate operator step. Not for a throwaway/offline-suite workspace (`ws:test`, `ws:nlq-eval`) — those call `bootstrap_schema.sh` directly, deliberately. |
| `./scripts/test_queries.sh` | End-to-end test suite against the live instance; must pass before any schema change is committed. Wipes only `ws:test` and the throwaway reference graph `reference-test` (it exports `FALKORCHAT_REFERENCE_GRAPH=reference-test`), never the live `reference` — no re-seed needed afterward. |
| `./scripts/reembed_unembedded_chunks.sh <wsId> [--apply]` | One-off repair (K-102): lists (dry run, default) or re-embeds (`--apply`) `Chunk`s with no embedding via `EmbeddingWorker`; never changes `Document.status`, and reports which documents stay `failed`. Embeds through the same config the server resolves (`shlib/opencode_config.sh`). |
| `./scripts/backfill_thread_ids.sh <wsId> …` | One-off: stamps `Message.threadId` on pre-K-007 messages. Idempotent; run once per existing workspace. |
| `./scripts/backfill_document_lsh_bands.sh <wsId> … [--apply]` | One-off (K-091): lists (dry run, default) or stamps (`--apply`) `Document.lshBand0..7` on documents ingested before the ingest write stored them, computed as ingest does. Idempotent; no model calls. Restart servers on K-091 code first, then `--apply` (a re-run repairs anything ingested in between). |
| `./scripts/load_test.sh` | Load-tests the REST append path, profiles the four hot reads, and measures per-workspace RAM delta against a throwaway `ws:load`. Env: `LOAD_MESSAGES`/`LOAD_WORKERS`/`SERVER_PORT`. |
| `./scripts/load_sample_data.sh [<wsId>]` | The only loader of the sample data: the next two rows in full, for channel `demo-general`, thread `demo-welcome` and the example `access-request@v1`. By hand, after the server's first start on that workspace. |
| `./scripts/seed_demo.sh [--agent-only] [<wsId>]` | Registers the demo AI **Agent** plus a demo `Channel`/`Thread`/`MEMBER_OF` edges, so a human can `@mention` the agent in the web UI; `--agent-only` stops after the user and the agent. Idempotent; run after `bootstrap_schema.sh`. **`ws:acme` is the populated demo tenant** (`config.WS_ID` default), not scratch: with no argument and no `FALKORCHAT_WS_ID`, this script, `load_sample_data.sh`, `seed_workflows.sh`, `seed_salesperson.sh`, `verify_salesperson.sh`, `verify_workflows.sh` and `start_server.sh` target it — pin a workspace explicitly in any destructive or seeding run. |
| `./scripts/seed_agent_team.sh [<wsId>]` | Registers every `claude/` subagent (`claude/AGENTS.md`'s roster — a point-in-time copy baked into the script, not read live) as an **Agent** node in `ws:agent-team`, so `ingest_document`'s `produced_by` (K-030, `claude/docs/plans/agent-knowledge-base-strategy.md` §4.1/§4.2) has a real node to resolve each agent against. Idempotent; run after `EMBEDDING_DIM=1024 ./scripts/bootstrap_schema.sh agent-team`. **Whoever next updates `claude/AGENTS.md`'s roster-touch rule should add this script to it** — not wired automatically. |
| `./scripts/seed_workflows.sh [--only triage] [<wsId>]` | Publishes + materializes `triage@v1` and, without `--only triage`, `access-request@v1` into `reference` + `ws:<id>`. Run after `bootstrap_schema.sh` + `seed_demo.sh`. **⚠️ Published defs are topology-immutable (K-034)**: re-running after editing a def's steps/transitions/start fails loudly (`409`) on the *materialize* half — publish a new version instead of editing this one. Property-only edits (name, step config, guard text) silently no-op. `reference` and `ws:<id>` can drift independently (the workspace snapshot is what executes) — detect it with `verify_workflows.sh` or the `/diff` route. |
| `./scripts/verify_workflows.sh [<wsId>]` | Read-only check that `reference` and `ws:<id>` agree on both seeded defs — right version, right content, exactly one start key. `access-request` with no copy in `ws:<id>` is "sample not loaded", not a failure, whatever `reference` holds. Exit `0` = in sync, `1` = missing/divergent (prints what and the fix command). Never re-seeds; works with no uvicorn running. |
| `./scripts/seed_catalog.sh [<wsId>]` | Seeds the fixed ~15-product electronics catalog into the GLOBAL `reference` graph only — `<wsId>` is accepted for CLI parity with the other seed scripts but unused (the catalog is workspace-independent, FR-6). Idempotent: `productId` is a deterministic slug of the product name, not `uuid4()`, so a re-seed after `reference` is wiped reconstructs byte-identical data. Run after `bootstrap_schema.sh` (needs the `Product` index/constraint pair it creates). |
| `./scripts/verify_catalog.sh` | Read-only (`GRAPH.RO_QUERY` only) check that the product catalog is present as expected — total count plus two named products' category/price. Exit `0`/`1` with a printed diagnosis, same contract as `verify_workflows.sh`. |
| `./scripts/seed_salesperson.sh [<wsId>]` | Publishes + materializes two defs into `reference` + `ws:<id>`, imported from `falkorchat.proof_defs`: `salesperson@v9` (`conversation`-kind demo agent) and `order-fulfillment@v1` (`process`-kind). Run after `bootstrap_schema.sh` + `seed_demo.sh` + `seed_catalog.sh`. Three traps below. |
| `./scripts/verify_salesperson.sh [<wsId>]` | Read-only check that `reference` and `ws:<id>` agree on **both** `salesperson@v9` and `order-fulfillment@v1` — present, in sync, exactly one start key, and each def's own expected topology (salesperson: 2-step/1-transition; order-fulfillment: 4-step/3-transition) — **plus every stored step `config`, on both sides, against the shipped `falkorchat.proof_defs` constant**. That last check is the only one that can see a version whose `config` was stored from an earlier or uncommitted tree: the def↔snapshot diff compares the two sides against *each other*, so both agree, the topology is right, and the version name silently denotes something `proof_defs.py` can no longer produce (exactly the burned-`v6` shape in `ws:acme`). `config` is create-only, so re-seeding cannot repair it — the failure names the drifted fields and says to bump the version. Exit `0`/`1`, same contract as `verify_workflows.sh`, scoped to these two defs. |
| `./scripts/start_demo.sh` | From-cold-box bring-up of the `salesperson` storefront demo (`docs/plans/salesperson-ui.md` S11): FalkorDB → model ensure (next row) → schema → seed demo/catalog/salesperson → catalog/salesperson preflight → `salesperson/build.sh` → uvicorn as the **storefront** deployment (trigger pinned to `salesperson@v10`, responder fall-through off, `--reload` off, **2 turn workers** for a local model (KV-pool overflow, RCA DEF-1) and 16 for a hosted one, not `config.py`'s 4). **Pins `FALKORCHAT_WS_ID=demo`**, never `config.py`'s `"acme"` default. Fails loudly, before uvicorn starts, when FalkorDB, the demo's models, Node, the built bundle, a def, the catalog, or the demo Agent is missing — env overrides in the script's own header comment. Skips `seed_workflows.sh`. |
| `./scripts/ensure_demo_models.sh` | K-066 ensure step, run by `start_demo.sh` (safe alone): loads whichever demo model is missing — ministral at 8192, the embedder at 2048 — at the `lmstudio` baseURL in `FALKORCHAT_OPENCODE_CONFIG` (unset: `opencode.local.json`, else the shared file — `scripts/shlib/opencode_config.sh`). **Never unloads or reloads** — refuses while a foreign model is loaded or ministral's context isn't 8192; an embedder at another context (per `lms ps --json`, the API misreports it) only warns. Ignores `ws:demo` model overrides. Exit 0 ready, 1 refused, 3 not LM Studio; details in the script header. |

Bootstrap takes an optional `EMBEDDING_DIM` env var (default `1536`). Set it to match the
embedding model before creating a workspace — **for this system that means `EMBEDDING_DIM=1024`**
(DESIGN §1.3), so `bootstrap_schema.sh`'s default is wrong for every new workspace here and must be
overridden explicitly. `start_server.sh` already passes 1024.

**Three traps when bumping `SALESPERSON_DEF`.** (1) `config.tools`, `systemPrompt` and
`config.model` are **create-only** — changing any of them requires a new version, and every new
version must repeat `config.model` or **both** the `assistant` step and `query_graph_data` (which
inherits the step's model) silently fall back to the overlay's `step` default (shipped:
`qwen/qwen3-4b-2507`; may differ per machine) and undo K-056's Ministral re-point. Topology is byte-identical
across versions, so a bump never hits K-034's `409`. (2) **`v6` is burned** — denoted a reverted K-060 experiment; the stray copy it left in `ws:acme`
(`config` create-only, so unfixable in place) was removed in a 2026-09-18 graph cleanup
(`docs/HISTORY.md`), but the version number itself stays retired; never reuse it. (3) **`salesperson` is chat-triggered, not startable via a bare
`POST /workflow-runs`** (no trigger message ⇒ no thread for `post_message`) — point
`FALKORCHAT_TRIGGER_DEF_KEY`/`_VERSION` at it and `@mention` the demo agent. `order-fulfillment`
starts over REST; advancing `Order.status` is a separate `services.advance_order` call, not a
REST route. Per-version history lives in `proof_defs.py`'s `SALESPERSON_DEF` comment block.

**A live, audience-facing storefront demo needs exactly the demo's models resident (`docs/HISTORY.md`
2026-10-22) — `start_demo.sh` step 3 ensures it, never by unloading.** The demo calls **one** chat
LLM, `ministral-3-3b` (the `assistant` step, and, inherited from it, `query_graph_data`'s internal
call), plus the embedding model (at its own 2048 context); bring-up loads whichever is missing and **refuses** while any other
model (e.g. `qwen/qwen3-4b-2507`) is loaded or ministral's context isn't 8192 — unloading is the
operator's call, since the `:8200` agent-team server may be using it. Bring-up checks once:
keep `:8200` idle for the whole demo (no `ingest_document`, no `@bot1`) — a local `extraction`
default (shipped: `qwen`; may differ per machine) would JIT-load onto the same GPU and evict the
demo's models (the storefront process itself mounts no `/mcp`, `app.py` `dev_surface`). The check runs
against the `lmstudio` baseURL in `FALKORCHAT_OPENCODE_CONFIG`, so it fails loudly when that URL is
unreachable rather than serving a storefront whose every turn would fail. Left unset, it resolves to
`~/.config/opencode/opencode.local.json` when present (INFO line) — the reachable one on the usual
dev box, whose shared `opencode.json` is stale — else the shared file with a WARNING.

**`FALKORCHAT_WORKFLOW_ENABLED=1` alone is not enough to run a workflow** — the executor/trigger
are wired only *inside* the `FALKORCHAT_ENABLE_AGENT` branch of `_build_default_app()`; without
`ENABLE_AGENT` also set, `POST /workflow-runs` 503s (`WorkflowEngineDisabledError`) even though the
flags read as independent. Both flags are needed to exercise a workflow end-to-end, including the
LLM-free `access-request@v1` proof flow (sample data: `load_sample_data.sh` first).

**The reference graph's name is `FALKORCHAT_REFERENCE_GRAPH` (default `reference`).** `tests/conftest.py`
forces `reference-test` for every pytest run (unset or `reference` is replaced) and `test_queries.sh` does the
same, so neither suite touches the live `reference` (guard: `server/tests/test_reference_graph_isolation.py`).
`pytest -m live` tests that read the catalog (`test_querygen_live.py`) therefore need it seeded into
`reference-test`: `FALKORCHAT_REFERENCE_GRAPH=reference-test ./scripts/bootstrap_schema.sh <ws>` then
`seed_catalog.sh` with the same variable. Never set the variable to `reference` for a test run.

**Model/provider configuration is two hand-edited files, not env vars.** Every LLM/
embedding consumer resolves through `falkorchat.modelconfig.ModelGateway` — the pristine, shared
`FALKORCHAT_OPENCODE_CONFIG` (providers only; no product default, `scripts/start_server.sh` sets
the dev convenience default) and falkor-chat's own overlay, `FALKORCHAT_MODEL_CONFIG` (per-kind
defaults/timeouts, per-model settings). The start scripts and `ensure_demo_models.sh` resolve the overlay as: the variable
(unchecked) → `~/.config/graphmind-ai-lab/models.json` → the shipped `config/models.json`; a bare
`uvicorn`, the tests and the one-off scripts skip the per-machine file. **Chat models may differ per
machine; the embedding model and its settings may not** — bring-up stops on a per-machine file that
breaks this or cannot be used, so a shipped embedding, `dim` or kind change, and the hosted shop model's `timeout`, must be copied into it
(`scripts/check_model_overlay.py`; proof: `scripts/test_machine_model_overlay.sh`, needs Docker and a user manager). The four
legacy per-provider/per-model env vars are gone — `config.assert_no_legacy_model_env()` (see
`config.LEGACY_MODEL_ENV_VARS`) refuses to start if any is still set. Also: a ref with no `/`
resolves as a **role** to an ordered fallback chain; a per-workspace override is a **hard cap**
that wins over every consumer's own choice, reaching all four kinds including the `guard` judge;
and publishing a workflow def that names an unresolvable model or role fails at publish time
(400) instead of first use. See `falkor-chat/docs/plans/llm-provider-config.md` §4/§7 for the
design, `falkor-chat/docs/SERVER.md` §1.8 for the shipped seam, and
`config/opencode.example.json` / `config/models.json` for the shipped shapes.

**`node` is not on `PATH` on the usual dev box (WSL2).** The web unit tests are bare-`node`
scripts (`node web/tests/<name>.test.js`), so find a working interpreter before assuming the
suite is unrunnable: a Playwright-bundled Node binary, or the Windows `node.exe` reachable from
WSL, both work.

### Probing shared graph state without mutating it

- **A workflow-def *publish* writes the graph named by `config.REFERENCE_GRAPH`**
  (`FALKORCHAT_REFERENCE_GRAPH`, default `reference`; `db.reference_graph()` is the one resolver). A probe
  that must not touch the live graph sets the variable to a throwaway name, or uses the snapshot side:
  `materialize_snapshot` formats the same `_PUBLISH_CYPHER` against a throwaway `ws:<probe>` graph and
  `get_snapshot` reads it back, torn down with `GRAPH.DELETE`.
- **`server/tests/test_services.py` is the review-safe pytest subset** — it builds
  `Services(FakeRepo())` (a module-local fake) and requests no `conftest.py` fixture that reaches
  a real `conn`/`wf_repo`, so it (and any `test_api.py` node that builds its own throwaway
  `FastAPI` app rather than requesting `wf_client`) can run against a live shared instance with
  zero risk to `reference` or any `ws:<id>`. Pair with `./scripts/verify_workflows.sh <wsId>`
  (read-only, `GRAPH.RO_QUERY` only) for a before/after check that a review didn't disturb shared
  state.

### M1 server (`server/`)

The M1 app (FastAPI REST + MCP Streamable-HTTP + static web UI on one process) lives in `server/`
(and `web/`). No `uv` on the box — use a `venv`.

```bash
cd server
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'   # first time
.venv/bin/python -m pytest -q                                # needs FalkorDB up; network-free
.venv/bin/python -m pytest -m live -s                        # opt-in live e2e — needs LM Studio too
.venv/bin/uvicorn falkorchat.app:app                         # web UI + REST under /, MCP at /mcp
```

Application architecture (layering, front doors, REST/MCP surface, layout) is
`falkor-chat/docs/SERVER.md` §1–§2 — not restated here. **Testing hazards specific to this suite**
(the reference-graph isolation seam, skip-count reading, `ws:test`'s fixed dim-4
vector index, ruff not being a wired gate) are `falkor-chat/docs/SERVER.md` §1.7. Model-output parse tolerance (`llm.py`)
and the executor/workflow-def invariants are documented at their own definitions
(`llm.py` docstrings; `services._validate_def_spec`, `executor.py`) and in `falkor-chat/docs/DESIGN.md` §6 —
read the code, don't look for a copy here.

---

## Key documents

| File | Contents |
|---|---|
| `falkor-chat/docs/DESIGN.md` | Live spec, **graph** — topology, data model, indexes, capacity, ops. The *why*; queries live in QUERIES.md, DDL in `bootstrap_schema.sh`. Stops at the graph. |
| `falkor-chat/docs/SERVER.md` | Live spec, **server process** — layering, auth/tenancy seam, REST + MCP front doors, `server/` layout, testing hazards, model-resolution seam. (DESIGN §14 redirects here.) |
| `falkor-chat/docs/test-reports/capacity-report.md` | All capacity measurements — per-message RAM, append throughput, hot-read plans, shard packing. DESIGN §11 keeps only the design-shaping numbers. |
| `falkor-chat/docs/QUERIES.md` | Live spec, canonical query library, verified against the live instance — source of truth for queries. |
| `falkor-chat/docs/BACKLOG.md` | Forward-looking backlog: open K-numbered items and the milestones still open. A delivered item is not kept there — its record is `HISTORY.md`. |
| `falkor-chat/docs/HISTORY.md` | Dated change log, most recent first — one entry per delivered change. |
| `falkor-chat/docs/archive/` | Frozen plans/test-plans/test-reports from closed milestones — **read-only history of the previous convention, not a destination.** Nothing moves here and nothing is un-archived; a document that freezes stays in place with `Status: archived` (root `AGENTS.md`). |
| `scripts/bootstrap_schema.sh` | Source of truth for executable DDL — indexes, constraints, full-text/vector. |
| `claude/graph-dba/falkordb-quirks.md` | General FalkorDB engine/dialect facts for this lab's pinned build — not project-specific. |
| `falkor-chat/docs/archive/plans/m1-chat-mcp.md` | K-002 plan: MCP transport + mentions + read-cursors. |
| `falkor-chat/docs/archive/plans/m2-groundwork.md` · `falkor-chat/docs/archive/plans/m2-groundwork-queries.md` | K-007 plan + verified-query deliverable: v2 write paths, keyset cursors, threadId denorm, TIMEOUT/RAM findings. |

---

## Rules for future work

1. **Always parameterise Cypher.** Never interpolate variables into query strings.
2. **Verify dialect before assuming.** This is FalkorDB OpenCypher, not Neo4j. No APOC, no GDS, no `PROFILE` keyword prefix. Check `CALL dbms.procedures()` when unsure.
3. **Profile before tuning.** Use `GRAPH.PROFILE` to confirm an index is actually hit before declaring a query fast. Look for `Node By Index Scan`, not `NodeByLabelScan`.
4. **All writes that touch HEAD/TAIL must be a single `GRAPH.QUERY`** — atomicity is per-query.
5. **Test suite must stay green.** The full suite (`./scripts/test_queries.sh`) must pass before any schema or query change is committed.
6. **RAM is the binding constraint.** Any new node type, index, or vector dimension affects per-workspace RAM. Call it out.
7. **One graph per workspace.** Never add a `workspaceId` property to filter inside a shared graph.
8. **`ctx`, `input`, `output` on workflow nodes are serialised strings.** Do not design queries that filter inside them.
