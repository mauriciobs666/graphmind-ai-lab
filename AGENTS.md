# graphmind-ai-lab

A monorepo of independent, self-contained components, each carrying its own docs and run
instructions. **No root-level build/test script and no root pytest config** — run a component's
suite **with that component as the working directory**: from the repo root, pytest sets `rootdir`
to the monorepo, ignores the component's own `testpaths`, and walks into other components' tests.
Two themes run through the repo: **graph-backed AI apps** (FalkorDB + LLMs) and **agent/skill
engineering** (Claude Code and OpenCode artifacts).

## Structure

- `falkor-chat/` — Hybrid chat system (humans + AI) where **FalkorDB is the single store for
  everything**: chat history, workspace/reference data, workflow definitions and execution
  traces. GraphRAG (in-graph vector + traversal) and graph-state-machine workflows. Design and
  query library are locked and live-verified; milestone status: `falkor-chat/docs/BACKLOG.md`.
- `salesperson/` — **Synthwire**, the demo online shop with a salesperson agent to chat with (React + Vite + TypeScript, English,
  Brazilian Portuguese, Spanish): a static bundle served at `/shop`, with its API `/shop/api`, by a `falkor-chat` server. That
  server is **a deployment of its own**, started by `falkor-chat/scripts/start_demo.sh`; `dev-env`'s main server on port 8000 does
  not serve it. Live spec `salesperson/docs/DESIGN.md`; requirements/plan `docs/requirements/cyber-storefront.md` /
  `docs/plans/cyber-storefront.md`; record and open items: `falkor-chat/docs/HISTORY.md`/`BACKLOG.md`.
- `opencode/` — Personal OpenCode configuration. **`agents/tank/`** is the one live agent: a
  headless, local-model DevOps variant that runs a read-only health/hygiene check by default and
  can bring up/tear down one Docker-Compose environment it itself started
  (`opencode/agents/tank/README.md`); it builds on the LM Studio manual `opencode/docs/manuals/local-llm.md`.
- `cpg/` — Code-Property-Graph component code home. Holds the durable CPG reload artifacts
  (`.cpg-artifacts/`, gitignored) for the Joern-built `cpg_<component>` graphs, and the **connected code graph**
  (`ccg`, C-1001), **P0, P1 and P3 delivered** (P2 generality is last): the `ccg` package (extractors, packs, linker, assembler, store loader,
  refresh, answer engine), four clients in `cpg/clients/` (MCP `ccg` tools `ask`/`resolve`/`refresh`/`raw_query`/`preview`, CLI,
  plain-language front, raw read-only query), the egress broker (run with `cpg/infra/ccg-broker.sh`, by agents too; **restart it after a commit to its code**) and offline sandbox, and the dedicated
  `ccg-falkordb` store (`127.0.0.1:6390`, no persistence: a restart means a rebuild, `cpg/infra/`), plus fixtures and eval
  data (`cpg/README.md`). What bites: `ask` answers impact, depends-on, test map, tests-for-change and review (also over a change preview); python flow is unavailable, so data-flow items
  are `possible`; tests the coverage run cannot measure are named by the `test-evidence-not-measured` notice, not hidden; **`raw_query` has no memory cap** (documented limit); `cpg/spikes/vertical-slice/` is frozen, do not edit;
  which ACs closed: `docs/requirements/connected-code-graph.md` decision log and `docs/HISTORY.md`; open items carry in `docs/BACKLOG.md` C-1001; no live spec yet (owed after P2).
  The MCP server for `cpg_*` graphs is **not** here — it's the top-level `cypher-mcp/`, generic rather than
  CPG-specific. **Root `docs/HISTORY.md`/`docs/BACKLOG.md` are this component's own** (their own
  headers say so) though they sit at the repo root — a
  delivery entry or backlog item for any other component belongs in that component's own `docs/`
  tree instead (or, for one with no backlog or history of its own, e.g. `salesperson/`, the tree of the component
  that hosts it — see that Structure bullet above).
- `cypher-mcp/` — the **`cypher` MCP server** (stdio, Python): the single read-only tool
  `mcp__cypher__query(graph, cypher)` over FalkorDB, generic (not `cpg_*`-only). **Runs
  containerized** via `cypher-mcp/docker-run.sh` (built by `build.sh`; image tag = **content hash of
  the build inputs**), reaching FalkorDB over the host's published port, not the shared `falkordb-dev`. **Host venv retained**
  (`setup.sh`/`run.sh`) as the fast test loop and fallback. Repo-root `.mcp.json` wiring is
  **Claude-Code-only**; OpenCode/Kiro are not wired yet (backlog C-310).
- `claude/` — Custom Claude Code subagents (one folder per agent, each with a `kaizen/` plan +
  history). Every agent's raw capture writes into one shared `ws:agent-team` workspace
  (falkor-chat), so one query reaches every agent's raw learnings; `cobb` distills it. The former
  `kaizen_team` FalkorDB graph is retired and deleted. `claude/AGENTS.md` carries the agent
  context, incl. the raw-capture write shape; `claude/CLAUDE.md` is a `@AGENTS.md` import stub.
- `coordination-graph/` — `coordgraph` CLI mirroring the coordination files (teco ledgers, reviews,
  requirements, `BACKLOG.md`, agent `kaizen/plan.md`, registered KB files) into a FalkorDB `coordination`
  graph: read views (in flight, unit status, planned, milestone proposal), a post-edit hook (registered in `.claude/settings.json`), KB freshness.
  Files are the truth.
- `dashboard/` — Read-only, owner-only pages for the local network (stdlib Python server on port 8300, no login by
  stakeholder decision): a Summary of problems only, in three areas (waiting on the owner, execution/blocked, service
  health), and an Initiatives page (every registered feature, its stage, progress and last change). Reads the
  `coordination` graph through `coordgraph`, the work-item registry, documents, git history and the shop's spending record,
  and probes `falkordb-dev`, `ccg-falkordb`, the falkor-chat server and the `cypher` MCP; within 60 s of a change. View only (no
  control changes data); run tests with `dashboard/` as cwd.
  AC-7 (reachable from another device) stays an owner check until recorded.
- `dev-env/` — `dev-env start` brings up this repository's own services (main database, both falkor-chat servers, ccg's
  database and broker, dashboard) and says per service whether it is ready; `status` only reads; `stop` lists what is open, asks,
  and stops everything (it costs ccg's graph). Standard-library Python, one systemd
  user unit per server; opening `teco` or `tico` in any project runs `start`, nothing starts after a reboot by itself. **The
  shipped entry acts on the live environment; tests go through `dev-env/tests/run-dev-env`.**
- `kiro/` — A checked-in Kiro CLI agent (`falkor-chat-demo`) connecting to `falkor-chat`'s MCP
  server as a client, restricted to `send_message`/`read_messages`, demoing that
  connectivity; plus a broader, still-Draft multi-agent vision in `kiro/DESIGN.md`.
- `mcp-monitor/` — Standalone, generic MCP tool-result watcher: polls a configured MCP tool on an
  interval, matches its result against a regex, and launches a command on match — its own MCP
  *client*, Python 3.12 + `mcp` SDK, TOML config, one `asyncio.Task` per watch. Wakes a headless
  agent CLI on an `@mention` in a `falkor-chat` thread (no falkor-chat-side change); also proven generic.
- `model-bench/` — Standalone, human-started harness for benchmarking **small local LLMs** against
  LM Studio: one model × one versioned task pack per run, stored with a full environment
  fingerprint, compared only within a role. Python 3.12, **zero runtime dependencies**; no CI hook,
  no pass/fail gate, no leaderboard, no runtime read outside `model-bench/` (golden data copied in
  and versioned here). **Delivered and closed (S0–S8)**, plus the three typed-decision-point packs
  (guard, join-in, message type). Live spec: `model-bench/docs/DESIGN.md`, `FORMATS.md`. Requirements/plan live at the **repo root**; working
  state: `model-bench/AGENTS.md`, record: `model-bench/docs/HISTORY.md`.
- `llm-gateway/` — Common LLM gateway (stdlib Python): provider choice, fallback, loading, call records and hosted token ceilings by configuration; ccg is the first adopter (`docs/plans/llm-gateway.md`). Active: the simple key mode (`docs/requirements/simple-hosted-key.md`), hosted calls for model-bench and ccg without the full install; everything else is parked.
- `decision-models/` — Synthetic, labelled datasets and fitted candidates for `model-bench/` (`docs/requirements/typed-decision-models.md`).
- `skills/` — **Agent Skills home** (`SKILL.md` packages, the open `agentskills.io` standard) for
  cross-tool / Claude-Code-oriented capabilities: `agent-maintenance` + `agent-standards` (cobb's
  machinery), `joern-cpg` (drives `graph-dba`'s on-demand Joern CPG→FalkorDB pipeline),
  `cpg-analysis` (the consumer side), `work-items` (work-item IDs + the `wi` CLI; live spec
  `skills/work-items/docs/SPEC.md`), `python-web-quirks` (live-verified Python web/async/test-harness gotchas for the implementers and reviewers). OpenCode-only skills go in `opencode/skills/` (currently empty). Format ports across Claude Code/OpenCode/
  Kiro; tool-gating & activation behavior do not — verify per tool.

## Component docs (read before working in a component)

| Component | Entry doc(s) |
|---|---|
| `falkor-chat/` | `falkor-chat/README.md` · `falkor-chat/AGENTS.md` · live spec: `falkor-chat/docs/DESIGN.md` (graph), `falkor-chat/docs/SERVER.md` (server process), `falkor-chat/docs/QUERIES.md` |
| `salesperson/` | `salesperson/README.md` · `salesperson/AGENTS.md` · live spec: `salesperson/docs/DESIGN.md` · `docs/requirements/cyber-storefront.md` · `docs/plans/cyber-storefront.md` |
| `opencode/` | `opencode/AGENTS.md` · `opencode/docs/manuals/local-llm.md` · `opencode/agents/tank/README.md` |
| `cpg/` | `cpg/README.md` (incl. "Running a build and an answer") · `docs/HISTORY.md` · `docs/BACKLOG.md` · `docs/requirements/cpg-query-access.md` · `docs/requirements/connected-code-graph.md` · `docs/plans/connected-code-graph-p1.md` · `docs/test-reports/connected-code-graph-p1-closure-report.md` · `skills/cpg-analysis/SKILL.md` |
| `cypher-mcp/` | `cypher-mcp/README.md` |
| `claude/` | `claude/README.md` · `claude/AGENTS.md` |
| `coordination-graph/` | `coordination-graph/README.md` · `coordination-graph/AGENTS.md` · `skills/coordination-graph/SKILL.md` |
| `dashboard/` | `dashboard/README.md` · `dashboard/AGENTS.md` · live spec: `dashboard/docs/DESIGN.md` · `docs/requirements/dashboard.md` · `docs/plans/dashboard.md` · `docs/requirements/dashboard-initiatives.md` · `docs/plans/dashboard4.md` |
| `dev-env/` | `dev-env/README.md` · `dev-env/AGENTS.md` · live spec: `dev-env/docs/DESIGN.md` · `docs/requirements/dev-environment-switch.md` |
| `kiro/` | `kiro/README.md` · `kiro/docs/requirements/kiro-demo-agent.md` · `kiro/DESIGN.md` |
| `mcp-monitor/` | `mcp-monitor/README.md` · `mcp-monitor/AGENTS.md` |
| `model-bench/` | `model-bench/README.md` · `model-bench/AGENTS.md` · live spec: `model-bench/docs/DESIGN.md` (design), `model-bench/docs/FORMATS.md` (formats) · `docs/requirements/small-model-benchmarking.md` · `docs/plans/small-model-benchmarking.md` |
| `llm-gateway/` | `llm-gateway/README.md` · `llm-gateway/AGENTS.md` · `docs/requirements/llm-gateway.md` · `docs/plans/llm-gateway.md` |
| `decision-models/` | `decision-models/README.md` · `decision-models/AGENTS.md` · `docs/requirements/typed-decision-models.md` · `docs/plans/typed-decision-models4.md` |
| `skills/` | `skills/README.md` · `skills/*/SKILL.md` |

## Working in this repo

- **FalkorDB chat platform** → `falkor-chat/`, follow `falkor-chat/AGENTS.md`
  (`falkor-chat/CLAUDE.md` imports it) — FalkorDB OpenCypher (not Neo4j): no APOC/GDS, vector
  indexes via DDL, index-before-constraint. Keep the query suite green
  (`./scripts/test_queries.sh`).
- **Salesperson storefront tasks** → `salesperson/` (the SPA) plus `falkor-chat/` (the server and the agent behind it) —
  follow `salesperson/AGENTS.md`, `salesperson/docs/DESIGN.md` and `falkor-chat/docs/SERVER.md` §1.3/§1.4; delivery record and open items in
  `falkor-chat/docs/HISTORY.md`/`BACKLOG.md`, not root `docs/`.
- **OpenCode agent tasks** → `opencode/` — `agents/tank/` is the one live agent; follow `opencode/AGENTS.md` and
  `opencode/agents/tank/README.md` for setup/run, `opencode/docs/manuals/local-llm.md` for local
  LM Studio setup.
- **Skill tasks** → `skills/` for cross-tool/Claude-Code-oriented skills; a new OpenCode-only one goes in `opencode/skills/`. Follow
  each `<name>/SKILL.md` and the directory's `README.md`.
- **Claude subagent / skill tasks** → `claude/` (agents) and `skills/` (skills); follow
  `claude/AGENTS.md`, which also owns the add/edit/rename update rule (source, `kaizen/`, catalogs)
  for agents and skills alike.
- **Context-file convention** — an `AGENTS.md` / `CLAUDE.md` / `.kiro/steering/*.md` file is
  **always loaded, in full, into every session in its scope**, so it is the most expensive prose
  in the repo and the only documentation with a hard duty to stay small. It answers one question
  — *what is true now, and what will bite me* — and nothing else.
  - **It is rewritten, not appended to.** The `docs/` rule below ("an open item is rewritten")
    applies here with more force: a context file never freezes, so it never sheds weight on its
    own. When a change makes an entry wrong, **replace the entry** — never add your version's
    paragraph after the previous author's. The failure is silent and cumulative — precedent in
    `claude/cobb/kaizen/history.md` (the `falkor-chat/AGENTS.md` `seed_salesperson.sh` row).
  - **History is not context, and never a third copy of it.** Version sequences, "as of K-0NN",
    "fixed on `<date>`", "now fails loudly", rationale for a settled decision — all belong to
    `<module>/docs/HISTORY.md`, the design doc, or the docstring concerned; a context file
    **cites** that home in a clause. Duplicated prose drifts, and the always-loaded copy is the
    one that drifts unnoticed.
  - **The bar:** `awk 'length($0)>700{print FILENAME": "FNR}' $(git ls-files '*AGENTS.md')` —
    a line past ~700 chars is a cell being used as a changelog. Whole file: **~2,500 words**.
    Smells, not gates.
- **Module documentation convention** — a module's documentation lives under `<module>/docs/`:
  `BACKLOG.md` (living backlog; `K-`numbered items), `HISTORY.md` (dated change log — append an
  entry per delivered change), plus `requirements/`, `plans/`, `reviews/`, `test-plans/`,
  `test-reports/`, `manuals/`. `falkor-chat/` is the reference implementation; other modules adopt
  it when first needed. Modules do **not** use `kaizen/` dirs — that's for agent folders only
  (`claude/<agent>/kaizen/`).
  - **`manuals/` is the one end-user-facing kind** — everything else here is engineering-process
    documentation (requirements/design/review/test artifacts for the people building the system).
    A `manuals/<slug>.md` explains how to *use* the shipped product — screens, workflows, recovery
    from mistakes, never internal architecture or layout. Owned by `tico`, illustrated with Mermaid
    diagrams wherever a picture replaces a paragraph (`claude/tico/tico.md`, Mode 3). Unlike other
    kinds, a manual need not shadow one feature's topic slug — it's often broader (a whole workflow
    or subsystem); when it does document one feature end-to-end, it reuses that slug per the
    family rule below.
  - **A document that freezes does not move.** It gets `Status: archived` in its own header
    block and stays exactly where it is.
  - **A live spec is a component's current behavior** — the documents its `AGENTS.md` names:
    externally observable contracts, no change history. They are never `archived`, carry no
    `Version:` or revision note and keep their numbering (an emptied section keeps its heading
    and a pointer). A plan against it states only the change, citing the affected sections and
    any open feature's plan it relies on.
  - **The live spec is updated once, at a feature's close.** A feature is one backlog item,
    else one requirements document, or a `HISTORY.md`-recorded spec-contract change. `teco`'s
    close: (1) every build unit is gated; (2) a delegated writer updates the cited sections and
    any contract the diff changed; (3) `analyst` checks that against the shipped diff
    (`reviews/<slug>-impl.md`); no close on "needs changes"; (4) `teco` applies the reviews'
    proposed `REVIEW.md` additions and prunes verbatim, their only source; `cobb` gates a
    narrowing one (`analyst` if `cobb` proposed it); (5) the `HISTORY.md` entry, last, cites the
    updated sections and the check. A spec-less component gets a whole-component spec, checked
    as in (3), before its first close.
  - **A living document is compacted at milestone close, not only appended to.** A document read
    **whole** to be used — `BACKLOG.md`, `DESIGN.md`, `AGENTS.md`, `README.md` — can never
    freeze, so it never sheds weight on its own; one read **by lookup** — `HISTORY.md`,
    `QUERIES.md`, `test-reports/`, `-coordination` ledgers, and any `archived` document — may grow
    without bound, and that is correct. A not-yet-`archived` `requirements/`, `plans/` or
    `reviews/` document also counts as read whole, but the next bullet bounds it, not the closeout
    below. So at milestone close, in the same pass that flips that milestone's documents to
    `archived`, **`teco` lists what should go** — every delivered item, plus each section of a
    living document that tracks **work status** rather than the system itself: a "currently in
    progress" header, a plan-doc row for a document that now exists, a delivered-ticket
    annotation. **The human applies the list** — the by-kind owner table below routes none of
    these document kinds, and deleting a delivered item is a judgment call, not a mechanical edit.
    **Verify it is in `HISTORY.md` before deleting** — a closeout is a move, not a discard.
  - **A not-yet-`archived` `requirements/`, `plans/` (not `-coordination`) or `reviews/` document
    stops growing across revisions** (`docs/requirements/document-size-discipline.md`). Only new
    scope adds words. Rework replaces the affected text in place: answering findings, folding in
    answers, fixing errors. A plan or specialist note states the current design only. Its reasons
    are stated as design, findings are cited by ID at most, and it has no finding→resolution
    table or disposition list. An open stakeholder question stays until it is answered, then it is
    folded in and removed. The review's next `## Pass N` records outcomes (collision rule 5). A
    requirements decision log is append-only: each entry is one question → one answer, plus the
    FR/AC it affects. A reversing entry names the entry it overturns. A fact has one home, and
    other documents cite it. Reviews run the growth-stops check (root `REVIEW.md`). An existing
    document complies at its next ordinary revision.
  - **`BACKLOG.md` is forward-looking only — a delivered item does not stay in it, not even as an
    index row.** Its record is `HISTORY.md`, which indexes every delivered item by milestone; the
    exception is a fact that is a **live constraint on the system** rather than a record of work
    (an interface limit, a rejected option with a reversal trigger), which belongs to the design
    surface that owns it — the component's live spec, or the requirements doc for
    a scope decision. Backlogs are mirrored in the coordination graph (`coordination-graph/`; the file stays
    the source) and headed there; history stays a file (`HISTORY.md`), so finished work stays out of them.
  - **An open item is rewritten, not appended to.** Revisiting one produces a *replacement* body:
    fold what you learned into it so the item reads as one present-tense statement of what is true
    now and what remains — **never a dated `Update:` clause stacked under the previous one.** After
    three of those the current ask is the last sentence of a wall of text and the two above it are
    false. What an update supersedes is owed nothing: a stale guess at what remained was never
    acted on, and any real change it reported has its own `HISTORY.md` entry — verify that, then
    drop it. What the revisit *found* is different and stays, folded in as the item's content
    rather than as news: a decision taken, a constraint discovered, a partial precedent set,
    evidence that moves the call. Where the fact of the revisit is itself worth recording, it is
    **one dated line, not a narrative** — the same rule collision rule 5 applies to a document
    revised in place, and deliberately the same words.
  - **A milestone-map row, wherever one is kept, says what the milestone is and when it landed.**
    Gate sequences, defect trails and superseded framings belong in `HISTORY.md`.
  - **The existing `archive/` trees are read-only history of the previous convention.** Nothing
    is ever moved into them again, and nothing is un-archived.
  - **Citing another document:** write a **backticked path from the repo root** —
    `docs/plans/cpg-query-access.md`. A markdown link is **permitted and never required**; if
    you write one, its target must be **relative**, never `/docs/…`: a leading slash resolves
    against the filesystem root, so agents cannot follow it.
  - **Filename grammar:** `<component>/docs/<kind>/<topic-slug>[-<role>].md`.
  - **The prohibition:** a new document's basename **never begins with `m<digit>`, `k<digit>`,
    or a date.** The one exception — when a topic genuinely *is* a milestone or a recurring
    per-milestone activity, the milestone token goes **inside the slug, never as a prefix**
    (`followups-m4-coordination.md`); the test is *the topic has no name without it*.
  - **The closed role set:** *(none)* · `-coordination` · `-ml` · `-graph` · `-rca` · `-impl` ·
    `-report`. Everything else is part of the topic slug, not a role.
  - **Collision rules.** (1) The primary key is `(component, kind, topic-slug, role)`. (2) The
    **same slug across several kinds is the family** — required, not merely tolerated:
    `requirements/x.md` → `plans/x.md` → `plans/x-coordination.md` → `reviews/x.md` →
    `test-plans/x.md` → `test-reports/x-report.md` → optionally `manuals/x.md` (only when the
    manual documents that exact feature end-to-end; a manual with broader scope is its own topic
    slug, not a family member); a downstream document that invents a new slug is a defect. (3) A
    topic slug is never reused for a different topic. (4) The same
    basename in two directories is safe **because every citation carries a directory** — rules
    2 and 4 are a matched pair: adopt both or neither. (5) For a second document of the same
    kind, topic, **and role**, the selector is one question — **has the earlier document been
    approved, gated, or executed against?** **No** → revise it in place (bump the optional
    `Version:` and add a dated revision note — **one dated line, not a narrative** — under the
    growth-stops bullet it replaces the previous line; a review gets
    a dated `## Pass N` section). **Yes** → it stays
    intact and you write a successor with the **ordinal on the slug** (`executor2.md`,
    `executor2-coordination.md`), *even while the earlier one is still `active`*. **A `reviews/`
    document is the exception:** it revises in place regardless of the selector's answer — a
    re-review's value is pass 1 and pass 2 read together. **A later `## Pass N` is compact
    by rule:** the verdict and genuinely new findings in full, while a finding already reported
    gets **one disposition line** — fixed / not fixed / superseded, plus the evidence you
    rechecked — never re-argued prose; so does each stakeholder answer folded into the artifact
    since the last pass (question → answer). Two pointer
    pairs, never mixed: a successor that **replaces** carries `Supersedes:` and the earlier
    document gains `Superseded by:` and flips to `superseded`; a successor that **adds to** an
    earlier document that stays authoritative carries `Extends:` and the earlier one gains
    `Extended by:` with its `Status:` unchanged. **A header pointer is metadata, not an
    amendment** — it is the one edit permitted on an `archived` document.
  - **The header block** — one line, **immediately under the H1** (a blank line between them is
    permitted; nothing else may precede it), bolded labels, ` · ` separator:

    ```markdown
    # <Document title>

    > **Status:** <token> · **Owner:** `<agent>` · **Tracks:** <id(s)> (<M<n>>)
    ```

    `Owner:` is the producing agent, backticked; `Tracks:` is the backlog ID(s) plus milestone
    (`K-022 (M3)`), or `—`. **The canonical `Status:` token is the first thing after
    `Status:`**; free text is preserved *after* the token, never before it. Optional fields
    take the same bolded form and follow the three: `Version:`, `Supersedes:` /
    `Superseded by:` / `Extends:` / `Extended by:`, `Last updated:` (`tico` keeps it; nobody
    else needs it), `Reviews:`, `Item:` / `Aliases:` (the work-item ID and its former IDs; written
    by `wi headers sync`, `skills/work-items/SKILL.md`).
  - **The closed `Status:` set — five values, and who flips each:** `Interviewing` and
    `Ready for design` (`requirements/` only — `tico` owns both, the second only on explicit
    stakeholder confirmation, after an `analyst` review of the document that includes the
    growth-stops check (root `REVIEW.md`) and whose latest verdict is not "needs changes") ·
    `active` (the producing agent, at creation; amendable in place until the document has been
    approved, gated, or executed against) · `superseded` (whoever writes the successor) · `archived` (**`teco`, at
    milestone close** — `teco` performs the mechanical flips itself: its write guard allows any
    in-repo edit). For any `archived` flip that is **more than** that mechanical one-token edit —
    bundled with other changes, disputed, or needing judgment about what freezes — the flip still
    routes to the by-kind owner:
    `plans/<slug>.md` → `architect` · `plans/<slug>-coordination.md` → `teco` ·
    `plans/`+`reviews/<slug>-ml.md` → `data-scientist` · `plans/<slug>-graph.md` → `graph-dba` ·
    `reviews/*` → `analyst` · `requirements/*` and `manuals/*` → `tico` · `test-plans/*` and
    `test-reports/*` → `qa-engineer`. **This table controls where it disagrees with a document's own
    `Owner:` field** — a `reviews/*` document authored by some other specialist still flips via
    `analyst`; only the `-ml` and `-graph` rows follow the owner, and they do so because they are
    named rows here, not by inference.
  - **The whole lifecycle, one line:** `grep -m1 -H 'Status:' docs/plans/*.md`.
  - **An existing `m<n>-` filename prefix is part of a name, not a lifecycle claim** — nobody
    should read meaning into it, and nobody should "fix" it.
- The root `CLAUDE.md` contains only `@AGENTS.md` — this file is the single source of truth for
  root-level context; per-component context files carry the detail.
