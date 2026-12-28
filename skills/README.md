# Skills

[Agent Skills](https://agentskills.io) home for this repo's Claude-Code-oriented and
cross-tool capabilities — one `SKILL.md` package per folder (with optional `references/`,
scripts, and storage). This is the open, cross-tool skill standard read by **Claude Code**,
**OpenCode**, and **Kiro**; OpenCode-authored skills used only by OpenCode agents live
separately in [`opencode/skills/`](../opencode/skills/), not here — see that directory's own
catalog.

> **Portability:** the `SKILL.md` *format* ports across all three tools, but *behavior* does not
> automatically — tool-gating frontmatter (e.g. Claude Code's `allowed-tools`) and
> activation/matching semantics differ per tool. Each tool also keeps `name` ≤ 64 chars (must
> match the folder) and `description` ≤ 1024 chars. Re-verify any skill you deploy to a new tool.

## Catalog

| Skill | What it does | When to use | Origin |
|-------|--------------|-------------|--------|
| [`agent-maintenance`](./agent-maintenance/SKILL.md) | Kaizen plan/history upkeep, dual-audience documentation, file-location conventions, the drift audit/reconcile method, the team-coherence certification pass (§4; deterministic checks scripted in `claude/scripts/audit-team.sh`), the learnings-inbox distillation procedure (§5 — the team's capture→distill self-improvement loop), and the single-artifact prompt-quality lint (§7 — semantic review of one prompt over seven dimensions: contradiction, ambiguity, persona, cognitive load, coverage, composition conflict, prompt waste). | Creating/editing/renaming/removing/reviewing any agent, subagent, skill, steering doc, or memory file; certifying an agent team; processing learnings inboxes; linting a single prompt's quality. | cobb machinery |
| [`agent-standards`](./agent-standards/SKILL.md) | Perishable per-tool reference: exact frontmatter fields, directory paths, inclusion modes, config keys, what-loads-where tables, **settings precedence** (per key, list keys unioned, rules deny→ask→allow), and **MCP wiring per tool** (scopes/approval, `.mcp.json` shape and `${VAR}` expansion, tool naming, timeouts, tool search + `alwaysLoad`, output limits, and how MCP meets subagent `tools:` allowlists and skill `allowed-tools`) for Claude Code/Kiro/OpenCode. Every fact `Verified:`-stamped. | Producing/porting/debugging a concrete artifact and needing exact field names/paths rather than mental models. | cobb machinery |
| [`agent-kb-retrieval`](./agent-kb-retrieval/SKILL.md) | The retrieval calling convention for the team's distilled-knowledge base in falkor-chat's `ws:agent-team` workspace (K-030 Track 2), via the shipped `search_documents`/`get_document` MCP tools: the exact asymmetric query-instruction prefix template as a fenced literal, fixed top-K=5, and the score floor's current provisional-disabled status (calibrated number lands once Stage 8's golden-set pilot runs). A structural drift check on the fenced prefix lives in `claude/scripts/audit-team.sh` (check 11). | Any agent querying the team KB by describing its current situation, rather than restating the convention or re-deriving it from memory. | `cobb` (K-030 Track 2 Stage 7) |
| [`joern-cpg`](./joern-cpg/SKILL.md) | Operates the **Joern** toolset to turn a source repo into a Code Property Graph and export/load it into **FalkorDB** as Cypher: scripts for parse → export (neo4jcsv) → transform → load (pinning `JOERN_HOME`/`JAVA_HOME`), the default CPG→FalkorDB model (shared `:CpgNode` label + indexed `id`), and a CPGQL cheat-sheet (`references/cpg-model.md` for the deeper schema). Stamps the `:CpgBuildInfo` provenance marker `cpg-analysis`'s freshness recipe reads, capturing commit/tree/dirty **before the parse and scoped to the source** (`scripts/git-provenance.sh`) so a multi-hour build cannot record a commit it never parsed; `--source-origin` supplies that identity when the parse root is a staged copy. The stamp is a **map assignment** (`SET b = {…}`), so it replaces the marker's whole property set and a rebuild silently erases any hand-authored annotation on it — closure by construction, no list of keys to maintain; a post-stamp assertion re-checks it on every build and fails the run if anything the stamp didn't write is still there. | Building a CPG for a codebase, running CPGQL queries, or exporting/ingesting a repo's code graph into FalkorDB / Cypher. | `graph-dba` (on demand — CPG generation is rare) |
| [`cpg-analysis`](./cpg-analysis/SKILL.md) | **Consumer** counterpart to `joern-cpg`: queries an already-loaded CPG in FalkorDB with Cypher (read-only for CPG graphs — the tool's narrow kaizen-scoped write path can never match one) through the **`mcp__cypher__query` MCP tool** (one tool, two parameters: `graph`, `cypher`; `EXPLAIN` supported, `PROFILE` refused), with **`redis-cli GRAPH.QUERY` kept as the documented fallback**. Lean `SKILL.md` core (query surface + shared CONTAINS→CALL / `REACHING_DEF` / symbol def-ref idioms + the topology gotchas) plus five copy-adaptable `references/` recipes — impact analysis, root-cause analysis, code review (taint), test-gap, and the freshness check (`teco`'s dispatch-time gate on whether a graph is current enough to trust); §5 covers the four `ccg` tools (`ask`/`resolve`/`refresh`/`raw_query`) for systems the connected code graph covers, incl. how to read an answer's stamp, staleness and `notices`. Cites `joern-cpg/references/cpg-model.md` as the one schema source; live-verified against a `pysrc2cpg` CPG. ⚠ **The MCP wiring is Claude-Code-only** (repo-root `.mcp.json`); under OpenCode/Kiro the `redis-cli` fallback is the only path — see the portability note below. | Impact / root-cause / taint / test-gap questions over a loaded CPG — when analyst, architect, qa-engineer, coder, tdd-engineer, or frontend-engineer need call-graph or data-flow answers instead of reading files. Building/loading a CPG routes to `graph-dba`. | `graph-dba` (M2) |
| [`work-items`](./work-items/SKILL.md) | Work-item standard: ID shape (`GAL-I03-F0042-S01-T02`), the glossary (initiative → feature → story → task; requirement, defect, kaizen; "epic" an alias), the FR-25 allowed-parent table, and the stdlib-Python `wi` CLI (`scripts/wi.py`: new/resolve/move/promote/retire/link/set/mint-legacy/headers/flush/check/rebuild/key/init) over a per-project `.work-items/` registry; the flush-with-the-allocating-commit rule. A drift test guards the table, glossary and subcommand names. Live spec: `work-items/docs/SPEC.md`. | Creating, citing, moving or promoting a feature/story/task/defect/kaizen item; first cite of a legacy `K-`/`C-` item; choosing a project key in a new repo. Machine step: `ln -s <repo>/skills/work-items ~/.claude/skills/work-items`. | `cobb` + `tdd-engineer` (work-item-numbering step 9) |
| [`project-kickoff`](./project-kickoff/SKILL.md) | Starting a new project on this repository's stack in an empty repository: agree the work-item key and whether lessons feed the shared pool, set up the registry, interview, inline readiness review, then write a minimal `AGENTS.md` from `references/AGENTS.md.template`; no `REVIEW.md`, tests or graph at kickoff. Also how to add those later. Repositories with existing code are not covered. | A new project's first session (`tico`); a request from the stakeholder or `teco` to add a `REVIEW.md`, code graph or convention there. Machine step: `ln -s <repo>/skills/project-kickoff ~/.claude/skills/project-kickoff`. | `coder` (GAL-F0063) |
| [`coordination-graph`](./coordination-graph/SKILL.md) | How to read and write the **coordination graph** — the read-only FalkorDB mirror of ledgers, reviews, requirements, backlogs and agent plans — through the `coordgraph` CLI (`coordination-graph/coordgraph.sh`): the never-bend rules (relay the sync header; a drift flag means quote the file; a hook exit 2 means the edit is not done; a proposal never takes effect without stakeholder approval), the backlog item grammar (field block, parking-lot items, fixed `Milestone`, fact tokens), the delivery-heading and milestone-`started` conventions, scheme-ID/`Item`/`Needs` identity and unit lookup (`references/`). **Built today:** `lint`, `migrate`, `facts`, `history-coverage`; the store, views, `propose`, KB sync and the hook are marked *planned* in the skill and land with S3/S6/S7/S8. | What is in flight / waiting / planned, a unit's status, a milestone proposal, resuming a coordination; writing a backlog item, `Depends on`/`Touches`/`Milestone`, a ledger `Item`/`Needs` column or a delivering history heading; a hook sync failure. Machine step: `ln -s <repo>/skills/coordination-graph ~/.claude/skills/coordination-graph`. | `cobb` (coordination-graph S5) |
| [`python-web-quirks`](./python-web-quirks/SKILL.md) | Live-verified Python gotchas, version-pinned per entry: web/async framework traps (asyncio, FastAPI/Starlette, uvicorn, urllib/redis clients) plus pytest/import-timing and test-harness traps. | Writing, reviewing or testing Python web/async code, HTTP clients, or pytest harnesses (TestClient, monkeypatch, mutation runs, stale `.pyc`) when behavior contradicts a quick docs read; for `coder`, `tdd-engineer`, `architect`, `analyst`, `qa-engineer`. | `cobb` (analyst + coder inbox distillations, 2026-08-09 / 2026-08-11 / 2026-09-16) |

## Deployment

Skills live here, version-controlled, and are surfaced to Claude Code and Kiro via symlinks from
each tool's global config, so edits here are picked up live.

| Tool | Link |
|---|---|
| Claude Code | `~/.claude/skills/<name>` → `skills/<name>`, one per skill (real directory, not a whole-dir link) |
| Kiro | `~/.kiro/skills` → `skills/` (whole-dir) |

Claude Code gets **per-skill** links because it also *writes* into `~/.claude/skills/`: the
account-synced Anthropic skills land in `~/.claude/skills/synced/`, and with a whole-dir link they
appeared inside this repo as untracked files (`skills/synced/` is gitignored as a belt-and-braces
guard). Recreate on a new machine with
`mkdir -p ~/.claude/skills && for s in <repo>/skills/*/; do ln -s "$s" ~/.claude/skills/; done`
(skip `README.md`); a **new skill here needs its own link added** (`claude/scripts/audit-team.sh` check 21 fails without it). Kiro keeps the whole-dir link
(`ln -s <repo>/skills ~/.kiro/skills`) — it only reads. Skills are progressively-disclosed (only
the `description` is always-on), so exposing every skill costs ~nothing; unused ones never activate.

**OpenCode** separately symlinks `~/.config/opencode/skills` → `opencode/skills/`, currently
empty: the former OpenCode-only packages are retired; it waits on
whatever the new `tank` agent needs (`opencode/docs/requirements/devops-opencode-headless.md`) —
the symlink itself stays, just pointed at nothing for now.

### Portability notes (verified 2026-07-25)

- **Claude-only frontmatter is ignored, not rejected.** `cpg-analysis` declares
  `allowed-tools: mcp__cypher__query, mcp__ccg__*, Bash, Read` (the four `ccg` tools spelled out) — MCP tool names that exist only under Claude
  Code. OpenCode still discovers and parses the skill with its description intact (`opencode debug
  skill`, 6 runs, no warning on stderr), and its docs state that unknown `SKILL.md` frontmatter
  fields are ignored (`opencode.ai/docs/skills`; its recognized set is `name`, `description`,
  `license`, `compatibility`, `metadata` — gating is done with `permission.skill` patterns, not
  `allowed-tools`). **Not** exercised: an actual OpenCode *invocation* of the skill — tracked as
  **C-310** with the OpenCode/Kiro MCP wiring.
- **⚠ OpenCode's discovery over a whole-dir symlink was observed to be non-deterministic** when it
  pointed at this directory (repeated `opencode debug skill` runs returned *different subsets*, no
  error or warning). Recorded here as a harness behaviour to watch for, not a defect in any skill —
  it has not been re-measured since OpenCode's symlink moved to `opencode/skills/`.

## Maintenance

`agent-maintenance`, `agent-standards`, and `agent-kb-retrieval` are cobb's machinery; changes to
them are logged in [`claude/cobb/kaizen/history.md`](../claude/cobb/kaizen/history.md). Keep this
catalog and the root [`AGENTS.md`](../AGENTS.md) in sync when adding/editing/removing a skill.
