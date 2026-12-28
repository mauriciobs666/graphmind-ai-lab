# Claude agents — context for AI agents working here

This directory (`claude/`) holds custom Claude Code subagents. **Live spec:** `claude/docs/SPEC.md`.

- **Layout** — one folder per agent: `<name>/<name>.md` (Markdown + YAML frontmatter) plus
  `<name>/kaizen/{plan,history}.md`. There is **no `inbox.md`**, and `audit-team.sh` check 1
  requires only that pair.
- **Learnings capture** — each agent's own `<name>.md` carries the actual operative "Learning
  capture" write instruction; this bullet is the summary, kept in sync with it, not the mechanism
  itself. **Team-wide since 2026-09-19** (piloted 2026-09-18 with `cobb`/`teco`, cut over for the
  remaining 11 agents the next day — K-030's last Track 1 item): every agent's own file writes a
  document into `ws:agent-team`, a dedicated falkor-chat workspace, via
  `mcp__falkor-chat-agent-team__ingest_document(text=..., title=..., produced_by=<own agentId>)`.
  `title` = the entry's `fact` (one line, ≤ 200 characters — the tool refuses a longer one, so
  shorten and retry; the full fact stays in `text`'s `Fact:` line); `text` is a fixed, labeled
  rendering, one paragraph per field:
  ```
  Fact: <fact>
  Evidence: <evidence>
  Context: <context>
  Suggested home: <suggestedHome>
  ```
  `produced_by` must be the writer's own, already-seeded `Agent.agentId` (this roster, kept
  current via `seed_agent_team.sh`) — an unresolvable id raises `AgentNotFoundError` loudly, never
  a silent fallback. Reread with `list_documents`/`get_document` on the same MCP server, or a
  direct `mcp__cypher__query` read against `ws:agent-team`. **`kaizen_team`, the pre-cutover
  shared FalkorDB graph, is deleted** (`claude/docs/plans/kaizen-team-retirement-coordination.md`)
  — `ws:agent-team` is the sole live raw-capture store, for every agent, with no entry left to
  migrate (this cutover's own no-retrofit rule; the prior pass had already drained it to zero,
  `claude/docs/plans/kaizen-distillation3-coordination.md`).
- **Distillation** — `cobb` periodically verifies each entry, routes it (agent prompt /
  knowledge base / project docs / discard), logs the promotion in that agent's `history.md`, and
  clears it. Procedure: `agent-maintenance` skill §5, which reads/clears `ws:agent-team` via
  `list_documents`/`get_document` to review and `delete_document` to clear.
- **Skills do not live here** — their home is the repo-root [`skills/`](../skills/) (see
  [`skills/README.md`](../skills/README.md)); cobb's `agent-maintenance`, `agent-standards`, and
  `agent-kb-retrieval` skills are there. `agent-kb-retrieval` holds the exact query-instruction
  prefix/top-K/score-floor convention for searching `ws:agent-team`'s distilled KB content via
  `search_documents` (K-030 Track 2 Stage 7) — every agent below that carries an on-demand
  knowledge base points at it with one line rather than restating it.

**The full agent catalog — what each does, when to use it, handoff contracts, hook enforcement — lives once, in [`README.md`](./README.md).** Each agent's frontmatter `description` is its routing contract and is auto-injected into sessions; each `<name>/<name>.md` is the source of truth for its behavior. This file keeps only the index plus directory-level conventions.

## Agents

Roster — behavior source is always `<name>/<name>.md`, kaizen at `<name>/kaizen/`; what each
does and when to use it lives in the injected descriptions and [`README.md`](./README.md):

`teco` (coordinator; carries seven on-demand playbooks, `teco/playbooks/*.md`, delivered by its hook or read at a
named step of `teco.md`) · `tico` (product owner, project explainer, user-manual curator; **interactive**: `claude --agent tico`;
since 2026-08-29 may proactively initiate a single-topic specialist consult — review-shaped or
fast-track Q&A, across `architect`/`analyst`/`graph-dba`/`data-scientist`/`qa-engineer`/
`security-expert`/`devops`, never implementers — announced then proceeded, not offered; since
2026-09-01 also coordinates its own docs-only multi-unit chains (requirements → plan → review,
ledger-tracked like `teco`'s), handing the whole chain to `teco` the instant a unit needs an
implementer; see `tico/tico.md`) ·
`architect` (carries an on-demand knowledge base: `plan-authoring-techniques.md`) · `coder` ·
`tdd-engineer` (carries three on-demand knowledge bases: `guard-testing-techniques.md`,
`estimator-test-fixtures.md` and `test-design-techniques.md`) ·
`frontend-engineer` (carries an on-demand knowledge base: `frontend-quirks.md`) ·
`qa-engineer` (carries an on-demand knowledge base: `qa-testing-techniques.md`) ·
`analyst` (carries an on-demand knowledge base: `review-techniques.md`) ·
`data-scientist` (carries two on-demand knowledge bases: `lm-studio-model-notes.md` and
`statistical-method-techniques.md`) ·
`graph-dba` (carries two on-demand knowledge bases: `falkordb-quirks.md`,
live-verified and perishable — re-verify on upgrades — and `falkordb-reference.md`; also drives
Joern via the `joern-cpg` skill, on demand, to build a repo's CPG and export/load it into
FalkorDB as Cypher — a rare capability, not a proactive default) ·
`devops` (user-scoped — runs in every project; carries an on-demand knowledge base:
`ops-quirks.md`) ·
`security-expert` (on-demand deep security reviewer: code/app security, agent/prompt-safety,
secrets/infra-hardening, compliance checklists — advisory to `analyst`/`cobb`/`devops`; the only
agent on this team gated to attempt active exploitation, local/dev targets only, fresh explicit
approval every time) ·
`cobb` (team maintainer: `agent-maintenance`/`agent-standards` skills,
`scripts/audit-team.sh`, testing standards in `cobb/TESTING.md`).

## Hook machinery

Behaviour of every guard, hook and test is the live spec `claude/docs/SPEC.md` (§3 to §7 hooks, §8 commit
authority, §12 checks); this section is the map and the policy the spec does not carry. Each core lives
in `scripts/` and is thin-wrapped per agent through frontmatter `hooks:` →
`$HOME/.claude/agents/<name>/hooks/<script>.sh` (resolves through the deployment symlink). Wrapper →
core → agents:

- **`guard-doc-writes.sh`** (`Write|Edit`, allow list; SPEC §3.1) ← `architect`, `analyst`,
  `data-scientist`, `security-expert` (`guard-review-doc-writes.sh`), `cobb`, `qa-engineer`. Only
  `qa-engineer` passes `on_mismatch=pass`: it also writes source and tests, which must fall through to
  the ambient permission flow, not newly ask.
- **`guard-broad-write.sh`** (`Write|Edit`, deny list; §3.2) ← `coder`, `tdd-engineer`
  (`guard-coder-broad-write.sh`, `guard-tdd-broad-write.sh`); the two deny lists stay in lockstep.
- **`guard-repo-writes.sh`** (`Write|Edit`, repository-bounded; §3.3) ← `teco`, `tico`
  (`guard-tico-repo-writes.sh`). What an orchestrator may author stays prompt-held: its hooks also see
  its delegates' calls, so a doc-scoped guard there would make every delegate ask.
- **`guard-destructive-ops.sh`** (`Bash`, ask-only; §4.1) ← `devops`, `graph-dba`, `qa-engineer`
  (`qa-engineer` carries it beside its doc guard).
- **`guard-broad-bash.sh`** (`Bash`; §4.2) ← `coder`, `tdd-engineer`: relays the destructive guard's
  ask, else allows. It exists because `acceptEdits` auto-approves file edits but not Bash.
- **`guard-agent-dispatch.sh`** (`Agent|Task`, ask-only; §5) ← `teco`, `tico`
  (`guard-tico-agent-dispatch.sh`): an omitted `subagent_type` silently spawns a `general-purpose`
  delegate and a later `SendMessage` resume inherits the wrong identity.
- **`security-expert/hooks/guard-exploitation-approval.sh`** (`Bash`; §4.3) is standalone, not a shared
  core, and deliberately not layered on `guard-destructive-ops.sh` (different hazard class: offensive
  tools and network exploitation, not shared-state destruction). Extract a core only if a second
  exploitation-shaped agent appears (`security-expert/kaizen/plan.md` K-003).
- **`guard-pool-capture.sh`** ← `teco`, `tico` (`guard-tico-pool-capture.sh`), two entries, matchers exactly
  `mcp__falkor-chat-agent-team__.*|mcp__cypher__query` and `Agent|Task|Skill`, each `<wrapper> || exit 2` with `timeout: 10`
  and `onFailure: "block"`: a hook that cannot run blocks every pool and graph call, delegation and skill of new
  `teco`/`tico` sessions. In another project (another work-item key) a `feeds_pool: false` key writes nothing to
  the pool, a capture needs the line `Project: <KEY>`, any graph call that names an `agent` is denied (one without
  is a read), and a `teco`/`tico` running as a subagent cannot delegate or run a skill outside the team's (its
  delegates would hold the tools unguarded). Decision table: the script's header; `audit-team.sh` check 23 pins
  both entries, keeps both servers to these two prompts under these names, bars `Workflow` from them and
  `context: fork` from skills, and runs `scripts/test-guard-pool-capture.sh`.
- **`inject-playbook.sh`** (not a guard; §6) ← `teco/hooks/inject-playbook.sh`; triggers in
  `teco/playbooks/selectors.tsv`. `teco` also carries the `SessionStart` hook `ensure-environment.sh`
  (§7; CPG freshness only).
- **`scripts/start-dev-env.sh`** (not a guard) ← three `SessionStart` hooks of `teco` and `tico`, matcher
  `startup|resume`: `notice`, `run` (the only one that launches `dev-env start`; wakes the agent on a
  failure) and `success`. `scripts/wait-for-mcp-server.sh` is the `headersHelper` of their
  `falkor-chat-agent-team` server. **Both agents' `mcpServers` repeat the root `.mcp.json`: change the two
  together**, and the `dev-env` rule (stop only when the user asks) in `teco`, `tico` and `devops` alike;
  `scripts/audit-team.sh` check 20 compares them.
- **Project-settings hook** `coordination-graph/hooks/post-tool-sync.sh` (§10): registered by the
  stakeholder in `.claude/settings.json` (never a frontmatter hook, never agent-edited;
  `coordination-graph/docs/hook-settings.md`) on `PostToolUse` and `PostToolUseFailure` (matcher `Write|Edit|Bash`); exits 2 when the
  sync failed. Not every context is proven to fire settings hooks, so an agent that sees no hook report
  runs `coordgraph sync <file>` itself (`skills/coordination-graph/SKILL.md`). `scripts/audit-team.sh`
  check 15 judges the registration.

Tests and drift checks for all of the above: SPEC §12 (`scripts/audit-team.sh` checks 15 to 23).

**Git-commit authority is prompt-level, not hook-enforced — except the no-footer rule below, which is a
native settings.json deny rule, not a hook.** No `PreToolUse` hook checks a `git commit`, so the
authority, staging and race discipline below is self-discipline, backstopped only by
`scripts/audit-team.sh` check 8 (every agent claims the grant and states the delegated-subagent
carve-out). The grants table is SPEC §8. Two layers:

- **Standing broad grants: `tico` and `teco` only, unconditioned on invocation mode** (interactive or
  delegated; tied to the role). `teco` commits any coordinated specialist's verified deliverable by
  explicit path (integrator role, wider than its Write/Edit guard). `tico` commits four things (SPEC
  §8), plus, under `project-kickoff`, a new project's kickoff files and its `keys.json`
  entry; of these, a one-off outside its doc kinds covers only files it wrote itself this session, because
  the stakeholder's approval of the write is the review. `tico` also has a standing duty, not an offer,
  to verify at every session close that everything in its remit is committed and to report plainly
  anything left dirty that is not its to commit (`tico/tico.md`, "Session close is your
  responsibility"). `tico` coordinates its own docs-only chains and hands the whole remaining chain to
  `teco` the instant a unit would touch source, tests or config (`tico/tico.md`, "Coordinating a
  docs-only chain"); `teco` resumes from an existing tico-authored coordination doc as its state of
  record. The milestone-close archive flip on a `-coordination` doc stays `teco`'s.
- **Universal interactive-mode grant: every agent.** Each may `git add`/`git commit` its own verified
  work from the current session, by explicit path only (never `git add -A`/`git add .`/`git commit -a`,
  never `push`/`reset`/`rebase`, never amend), **only when running interactively**
  (`claude --agent <name>`). As a delegated subagent, committing stays `teco`'s integration step: a
  human steering turn by turn is the review an isolated chain lacks. It never extends to another
  agent's in-flight work. Each agent's own prompt states the grant in its own words.

**A docs-only coordination chain commits once, at its terminal state, not per gate round**
(`docs/requirements/commit-granularity.md`; SPEC §8, §10). A chain where no unit touches source, tests or
config stages and commits every constituent document together, by explicit path. A chain paused across
a session boundary leaves its pending documents uncommitted; that is expected, and the ledger's
`Status`/Notes is the record. Terminal means rows `accepted`, or `gated` with no further round
scheduled, or the handoff to an implementer; there is no `closed` status, and `delivered` is not
terminal. A code-implementation chain still commits each verified unit.

**No attribution footer on a commit or PR — mechanically enforced.** The `Claude-Session:` guidance that
arrives as a harness `system-reminder` is a platform default that does not know this user's settings,
memory or repo docs, all of which forbid the footer. `includeCoAuthoredBy: false` is already set and
does not suppress that injection, so its recurrence is not evidence the preference changed. Write a
clean message; this is not a conflict to escalate. `.claude/settings.json` `permissions.deny` blocks
`Bash(git commit*claude.ai/code/session_*)`, `Bash(gh pr create*claude.ai/code/session_*)` and
`Bash(gh pr edit*claude.ai/code/session_*)` outright (SPEC §2.3): a native settings rule, which
resolves ahead of hooks and the auto-mode classifier (`skills/agent-standards/claude-code.md`, Hooks).
It matches the whole command text, so a commit message that spells the pattern is blocked too:
describe it instead. It does not cover `Write`/`Edit` or any other part of commit authority. Rationale: `claude/cobb/kaizen/history.md`, 2026-09-13.

**`git add` then `git commit` is not atomic against a concurrent process sharing the working tree.**
A staged file sits in the shared index until the commit runs; a second session that stages and commits
in that window commits both sets under its own message. File-disjoint work does not avoid it: the race is on the
index. Commit **path-limited**: `git commit -F - -- <path>…` (or `-m … -- <path>…`) commits exactly
those paths' working-tree content and leaves other sessions' staged entries alone. `git add` first
only for a path still untracked (a pathspec commit cannot name a file git does not know). A
path-limited commit **ignores the index for every path it names**: it takes the whole working-tree
content and rewrites the index to match, discarding a staged partial hunk, and a concurrent session's
edit to that file lands under your message. A prior `git diff --cached` proves nothing about what lands. So never stage a path you then
name in one, and never use the no-pathspec `git commit` to get the staged version: that is the race
above. A `git status` snapshot also goes stale mid-session: a file untracked at start can become tracked
by another session's commit and look vanished. Confirm with `ls`, `git ls-files` and
`git log --all -- <path>` before treating it as data loss.

**Work-item registry: every committing role flushes with the unit that allocated an ID.** After any
`wi new`/`mint-legacy`/`move` etc. in a unit, run `wi flush` and add `.work-items/registry.jsonl` to that
commit's explicit path list. Run `wi flush` only after a merge has completed, never mid-merge
(`skills/work-items/SKILL.md`, Flush rule).

## Maintenance rules

- **A stakeholder proposal for a new team member is a `tico` requirements interview, not a
  straight-to-`cobb` request.** It's an ordinary Mode 1 interview with `claude/` treated as the
  component — WHAT/WHY only (the new agent's remit, its boundaries with existing agents, any
  destructive-shaped capability), landing at `claude/docs/requirements/<slug>.md`. Only once that
  doc reaches **Ready for design** does `cobb` design the actual agent (name, prompt, tools,
  hooks) from it. Precedent: `claude/docs/requirements/security-expert.md`.
- Adding/editing/renaming/removing an agent → update the agent source, its `kaizen/{plan,history}.md`, the full catalog entry in [`README.md`](./README.md), the name roster here, and — when team behavior or roster changes — the end-user manual `claude/docs/manuals/agent-team.md`, in the same change.
- Every agent prompt carries, byte for byte, the two other-project sentences (what a capture may say, with its `Project:` label; where a `claude/…`, `skills/…` or `cpg/…` path resolves). A new agent gets both (`audit-team.sh` check 22).
- Skills live in the repo-root [`skills/`](../skills/) home, not here. Their catalog is [`skills/README.md`](../skills/README.md); cobb's kaizen logs changes to `agent-maintenance`/`agent-standards`.
- Don't paste full system prompts or duplicate the README catalog here — point to the source.
