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
`tdd-engineer` (carries three on-demand knowledge bases: `guard-testing-techniques.md` — testing a
guard whose subject is other code's text: coverage probe vs. mutation test, the two axes of a
hand-written resolver, the docstring-states-more-than-the-body defect —
`estimator-test-fixtures.md` — fixture design for a test over a computed value: a degenerate
sample as boundary tool and as blindfold, pinning a `len()`-derived constant — and
`test-design-techniques.md`) ·
`frontend-engineer` (carries an on-demand knowledge base: `frontend-quirks.md` — live-verified
React/TS/Vite/TanStack Query/i18next/RTL gotchas for this lab's storefront stack) ·
`qa-engineer` (carries an on-demand knowledge base: `qa-testing-techniques.md` — environment/
tooling techniques such as the WSL2 browser-automation fallback, driving an interactive TUI, and
CLI health-check gotchas) ·
`analyst` (carries an on-demand knowledge base: `review-techniques.md` — review-methodology
techniques consulted on demand) ·
`data-scientist` (carries two on-demand knowledge bases: `lm-studio-model-notes.md` —
live-verified small-model realism notes for this lab's LM Studio stack — and
`statistical-method-techniques.md`) ·
`graph-dba` (carries two on-demand knowledge bases: `falkordb-quirks.md`,
live-verified and perishable — re-verify on upgrades — and `falkordb-reference.md`; also drives
Joern via the `joern-cpg` skill, on demand, to build a repo's CPG and export/load it into
FalkorDB as Cypher — a rare capability, not a proactive default) ·
`devops` (user-scoped — runs in every project; carries an on-demand knowledge base:
`ops-quirks.md` — live-verified Docker/BuildKit/Bash-scripting and host-toolchain traps) ·
`security-expert` (on-demand deep security reviewer: code/app security, agent/prompt-safety,
secrets/infra-hardening, compliance checklists — advisory to `analyst`/`cobb`/`devops`; the only
agent on this team gated to attempt active exploitation, local/dev targets only, fresh explicit
approval every time) ·
`cobb` (team maintainer: `agent-maintenance`/`agent-standards` skills,
`scripts/audit-team.sh`, testing standards in `cobb/TESTING.md`).

## Hook machinery

**Six shared guard cores and one delivery core** (`inject-playbook.sh`), all under `scripts/`, all thin-wrapped per agent via frontmatter
`hooks:` → `$HOME/.claude/agents/<name>/hooks/<script>.sh` (resolves through the deployment
symlink):

- **`scripts/guard-doc-writes.sh`** — an ALLOW-LIST core for a doc-scoped (or topic-scoped)
  agent: escalate everything except a small set of paths that ARE the whole remit. Six
  `Write|Edit` wrappers sit on this core today: three of the original doc-scoped agents (`architect`,
  `analyst`, `data-scientist`), plus `security-expert`'s review guard, plus
  `cobb` (topic-bounded — any agent's own
  definition file, kaizen curation for the team, and a small explicitly-maintained list of
  MCP/agent-standards docs outside `claude/`/`skills/`, e.g. `cypher-mcp/README.md` — cuts across
  folders rather than living in one, so its allowlist is a wider glob union than the others') and
  `qa-engineer` (`docs/test-plans/*`, `docs/test-reports/*`). Each wrapper passes its allowed-path
  globs (every `claude/`/`skills/`-rooted glob doubled — a bare form plus a `*/`-prefixed sibling
  — because `tool_input.file_path` can arrive absolute, and a leading `*` is what lets the doubled
  form absorb an arbitrary absolute prefix ahead of the literal directory), an escalation message,
  and an optional third arg, `on_mismatch` (`ask`, the default — five of the six wrappers use
  this; or `pass`, used only by `qa-engineer`, whose remit is genuinely wider than its two doc
  kinds — it also authors source/test files as part of execution, and those must fall through to
  the ambient permission flow unmediated rather than newly escalate). On a match the core emits an
  explicit `permissionDecision: "allow"`; on a mismatch (`on_mismatch="ask"`) it emits
  `permissionDecision: "ask"`.
- **`scripts/guard-repo-writes.sh`** — a REPOSITORY-BOUNDED `Write|Edit` core for the two
  orchestrators, `teco` (`teco/hooks/guard-repo-writes.sh`, 2026-10-14) and `tico`
  (`tico/hooks/guard-tico-repo-writes.sh`, 2026-10-17); each passes its agent name. Allow any path
  inside the git repo the session started in (or `/tmp`), ask for anything outside it or inside its
  `.git/` (contract in its header). An orchestrator's frontmatter hooks also gate its delegates'
  calls, so a doc-scoped guard there made every delegate ask for its own deliverable; what each
  orchestrator may *author* stays prompt-held.
- **`scripts/guard-broad-write.sh`** — the DENY-LIST inverse: for an
  implementer agent whose remit is genuinely "the whole codebase, this task" and has no single
  folder/kind to allowlist. Allow everything except a small set of paths KNOWN to belong to a
  *different* specialist's documented deliverable-path convention (every other agent's doc kind,
  `claude/`/`skills/`-rooted agent-standards paths, and `docs/BACKLOG.md` — the last one
  deliberately kept escalating rather than resolved either way). Two wrappers today:
  `tdd-engineer/hooks/guard-tdd-broad-write.sh` and `coder/hooks/guard-coder-broad-write.sh`
  (added 2026-08-28), deny-lists kept in lockstep between the two.
- **`scripts/guard-broad-bash.sh`** (added 2026-09-11) — the Bash counterpart to
  `guard-broad-write.sh`, for the same two broad-implementer agents. Closes a gap the Write/Edit
  guard alone didn't: `permissionMode: acceptEdits` auto-approves in-working-directory file edits
  but has no effect on Bash, so a hook-free Bash call still hits the plain confirm prompt on every
  invocation. Rather than duplicating `guard-destructive-ops.sh`'s destructive-command
  catalog, this core pipes the same stdin JSON through that script (same `<agent-name>` arg) and
  relays its `"ask"` decision on a match; when it stays silent (no destructive pattern matched),
  this core emits an explicit `"allow"` instead of leaving the command to whatever ambient
  permission mode governs. Two wrappers: `tdd-engineer/hooks/guard-tdd-broad-bash.sh` and
  `coder/hooks/guard-coder-broad-bash.sh`. Same limit as the Write/Edit guard: a delegated
  subagent's Bash call is classifier-reviewed independently of this hook's decision
  (`skills/agent-standards/claude-code.md`, 2026-08-24).
- **`scripts/guard-destructive-ops.sh`** — thin-wrapped by the three destructive-ops guards
  (`devops`, `graph-dba`, `qa-engineer`; each passes its agent name; the core matches Bash command
  patterns — `GRAPH.DELETE`, `FLUSHALL`/`FLUSHDB`, volume wipes, `docker rm -f`, and
  `pipeline.sh ... --reset` — a wrapper invocation matched ad hoc because the
  script runs `GRAPH.DELETE` internally, where the literal string never reaches the guard — not
  write paths). Unlike the three cores above it is **`ask`-only, with no allow branch** — it's
  `guard-broad-bash.sh` that adds the allow branch on top of it for `tdd-engineer`/`coder`.
- **`scripts/guard-agent-dispatch.sh`** — thin-wrapped by two `Agent|Task` dispatch guards
  (`teco`, `tico`; each passes its agent name) that escalate any `Agent` dispatch missing
  `subagent_type` — an omitted field silently spawns a `general-purpose` delegate with none of
  the named agent's prompt, tools, or hooks, and a later `SendMessage` resume inherits the wrong
  identity for the rest of the thread. `ask`-only, no allow branch, same fail-open/jq→python3
  contract as the other cores. Extracted from `teco`'s standalone script when `tico` gained the same `Agent`+`SendMessage` shape
  (`claude/docs/requirements/tico-specialist-collaboration.md`); the shared hazard is that combination, not orchestrator status.
- **`scripts/inject-playbook.sh`** — not a guard: delivers a playbook at the tool call that needs
  it, by denying the call with the playbook as the reason (a predicate class is held until the
  brief carries its token, within a bound). One wrapper (`teco/hooks/inject-playbook.sh`),
  triggers in `teco/playbooks/selectors.tsv`, contract in the core's header. Test:
  `teco/hooks/test-inject-playbook.sh`; deliverability: `scripts/audit-team.sh` check 16.

**One project-settings hook class** sits beside those frontmatter cores: `coordination-graph/hooks/post-tool-sync.sh`,
registered by the stakeholder in `.claude/settings.json` (never a frontmatter hook, never agent-edited;
`coordination-graph/docs/hook-settings.md`) on both `PostToolUse` and `PostToolUseFailure`, matcher
`Write|Edit|Bash`. It mirrors an edited coordination or KB file into the graph and exits 2 when the sync
failed. Settings hooks reach every agent, subagents included, but not every context is proven to fire them, so an agent that sees no hook report runs `coordgraph sync <file>` itself (`skills/coordination-graph/SKILL.md`). Registration state: `scripts/audit-team.sh` check 15.

Each agent named above carries its
`PreToolUse` hooks under a single frontmatter `hooks:` block — one hook per agent is the common
case, not a hard rule. `security-expert`'s `Write|Edit` guard
(`security-expert/hooks/guard-review-doc-writes.sh`) is a normal thin wrapper over
`guard-doc-writes.sh`, scoped to `docs/reviews/*` only; its `Bash` guard
(`security-expert/hooks/guard-exploitation-approval.sh`), enforcing FR-10's "active exploitation
needs a fresh, explicit approval every time, local/dev targets only"
(`claude/docs/requirements/security-expert.md`), is deliberately **not** layered on
`guard-destructive-ops.sh` — that core's catalog is shared-state-destruction literals
(`GRAPH.DELETE`, `FLUSHALL`, volume wipes), a different hazard class from the offensive-tool/
network-exploitation patterns this guard matches (named tools like `sqlmap`/`nmap`/`msfconsole`,
listener setups, or a network-reaching command with no visible local/dev marker). It's a
standalone, agent-owned script with the same mechanics/contract as the shared cores (fail-open,
`ask`-only, jq→python3 extraction) — extract it into a shared core only if a second
exploitation-shaped agent is ever added (`security-expert/kaizen/plan.md` K-003). `qa-engineer`
carries two: its `Bash` destructive-ops guard alongside the `Write|Edit` doc-write guard above.
`teco` and `tico` each carry, alongside their `Write|Edit` guard, an `Agent|Task`
dispatch guard (`teco/hooks/guard-agent-dispatch.sh`, `tico/hooks/guard-tico-agent-dispatch.sh`)
thin-wrapping the shared `scripts/guard-agent-dispatch.sh` core described above. `teco` also
carries the playbook hook (`PreToolUse` on `Bash|SendMessage|Agent|Edit|Write`, plus `SessionStart`
on `compact|clear` to re-arm delivery) and a non-guard `SessionStart` hook,
`teco/hooks/ensure-environment.sh` (also teco's step-1 probe), that brings FalkorDB and the
`ws:agent-team` server up and reports CPG freshness (contract in its header). `tdd-engineer`
and `coder` also carry two each (since 2026-09-11): their `Write|Edit` `guard-broad-write.sh`
wrapper, alongside a `Bash` `guard-broad-bash.sh` wrapper closing the gap where `acceptEdits`
covers file edits but not Bash.

**Git-commit authority is prompt-level, not hook-enforced — except the no-footer rule below,
which is a native settings.json deny rule, not a hook.** No `PreToolUse` hook checks a `git
commit`: the destructive-ops guards match Bash command patterns like `GRAPH.DELETE`, not
versioning commands, and `teco`'s playbook hook holds its first commit only to deliver text. So
the staging/grant/race discipline below is entirely self-discipline, backstopped only by
`scripts/audit-team.sh` check 8. The policy has two layers:

- **Standing broad grants — `tico` and `teco` only, unconditioned on invocation mode.** `teco` may
  commit any coordinated specialist's already-verified deliverable **by explicit path** (its
  integrator role, deliberately wider than its own Write/Edit guard). `tico` may commit four
  things: its own doc kinds (requirements, manuals, and — since 2026-09-01 — its own docs-only
  coordination ledger, `docs/plans/<slug>-coordination.md`); the returned artifact of a
  review-shaped consult it itself called under "Proactive specialist consultation"
  (announce-then-proceed since 2026-08-29, not an offer — `tico/tico.md`) — from any agent in
  tico's consult roster (`architect`, `analyst`, `graph-dba`, `data-scientist`, `qa-engineer`,
  `security-expert`, `devops`; widened 2026-09-01 from Mode 3's original qa-engineer/analyst-only
  case), once tico has confirmed the artifact fits; the returned deliverable of a unit tico is
  **actively coordinating** under its own docs-only coordination (new 2026-09-01, mirrors teco's
  integrator grant, narrower in scope — only tico's own docs-only chain, never one already handed
  off to teco), once checked against its done-condition; and **a one-off outside its doc kinds that it
  itself wrote in the current session on the stakeholder's explicit approval** (e.g. a
  `docs/BACKLOG.md` entry) — not merely one its repository-bounded write hook let through. In
  that last case the write-approval is what confers committability — a human who has just approved the write has
  already supplied the review — so **that case alone** covers only files `tico` wrote itself this
  session; it does not stretch to an earlier session's writes, and it does not narrow the other
  three. Explicit-path staging applies to all four. Both agents' grants hold whether they are
  running interactively or as a delegated subagent — they're tied to the agent's role, not its
  invocation mode. **Since 2026-09-01, `tico` also carries a standing, mandatory duty (not an
  offer) to verify at every session close that everything in its own remit — its document(s) and
  any consult/coordination artifact it's authorized to commit — is actually committed, and to
  report plainly anything left dirty that isn't its to commit** (`tico/tico.md`, Guardrails,
  "Session close is your responsibility"). **Also since 2026-09-01, `tico` coordinates its own
  docs-only multi-unit chains** (requirements → plan → review, ledger-tracked like `teco`'s own
  coordination docs) **and hands the whole remaining chain to `teco` the instant a unit would
  touch source, tests, or config** — `tico/tico.md`, "Coordinating a docs-only chain"; `teco`
  treats an existing tico-authored coordination doc for that slug as its state of record to
  resume from, same as one it opened itself. The milestone-close archival flip on any
  `docs/plans/<slug>-coordination.md` stays `teco`'s mechanical step regardless of who ran the
  chain (unchanged from the by-kind owner table below) — a one-token edit, not a judgment call.
- **Universal interactive-mode grant — every agent.** Every agent in this directory may `git
  add`/`git commit` its **own verified work from the current session**, by explicit path only
  (never `git add -A`/`git add .`/`git commit -a`, never `git push`/`reset`/`rebase`, never amend
  history) — **but only when it is running interactively** (`claude --agent <name>`, a human
  conversing with it turn-by-turn). **The grant does not apply when the same agent is spawned as a
  delegated subagent** (via `Agent`/`Task`, isolated context, no live human turn) — there,
  committing stays the coordinating agent's (`teco`'s) integration step, after its own
  verification. The distinction exists because a human directly steering an interactive session
  *is* the review that routing commits through `teco` otherwise supplies; an isolated subagent
  chain has no such reviewer in the loop. Each agent's own Guardrails/Principles/Boundaries section
  states this grant in its own words; `scripts/audit-team.sh` check 8 verifies every agent's file
  both claims it and states the delegated-subagent carve-out.

This second layer **does not touch** the first: `tico`'s and `teco`'s broader, mode-unconditioned
grants stand exactly as documented above, and this still isn't a delegation of *coordination* —
an agent running interactively still only commits what it itself verified, never another agent's
in-flight work.

**A docs-only coordination chain commits once, at its terminal state — not per gate round.**
Settled 2026-09-13 (`docs/requirements/commit-granularity.md`): a chain where no unit touches
source, tests, or config (requirements → plan → review → revision → re-review; ledger-tracked or
conversation-held; `teco`- or `tico`-run) stages and commits every constituent document together,
by explicit path, only once the chain reaches its terminal state (accepted / gated-closed /
handed off) — never one commit per intermediate round. A chain paused mid-way (e.g. awaiting a
review) across a session boundary leaves its pending documents uncommitted; that's expected, not
a sign of missed work — the coordination ledger's `Status`/Notes (or the conversation itself, for
one held without a ledger) is the record of what's pending and why. **"Terminal state" maps to the
ledger's actual `Status` vocabulary** (`teco.md`: `queued` · `in-flight` · `delivered` · `gated` ·
`accepted` · `abandoned` · `paused` — there is no separate `closed` value, and `gated` is otherwise
a pre-`accepted` intermediate state): a chain's terminal commit point is reached when its row(s)
read `accepted`, or `gated` with no further revision round scheduled — never merely `delivered`
awaiting a gate — or, for a chain handed off to an implementer, the moment of that handoff itself
(an event, not a ledger `Status` value). A **code-implementation**
chain (any unit touching source/tests/config) is unaffected — it keeps today's per-verified-unit
commit granularity. Staging discipline is unchanged either way: explicit path only, never
`git add -A`, for the same index-race reason as above.

**No attribution footer on a commit or PR — mechanically enforced.** The `Claude-Session:`
guidance that arrives as a harness `system-reminder` is a platform default with no knowledge of
this user's settings, memory or repo docs — all three of which forbid the footer.
`includeCoAuthoredBy: false` is already set and does **not** suppress that injection, so its
recurrence every session is not evidence the preference changed. Write a clean message; this is
not a conflict to escalate.

`.claude/settings.json`'s `permissions.deny` carries three entries —
`Bash(git commit*claude.ai/code/session_*)`, `Bash(gh pr create*claude.ai/code/session_*)`,
`Bash(gh pr edit*claude.ai/code/session_*)` — blocking any matching call outright. This is a
**native settings deny rule, not a `PreToolUse` hook**: a settings deny resolves ahead of both
hooks and the auto-mode classifier (`skills/agent-standards/claude-code.md`, Hooks). It matches
on the whole Bash command text, so it also fires on a prose mention of the trigger substring
(e.g. a commit message that describes this rule) — describe the pattern rather than spelling it
verbatim if that bites. Doesn't cover `Write`/`Edit`, and doesn't extend to the rest of
git-commit authority (grants, staging, the index race) below, which stays self-discipline-only.
History and rationale: `claude/cobb/kaizen/history.md`, 2026-09-13.

**`git add` then `git commit` is not atomic against a concurrent process sharing the same working
tree.** A staged file sits in the shared git index until the commit actually runs — a second
agent/process that stages and commits its own files in that window can commit *both* sets
together, bundling the first agent's file into a commit message it never approved (observed
2026-08-21: an `analyst` review doc staged cleanly, but a concurrent `qa-engineer` pass staged and
committed first, sweeping the review doc in under its own unrelated message). File-disjoint work
does not avoid this — the race is on the index, not on any one path. Commit **path-limited**, so the shared index is never
involved: `git commit -F - -- <path>…` (or `git commit -m … -- <path>…`) commits exactly those
paths' working-tree content and leaves every other session's staged entries untouched. `git add`
first only when a path is still untracked — a pathspec commit cannot name a file git does not know
yet, and that is the only staging a path-limited commit needs. **A path-limited commit ignores the index for every path it
names:** it takes that path's *whole* working-tree content and rewrites the index to match,
discarding whatever was staged there — a partial hunk, or a blob that never existed in the working
tree at all. A `git diff --cached` beforehand therefore proves nothing about what lands (observed:
it counted one appended section; the commit shipped three), and a concurrent session's edit to the
same file is committed under your message. So never stage a path you then name in one — and never
reach for the no-pathspec `git commit` to get the staged version instead: that is the shared-index
race above, and it sweeps every other session's staged files with it. Other paths' staged entries survive untouched either way.
The same concurrency makes any `git status` snapshot stale mid-session: a file that was
**untracked** at session start can become **tracked** by another session's commit, which reads
as its having vanished from your untracked list. Confirm with `ls` plus `git ls-files` and
`git log --all -- <path>` before treating an apparent disappearance as data loss.

**Work-item registry: every committing role flushes with the unit that allocated an ID.** After any `wi new`/`mint-legacy`/`move` etc. in a unit, run `wi flush` and add `.work-items/registry.jsonl` to that commit's explicit path list. Run `wi flush` only after a merge has completed, never mid-merge (`skills/work-items/SKILL.md`, Flush rule).

## Maintenance rules

- **A stakeholder proposal for a new team member is a `tico` requirements interview, not a
  straight-to-`cobb` request.** It's an ordinary Mode 1 interview with `claude/` treated as the
  component — WHAT/WHY only (the new agent's remit, its boundaries with existing agents, any
  destructive-shaped capability), landing at `claude/docs/requirements/<slug>.md`. Only once that
  doc reaches **Ready for design** does `cobb` design the actual agent (name, prompt, tools,
  hooks) from it. Precedent: `claude/docs/requirements/security-expert.md`.
- Adding/editing/renaming/removing an agent → update the agent source, its `kaizen/{plan,history}.md`, the full catalog entry in [`README.md`](./README.md), the name roster here, and — when team behavior or roster changes — the end-user manual `claude/docs/manuals/agent-team.md`, in the same change.
- Skills live in the repo-root [`skills/`](../skills/) home, not here. Their catalog is [`skills/README.md`](../skills/README.md); cobb's kaizen logs changes to `agent-maintenance`/`agent-standards`.
- Don't paste full system prompts or duplicate the README catalog here — point to the source.
