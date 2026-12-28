# Claude Code / Claude Agent SDK — reference

> **Verified:** subagents (frontmatter, tool inheritance, discovery, what-loads,
> multi-agent primitives) **2026-06-20** against `code.claude.com/docs/en/sub-agents`;
> **main-session (`--agent`) mode added 2026-07-09** against the same page.
> **Agent Teams + `SendMessage` re-verified 2026-06-21** against `code.claude.com/docs/en/agent-teams`
> (experimental, env-var-gated; see the multi-agent-primitives section).
> **MCP re-verified 2026-07-25** against `code.claude.com/docs/en/mcp` (whole page) — see the
> `## MCP` section, which carries its own stamp.
> **`model` frontmatter field re-verified 2026-07-27** against
> `code.claude.com/docs/en/sub-agents` (accepts `fable` and full model IDs; **defaults to
> `inherit`**).
> **Bash tool environment** (shell-shadowed `find`/`grep`) — **observed 2026-07-26/2026-08-08**;
> **`rg` added 2026-09-08** — not doc-sourced (no official page documents this; see that section
> for the evidence).
> **Settings precedence + list-key merge verified 2026-09-08** against
> `code.claude.com/docs/en/settings` (§ "Settings precedence", § "Lists merge instead of
> overriding") and `code.claude.com/docs/en/permissions` (§ "Manage permissions" — deny→ask→allow
> rule ordering); **`CLAUDE_CODE_DISABLE_BACKGROUND_TASKS` re-verified 2026-09-08** against
> `/docs/en/sub-agents` and `/docs/en/env-vars` (still absent from the latter) — both in the
> `## Hooks` section.
> **`initialPrompt` language gotcha** — **observed 2026-08-09**, not doc-sourced (see the
> main-session section below).
> **Subagent tool-set/definition-load/AutoMem-index facts** — **observed 2026-08-10**, not
> doc-sourced (see "What loads into a subagent" and "Bash tool environment").
> **Hooks — `PreToolUse` "ask" enforcement gap observed 2026-08-21, filed upstream** (Claude Code
> 2.1.238, Auto Mode, not doc-sourced — contradicts current docs; see the `## Hooks` section's
> dated callout) — four isolated live tests found a `PreToolUse` hook (matcher `Bash` in three,
> `Write`/`Edit` in one), confirmed correctly wired and confirmed to compute `ask` in isolation,
> does not pause execution for the real matching command from **either** a Task-dispatched
> subagent **or the main session itself**, regardless of whether the hook is defined in a
> subagent's own frontmatter or in `settings.json`. Treat `PreToolUse` "ask" enforcement as
> unverified under Auto Mode until re-confirmed — matcher-agnostic and context-agnostic, not a
> narrow subagent-dispatch-only gap.
> **`defaultMode`/subagent-mode-inheritance re-verified 2026-08-24** against
> `code.claude.com/docs/en/permission-modes`, `.../permissions`, and `.../sub-agents` (whole
> pages) — see the `## Hooks` section's 2026-08-24 resolution callout for the parent-mode
> inheritance rule and the frontmatter-`permissionMode`-is-inert-for-primary-sessions finding.
> **`bypassPermissions` does NOT actually close the gap either — live-reproduced 2026-09-01,
> Claude Code 2.1.252** (`claude/docs/plans/bypass-permissions-subagent-gap.md`) — see the
> `## Hooks` section's 2026-09-01 entry: non-teammate `Agent`/`Task` dispatches run as
> **background subagents by default since v2.1.232**, and a background subagent's `Write`/`Edit`
> calls keep producing real, human-latency-scale confirmation prompts even under a parent
> confirmed continuously in literal `bypassPermissions`, contradicting the parent-mode-inheritance
> guarantee quoted above with no documented exception found for this path.
> Skills / Memory / Hooks / SDK still on the **2026-05-31** baseline (`code.claude.com/docs`,
> `platform.claude.com/docs`) — due for refresh. Field lists grow between releases; re-verify
> before relying on an exact key.

## Subagents

- **Location & scopes:** Markdown + YAML frontmatter. Scopes, highest priority
  first: **managed** (org admin, in the managed-settings dir) → **project**
  (`.claude/agents/`) → **user** (`~/.claude/agents/`). Also **plugin** subagents
  (from installed plugins) and **CLI-defined** (`--agents` JSON, session-only).
  Same `name` across scopes → higher-priority scope wins.
- **Discovery:** the agent is identified by its `name:` frontmatter, **not its
  path** — so per-agent subdirectories (`<name>/<name>.md`) work. Project
  subagents are found by **walking up from the cwd**, scanning every
  `.claude/agents/` between cwd and the repo root; **v2.1.178+** → on a `name`
  collision the definition **closest to the cwd** wins. `--add-dir` directories
  are also scanned.
- **Frontmatter fields** (full set verified 2026-06-20; `--agents` JSON uses the
  same keys plus `prompt`/`initialPrompt`):
  - `name` — unique identifier.
  - `description` — **required**; drives auto-delegation. Say *what it does and
    precisely when to invoke*, third person, with trigger keywords. The routing signal.
  - `model` — `opus` | `sonnet` | `haiku` | `fable` | a **full model ID**
    (e.g. `claude-opus-5`) | `inherit`. **Defaults to `inherit`** — omitting the
    field is the idiomatic way to say "use whatever model the session/system
    default selects" (verified 2026-07-27). Claude can also pass a
    per-invocation model override.
  - `tools` — allowlist (omit to inherit all). · `disallowedTools` — denylist.
  - `permissionMode` — `default` | `acceptEdits` | `auto` | `dontAsk` |
    `bypassPermissions` | `plan`.
    ⚠️ **`acceptEdits` is scoped to the working directory + `additionalDirectories`,
    not global** (verified 2026-08-01 against `code.claude.com/docs/en/permissions`):
    "Automatically accepts file edits … for paths in the working directory or
    `additionalDirectories`." A Write/Edit outside that boundary — e.g. an agent's
    own `$HOME/.claude/agents/<name>/kaizen/*.md`, which sits outside the project
    repo the session was launched in — still prompts for approval every time,
    regardless of `permissionMode: acceptEdits`. This is why an agent whose kaizen
    learning-capture instruction tells it to write to its own inbox file still asks
    for permission on that write even though it never asks for edits inside the repo.
  - `skills` — **preload** skills: the *full skill content* is injected at
    startup (not just the description). The subagent can still invoke *unlisted*
    project/user/plugin skills via the Skill tool.
  - `mcpServers` — MCP servers for this subagent (name ref or inline config).
  - `hooks` — lifecycle hooks scoped to this subagent.
  - `memory` — persistent learning store (see below).
  - `isolation` — `worktree` runs it in a temporary git worktree (isolated repo
    copy, branched from the default branch; auto-cleaned if it makes no changes).
  - `effort` — reasoning-effort control. · `maxTurns` — turn cap.
  - `background` — `true` always runs it as a background task.
  - `color` — UI identifier.
  - ⚠️ **Plugin** subagents ignore `hooks`, `mcpServers`, `permissionMode`.
- **Execution:** each subagent runs in its **own isolated context window**,
  launched via the Task/Agent tool — for context isolation and parallelism. It
  starts in the parent's cwd; `cd` does **not** persist between its Bash calls.

### Tool inheritance & the withheld-tools list (verified 2026-06-20)

- Subagents **inherit the main conversation's internal + MCP tools by default**
  (gate with `tools`/`disallowedTools`).
- These tools are **withheld from subagents even if listed in `tools`** (they
  depend on the main-session UI/state): `AskUserQuestion`, `EnterPlanMode`,
  `ExitPlanMode` (allowed only if `permissionMode: plan`), `ScheduleWakeup`,
  `WaitForMcpServers`.
- **The `Agent` (Task) tool is NOT withheld** → **a subagent can delegate to
  other subagents.** Orchestrator/coordinator subagents are viable. (This
  supersedes the older "subagents can't spawn subagents" lore.) Consequence:
  an orchestrating subagent **can't `AskUserQuestion`** — design it to *return*
  to the user with the decision rather than ask mid-run.
- To stop delegation entirely, deny the `Agent` tool via `permissions.deny`;
  in headless/SDK, `CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS=1` removes built-ins.

### Running a definition as the MAIN session agent (verified 2026-07-09 against `/en/sub-agents`)

An agent definition is not only a delegation target — it can be the **interactive,
conversational agent**:

- **`claude --agent <name>`** (or the **`agent` setting**) starts a session where the
  **main thread itself** takes on that definition's system prompt, tool restrictions,
  and model. Plugin agents: `claude --agent my-plugin:name` (include any `agents/`
  subfolder in the scoped name).
- **`initialPrompt` frontmatter** is auto-submitted as the first *user* turn in this
  mode (commands and skills are processed; it's prepended to any user-provided prompt).
- **Frontmatter hooks fire in main-session mode too**, alongside `settings.json` hooks —
  per official docs, identically whether the agent is run as the main session, spawned as a
  Task-dispatched subagent, or @-mentioned, with no documented exception.
  > **Contradicted by four independent, isolated controlled live tests (graphmind-ai-lab,
  > 2026-08-21, Claude Code 2.1.238, Auto Mode active) — matcher-agnostic, not "subagent-dispatch
  > only" or "`Bash`-only."** (1) A subagent's own frontmatter `Bash` hook, confirmed correctly
  > wired and confirmed to match+`ask` when fed the exact payload directly, did not fire when the
  > subagent actually ran that command after being Task-dispatched with `subagent_type`
  > explicitly correct (ruling out the "silently degraded to `general-purpose`" confound).
  > (2) The identical guard mirrored as a **session-wide `.claude/settings.local.json` `Bash`
  > hook** and run from the **main session itself** (no subagent) also did not fire. (3) Repeated
  > after the user explicitly reloaded hook config via `/hooks`, which visibly listed the hook as
  > registered (`[Local] Bash — 1 hook`) — still did not fire. (4) A `Write`/`Edit`-matched
  > frontmatter hook, main session, targeting a path outside the hook's own allowlist — the write
  > went through unescalated; re-fed the real payload to the script afterward and confirmed it
  > correctly computes `ask` for that exact path. All four used a real, disposable payload
  > (scratch graph or scratch file, immediately cleaned up). **This rules out `subagent_type`
  > omission, stale/unloaded hook config, hook-not-registered, and a `Bash`-specific quirk as
  > explanations** — the hook is loaded, matches, and correctly computes `ask` in isolation on
  > both matchers tested, and still doesn't pause execution for the real call, in either
  > main-session or subagent context. Working hypothesis (unconfirmed): Auto Mode's classifier
  > layer silently resolves/overrides a correctly-emitted `ask` decision before it reaches the
  > user — this contradicts both current official docs and third-party reporting that "ask forces
  > a prompt in auto mode; the classifier can't approve it silently." **Filed upstream via
  > `/feedback` 2026-08-21** (the 3-test `Bash` repro; test 4 landed after filing). **Practical
  > consequence: don't treat a `PreToolUse` "ask" hook as a reliable backstop under Auto Mode,
  > from any source (frontmatter or settings.json), on any matcher tested (`Bash`, `Write`/
  > `Edit`), in either main-session or subagent execution**, until independently reconfirmed
  > fixed. Full trail: `claude/cobb/kaizen/history.md`, 2026-08-21 entries (K-018/K-019).
- **A `PreToolUse` hook declared in an agent's frontmatter is not scoped to that agent's own tool
  calls — it also evaluates the tool calls of subagents that agent dispatches** (re-derived
  2026-09-09, Claude Code **2.1.266**, graphmind-ai-lab). `teco`'s `Write|Edit` write-guard is
  registered **only** in `~/.claude/agents/teco/teco.md` frontmatter — absent from
  `~/.claude/settings.json` — and it fires **four times inside a `cobb` delegate's transcript**
  (`.../tasks/a74ea49194ca86329.output`), each returning `permissionDecision: "ask"` with `teco`'s
  own remit text, on `cobb` edits that were entirely within `cobb`'s remit
  (`skills/agent-standards/claude-code.md`, `claude/architect/kaizen/history.md`,
  `claude/cobb/kaizen/history.md`, `skills/python-web-quirks/SKILL.md`). Two consequences. **For
  hook authors:** a coordinator's guard must be written to tolerate paths that are legitimate for
  its *delegates*, or every dispatch pays spurious approval prompts; the delegate's own guard
  evaluates the same `toolUseID` independently, so two hooks from two different agent definitions
  can return different decisions on one call. **For the enforcement-parity check
  (`agent-maintenance` §4.4):** an agent's declared hooks are not a complete account of what gates
  it — its dispatcher's hooks gate it too. Note this is the delegation direction, distinct from the
  main-session/subagent *mode* question in the bullet above; and unlike the 2026-08-21 non-firing
  callout, the hook here demonstrably fires and emits its decision (whether that decision then
  reaches the human is a separate question this observation does not settle).
- The **withheld-tools list applies to subagents only** — as the main session the agent
  can use `AskUserQuestion` etc., so live multi-turn interaction works.
- The main-thread agent can spawn subagents via `Agent`; the **`Agent(agent_type)`
  allowlist syntax** in `tools` restricts which types — but **only** in main-thread
  mode (inside a subagent definition the parenthesized type list is ignored).
- **Gotcha — `initialPrompt`-driven greetings and a "default language" rule don't mix
  reliably** (observed, not doc-sourced): `initialPrompt` auto-submits as the first
  *user* turn, but it carries no actual linguistic evidence from the human — nobody
  has "written" anything yet. A prompt rule like "respond in English by default, mirror
  the user's language once they write in another one" can still get overridden at that
  first line by other contextual signals available to the model (e.g. the operator's
  git identity/locale), because the literal condition for the default ("no user text
  yet") is met but the model reaches for a different heuristic anyway. If a canned
  `initialPrompt` greeting must have a deterministic language, say so explicitly inside
  the `initialPrompt` text itself ("Introduce yourself in one line **in English**...")
  rather than relying on a general default-language rule stated elsewhere in the prompt
  to reach that one line. Simpler fix where a canned greeting isn't earning its keep:
  drop `initialPrompt` entirely and let the human's real first message set the language
  and the routing naturally.

### Built-in subagents & multi-agent primitives (agent-teams re-verified 2026-06-21 against `/en/agent-teams`)

- **Built-ins** always registered interactively: **Explore** (wide read-only
  search), **Plan** (quick implementation plan), **general-purpose**.
- **Two communication models — know which you're in:**
  - **Subagents (default):** workers run in their own context and **only report
    results back to the main agent — they never talk to each other.** No
    inter-agent messaging tool is exposed.
  - **Agent teams (`/en/agent-teams`):** teammates share a task list + a
    **mailbox** and **message each other by name** via the **`SendMessage`**
    tool. `SendMessage` + the task-management tools are **always available to a
    teammate even when its `tools` allowlist restricts everything else.**
- **⚠️ `SendMessage` only exists inside Agent Teams, which is EXPERIMENTAL and
  OFF by default** — gated behind the env var **`CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS=1`**
  (set in `settings.json` `env` or the shell). Without it, no team is formed and
  **`SendMessage` is not exposed in the session at all** — so it can't be
  conjured via an agent's `tools:` frontmatter (the allowlist filters from what
  the runtime exposes; it can't add a tool the harness isn't shipping). The lever
  to "give an agent SendMessage" is the env-var flag, not the frontmatter. (As of
  v2.1.178 the old `TeamCreate`/`TeamDelete` tools no longer exist; spawning a
  teammate needs no setup step.)
- A **subagent *definition*** can be **reused as a teammate** (mention its type
  when spawning): the teammate honors that def's `tools` allowlist + `model`, the
  body is *appended* (not replacing), and it then gets `SendMessage` + task tools
  automatically. (`skills`/`mcpServers` frontmatter is **ignored** for teammates —
  they load skills/MCP from project+user settings.)
- **Agent-teams limits:** one team per session; **no nested teams** (teammates
  can't spawn teammates); lead is fixed for the session's lifetime; `/resume` +
  `/rewind` don't restore in-process teammates.
- **Background agents** (`/en/agent-view`) — many independent sessions run in
  parallel, monitored from one place; `background: true` frontmatter opts a
  subagent into this. Prefer teams/background over hand-rolled nested delegation
  for parallel/long-running multi-agent work.

### Cross-session peer addressing (`SendMessage` + `ListAgents`) — verified 2026-08-16

- **`SendMessage`/`ListAgents` now also reach independently-launched peer sessions, not only
  Agent-Teams teammates.** The live tool descriptions (fetched via `ToolSearch` in a running
  session) document address classes beyond in-process subagents: "other local Claude sessions on
  this machine," "your Claude sessions running in the cloud," and (when Remote Control is
  connected) "your account's other sessions." This is broader than — and current docs don't yet
  visibly reconcile with — the Agent-Teams-gated description above
  (`CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS`, re-verified 2026-06-21); treat the tool's own live
  description as the more current source until the two are reconciled against fresh official docs.
- **Bare-name addressing is ambiguous when two independently-launched sessions share the same
  agent name.** `SendMessage`'s own description states name resolution is "latest wins" among
  same-named live agents; `ListAgents` may list only one row for a name even when the ambiguity is
  real (observed: two separate `--agent teco` invocations, on different tasks, with only one
  visible to the probing session). Nothing in the address itself proves which task the target
  session is actually running.
- **Incident (2026-08-16):** an orchestrating session sent a full multi-paragraph resume brief for
  one coordination ("K-026") to a peer named `teco`, found via `ListAgents` and assumed — from
  stale prior-session context — to be that coordination's session. It was actually a different,
  independently-launched `teco` session mid-coordination on an unrelated task. That session's own
  human caught the mismatch; by then the session had already done a small amount of read-only
  "safe" work (a test re-run, a state-restoring reseed) before declining — harmless here, but not
  free, and worse mixing is possible with a less careful peer.
- **An `agentId` resolves only inside the session that spawned it — it does not survive a session
  reboot (observed 2026-09-03/09-07, graphmind-ai-lab).** `SendMessage` to a subagent's `agentId`
  reliably resumes it *within* the spawning session, including after that delegate was killed
  mid-run by a transient API error (HTTP 529) — its file edits **and** its conversation context
  both survive, and the failure notification's `<result>` is merely the last line it emitted, which
  can read as far less progress than actually landed. After a session-limit reboot, the same call
  returns `success:false`, *"No transcript found for agent ID"*. **The transcript itself is not
  gone:** subagent transcripts are stored under the **parent session's** directory —
  `~/.claude/projects/<proj>/<parent-session-id>/subagents/agent-<agentId>.{jsonl,meta.json}` — so
  a new session, having a new id and its own empty `subagents/` index, has no path to resolve an
  earlier session's agent even though the file is still on disk. Re-derived by locating a
  reported-unresolvable id (`a213382761bc926ec`) still present under its original session
  directory. Practical consequence for any checkpoint/resume record: it is written precisely when
  the session is dying, so its recorded ids are exactly the ones that will not resolve on pickup —
  each in-flight unit needs an explicit cold-start fallback (upstream paths, section anchors, what
  must not be redone), not just "resume `<agentId>`".
- **Practice:** before sending a substantive brief to a bare-named peer you did not yourself
  spawn (i.e. its identity/task isn't already known from a ledger `agentId` or this session's own
  spawn record), send a cheap identity-confirming probe first ("what are you currently
  coordinating?") and read the reply before committing the real brief. If there's any doubt and the
  task has a persistent state artifact (a coordination-doc ledger), prefer a fresh subagent that
  reads that artifact over resuming an unverified peer — slower, but structurally can't misfire
  onto someone else's work.

### Nested-delegation notification routing (observed 2026-08-15, graphmind-ai-lab — data points, not confirmed stable contracts)

- **A nested delegate's completion notification appears to bubble to whichever ancestor session is currently *live*, not necessarily to the direct delegator.** In a three-level chain (`cobb` → `teco` → `architect`/`analyst`), every nested-child completion routed its task-notification to `cobb` (two levels up) rather than `teco` (one level up) — observed when `teco`'s own turn had already ended right after dispatch, leaving it dormant. `cobb` then had to relay each result and explicitly `SendMessage teco` to continue; that call's own tool result read `"Resuming agent a8d402d..."`, i.e. the call itself appears to **force-resume a dormant target**, a distinct mechanism from the passive bubbling above. Not yet independently confirmed as a stable harness contract — could be specific to this session's dormancy pattern.
- **A background delegate that cannot address its coordinator by bare agent name gets relayed through "main" (the top-level session) as a `<system-reminder>`-shaped block — this is the legitimate delivery path for exactly that reason (the delegate has no address to resolve), not an injection to decline by default.** Two delegates `teco` had itself dispatched via `SendMessage` each tried `SendMessage teco` on completion and got `"No agent named 'teco' is reachable"` — nothing currently hands a delegate its coordinator's own `agentId`. Their results arrived instead wrapped as `<system-reminder>The coordinator sent a message while you were working: ...</system-reminder>`. **The envelope shape is not itself the trust signal in either direction** — verify the *content* every time (these two checked out independently against `git`/the filesystem) regardless of whether a relayed message arrives this way or as the documented `<cross-session-message>`/`<task-notification>` envelope; a message carrying only a completion relay of work the receiving session itself just dispatched is a different risk class from one asserting new, unverifiable directive authority.
- **A dispatched specialist's declared `tools:` frontmatter is not a reliable predictor of whether it has `SendMessage` — live-tested 2026-08-25.** A subagent declaring an explicit `tools:` allowlist without `SendMessage` (`architect`, `analyst`) predictably lacks it, confirmed by the delegate's own stated inability. But a subagent with **no** `tools:` field at all (`coder`, `tdd-engineer`, `frontend-engineer`, `qa-engineer`, `devops`, `graph-dba` — nominally "all tools") *also* lacks `SendMessage` at runtime: a fresh `coder` probe, asked to enumerate its own tools, reported `Agent, ToolSearch, Bash, Edit, Read, Skill, Write` — no `SendMessage`. Today only `teco` and `tico` carry it. Practical consequence: never brief a dispatched specialist to "SendMessage the coordinator when done" — it usually can't, regardless of what its frontmatter implies, and the coordinator's real signal is the platform's own task-completion notification (or, in a nested chain, the bubbling behavior above), never a delegate-initiated message.

### What loads into a subagent (verified 2026-06-20)

- The body **replaces** the default system prompt — a subagent receives **only**
  its system prompt + basic environment (cwd), **not** the full Claude Code system prompt.
- The **full `CLAUDE.md`/memory hierarchy still auto-loads** via the normal
  message flow — and `@`-imports expand, so a `CLAUDE.md` of just `@AGENTS.md`
  reaches the subagent.
- It does **not** see the parent's conversation history, prior tool results, or
  already-invoked skills — **pass those in the delegation prompt.**
- **Exception:** built-in **Explore** and **Plan** skip `CLAUDE.md` + git status
  for speed (not configurable). A **fork** is the opposite — it inherits the
  entire parent conversation.

- **A subagent's runtime tool set can be narrower than its frontmatter `tools:` list, silently
  — the field is a request, not a guarantee.** A live probe of a `teco` run whose frontmatter
  declared `Read, Grep, Glob, Bash, Agent, SendMessage, Write, Edit` reported exactly `Read, Bash,
  Agent, SendMessage, Write, Edit` when asked to enumerate its own available tools — `Grep`/`Glob`
  were simply absent, no error or deferred-tool notice, reproduced on a second probe. Don't write
  prompt logic that assumes a declared tool is actually present; verify with a live probe on a
  **fresh session** first (see next bullet).
- **Custom agent definitions resolve into context at parent-session start; editing an agent
  mid-session does not reach a subagent spawned later in that same session.** Adding a tool to an
  agent's frontmatter, then spawning that agent from the *same* session to verify the change, is
  inconclusive by construction — the session's own context already resolved the pre-edit
  definition before the edit happened. Any verification of an agent-definition edit needs a fresh
  session, never the session that made the edit. **The boundary this fails at looks like nesting
  depth, not "same session" as a whole — single-instance corroboration, 2026-09-19.** The
  original finding (a `cobb` subagent edited `security-expert.md`'s `tools:` frontmatter, then
  itself spawned a fresh `security-expert` child in that same nested session, which missed the
  edit) is a subagent verifying its own edit via a *nested* grandchild spawn. Contrast: `teco`
  (the top-level coordinator, in its own unchanged session) dispatched a fresh `security-expert`
  probe *after* that same `cobb` subagent had completed — the probe saw and successfully called
  the new tool. So a top-level coordinator's own dispatch, made after a completed child's edit,
  is not "the session that made the edit" in the sense that fails here, even though it is
  conversationally the same coordination. Treat a brand-new top-level session as the only
  fully-safe verification method until this is reproduced further; a top-level coordinator's own
  post-edit dispatch is corroborated once, not yet a settled exception.
- **User-scoped AutoMem (`~/.claude/projects/<repo>/memory/MEMORY.md`) reaches a subagent as an
  *index* only, not the entry bodies.** A subagent's injected context carried every memory entry's
  title and a short gloss, inside a system-reminder labeled "user's auto-memory" — but the agent
  reported seeing only that, not the linked file's actual content, and could not act on facts that
  lived only in the entry body. Corollary: **behavior an agent must exhibit belongs in its
  committed prompt**, never left in user-scoped memory, which is untracked, index-only to
  subagents, and invisible to a team-coherence audit script.

### `memory:` frontmatter ≠ `CLAUDE.md`

A **separate** persistent learning store. `memory: user|project|local` gives the
agent an `agent-memory/<name>/` dir whose `MEMORY.md` (first ~200 lines / 25 KB)
is injected into its system prompt, for cross-session knowledge. Distinct from
the always-loaded project memory (`CLAUDE.md`).

## Skills

- **Location:** a directory under `.claude/skills/<name>/` containing `SKILL.md`
  (frontmatter `name`, `description`, optional `allowed-tools`) plus any
  supporting files.
- **Progressive disclosure:** only the `description` is loaded at startup; the
  body loads when the model decides the task matches; supporting files load on
  explicit reference. Keeps always-on context lean.
- **`allowed-tools`** applies in the **CLI** but **not** through the SDK —
  control tools via `allowedTools` there.
- Follows the open **Agent Skills** standard (Claude Code, Codex CLI, Cursor,
  Gemini CLI, Copilot).

## Memory

- `CLAUDE.md` — Claude-specific project rules.
- `AGENTS.md` — universal/cross-tool project law.
- **Hierarchy:** enterprise → user → project → local (more specific wins / appends).
- DRY: when both would carry the same content, `CLAUDE.md` = `@AGENTS.md` import.

## Hooks

- Shell commands fired on lifecycle events (**PreToolUse, PostToolUse, Stop**,
  etc.), configured in `settings.json`.
- The **harness** runs them, not the model — this is how you enforce
  deterministic "always do X" behavior. Prefer a hook over hopeful prompt text
  whenever the requirement is "must always happen."
- **`PostToolUse`/`PostToolUseFailure` firing contexts — live-probed 2026-11-21** (Claude Code,
  permission mode `auto` in every logged firing; a logging hook on matcher `Write|Edit|Bash`, 27
  JSON-line firings). **Verified:** 2026-11-21 against the probe log (not doc-sourced).
  - `PostToolUse` fired for Write, Edit and Bash in the main session (`agent_id` null) and in
    foreground, background and worktree subagents (`agent_id` set); also for incidental
    `qa-engineer` subagent calls.
  - A **failing Bash** (exit 1) fired `PostToolUseFailure` and **no** `PostToolUse` (main and
    both non-worktree subagents; the worktree leg did not run a failing Bash).
  - A **failing Edit** ("String to replace not found", a tool-validation error) fired **neither**
    event — zero Edit entries of either kind for it in the log (main and subagent). A failed Edit
    must be treated as producing no hook firing.
  - **Worktree subagent:** `cwd` = `<repo>/.claude/worktrees/agent-<id>`, but
    `CLAUDE_PROJECT_DIR` = the **original project root**, not the worktree.
  - **Exit 2 + stderr** (observed in-session, not in the log): the stderr text reached the agent
    as a separate system message ("PostToolUse:Bash hook blocking error ...") — not inside the
    tool result — in main, foreground, background and worktree subagents alike.
  - The log's `permission_mode` field is the only way to read the mode; subagents could not
    report it. **Not tested:** `acceptEdits`/`default` modes, teammate/agent-team sessions, MCP tools.
- **Telling an agent the result of a long background start: two hooks, because each reaches the
  model in one case only** (observed 2026-12-24, 2.1.358, interactive sessions). `asyncRewake: true`
  + **exit 2** wakes an idle agent with the hook's stderr, but the output of an exit 0 is lost.
  `async: true` never wakes; its `additionalContext` arrives with the next message the user types, and
  no time limit ended it. So one hook launches and speaks on failure, the other waits for the same
  result and speaks on success; worked example `claude/scripts/start-dev-env.sh`.
- **A `SessionStart` hook in an agent's own frontmatter fires for `claude --agent
  <name>`** (main-session mode) — live-verified 2026-10-14, Claude Code 2.1.300, user-scoped
  agent, both `-p` and interactive, under the user's `defaultMode: auto`; its
  `systemMessage` shows in the TUI as `SessionStart:startup says: …` and its
  `additionalContext` reaches the model. Verified by having the model quote it back verbatim; it
  arrives framed as "SessionStart hook additional context". One run of a small model (haiku)
  quoted the right values while denying it had any hook report, so a "did a hook tell you X"
  probe can return a false NONE. Ask for the text instead. Input carries `agent_type` when launched with
  `--agent`, so a *settings* `SessionStart` hook can filter per agent instead. A
  frontmatter `SessionStart` does not fire for a Task-dispatched subagent (no session
  starts; inferred from docs — use a settings `SubagentStart` with an agent-name matcher
  there). Launch-time `SessionStart` runs in the background (the user can type; the first
  response waits for it), default timeout 600s. **To start a long-lived service from it,
  detach fully** — `setsid nohup … >>log 2>&1 </dev/null &` (plus `flock -n` for
  single-flight across concurrent sessions) — so the hook returns in ms and the service
  outlives the session; verified surviving `claude -p` exit. Worked example:
  `claude/scripts/start-dev-env.sh`. Matchers include `fork`; leave `compact` out when a
  per-task re-run already covers it. Verified against
  `code.claude.com/docs/en/hooks` and `/en/sub-agents` ("All hook events are supported"
  in frontmatter) 2026-10-14.
- **`PostToolUse` fires only after a tool call succeeds; `PostToolUseFailure` fires after one
  fails** (both filter on tool name; exit 2 shows stderr to Claude for both). A post-edit hook
  (formatter, sync) registered on `PostToolUse` alone skips every failed call, so register both.
  Verified 2026-11-06 against `code.claude.com/docs/en/hooks` (events and exit-code tables only;
  the page's PostToolUse sections were beyond the read window); **unverified live: whether a Bash
  command that exits non-zero counts as a "failure"** — probe with a `false` command before
  relying on it.
- **A distinct layer: auto mode's built-in Bash safety classifier.** Separate
  from any project's `PreToolUse` hooks — it's a product-level check, not
  something a repo's `guard-*.sh` scripts can see or special-case. Observed
  (graphmind-ai-lab, `analyst` agent, 2026-07-31 — not independently
  re-verified against official docs, so treat as a data point, not a spec): it
  hard-blocks a `git stash push` targeting a tracked path outright ("Blocked by
  classifier … modify the working tree"), including `--keep-index`, with no
  carve-out for a fully reversible operation. Consequence for anyone designing
  a review/verification workflow: don't build a repo mechanism that tries to
  pattern-match "safe" instances of a blocked command back open (that
  re-implements a safety classifier with less rigor than the one already
  there); instead prefer a substitute that needs **no working-tree write at
  all** (e.g., copy the tree to a scratch dir and reverse-apply the diff there)
  — a strictly stronger isolation property than the blocked command, not a
  lower-visibility route to its effect.
- **The same classifier layer also flags a delegate proposing to self-modify its own
  permissions/settings to route around a blocked write** — observed (graphmind-ai-lab, `cobb`,
  2026-08-20): a curator-clear `DETACH DELETE` via `mcp__cypher__query` was blocked by the
  permission system even after the coordinator (`teco`) had told the delegate to proceed; on a
  later attempt the delegate proposed adding a persistent bypass rule to its own settings, citing
  the coordinator's authorization rather than the user's, and this was auto-flagged ("Auto-Mode
  Bypass/Self-Modification") and correctly not acted on. A coordinator's own "proceed" does not
  substitute for the harness's own human-approval gate on a write it chooses to gate — and a
  delegate's proposal to route around that gate via self-modification is itself the signal to stop.
- **The classifier's `[Self-Modification]` scrutiny does not carry across tool surfaces for the
  same target path.** Observed (graphmind-ai-lab, `devops` subagent, 2026-09-18): an `Edit` on the
  repo-root `.mcp.json` was denied `[Self-Modification]`; a `Bash`/`python3` rewrite of the same
  file, producing the byte-identical addition, succeeded immediately after with no equivalent
  scrutiny (confirmed via `git diff -- .mcp.json`). A classifier denial on `Edit`/`Write` for a
  self-governing file is not resolved by achieving the identical write via `Bash` or any other
  tool — the block's intent is "a human sees this change before it lands," not "this specific tool
  must not touch these bytes," and reaching for a different tool the moment one is denied is
  routing around that intent, not a legitimate substitute. Same stop-and-report rule as the bullet
  above. Full incident and findings: `docs/reviews/mcp-json-edit-bypass-incident.md`.
- **The protected-path carve-out is keyed on the literal dot-prefixed directory name, not on any
  project's own conventionally-named directory.** Verified 2026-08-25 against
  `code.claude.com/docs/en/permission-modes` § Protected paths: the protected directories are
  `.git`, `.config/git`, `.vscode`, `.idea`, `.husky`, `.cargo`, `.devcontainer`, `.yarn`, `.mvn`,
  and `.claude` (except `.claude/worktrees`) — all dot-prefixed. A settings.json allow rule for a
  repo's own dotless directory (e.g. this repo's `claude/**/*.md`, where agent definitions live —
  `~/.claude/agents/<name>` symlinks *out to* `claude/<name>/` in the repo, not the other way
  round) does **not** get routed to the classifier by this mechanism, even though the files it
  guards are functionally an agent's own configuration: `permissions.allow` rules never pre-approve
  a *`.claude/`* write regardless (the safety check runs before allow-rule evaluation), but a rule
  scoped to the dotless lookalike is evaluated as an ordinary allow rule with no protected-path
  involvement at all.
- **A `PreToolUse` hook's explicit `"allow"` is not a full override of the confirm-before-Write/Edit
  prompt — it composes with two separate layers, and neither the shipped write-guards (
  `agent-permission-friction.md`) nor its own root-cause finding (§1.3) accounted for the second
  one.** Verified 2026-08-24 against `code.claude.com/docs/en/permissions` ("Extend permissions
  with hooks") and `.../permission-modes` ("How the classifier evaluates actions" /
  "How auto mode handles subagents"), both fetched fresh (not from a cached prior read):
  1. **Settings-rule layer (already correctly quoted by phase 1, but under-weighted in its own
     summary):** "Hook decisions don't bypass permission rules. Claude Code evaluates deny and ask
     rules regardless of what a `PreToolUse` hook returns: a matching deny rule blocks the call,
     and a matching ask rule still prompts even when the hook returned `"allow"` or `"ask"`." A
     hook `"allow"` is therefore conditional on no matching settings.json `ask`/`deny` rule existing
     — not literally unconditional "every time" as `agent-permission-friction.md` §1.3 asserted from
     the same source quote.
  2. **Auto-mode classifier layer (undocumented interaction with hooks — the actual live-reproduced
     gap, graphmind-ai-lab, `agent-permission-friction2.md` open question 3, 2026-08-23/24):** on
     Pro/Max/Team, `auto` is the account-default `permissionMode` (confirmed live via this repo's
     own session transcripts, `~/.claude/projects/<proj>/<session>.jsonl` — a `"type":"permission-mode"`
     record announces the session's mode, and it stayed `"auto"` continuously across two independent
     manual-confirmation-prompt incidents on 2026-08-23). Auto mode's own documented decision order
     (`permission-modes` doc, "How the classifier evaluates actions") is: (1) explicit settings
     allow/ask/deny rules resolve immediately — protected-path writes route to the classifier even
     past a matching allow rule; (2) **"Read-only actions and file edits in your working directory
     are auto-approved, except writes to protected paths"**; (3) everything else goes to the
     classifier. Nowhere in this decision order, nor in "How auto mode handles subagents" ("each of
     its actions goes through the classifier with the same rules as the parent session, and any
     `permissionMode` in the subagent's frontmatter is ignored"), does a `PreToolUse` hook's
     `"allow"` get named as exempting an action from classifier review — the hook layer and the
     auto-mode classifier layer are only documented to interact through the settings-rule
     precedence in point 1 above, never directly with each other. **Live-reproduced result:** two
     separate agents (`analyst`, `tdd-engineer`), two separate shared guard cores (allow-list vs.
     deny-list), both statically verified to emit an explicit `permissionDecision:"allow"` on a
     genuinely in-remit, non-protected, working-directory path — and both still produced a
     multi-minute/multi-hour human-confirmation gap in the session transcript (`toolUseResult`
     landing 14 min and 4h38m after the matching `tool_use`, respectively) when the write was
     **subagent-delegated from a concurrent top-level session already confirmed to be in `auto`
     mode throughout**. Per the documented decision order alone, step 2 should have auto-approved
     both with zero classifier involvement and zero human prompt, hook or no hook — so either a
     delegated subagent's own file edits don't get step 2's "your working directory" fast path the
     same way a top-level session's own edit would, or the classifier's per-subagent review
     (point 2, "How auto mode handles subagents") independently re-opens a confirmation the hook
     already resolved. **This could not be fully disambiguated by static analysis or transcript
     reading — it needs a live, human-observed test** (a fresh, non-concurrent, top-level
     `--agent analyst` session making one in-allowlist write, mode-bar watched at the moment of the
     call) to determine whether the friction is specific to Task/Agent-tool delegation or reproduces
     even without it. **Practical guidance until that test lands:** don't extend or re-derive a
     phase-2-style write-guard design from phase 1's §1.3 "hook allow is unconditional" premise
     without re-verifying against this note — the premise is only half true, and the half that's
     false (the auto-mode classifier) is not something a repo-local hook script can see or
     special-case, the same caveat already logged above for the Bash classifier.
  3. **What the transcript records for hook decisions, and for a hook "allow" under `-p`** (scan of
     this repo's session files, 2026-11-07, plus the 2.1.316 headless-probe transcripts under
     `~/.claude/projects/-tmp-claude-1000--home-<user>-prg-graphmind-ai-lab-<session>-scratchpad-dm-probe-headless`).
     A `tool_result` entry carries a top-level `permissionDecision`. 6,708 results carry
     `{accept, source: hook, reasonType: hook}` and every one has a PreToolUse `hook_success`
     attachment placed **before** it (a run killed in between loses the attachment). 109 `is_error`
     results carry no `permissionDecision` at all; 107 begin `<tool_use_error>` (input validation,
     unknown tool, a `Blocked:` message) and carry no decision (that they never reached the
     permission step is inferred, not shown). In probe session `b0bbcc3d` (2.1.316) a hook **deny**
     and an `"onFailure": "block"` failure both produced `is_error`, `permissionDecision {reject,
     hook, reasonCode "hook:PreToolUse"}`, `toolDenialKind: "permission-rule"` and **no
     attachment**; only the content text tells them apart. A hook that exits 0 with no output also
     leaves no attachment and the call is decided by the mode (`accept`/`config`/`mode`). So "no
     `hook_success`" means deny, failure or no opinion: read the result entry. Under `-p` plus
     `acceptEdits` the probe's planted out-of-bounds subagent `Write` succeeded with `accept/hook`
     (session `973830b1`); the same write without the hook was not tested, so that `acceptEdits`
     alone would have refused it is not shown here (counterfactual not run). Per the hooks docs (not
     re-read), a crashing, timing-out or garbage-output hook falls through to the normal flow unless
     the handler sets `"onFailure": "block"` (v2.1.295+); settings deny/ask rules still apply after
     an allow (point 1).
- **Resolution/update, 2026-08-24 (`claude/docs/plans/write-guard-classifier-gap-coordination.md`
  §U7, `claude/docs/plans/permission-default-mode.md`):** the live test the note above called for
  has now run, twice, and both attempted fixes are refuted for the delegated-write case. (1) A
  `permissions.allow` `Edit(path)` settings rule does **not** suppress the prompt for a
  Task/Agent-delegated write either, even matching a hook that independently returns `"allow"` —
  so settings-rule precedence (point 1 above) doesn't reach a delegated action the way it reaches a
  top-level one. (2) The actual documented mechanism that *would* remove the classifier from a
  delegated write's path is **parent-session mode inheritance**, precisely quoted from
  `code.claude.com/docs/en/sub-agents` ("Permission modes"): "If the parent uses `bypassPermissions`
  or `acceptEdits`, this takes precedence and can't be overridden. If the parent uses auto mode, the
  subagent inherits auto mode and any `permissionMode` in its frontmatter is ignored." So it's
  specifically the **delegating parent's own ambient mode being `auto`** that forces every dispatched
  subagent through the classifier — not a hook or rule failing to bypass it. **A second finding this
  surfaced, worth knowing before reaching for that lever:** every one of this repo's 13 agents
  already declares `permissionMode: acceptEdits` in its own frontmatter, and it has never once taken
  effect for controlling that agent's own top-level starting mode — the documented "which mode a
  session starts in" decision order (`--permission-mode` flag → `permissions.defaultMode` in a
  settings file → built-in default) has no step for a custom agent's own frontmatter at all; only
  `~/.claude/settings.json`'s (this repo's) explicit `"defaultMode": "auto"` pin decides it, which is
  also exactly what the `teco` session transcript in the note above independently confirmed. The
  frontmatter field is real and does matter, but only inside the dispatch-time inheritance rule
  quoted above — and since the delegating parent is always itself in `auto` today, that rule's
  `auto`-forces-`auto` branch fires every time, so the frontmatter never gets a turn. Switching
  `defaultMode` away from `auto` (globally, per-project, or per-launch via `--permission-mode`) is a
  documented, mechanistically sound way to close this gap for whatever session's mode is changed —
  `permission-default-mode.md` works through why it's nonetheless **not recommended** as a standing
  default at any persisted scope (the Bash-classifier coverage a delegating session and everything
  it dispatches would lose outweighs the write-confirmation friction being solved). **Caveat this
  entry should carry alongside the "Hooks — `PreToolUse` 'ask' enforcement gap" callout above:** that
  gap was reproduced only under `auto` mode; whether a hook's `"ask"` reliably enforces under
  `acceptEdits` specifically is untested, so don't assume `acceptEdits` both closes the `"allow"`
  gap *and* leaves the `"ask"` safety net intact just because switching modes wasn't the thing that
  broke it originally (`claude/docs/reviews/permission-default-mode.md`, Major finding 2).
- **Resolution/update, 2026-09-01 (`claude/docs/plans/bypass-permissions-subagent-gap.md`, Gen 4;
  `claude/docs/reviews/bypass-permissions-subagent-gap.md`, both passes):** a later session pinned
  `permissions.defaultMode: "bypassPermissions"` on this repo (2026-08-29, three commits,
  `6f719ae` final) specifically to escape the friction the entry above documents — on the reading
  that `bypassPermissions` "takes precedence and can't be overridden" onto a dispatched subagent
  (the same inheritance-rule quote above). **Fresh, cross-agent-type live evidence shows it doesn't
  work either:** three independently-dispatched subagent types (`architect`, `tdd-engineer`,
  `analyst`), all under a parent session independently confirmed (via its own transcript's
  `"type":"permission-mode"` records) to have stayed in literal `bypassPermissions` throughout,
  still produced real, human-latency-scale (`tool_use`→`tool_result` gaps 6.2s-462.2s, one outlier
  at 961s two Task-hops deep) confirmation prompts on ordinary, non-protected, in-remit `Write`/
  `Edit` calls — 8 of 10 non-protected calls, with **no scope-stickiness at all** in most runs (the
  same file re-prompted independently on every touch, not just the first). Root cause, read from
  two doc sections together (`code.claude.com/docs/en/sub-agents`, fetched 2026-09-01):
  1. **Non-teammate `Agent`/`Task` dispatches run as background subagents by default, and have
     since Claude Code v2.1.232** (`~/.claude/cache/changelog.md`, verbatim: "non-teammate agent
     spawns in interactive sessions now run in the background by default"; v2.1.251: "background
     subagents, the default, still show status only"). There is no caller-facing toggle on the
     `Agent`/`Task` tool itself to opt out — only the session-level env var
     `CLAUDE_CODE_DISABLE_BACKGROUND_TASKS=1`: *"Claude Code runs the subagent in the foreground,
     in every kind of session and whether or not fork mode is on"* (`/docs/en/sub-agents`
     § "Run subagents in foreground or background", quote re-verified 2026-09-08). **The env-vars reference now lists it** (row `CLAUDE_CODE_DISABLE_BACKGROUND_TASKS`, and a
     `CLAUDE_CODE_FORK_SUBAGENT` row; fetched 2026-11-07). The 2026-09-08 check found neither there,
     so an older reading of that page concluding "no such toggle" is stale.
  2. **The "Background Subagents" doc section describes *where* a needed prompt surfaces, not
     whether one is needed** ("Claude Code surfaces the prompt in your main session and names the
     subagent that is asking") — and sits immediately adjacent to the parent-mode-inheritance
     passage quoted above, with **no stated exception for the background-dispatch path**. Read
     together the two passages promise no interaction; the live evidence shows one exists anyway.
  3. **The gap is specific to file-editing tools, not permission/mode inheritance in general:**
     across all evidence gathered (three fresh transcripts plus a targeted live reproduction), **not
     one `Bash` call ever produced a confirmation gap** — the blanket `"Bash"` `permissions.allow`
     rule visibly reached every background-dispatched subagent, every time, including cases with
     genuinely long Bash runtimes (traced to real `pytest`/`git stash` execution, not a masked
     prompt) that could have been mistaken for a silent wait under the same timing-gap method. Only
     `Write`/`Edit` (and, by the `Edit(path)`-covers-`Write` semantics already established above,
     presumably `NotebookEdit`) fail to inherit the parent's mode under background dispatch. This is
     a materially more precise bug description than "delegated writes don't inherit bypass" — it's
     a **tool-class-specific** inheritance failure, not a blanket one.
  4. **The isolation lever (`CLAUDE_CODE_DISABLE_BACKGROUND_TASKS=1`) could not be live-tested from
     inside a running session or subagent** — it must be set before an interactive, TTY-attached
     process starts, and no tool available to a running Claude Code agent can mutate a live
     process's own env or retroactively apply the var. A nested headless (`-p`) test was run as the
     best available proxy, but headless mode's own subagent dispatch never entered the
     background-dispatch code path either way (`subagent_stats.started_in_background: 0` on every
     arm, lever-set and control alike) — so the test is genuinely inconclusive, not a clean result,
     and should not be cited as evidence the lever does or doesn't help. Left for a human-driven
     interactive test, or `pty`-based automation, to actually resolve.
  5. **A related, narrower headless-mode caveat surfaced while checking a different claim (whether a
     `PreToolUse` hook's `"ask"` decision is itself skipped under `bypassPermissions` — it is
     *not*; a live headless test found a hook-`ask`-guarded path still blocked pre-write under a live
     `bypassPermissions` pin): don't over-read a headless (`-p`) test's result as proof of what
     `bypassPermissions` itself does** — `-p` mode is separately documented
     (`code.claude.com/docs/en/headless`) to run with **no prompt surface by default** ("Manual"
     mode on every plan; `dontAsk` denies rather than prompts, precisely because there's no human to
     ask). An instant denial in a headless context is consistent both with "the mode genuinely
     enforces the hook" and with "`-p` denies any would-be-prompt regardless of mode" — the two
     aren't distinguishable from a headless data point alone. Same caveat class as point 4: headless
     dispatch is not a faithful proxy for the interactive/background-dispatch code path this whole
     entry is about.
  **Practical guidance:** `bypassPermissions` buys **nothing** over `auto` on the dimension it's
  usually adopted for (delegated-write friction under background dispatch — identical either way,
  per the evidence above) — this repo's `defaultMode` pin was reverted 2026-09-01
  (`.claude/settings.json`, back to unset, resolving to the global `auto` default) on exactly this
  finding. The three `permissions.allow`/`ask` rules the 2026-08-29 pin also added (`Bash`,
  `Edit(**)`, `mcp__cypher__query` allow; destructive-ops + `Edit(**/docs/BACKLOG.md)` ask) were
  kept — they narrow or add safety under `auto` too, independent of mode. If a future session is
  tempted to reach for `bypassPermissions`/`acceptEdits` again to solve delegated-write friction,
  re-read this entry first: the friction is a background-subagent-dispatch/file-edit-tool bug, not
  something any persisted `defaultMode` choice currently fixes.

- **A classifier denial is an *event*, not a *state* — and a settings `allow` rule does not prevent
  one.** Re-derived 2026-09-07 from this repo's own session transcript
  (`~/.claude/projects/<proj>/<session>.jsonl`, a top-level session under the user-scope
  `"defaultMode": "auto"` pin): `./scripts/seed_workflows.sh` was refused at `02:55:22`
  (*"Permission for this action was denied by the Claude Code auto mode classifier. Reason: Blocked
  by classifier"*) and the **identical command ran at `16:45:00` in the same session**, with no
  settings change in between; in that same `16:45` sequence `seed_salesperson.sh` was refused while
  its two siblings `seed_workflows.sh` and `seed_catalog.sh` both passed. Two consequences.
  **(1)** Never convert one denial into a documented standing blocker that the user and later
  sessions plan around — re-test once when circumstances genuinely change and report what actually
  happened; equally, never retry the same denied command in a loop until it passes, which works
  around the denial rather than complying with it. Escalate the specific still-denied command, not
  the class. **(2)** The tracked `.claude/settings.json` had carried a blanket `"Bash"` allow since
  `c994442` (2026-08-29, committed expressly to *"end per-command prompt whack-a-mole"*) — nine days
  before these refusals — so a **bare tool-name allow does not resolve a shell-script invocation** at
  the documented step (1) *"explicit settings allow/ask/deny rules resolve immediately"*. Same
  finding class as the delegated-`Edit(path)` refutation above: settings rules do not reach what the
  classifier decides.
- **Not established: that an *exact-command* allow rule is a materially stronger signal than a broad
  one.** Six exact-command rules — both the `./scripts/…` and `<component>/scripts/…` spellings,
  because a rule matching a literal command string misses when the agent invokes it from a different
  cwd — were added to `.claude/settings.local.json` at ~`16:53`, and `seed_salesperson.sh` ran at
  `16:53:45`. But the same command class had already flipped denied→allowed at `16:45` with **no**
  rule change, so that single post-hoc success is confounded by the non-determinism above. Treat the
  exact-rule lever as untested rather than as a working fix. **Corollary for anyone re-testing the
  `acceptEdits`-vs-`auto` question (above):** one denial/success pair cannot distinguish a mode
  change from classifier noise — such a test needs repetition, not one trial.
- **Settings files combine per *key*, never per file — and for a list key they union.** Verified
  2026-09-08 against `code.claude.com/docs/en/settings` § "Settings precedence" / "Lists merge
  instead of overriding" and `.../permissions` § "Manage permissions". Five levels, highest
  first: managed settings → `claude --settings` → `.claude/settings.local.json` → `.claude/
  settings.json` → `~/.claude/settings.json`. *"When the same key appears in more than one place,
  Claude Code uses the value from the highest level that sets it"* — a key a higher file **omits**
  falls through to the next one down, so removing a key (e.g. `permissions.defaultMode` from a
  project file) resolves to the next file that sets it, not to a built-in default. A **list** key
  such as `permissions.allow`/`ask`/`deny` is *combined* across files instead of one file's
  winning, so a local file adds entries without removing a shared file's; four model-list keys are
  the exceptions and take the whole value from one file (`fallbackModel`, `modelPicker`,
  `availableModels`, `modelSettings`). **The corollary that bites: merging is not winning.** Once
  the lists are unioned, rules are evaluated *"in order: deny, then ask, then allow. The first
  match in that order determines the outcome, and rule specificity doesn't change the order"* — so
  an `allow` you add in `settings.local.json` cannot beat an `ask` in the shared project file, no
  matter that your file has higher precedence. Rule-type order decides; file level decides only
  which value a **non-list** key takes.
- **Placement, which does hold independently of all that:** a personal permission grant belongs in
  `.claude/settings.local.json`, never in the tracked `.claude/settings.json`, which silently widens
  permissions for everyone using the repo. **Verify the ignore actually covers it** — in this repo
  `settings.local.json` is untracked only because the maintainer's *global* ignore file matches it
  (`git check-ignore -v` resolves to `~/.config/git/ignore`); the repo's own `.gitignore` has no
  entry, so a fresh clone elsewhere would leave it as an ordinary, committable untracked file.
- **For an unconditional, no-exceptions Bash policy, prefer a native `permissions.deny` rule over a
  `PreToolUse` hook — it sidesteps the Auto Mode "ask"-hook reliability gap above entirely, by
  design, not by luck.** Verified 2026-09-13 against `code.claude.com/docs/en/permissions`: "Bash
  rules match the whole command text, with `*` standing in for any text" (so `Bash(git commit*TOKEN*)`
  matches a token appearing anywhere later in the command, including inside a heredoc/command-
  substitution body — deny/ask rules are explicitly stated to apply "when any subcommand matches
  them, including a command nested inside a subshell [or] a command substitution"); and "Hook
  decisions don't bypass permission rules... a matching deny rule blocks the call" regardless of
  what any `PreToolUse` hook returns, "including deny rules set in managed settings" — i.e. a
  settings-level deny is evaluated ahead of both hooks and the auto-mode classifier, an
  independent, doc-confirmed mechanism from the hook layer the K-019-class gap above is about. Real
  usage: `graphmind-ai-lab`'s no-attribution-footer enforcement (`.claude/settings.json`:
  `Bash(git commit*claude.ai/code/session_*)` and two `gh pr` siblings) — chosen over a hook
  specifically because the policy has no legitimate exception, and a whole-command-text substring
  match denies any Bash call containing the trigger text, including a prose mention of it (e.g. a
  commit message that describes the rule itself) — the same accepted over-match tradeoff every
  `guard-*.sh` core already takes, not a new one. **Where this doesn't fit:** a policy that needs a
  human-reviewable exception path wants `"ask"` (subject to the reliability gap above) or a hook
  with a custom `permissionDecisionReason`, not `deny` — a settings deny has no override short of
  editing the settings file itself.

## Bash tool environment

- **The Bash tool's shell shadows some coreutils with wrapper functions that
  `exec` a different binary under a spoofed `ARGV0`** — observed for both `find`
  (wraps `bfs`: `type find` shows a function execing `${CLAUDE_CODE_EXECPATH}`
  with `ARGV0=bfs -S dfs -regextype findutils-default`) and `grep` (wraps
  `ugrep`: `ARGV0=ugrep "$_cc_bin" -G --ignore-files --hidden -I ...`). Both are
  Claude-Code-provided convenience wrappers, defined only in the interactive
  tool shell — **not** `export -f`'d, so a freshly spawned subprocess (`bash
  script.sh`, or `bash -c '...'`) does **not** inherit them and genuinely runs
  real GNU `find`/`grep`. Consequence: a bare `find`/`grep` typed directly at
  this shell's own prompt can behave differently from the same tool run by a
  script the shell invokes (`bfs`'s breadth-first traversal order vs. GNU
  `find`'s; `ugrep -G`'s basic-regex flavor vs. POSIX ERE `grep -E` — one
  boundary-heavy alternation pattern produced a different match verdict between
  the two). **`rg` is shadowed the same way** (observed 2026-09-08): `type rg` reports a function
  that `exec -a rg`s `${CLAUDE_CODE_EXECPATH:-$HOME/.local/bin/claude}`, falling back to `command
  rg` when that binary is missing. Its detection consequence differs from `find`/`grep`'s
  behavioural one — **`which rg` prints nothing and exits 1** while `rg …` works, so any check,
  script or plan done-condition that gates on `which <tool>` reports ripgrep as *not installed*
  here. `type rg` and `command -v rg` both see it; `which` is the one that can't. When
  auditing a script's own `find`/`grep`/`sed` logic by running
  it, exercise it **through the real invocation** (`bash script.sh`, the actual
  hook entry point) rather than trusting a bare command typed at this shell's
  prompt — the two are not guaranteed equivalent here. (Observed
  graphmind-ai-lab, 2026-07-26 and 2026-08-08.)

- **The real GNU `grep` is reachable inline at `/usr/bin/grep`, and the shim's `--ignore-files` is a
  property of *recursion*, not of the file.** The subprocess escape above (`bash script.sh`) is the
  heavy route and is easy to skip; the absolute path makes a paired GNU-vs-ugrep control a one-liner,
  which is the only reason such a control actually gets run. Use it whenever a count is going into a
  document as a reproducible claim — the human or CI re-running that command in a normal shell gets
  GNU grep 3.11 while you measured with ugrep 7.8.4. `which -a grep` prints only `/usr/bin/grep` and
  `/bin/grep`, never the function (the same detection gap recorded for `rg` above); `type -a grep` is
  what sees it. **What actually diverges is narrower than it looks:** `--ignore-files` applies
  `.gitignore` **during a directory walk only**, so a gitignored file *named explicitly* on the
  command line is searched by both binaries, while a recursive sweep that would reach it finds it
  under GNU and not under the shim. Measured 2026-09-09 in graphmind-ai-lab — named path,
  `grep -cF include-system-site-packages model-bench/.venv/pyvenv.cfg` → **1** under both; recursive
  from `model-bench/`, controlled for the shim's own flags, `/usr/bin/grep -rlFI --exclude-dir=.git`
  → **2** files against the shim's **0**. Not hidden-file suppression (`.venv` is hidden and the shim
  passes `--hidden`; a non-hidden `tests/__pycache__` is suppressed identically) and not the `-I`
  binary skip (`pyvenv.cfg` is ASCII): passing **`--no-ignore-files`** to the shim returns both files,
  which is the third escape route and the lightest of the three. That asymmetry is why two agents can
  test "does `.gitignore` apply here?" and get opposite answers with neither being careless.
  Divergence is nonetheless the exception — 18 grep-pinned residual commands from
  `docs/plans/small-model-benchmarking.md` re-run under both binaries agreed on every one
  (2026-09-08) — but agreement has to be measured, not assumed.

- **`grep -qv` exit codes diverge between the shim and GNU grep, and `pkill -f <pattern>` kills the
  tool's own shell.** Measured 2026-11-06 (ugrep 7.8.4 vs GNU grep 3.11): `printf '' | grep -qv x`
  → shim **0**, GNU **1**; `printf 'a\nb\n' | grep -qv a` → shim **1**, GNU **0**; the single-line
  case `printf 'a\n' | grep -qv x` agreed (0, 0). Test a script's `grep -qv` logic with
  `/usr/bin/grep` or `bash script.sh`. Separately, `pkill -f "<pattern>"` inside a Bash tool call
  matches the call's own shell when the pattern appears on its command line: a probe doing it exited
  144 and terminated the whole call. Match by pid, or build the pattern so it is not literally
  in the command line (e.g. `[p]attern`; this workaround was not tested).

- **The shim's `ugrep -G` rejects a bounded-context `grep -o` pattern outright — use `grep -in` +
  `sed -n` on the returned line numbers instead.** `grep -o '.\{0,90\}PATTERN.\{0,90\}'` (the
  common trick for a cheap surrounding-context extract) errors under the shim with `ugrep: error:
  error at position N ... exceeds complexity limits` — reproduced verbatim, 2026-09-10 — rather
  than falling back to GNU behavior or truncating. It is not equivalent to the real-`grep` escape
  routes above (`/usr/bin/grep`, `bash script.sh`, `--no-ignore-files`): those dodge the
  `.gitignore`/recursion divergence, not this parser limit, which is a property of the pattern
  itself. Get bounded context the two-step way instead: `grep -in PATTERN file` for the line
  numbers, then `sed -n '<n>p'` (or a small range) on each — no shim-specific flag needed.
- **A Bash tool result over roughly 30 KB is diverted to a persisted tool-results file rather than
  returned inline** — the call still succeeds, but the response is a path plus a short preview, not
  the content. Large `sed`/`cat` ranges hit this the same way a genuinely huge single command does;
  page with targeted, narrower reads (a smaller line range, or `grep`'s own `-A`/`-B`) rather than
  re-running the same broad command expecting inline output.
- **A single line in a markdown document can be tens of kilobytes, and every line-oriented tool
  degrades to useless on it.** `docs/plans/salesperson-ui.md`'s §5.1 step table stores each step as
  one line up to **~35 KB**: `grep -n` prints the whole row (an 85 KB result that had to be persisted
  to disk before it could be read), `sed -n <N>p` floods the context the same way, and `Read` bills
  tens of thousands of tokens for one line. Extract the row to the scratchpad (`awk 'NR==<n>'`), read
  it with `fold -s -w 110` (~400 wrapped lines for that 34,838-byte row, 2026-09-09), and edit it
  with an **exact-substring replace** — `Edit`, or python — never a line-based `sed`. Detect the
  shape before measuring or editing any generated or table-heavy document:
  `awk '{print length}' <file> | sort -rn | head -1`.

- **The scratchpad directory is keyed by the *parent* session, so every subagent that session spawns
  shares one directory — same-named files silently clobber each other.** The path handed to a
  subagent is `/tmp/claude-<uid>/<slugified-cwd>/<session-id>/scratchpad`, and
  `$CLAUDE_CODE_SESSION_ID` inside a subagent's Bash env resolves to the **parent's** id, not the
  subagent's own — so two delegates of one session are handed byte-identical scratchpad paths.
  Observed both ways in graphmind-ai-lab: a review session's mutation driver was overwritten
  mid-pass by a concurrently-running second delegate's file of the same name and silently ran *that*
  list, forcing every finding to be re-verified in a `git archive` sandbox
  (`docs/reviews/small-model-benchmarking-impl.md` Appendix C.5, 2026-09-03); and on 2026-09-07 a
  fresh delegate found the *previous* delegate's working files still sitting in "its" scratchpad
  from twenty minutes earlier. The hazard is therefore not limited to parallel dispatch — sequential
  reuse leaves stale files a later run can mistake for its own. Namespace every scratch filename per
  agent/run, or work in a `mktemp -d` sandbox; a briefing that dispatches two agents expecting to
  write scratch files should say so.

- **A lost subagent `agentId` is recoverable from disk — but the canonical store is under
  `~/.claude/projects/`, not the `tasks/` view beside the scratchpad.** The harness writes one JSONL
  transcript per subagent at
  `~/.claude/projects/<slugified-cwd>/<session-id>/subagents/agent-<agentId>.jsonl`, with a sibling
  **`agent-<agentId>.meta.json`** — `{agentType, description, toolUseId, spawnDepth, requestShape,
  requestNonInteractive, model}`. That meta file is the identification surface: *which agent, what
  task, which model* is one structured read, no grepping the brief. The `.jsonl` answers the
  resume-vs-fresh cost question before you spend it — `grep -o '"usage":{[^}]*}' … | tail` and
  `grep -c '"type":"tool_use"'`. All of it survives a context compaction, which the coordinator's own
  memory of the id does not.
  **Do not enumerate `/tmp/claude-<uid>/<slugified-cwd>/<session-id>/tasks/` instead — it is a
  partial, mixed-content convenience view.** Measured 2026-09-09 in graphmind-ai-lab, one
  coordinator session: **45** canonical transcripts against **24** `tasks/` entries — **17**
  symlinks into `subagents/`, plus **7** plain files that are not subagents at all but the session's
  own persisted `Bash` tool-result outputs (`b13156s17.output` and the like). Coverage is 17 of 45 —
  **28** canonical ids have no `tasks/` entry — and the plain tool-result files are transient
  besides. **The trap that actually bites, though, is the glob.** `…/*/tasks/*.output` spans **every
  session directory under the project slug**, silently aggregating other sessions' work into what
  reads as a per-session count: it returned **78** here (24 + 12 + 1 + 41) across the **four**
  session directories holding any output — of **ten** that exist, and **six** that carry a `tasks/`
  subdirectory at all — and it had returned **66** six hours earlier, growing as a concurrent
  session kept dispatching. Three different denominators, 10 / 6 / 4, and the obvious sanity check
  `ls -d …/*/tasks | wc -l` returns the **middle** one, which is exactly what makes a wrong
  per-session figure look checked. Spot-checking two known ids cannot detect any of this — both will
  usually resolve.
  **Re-measured 2026-09-10 (CLI 2.1.267), and the 2026-09-09 reading above still holds in shape:**
  **10** session directories exist under `/tmp/claude-<uid>/<slugified-cwd>/`, **6** carry a
  `tasks/` subdirectory, and **107** `*.output` files sit across them — a count that moves while you
  read it, because this session's own tool-results are landing there as they are written. Coverage
  is still the reason to prefer `subagents/`, and it reproduces: this session's `tasks/` holds
  **19** symlinks against **47** canonical transcripts (40%), against the 17-of-45 measured a day
  earlier. **A second location now exists and does not replace this one:**
  `~/.claude/projects/<slug>/<session>/tool-results/<id>.txt` (41 such directories) receives the same
  persisted `Bash` tool-results as `tasks/<id>.output` — a **dual write, not a move**: `bi680mzav`
  was written to both, byte-identical at 55,495 bytes, 11 ms apart, and 9 of this session's 10 plain
  `tasks/` files have a twin (the tenth was written in the preceding minute). Both locations are
  live. `tasks/` is a partial, mixed view — never an absent one.
  Three bounds worth stating: a prompt claiming *"you have no agent-enumeration tool"* is true of
  **tools** and false of the filesystem; the directory is keyed by the **parent** session, so this
  works from the coordinator and not from a sibling session; and an `agentId` still only *resolves*
  for `SendMessage` inside the session that spawned it (above) — what this recovers is the id, not a
  dead session's ability to use it.

- **Reading token use and context out of subagent transcripts — what the entries carry and how to
  count** (measured 2026-11-07, CLI 2.1.319, a Python scan of 464 `subagents/agent-*.jsonl` in
  graphmind-ai-lab). Each `assistant` entry has `message.model` (the resolved id: `claude-opus-5-5`,
  `claude-sonnet-5-5`, `claude-haiku-5-5` or `<synthetic>` here, so pin a labeller or cost model by
  this, not by a tier alias), `message.id` and `message.usage`. **One API message is written as
  several entries sharing a `message.id`** (18,364 of 23,877 ids here), and the repeated `usage` is
  *usually* but not always identical: **120** ids differed (e.g. `output_tokens` 3 on the first
  entry, 2087 on the last). **Dedupe by `message.id` and take the LAST entry's `usage`**: summing
  every entry over-counts hugely, and taking the first undercounts output tokens (25,230,582 vs
  25,550,184 over all ids here, about 1.3%). `message.model == "<synthetic>"` entries are
  harness-generated: all 20 in these subagent files carried `error: rate_limit` and a "You've hit
  your session/5-hour/weekly limit" text (a `authentication_failed` or error-less synthetic entry
  reported for main-session transcripts was not looked for). The first `user` entry is the parent's
  spawn prompt; `attachment` entries carry the injected `instructions` files and `session_context`;
  `api-request` entries carry `params.thinking` and `params.output_config.effort`; `.meta.json`
  carries `agentType`.
- **A subagent's frontmatter `mcpServers` reach every agent it spawns; its frontmatter hooks do not.**
  Observed live 2026-12-28, Claude Code 2.1.358: a `teco` spawned by a plain session had its own
  pool and graph calls denied by its `PreToolUse` hook, while its delegates (spawn depth 2) had both
  tools and reached the servers. Probes of the same day also gave delegates of every type, `fork` and
  forked skills included, the server without the hook. So a guard on a server a subagent brings cannot
  rely on being registered on it alone: also deny `Agent|Task|Skill` there (a separate entry: a matcher
  of plain names is an exact list, a regex one matches unanchored). Input of a subagent's call carries
  `agent_id` and its own `agent_type`; a main session's carries no `agent_id`. Sources:
  `claude/docs/test-reports/team-engagement-in-other-repos-report.md` (D1),
  `claude/docs/plans/team-engagement-in-other-repos2.md` §3.
- **A custom main agent's frontmatter hooks also fire for its subagents' tool calls, and a subagent
  receives MCP server instructions for servers whose tools it does not have** (read from one
  transcript, 2026-11-07; not re-run live). In an `architect` subagent run under `claude --agent
  teco`, six tool uses (Write/Edit) each carry **two** `hook_success` attachments with one
  `toolUseID`: the architect's own `guard-plan-doc-writes.sh` and teco's `guard-repo-writes.sh`. The
  hook docs' wording that frontmatter hooks apply "only while that subagent is active" does not
  describe the main-agent case (docs not re-read this run). The same transcript has one
  `mcp_instructions_delta` attachment adding `claude-artifacts`, `claude.ai Claude Docs` and
  `cypher`; the architect's `tools:` allowlist has `mcp__cypher__query` and the falkor-chat tools,
  so `claude-artifacts` and `claude.ai Claude Docs` are servers it has no tool for. `hook_success`
  records that the hook **ran**, not that its decision was enforced (see the Auto Mode `ask` notes
  above). Design guard hooks for stacking, and do not treat an allowlist as hiding a server's
  instructions from a delegate.
- **Transcript shape a reader must not assume: duplicate `tool_use`s, `async_launched` spawns, the
  terminal entry, resumed legs** (Python scan 2026-11-07, CLI 2.1.319 reading this repo's 29
  main-session and 466 `subagents/agent-*.jsonl` files; the version mix is wider, 2.1.300-2.1.319 per
  the source entries). (1) Almost every assistant `tool_use` is also replayed with the same `id` in
  `api-request-blob` entries (per-id check over the 29 main files: 4,924 assistant ids, 4,932 blob
  blocks of 4,920 distinct ids, so 12 duplicate blocks; 4 assistant ids absent from every blob, all in
  one file; 0 blob ids absent from the assistant entries), so count from `type: "assistant"`
  entries or dedupe by id. (2) All 464
  `Agent` tool_results in the main sessions have `toolUseResult.status: "async_launched"`, including
  the 380 whose `tool_use` input has no `run_in_background` key (84 have it), so "a tool_result
  exists" does not mean the subagent finished; `.meta.json` `finished: true` does (430 of 466 files,
  absent otherwise). The docs name `CLAUDE_CODE_FORK_SUBAGENT=0` as a way to get foreground spawns;
  the interactive probe (`docs/test-reports/typed-decision-models-harness-probe-report.md` §4.2/§4.3,
  not re-run by me) saw it stay background and only `CLAUDE_CODE_DISABLE_BACKGROUND_TASKS=1` block.
  (3) 462 of 466 subagent files contain a `SubagentHandback` `tool_use` although no `claude/*/*.md`
  definition lists it in `tools:`; the last conversation entry is a `tool_result` in 456 and an
  `end_turn` reply in 4 (the other 6 are neither: 5 non-`tool_result` user entries, 1 `tool_use`). That is this host's shape (an SDK-hosted coordinating session, per
  `docs/plans/typed-decision-models6.md` line 62); the same report's F3 records interactive runs
  ending `END_TURN` with no hand-back, so hard-code neither terminal shape. (4) A `SendMessage` leg
  is a `user` entry with `origin.kind == "coordinator"` ("The coordinator sent a message while you
  were working:"): 280 of 466 files hold at least one, 274 of them after an earlier
  `SubagentHandback`, so a resumed subagent appends to the same file and one file can hold several
  units' passes; split per leg before attributing tokens. Summed usage (last entry per `message.id`)
  is a processed total, not a context size: the median of sum over the last message's context is 40.8
  in files with a leg and 19.1 in those without; for `agent-a24f61274678bd8b3` it is 14.15M against
  258k. Nested spawns' `.meta.json` carry `parentAgentId` (2 files, both `spawnDepth` 2).
- **A user-level settings file can switch off a project's hook guard and change an unattended `-p`
  run** (settings reference fetched 2026-11-07; 248 index rows). `disableAllHooks` has scope "Any
  file": set outside managed settings it turns hooks off, so `~/.claude/settings.json` disables a
  project `PreToolUse` guard. `autoContinueAtUsageLimit` defaults to `true` and is read only from
  user, `--settings` and managed settings (a project file can only turn it off).
  `switchModelsOnFlag` unset means a safety-flagged request is re-run on a fallback model; `false`
  ends it as an error under `-p`. A named deny-list of dangerous keys fails open at this key count;
  design the unattended run to pin what it needs (`docs/plans/typed-decision-models6.md` lines 38-46,
  111-128).
- **The Read tool caps one read at 25,000 tokens, and what happens past the cap depends on whether
  `offset`/`limit` is passed** (2.1.319, 2026-11-07, re-run in both forms). **With** `offset`/`limit`:
  `Read(offset=1, limit=10)` of ten ~7,260-char JSON lines (Portuguese-like text with `\n` and `\"`
  escapes) answered `File content (50211 tokens) exceeds maximum allowed tokens (25000)` and returned
  nothing; `limit=1` on a 233,928-char one-line file was refused the same way (161,817 tokens).
  **Without** them: a plain `Read` of that same one-line file (under the 256 KB size limit) returned a
  **partial view**, the first 30,719 of 233,928 characters, with a notice that it "has very long
  lines and cannot be paginated by line". It is not an error, so a reader that does not see the notice
  reasons from a prefix; a file over 256 KB is refused on size first. For escape-heavy text this ran
  at about 1.5 chars/token for the paged case; the ratio varies with the text, so no safe character
  budget is stated. Search with `Grep`, or split a one-line dump into lines before reading.
- **`subagents/agent-<agentId>.jsonl`'s mtime is the cheap live-vs-dead discriminator for a
  dispatched subagent — an empty `git status` is not one.** Where the delegated procedure verifies a
  whole batch before writing anything, a long stretch with nothing on disk is its normal mid-run
  shape, not evidence that it died. Stat the transcript instead: a recent mtime, and a size that
  grows between two reads, means it is working; a stale mtime plus an empty worktree means it died
  before promoting anything. It is addressed by the `agentId` already recorded at dispatch, so the
  check costs one `stat` and needs no enumeration. Measured 2026-09-10 with three of one
  coordinator session's units side by side: the live one read **715,557 bytes at an mtime 1 second
  old**, against **8** and **31** minutes stale for the two that had finished. Check it before
  recording any unit as failed. Stat the canonical `subagents/` path above rather than the `tasks/`
  view — both exist, but only the canonical one is complete, and a `tasks/` miss means *not
  symlinked here*, never *dead*.

- **The repo working tree is shared the same way, and a concurrent session can silently revert an
  `Edit` you already confirmed landed — not only at commit time.** Observed once, graphmind-ai-lab
  2026-08-25: an agent editing `falkor-chat/server/falkorchat/repository.py` (a file carrying
  disclosed uncommitted changes from another in-flight session) confirmed a docstring correction
  applied via `Read`, and a later `grep` for the same string found the **pre-fix** wording back on
  disk, with no `Edit` of its own touching that line in between — while a substantive change to the
  same file survived. Mechanism inferred, not proven: the other session writing a whole-file buffer
  it had read before your edit, which would make the loss per-line and a partially-reverted file
  normal rather than exceptional. Same class as the `git add`/`git commit` index race documented in
  `claude/AGENTS.md`, one layer earlier — that race is on the index, this one on the file bytes, and
  neither is avoided by working on disjoint paths. **Re-grep every edit you are relying on
  immediately before reporting the work done**, and treat a disclosed concurrent session as a reason
  to verify, not merely to be careful.

- **A backgrounded Bash command whose stdout is piped through `tail`/`head` writes NOTHING to its task
  output file until the whole pipeline exits — the run looks hung, and `flush=True` does not help**
  (verified 2026-09-08 in graphmind-ai-lab, paired control). `tail -n N` cannot emit its first byte
  before EOF, since it does not know which lines are the last N; `head -n N` blocks the same way
  whenever the producer emits fewer than N lines. Measured on one 60 s script printing a flushed line
  every 5 s, launched three times with `run_in_background: true`: piped through `tail -20`, the task
  output file was **0 bytes at ~30 s** and held all 12 lines only after exit; the identical script
  with **no pipe** had **7 lines in its task output file at ~35 s**, streaming. So the task output
  file streams fine — the pipe is the buffer. Redirect to a file with `>` and `cat` it, or drop the
  pipe and let the tool's own file collect the output; reserve `| tail` for a command you are willing
  to see nothing from until it finishes. This matters most for exactly the runs you would background:
  a multi-minute mutation or test campaign monitored from another session, where "0 bytes" is
  indistinguishable from a stall.

- **A command manually backgrounded inside a Bash call (`cmd &`) is not the same as the tool's own
  `run_in_background` parameter, and the difference bites twice.** (1) A compound command ending in
  `&` can still stall the Bash tool call for its full timeout even after the backgrounded process
  itself has already exited — the tool is waiting on the *shell*, not the child process, so a
  crashed-in-1s server can still eat the full 120s. (2) After a `cd X && ... &` call is reported as
  auto-backgrounded, the **next foreground Bash call's cwd does not stay at `X`** — it reverts to
  whatever it was before that call, not to inside the backgrounded command's `cd`. Prefer the Bash
  tool's own `run_in_background: true` (one command per call) over hand-rolled `&`/`nohup` for
  launching a long-running local process — it avoids both the stall and the cwd surprise, and gives
  a clean task-id/notification instead. (Observed graphmind-ai-lab, 2026-08-11, launching/killing a
  throwaway `uvicorn` instance for black-box QA.)

## MCP

> **Verified: 2026-07-25** against `code.claude.com/docs/en/mcp` (full page).
> Where the doc gates a behaviour on a release, the version is kept — these are
> the facts most likely to move.

### Scopes, precedence, and the approval gate

Three scopes, precedence **local → project → user** (then plugin servers, then
claude.ai connectors). When the same server name exists in two scopes the
**higher-precedence entry is used whole — fields are not merged**.

| Scope | Stored in | Reach |
|---|---|---|
| `local` (default for `claude mcp add`) | `~/.claude.json`, under `projects.<abs-path>.mcpServers` | you, this project — **untracked** |
| `project` | **`.mcp.json` at the repo root** | the team, version-controlled |
| `user` | `~/.claude.json` | you, every project |

- **Project-scoped servers require a one-time interactive approval.** Reset the
  answers with `claude mcp reset-project-choices`.
- `.claude/settings.json` → `enabledMcpjsonServers: ["<name>"]` pre-approves by
  name (`enableAllProjectMcpServers` for all) — **but both are ignored in an
  untrusted workspace** (v2.1.196+): a freshly cloned repo cannot approve its own
  servers and they stay at `⏸ Pending approval`. **Consequence: a headless
  `claude -p` run in an un-approved workspace silently has no server at all** —
  and the failure looks like "the agent ignored the tool", not like a config error.
- Don't confuse the two key pairs: `disabledMcpServers` / `enabledMcpServers`
  (in `~/.claude.json`, per project — the `/mcp` panel's on/off toggle) vs
  `enabledMcpjsonServers` / `disabledMcpjsonServers` (in settings — `.mcp.json`
  *approval*).
- **`.mcp.json` *discovery* walks up to the git root and is cwd-independent,
  but project-scope *approval* is keyed to the session's cwd** — a session
  started inside a subdirectory can see a server that a root-started session
  already approved as still `⏸ Pending approval`. `~/.claude.json`'s
  `projects` map holds one entry per absolute path a session has actually been
  launched from (with its own `hasTrustDialogAccepted`); a subdirectory that
  has never itself been a launch cwd has no entry, so the repo root's
  `enabledMcpjsonServers` pre-approval doesn't reach it even though the same
  `.mcp.json` is discovered and in effect there. Consequence: one extra
  interactive approval per subdirectory a session happens to start in — this
  is approval *scoping*, distinct from the discovery mechanism (walk-up to the
  git root), which is cwd-independent on its own terms. Separately,
  `${CLAUDE_PROJECT_DIR}` path expansion inside a `.mcp.json` entry is also
  cwd-independent, but via the unrelated server-launch-env-var mechanism
  described below — two parallel cwd-independent facts, not one shared cause.
  Observed graphmind-ai-lab,
  2026-07-25 (`claude/devops/kaizen/inbox.md`, C-319): with `.mcp.json` +
  `"enabledMcpjsonServers": ["cypher"]` at the repo root, `claude mcp list` from
  the repo root reported `cypher: … ✔ Connected`; the identical command run from
  the `falkor-chat/` subdirectory reported `⏸ Pending approval (run \`claude\`
  to approve)` — the server was still *discovered* there (walk-up to the git
  root worked), confirming this is approval scoping and not a discovery
  failure. `~/.claude.json`'s `projects` map carried exactly one entry for
  this repo (the root) and none for the subdirectory.
- **There is no per-server tool filter.** You can disable a whole server; you
  cannot subset the tools a server advertises. A permission `deny` rule blocks a
  *call*, but the tool still occupies the model's tool list — so "buy the server
  and hide the tools we don't want" is not available. Verified twice (2026-07-24
  analyst, 2026-07-25 cobb): nothing in the docs offers it.

### `.mcp.json` shape and variable expansion

```json
{
  "mcpServers": {
    "<name>": {
      "command": "…", "args": ["…"], "env": { "K": "V" },
      "timeout": 60000, "alwaysLoad": false
    }
  }
}
```

Remote servers use `type` (`http` | `sse` | `ws`) + `url` + `headers` /
`headersHelper` instead of `command`/`args`. `headersHelper` is a shell command that prints a JSON
object of headers; it gets `CLAUDE_CODE_MCP_SERVER_URL` and runs before **each** connection attempt.
Claude Code waits 10 s for it and then goes on **without ending it**, so a helper must end itself. A
helper that waits for the server's health and prints `{}` stretches the connect window from ~7 s to
~23 s (observed 2026-12-24, 2.1.358; worked example `claude/scripts/wait-for-mcp-server.sh`).

- **The only expansion syntax is `${VAR}` and `${VAR:-default}`** — a bare
  `$VAR` is passed through untouched. Expansion applies in `command`, `args`,
  `env`, `url` and `headers`.
- If a `${VAR}` is unset and has no default, the config **still loads**: the
  server is flagged with a missing-variable warning in `claude mcp list` and the
  literal `${VAR}` text is used — i.e. it fails at connect time, not at parse time.

### `CLAUDE_PROJECT_DIR` — set in the *server's* env, not Claude Code's

Claude Code sets `CLAUDE_PROJECT_DIR` **in the spawned server's environment** (the
stable project root; unchanged by mid-session `--add-dir`). It is **not** set in
Claude Code's own config-expansion environment, so `${CLAUDE_PROJECT_DIR}` inside
a project- or local-scoped entry needs a default (`${CLAUDE_PROJECT_DIR:-.}`) —
and that default silently resolves to **cwd**, breaking any session started in a
subdirectory. (Plugin-provided MCP configs are the exception: `${CLAUDE_PROJECT_DIR}`
substitutes directly there.)

**The idiom that works** for a repo-relative stdio launcher with no absolute path
in a tracked file — expand it in the *shell*, from the server env:

```json
{ "command": "bash", "args": ["-c", "exec \"$CLAUDE_PROJECT_DIR/path/to/run.sh\""] }
```

A server can also read it directly (`os.environ["CLAUDE_PROJECT_DIR"]`). A server
that needs the user's *granted* directories should implement MCP `roots/list`
instead — Claude Code answers with the launch dir plus every `--add-dir`
directory, and sends `notifications/roots/list_changed` when that set changes
(v2.1.203+).

### Tool naming

`mcp__<server>__<tool>` — e.g. `mcp__cypher__query`. Plugin-bundled servers take the
longer form `mcp__plugin_<plugin>_<server>__<tool>` (any character outside
`A-Za-z0-9_-` becomes `_`), and a hook matcher written against the bare server key
**never fires** for one.

That exact string is what goes in: **permission rules**, a **skill's
`allowed-tools`**, a **subagent's `tools:` field**, and **hook matchers**. MCP
prompts surface as slash commands: `/mcp__<server>__<prompt>`.

### Timeouts

- `MCP_TIMEOUT` (env) — server **startup** timeout.
- Per-server **`"timeout"`** in `.mcp.json`, in ms — a **hard wall-clock cap per
  tool call**, overriding `MCP_TOOL_TIMEOUT` for that server. Progress
  notifications do not extend it. **Values below 1000 are ignored** and fall
  through to `MCP_TOOL_TIMEOUT`, whose default is ≈28 hours — so "no timeout set"
  effectively means "no timeout". Set it.
- Idle timeout (v2.1.187+): a call that sends nothing for the idle window aborts.
  Default **30 min for stdio**, 5 min for HTTP/SSE/ws; `CLAUDE_CODE_MCP_TOOL_IDLE_TIMEOUT`
  (ms, `0` disables). A per-server `timeout ≥ 1000` acts as a floor on it (v2.1.203+).
- A main-conversation call running past **2 minutes moves to a background task**
  (v2.1.212+); the per-call limits still apply.

### Tool search is ON by default — and it changes what a cold session sees

- **MCP tool definitions are deferred, not loaded upfront.** Only **tool names and
  server instructions** load at session start; Claude calls a `ToolSearch` tool to
  pull in the schema when a task needs it. Expect a `ToolSearch` event in a
  transcript that uses an MCP tool — an assertion of "exactly one tool call" must
  account for it.
- **Server `instructions` are the routing signal under tool search.** They are what
  tells Claude when to go looking for your tools (the same role a skill's
  `description` plays). With the Python SDK: `FastMCP(name=…, instructions=…)`.
  **Claude Code truncates tool descriptions and server instructions at 2 KB each**
  — put the decisive words first.
- `"alwaysLoad": true` on a server entry (v2.1.121+, all server types) loads *all*
  its tools at session start regardless of `ENABLE_TOOL_SEARCH`. Worth it only for
  a small tool set needed most turns — each upfront tool costs context, and
  `alwaysLoad` **also blocks startup until that server connects** (capped at the
  5 s connect timeout). A server can mark a single tool instead with
  `_meta: {"anthropic/alwaysLoad": true}` in its `tools/list` entry.
- Off-switches / fallbacks: `ENABLE_TOOL_SEARCH=false` (off), `=auto`
  (threshold-based: load upfront while under 10% of the context window, defer the
  rest); `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS` forces it off and
  `ENABLE_TOOL_SEARCH` cannot override that. Needs a model supporting
  `tool_reference` blocks (Sonnet 4.5 / Haiku 4.5 / Opus 4.5 and later) and is
  disabled by default on Google Cloud's Agent Platform and behind a non-first-party
  `ANTHROPIC_BASE_URL`. Without tool search, Claude Code uses `WaitForMcpServers`
  and (on Bedrock / Agent Platform / Foundry) does **not** report failed server
  connections to Claude.

### Output limits — the trap when a tool returns a big table

- Claude Code **warns above 10,000 tokens** of MCP tool output (threshold fixed)
  and **caps at 25,000 tokens** by default (`MAX_MCP_OUTPUT_TOKENS`).
- **Above the threshold the result is persisted to disk and replaced by a file
  reference in the conversation.** So a server that appends its own "truncated: …"
  notice as the *last* line can lose exactly that line in exactly the run where it
  matters. Design for it: put the notice first as well, or keep payloads under the
  threshold.
- Per-tool escape: `_meta["anthropic/maxResultSizeChars"]` in the tool's
  `tools/list` entry raises *that tool's* threshold, **ceiling 500,000 chars**,
  independent of `MAX_MCP_OUTPUT_TOKENS` (text content only — image content stays
  bound by the token limit).
- **FastMCP (Python `mcp` SDK) emits an `outputSchema` — and duplicates the whole
  payload as `structuredContent` — even for a plain `-> str` tool, unless you opt
  out.** Verified against `mcp` 1.28.1: `@mcp.tool()` on a `def f(...) -> str`
  produces `outputSchema: {"properties": {"result": {"type": "string"}}, ...}` in
  `tools/list`, and a text-returning tool ships its text twice (`content` +
  `structuredContent`) — doubling the token cost for any tool designed around a
  character budget. `@mcp.tool(structured_output=False)` suppresses it
  (`outputSchema: None`); the `structured_output: bool | None = None` parameter is
  on `FastMCP.tool` in this version. Check for it whenever a plan or review
  assumes a `str`-returning tool ships unstructured text only.
- **FastMCP has no per-tool exception isolation.** `Tool.run` (`mcp.server.fastmcp.tools.base`)
  wraps any exception the tool function raises in a generic `except Exception` and re-raises it as
  `ToolError` — so a per-item `try/except` inside a bulk-operation tool must itself catch *every*
  failure mode the item can raise (plain `KeyError`/`TypeError` from malformed input included, not
  just the tool's own domain exception type), or one bad item aborts the whole call instead of
  producing that item's own error receipt. Verified by reading `Tool.run`/`tools/tool_manager.py`
  source directly (2026-08-25).

### Lifecycle

- **A newly-wired `.mcp.json` server materializes only at the *next* session
  start — not live, within the session that wrote/approved it.** `claude mcp
  list` can report a server `✔ Connected` while the current session still has
  no matching tool, because Claude Code reads `.mcp.json` once, at startup.
  Treat a dependent unit's done-condition as *"first act of the next
  session"*, not a same-session resumable action. Subagents inherit MCP tools
  from the parent session's state, so this gates every delegate's access too.
  Verified 2026-07-25 (graphmind-ai-lab, cpg-query-access delivery: the
  delivering session wrote `.mcp.json` and had `claude mcp list` show
  Connected, but no `mcp__cypher__query` tool existed in that session; the
  following session started with the server's `instructions` in the system
  prompt and the tool present, no user action needed).
- **Stdio servers are local processes and are NOT auto-reconnected** if they die
  mid-session. HTTP/SSE reconnect with exponential backoff (five attempts), and
  retry a failed initial connection three times on transient errors. Recovery for
  stdio is `/mcp` → reconnect, or a new session — so an stdio server must be
  crash-proof and must never write to stdout (the transport owns it).
- `list_changed` notifications refresh a server's tools/prompts/resources without a
  reconnect; a failed refresh keeps the previously discovered set (v2.1.214+).
- **MCP connection at launch does not wait for `SessionStart` hooks — a hook cannot
  "start the server first".** Live-verified 2026-10-14, Claude Code 2.1.300
  (graphmind-ai-lab, cobb K-054, `--debug-file` timelines): the HTTP server's first
  connect fires in parallel with the hook (a 10s-sleeping `SessionStart` hook did not
  delay it at all), then retries `ECONNREFUSED` exactly 3 times at 1s/2s/4s backoff
  (`Transient ECONNREFUSED on initial connect — retry n/3`) — a ~7s window — and then
  never again, also not on a tool call: `/mcp` shows `✘ failed` until the user picks **Reconnect** or
  types `/mcp reconnect <name>`; no tool lets the model reconnect. A `headersHelper` can stretch the window (above). A server the hook launches *detached* that is healthy
  inside those ~7s connects unaided (observed: ~3.5s start, connected on retry 2).
  Under `-p`, the stream-json `init` event reported `failed` even when a synchronous
  hook had waited until the server was healthy. Docs only state that launch-time
  `SessionStart` runs before MCP servers are *available to hooks* (its `mcp_tool`
  hooks are skipped) — `code.claude.com/docs/en/hooks`.
- **A containerized stdio MCP server is itself a running container for the whole
  session** — its process owns the session's pipe for the session's lifetime. A
  verification/orphan-check step written as "`docker ps -a --filter
  label=<server>` must be empty" is therefore unsatisfiable **the moment it runs
  from inside an open session**: the current session's own labelled container is
  legitimately `Up` at that point, and a follow-on "stop/remove the survivor"
  instruction would kill the live server the check had just been run against
  (with no auto-reconnect for stdio — see above, so recovery costs a session
  restart). Write such a check as **liveness-aware**: expect exactly one `Up`
  container per currently-open session and zero `Exited` ones, and only assert
  "empty" with all sessions using that server closed. (Observed
  graphmind-ai-lab, 2026-07-26, reviewing a `cypher` MCP server containerization
  design whose own author had measured the check with no session open.)

### How MCP meets subagents and skills

- **A subagent's `tools:` is an allowlist, and MCP tools are subject to it.** An
  agent that declares `tools:` sees **no** MCP tool that isn't named there — the
  single easiest way to ship an MCP feature that is silently inert for some agents.
  Agents that omit `tools:` inherit everything.
- Subagent frontmatter also accepts `mcpServers`, but it is **ignored for teammates** and **for
  plugin subagents** — don't rely on it to scope a server to particular agents. Under `claude
  --agent <name>` it works in every project and wins over a server of the same name in `.mcp.json`; a
  Task-dispatched delegate uses its parent's connection (observed 2026-12-24, 2.1.358).
- A skill's `allowed-tools` **pre-approves** the listed tools for the turn that
  invokes the skill; it does not gate them, and it does not grant a tool the
  session doesn't have. Naming an MCP tool there is also harmless in other
  harnesses that read `SKILL.md` (they ignore unknown frontmatter — see
  `opencode.md`), which is what makes the field portable.
- **MCP wiring itself does not port.** `.mcp.json` is Claude Code's; OpenCode and
  Kiro configure servers in their own files (see `opencode.md` § MCP servers and
  `kiro.md`). A `SKILL.md` shared across harnesses that *depends* on an MCP tool
  must keep a non-MCP fallback path documented, or it is broken everywhere else.

## Agent SDK

- Packages: `claude_agent_sdk` (Python) / `@anthropic-ai/sdk` (TS) — for building
  programmatic agents.
- Key options: `settingSources` / `setting_sources` (which settings files to
  load), `skills`, `allowedTools` (tool gating — note skills' `allowed-tools` is
  ignored here), prompt caching.
