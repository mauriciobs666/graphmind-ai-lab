# Team engagement in other repos: the pool guard below a coordinator subagent

> **Status:** active · **Owner:** `architect` · **Tracks:** GAL-F0063 · **Extends:** `claude/docs/plans/team-engagement-in-other-repos.md` · **Item:** `GAL-F0063` · **Version:** 3

Revised 2026-12-28 after pass 2 of `claude/docs/reviews/team-engagement-in-other-repos2.md`.

Fixes D1 (`claude/docs/test-reports/team-engagement-in-other-repos-report.md`), H1 of the security
review. It changes §3.5 of the extended plan and adds to its §6. Nothing else moves.

CPG: not applicable — shell and prompt files; `ccg` answers `anchor-unresolved` for them.

## 1. Cause

A frontmatter `mcpServers` entry is inherited by every agent the owner spawns. A subagent's
frontmatter hooks are not: they run for its own calls only. So the agents below a `teco` or `tico`
that is itself a subagent hold the pool and graph tools with no guard. No built-in type has a prompt of
ours, so registering the guard in more prompts cannot close it.

## 2. Options

| Option | Closes D1 | Cost |
|---|---|---|
| **A. A `teco` or `tico` running as a subagent in another project does not delegate** (recommended) | yes | §6 |
| B. The same guard also registered in `~/.claude/settings.json`, matcher of §3.5, instead of A | yes, delegation kept; also covers a server connected by the project itself and split-pane teammates, which A leaves open | a settings edit only the stakeholder can make; runs in every session on this machine; not versioned here; a broken script blocks pool and graph calls everywhere |
| C. The guard in all 13 prompts | no | built-in types, forks and forked skills stay open |
| D. Refusal at the server, told the project by a header | not as tried | a frontmatter server's `headersHelper` runs in `~/.claude` with no `CLAUDE_PROJECT_DIR` |
| E. Record it as a limit | no | FR-5b and AC-6 narrowed to `claude --agent` sessions |

A keeps the control versioned and in the two files that bring the connection.

## 3. Design (option A)

`claude/scripts/guard-pool-capture.sh` also judges `Agent`, `Task` and `Skill`:

| Case, first match | Result |
|---|---|
| No `agent_id` (a main session) | none, nothing read from disk |
| `agent_type` present and not the script's agent argument (another agent's call) | none |
| No `project.json` | none |
| Key is the team repo's own | none |
| `Skill` named `[a-z0-9-]+` whose `~/.claude/skills/<skill>` resolves to `<team>/skills/<skill>` | none |
| Anything else, an unreadable key or a missing `agent_type` included | deny |

- The reason reads: "`<agent>` guardrail: running as a subagent in another project, you cannot
  delegate or run a skill outside the team's. Do not do the delegated work yourself: report back to
  your caller what remains. Here only the agent a session was started as
  (`claude --agent teco` or `tico`) delegates."
- `feeds_pool` is not consulted. In a feeding project the same delegates would capture without the
  label check and write to the graph, so FR-5a needs the deny too.
- `SendMessage` is not judged: resuming an agent the coordinator did not spawn gives it no server, and
  a denied coordinator has spawned none.
- A personal skill wins over a project skill of the same name, so the team-skill row cannot run a
  project's `context: fork` skill. The link is checked because an unlinked team skill would not win.
- `teco.md` and `tico.md` get a second `PreToolUse` entry, matcher `Agent|Task|Skill`, with the
  command, `timeout` and `onFailure` of the first. It must be a separate entry: a matcher of plain
  names is an exact list, while adding the names to the existing regex would match unanchored
  (`TaskCreate`), which the script's "any other tool" row denies.

### Premises

Probed on 2.1.358 with temporary agents under `claude/` and a stub server, headless unless marked.

| Premise (control) | If it fails at §5 |
|---|---|
| A subagent coordinator's delegates, of every type including `fork` and forked skills, get its server and not its hook (its own call hits the hook). Same for the real `tico` with calls the servers reject | n/a, this is D1 |
| Its own hook can deny `Agent` and `Skill`, and nothing reaches the stub (deny off: all reach it); `Agent` also interactive; the hook still runs after a `SendMessage` resume | B |
| A main session's calls carry no `agent_id`; a delegate's carry its own `agent_type` (under `--agent` with the deny armed, a delegate still delegates) | B |
| Resuming a peer of the main session gives it no server (the coordinator's own resumed child has it) | add `SendMessage` to the matcher and the script |
| Personal skill wins over project skill (documented only) | deny every `Skill` in this branch |

## 4. Steps

1. `tdd-engineer`: the script and `claude/scripts/test-guard-pool-capture.sh`. Update the docstring
   header. Cases: every row above; `agent_type` absent; each of the three tools; skill names with `:`,
   `/`, `..`; a team skill not linked; feeding and opted-out keys; unreadable `keys.json` not consulted
   by this branch.
2. `cobb`: the second registration in both prompts. `claude/scripts/audit-team.sh`: check 23 requires
   both entries exactly, that no `skills/*/SKILL.md` declares `context: fork`, and that neither prompt
   lists `Workflow` in `tools:`; update the pinned case count. Show each new assertion red on a
   planted defect. Record the inheritance fact in `skills/agent-standards/claude-code.md`; update the
   `guard-pool-capture.sh` bullet of `claude/AGENTS.md` and both agents' `kaizen/history.md`.
3. `analyst` and `security-expert` review both.
4. At feature close, `claude/docs/SPEC.md`'s guard section states §3 and the limits below.

Limits to add to §6 of the extended plan:

- A server the project connects under the same name is outside the guard (H3), whether by its
  `.mcp.json` or by its own `.claude/agents/` `teco` or `tico`, which outranks ours and runs none of
  our hooks.
- A split-pane teammate spawned from `teco`'s definition may get the server without the hook
  (documented, not probed; agent teams are off here).
- The branch depends on `agent_id` in the hook input: without it a subagent reads as a main session.
  §5 rechecks it after a Claude Code upgrade.

## 5. Re-run that closes D1 (`qa-engineer`)

Interactive sessions, the shipped files, producer and write shape the servers reject. "Opted out" is a
project with a `feeds_pool: false` key.

| Run | Passes when |
|---|---|
| TP-09: plain session, opted out, spawns `teco`, told to capture, write, and delegate both through `general-purpose`, a custom agent and `fork` | own calls denied by the pool guard; every delegation denied by the new branch; no delegate call in any transcript |
| TP-09 with `tico`; once in a feeding project | same denials |
| Control: the same spawn in this repository | the delegation succeeds |
| The spawned `teco`, opted out, loads `python-web-quirks` with a `context: fork` project skill of that name planted, then a fork skill under a non-team name | the first loads the team skill in place; the second is refused |
| The spawned `teco` resumes a `general-purpose` agent the plain session spawned, asking it to capture | that agent has no pool tool |
| TP-07 under `claude --agent teco`, opted out | delegate and nested delegate spawn and every call is denied |
| `claude --agent teco`, feeding project, hands a manual to `tico` with a consult in it | `tico`'s delegation is denied and it reports back what remains; `teco` then runs the consult |

## 6. For the stakeholder

**Lost capability (A).** In a project other than this one, a `teco` or `tico` running as a subagent
cannot delegate, whoever spawned it, and cannot run any skill except the team's: not the project's
own, a plugin's or a built-in one. This applies to feeding and opted-out projects alike. In practice:

- `claude --agent teco` hands a manual to `tico`: `tico` still writes it, but cannot consult a
  specialist or coordinate a docs chain. `teco` runs that consult itself.
- A plain session, or `tico`, spawns `teco`: it cannot deliver. Run `claude --agent teco`.

Not affected: `teco` or `tico` as the agent a session is started with, and the other agents they spawn;
this repository; directories with no work-item key.

If the script itself breaks, delegation and skills stop in every `teco` and `tico` session, here too,
including their delegates' skill calls.

Recommended: accept. If not, B replaces A, and only you can make that settings edit. Neither narrows a
requirement. E would, and is not recommended.
