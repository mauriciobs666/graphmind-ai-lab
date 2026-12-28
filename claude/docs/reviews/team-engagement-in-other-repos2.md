# Review: pool guard below a coordinator subagent

> **Status:** active · **Owner:** `analyst` · **Tracks:** GAL-F0063 · **Item:** `GAL-F0063`

## Pass 1, 2026-12-28

**Scope.** `claude/docs/plans/team-engagement-in-other-repos2.md` against D1 of the test report, FR-4,
FR-5 to FR-5b and AC-6, `claude/scripts/guard-pool-capture.sh`, `teco.md`, `tico.md`, check 23, and the
current hooks, sub-agents, skills and agent-teams docs (each long page read in part). Ran
`claude/scripts/test-guard-pool-capture.sh` (498 passed, 0 failed) and read the architect's probe
transcripts (`~/.claude/projects/-tmp-arch-d1-cvjCmo-*`). No live probe.

CPG: considered, not relevant — the change is shell hooks and prompts.

**Verdict: needs changes.** No blocker. The design closes D1 on the subagent route: with teams off, as
here, I found no remaining way to the tools. The two majors are in what the stakeholder is told and in
what has been proved. Both are small edits.

## Findings

### M1 (major): what option A takes away is understated, and one real workflow is missed

- `teco.md:89` delegates a self-contained manual to `tico`. Under `claude --agent teco` in another
  project, that `tico` is a subagent with its own hooks, so A denies it `Agent`, `Task`, `SendMessage`
  and non-team skills. `tico.md`, "If you are invoked as a subagent anyway", tells it to consult
  specialists and coordinate docs-only chains there.
- The denial adds nothing in that session: the main `teco` hook already judges the nested calls
  (TP-07). The reason text then advises `claude --agent tico`, which is wrong advice mid-delivery.
- §6, the part the stakeholder reads, names only delegation. It omits resuming (`SendMessage`), every
  skill that is not the team's (the project's own, plugin and bundled ones), and that a broken script
  stops these calls in this repository too. In a `--agent` session that includes every delegate's
  `Skill` call, since the main hooks see them.
- §3 "Also lost" covers only `tico` to `teco`.

**Improve:** in §6, state the `teco` to `tico` case and the full list, and that this repository and
directories without `project.json` are unaffected while the script works. Word the reason so it holds
under a guarded main session too ("report back to your caller; a session you lead needs
`claude --agent <agent>`"). Either add the `tico.md` subagent caveat to step 2 or say why the denial
text is enough.

### M2 (major): premises the design rests on are unproved or have no failure route

- **`SendMessage` denial: never probed.** §1 row 4 denies `Agent` and `Skill` only. The transcripts
  hold 8 hook denials (7 `Agent`, 1 `Skill`) and none for `SendMessage`; row 6 is about resuming the
  coordinator. §5 has no `SendMessage` case either. §3 also gives no reason for denying it: an already
  running agent does not gain the coordinator's servers.
- **All probes ran headless** (`entrypoint: sdk-cli`). Production is interactive, where subagents
  start in the background by default. §5 covers this after the build.
- **No failure route.** §1 and §3 do not say what happens if a premise fails at §5, notably the
  unprobed "personal skill wins" (the docs confirm it). The extended `REVIEW.md` rule asks for a named
  route per premise.
- **§5 skill row has no positive control.** "Nothing forks" also passes if the planted skill could
  never fork. Add a planted fork skill under a non-team name, which must be refused.

**Improve:** add to §5 a `SendMessage` attempt to a named running agent, a non-team skill, and the
`claude --agent teco` to `tico` case. Add one line per row: what changes if it fails (for the skill
row, deny every `Skill`).

### m1 (minor): the first row fails open when a field is missing

`agent_id` present with `agent_type` absent yields "none", against the script's "anything it cannot
read is denied". A renamed or dropped `agent_id` silently reopens D1, and check 23's synthetic input
cannot see it. The hooks docs give both fields for subagents, so this is robustness, not a present hole.

**Improve:** deny when `agent_id` is present and `agent_type` is absent or equals the argument, with
that case in step 1. Record the `agent_id` dependency as a §6 limit, rechecked by §5 after a Claude
Code upgrade.

### m2 (minor): the team-skill exception checks the wrong file

The script tests `<team>/skills/<skill>/SKILL.md`, but what outranks a project skill is
`~/.claude/skills/<skill>`. A new team skill not yet linked there would let a project's `context: fork`
skill of that name run, giving a delegate with the tools and no hook. All 9 are linked today.

**Improve:** require `~/.claude/skills/<skill>` to resolve to `<team>/skills/<skill>`; test the unlinked
case.

### m3 (minor, inferred from docs): split-pane teammates are a route neither row covers

The agent-teams page says a split-pane teammate spawned from a definition gets its `mcpServers`, and
does not list `hooks` among the applied parts. A `teco` teammate could then hold the pool tools with no
guard. Teams are off here (the variable is unset in the environment and in the four settings files
read), and they are experimental.

**Improve:** add it to the §6 limit. A probe is needed only if teams are ever enabled.

### m4 (minor): option B is described as weaker than it is

A settings hook matches by tool name in every session, so it would also cover H3 (a project `.mcp.json`
naming the same server) and m3, which A leaves open. State that in the B row; the stakeholder is
choosing between them.

## What is solid

- The cause matches D1, and the transcripts show the delegate types, `fork` and the forked skill, with
  denials for `Agent` and `Skill`.
- Keying on own name plus `agent_id` leaves the main session and its delegates alone, per the documented
  fields and §1 row 5.
- A separate exact-name matcher entry is right per the matcher rules, and check 23 can require it.
- Not consulting `feeds_pool` is right: FR-5a needs the denial in feeding projects too.
- This repository's own use is untouched while the script works (key equality).
- C and E are stated truthfully. D was not re-checked.

## Open questions

- For the stakeholder, after M1: is a `tico` spawned by `teco` allowed to lose its consults in other
  projects? Recommended: yes, since `teco` can run the consult itself.

No `REVIEW.md` line proposed: the harness-premise line already covers M2.

## Pass 2, 2026-12-28

Plan version 2. Read the sessions, sub-agents and env-vars docs (in part), and the architect's probe
transcripts and hook dump under `/tmp/arch-d1-cvjCmo` and `~/.claude/projects/-tmp-arch-d1-*`. No live
probe.

**Verdict: needs changes.** No blocker proven. The new guarded-main row trusts two signals to mean "the
main session's hook is running", and the probes show a state where the first is true and the session
is not a full agent session.

### Pass 1 findings

- M1: fixed. `tico` under `teco` is exempt, §6 lists the skill and broken-script costs, the reason is
  reworded.
- M2: fixed for `SendMessage` (no longer judged), failure routes and the skill control. New premises
  are judged in M3.
- m1: fixed (§3 last row; `agent_id` limit). m2: fixed (link check). m3, m4: fixed (limit; B row).

### M3 (major, new in this revision): a resumed session can read as guarded without a proven hook

- **Observed in the probes:** on headless resume without `--agent`, the agent session keeps its
  restricted tool list but **loses the agent's `mcpServers`** (`retractedTools`, cause
  `not_configured`; transcripts `9c1e24d0` and `3b19be6c`). Its `agent-setting` entry stays.
- **Not shown:** that the agent's frontmatter hooks run in that state. No premise covers it, and the
  dump left in `log2/hook.log` holds only the plain interactive call.
- **If they do not run:** the transcript says `teco`, the variable is unset (or inherited `teco`), so a
  `tico` or `teco` spawned there is allowed to delegate. It brings its own server, and its delegates
  have no hook. That is D1 again, and version 1 would have refused it.
- **Same question, never probed:** in-session `/resume` from a plain process into a `teco` session
  (`transcript_path` then points at the `teco` transcript), and `/branch` after it. Interactive resume
  was not probed either.
- **§5 cannot catch it.** "TP-07 … repeated after `claude --resume`" spawns plain delegates, not a
  coordinator, and if the server is dropped as above they have no tool to be denied. §5 also has no run
  for resume under another `--agent`, so the variable check is never exercised live.
- The variable also fails open: "unset" passes, so a release that stops setting it silently leaves the
  transcript alone, which the plan says goes stale. A project's settings `env` can set it too.

**Improve (preferred): drop the guarded-main row.** It buys one thing, a `tico` spawned by `teco`
keeping delegation, and `teco` can run that consult itself. Version 1's rule needs neither signal, and
the sessions doc says the transcript entry format is internal and can break on any release. State the
loss in §6. If the row stays: probe hooks on headless and interactive resume and on `/resume`; require
the variable to be **set** to `teco` or `tico` (after probing that `--agent` sets it); and add to §5 a
spawned `tico` from a plain `--resume`, a plain `/resume` and a `--resume --agent cobb` of a `teco`
session, each passing only if its delegate's call is denied or the delegate has no tool.

### m5 (minor, new): a project's own `teco` or `tico` reads as guarded

A project `.claude/agents/` definition outranks the user one (documented). `claude --agent teco` there
writes `teco` in the transcript and runs none of our hooks, so a user-level `tico` spawned from it
delegates freely. Version 1 denied this. It needs a project that reuses the name.

**Improve:** goes away with the preferred fix for M3; otherwise add it to the §6 limits.

### m6 (minor, new): the transcript is read before the rows that exempt this repository

A read error or half-written line that raises would deny in this repository and in directories with no
key, which §6 calls unaffected.

**Improve:** if the row stays, place it last, just before the deny, so the transcript is read only when
the call would otherwise be refused.

### The signals when they break

| State | Result |
|---|---|
| Transcript missing, unreadable, no entry, or entry renamed | closed (deny) |
| Stale entry, variable names another agent | closed |
| Variable inherited `teco`, plain session with no entry | closed |
| Stale `teco` entry, variable unset or `teco`, hook not running | **open** (M3) |
| Project's own `teco` | **open** (m5) |

**Growth:** new scope (the exemption and its premises) and answers to pass 1; no restated history found.
I did not find evidence either way for the interactive `--agent` and `/clear` probes.

No `REVIEW.md` line proposed.

## Pass 3, 2026-12-28

Plan version 3, read in full. No new probe.

**Verdict: approve.** No finding that would change the stakeholder's decision, and no unguarded call
found beyond the limits the plan states.

- M3: fixed. The guarded-main row and both signals are gone; the branch keys only on `agent_id` and
  `agent_type`, so a resumed or `/resume`d session no longer matters to it.
- m5: fixed, as a stated limit (a project's own `teco` or `tico`, with H3).
- m6: fixed. No transcript is read.
- §6 cost: complete and true for the design in §3, including the `tico`-under-`teco` loss that
  dropping the row brings back. B is described fairly.

That A behaves as designed with the shipped files is still to be shown by §5.

No `REVIEW.md` line proposed.
