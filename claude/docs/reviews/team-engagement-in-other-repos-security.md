# Security review: shared-pool capture guard (unit U2)

> **Status:** active · **Owner:** `security-expert` · **Tracks:** `GAL-F0063`

## Scope and verdict

Code security review of the uncommitted U2 diff: `claude/scripts/guard-pool-capture.sh`, its test, the
two wrappers, the `claude/teco/hooks/ensure-environment.sh` change, and the registration shape planned
for U3b. Baseline: `claude/docs/plans/team-engagement-in-other-repos.md` §3.5 and §6, requirements
FR-5, FR-5a, FR-5b. Root `REVIEW.md` applied; `claude/` has none.

**Current verdict (Pass 5, 2026-12-31): approve with suggestions.** No blocker or major is open (S1 and
H1 are fixed). S4, H3 and H4 are left to the feature-close spec check.

CPG: not applicable — shell and embedded Python hooks; no CPG covers them.

Method: static reading, plus hook JSON piped into scratch copies of the scripts. The shipped suite
passes (236 of 236). No server was called and no tracked file other than this one was changed. The
`ensure-environment.sh` test was not run.

## Findings

### S1 (major, verified): output from the bash stage turns a deny into an allow

The wrapper and the core are both `#!/usr/bin/env bash`, so each sources `BASH_ENV` if it is set.

- A `BASH_ENV` script that only prints a line (`echo env loaded`) gives stdout `env loaded`,
  `env loaded`, then the deny JSON, exit 0.
- Claude Code reads stdout as a decision only when it is one JSON object with nothing around it. Text
  before it is plain text, which `PreToolUse` ignores (hooks reference, "JSON output"). The call goes
  ahead.
- Neither `onFailure: "block"` nor `|| exit 2` helps: the hook succeeded.

No hostile repository is needed: a chatty `BASH_ENV` from the user's own environment or a project's
settings is enough. It is unset in the reviewing shell. The deny is lost silently, for the one control
behind FR-5b.

The same stage is also open to deliberate overrides, which §6 puts out of scope: `BASH_ENV` holding
`exit 0`, and an exported function `exec` that exits 0, both gave "allow" in the probe.

**Fix** (run on scratch copies: all four plants deny, and the suite stays at 236 of 236):

- both files: `#!/bin/bash -p` (no `BASH_ENV`, no imported functions; `teco.md` already starts its MCP
  servers this way);
- `/usr/bin/readlink` and `/usr/bin/dirname` in place of the `PATH` lookups;
- add a suite case with a printing `BASH_ENV` and one with `exit 0`.

`-p` does not cover `LD_PRELOAD`; that stays under the hostile-repository limit.

### S2 (minor, verified): an empty program is an allow

`IFS= read -r -d '' code <<'PY'` is followed by `exec python3 -I -c "$code"` with no check. If the
here-document cannot be created, `code` is empty, Python exits 0 with no output, and the call is
allowed. Reproduced on a copy padded past the pipe buffer with file writes disabled (`ulimit -f 0`):
`cannot create temp file for here-document`, then `rc=0`.

At the shipped size bash uses a pipe and the same test still denies, so this is not reachable in normal
conditions. It needs a much smaller pipe buffer or a much larger script, plus an unwritable temp
directory.

**Fix** (verified, exit 2 under the same plant), before the `exec`:
`[ -n "$code" ] || { echo "pool guard: could not load" >&2; exit 2; }`

### S3 (minor): `mcp__cypher__query` can write into the pool's graph, outside the matcher

`authorize_write` (`cypher-mcp/server.py:564`) does not look at the graph name. Called directly, without
a server, it authorises a producer-write by `teco` that carries free text, so the same write aimed at
`ws:agent-team` would be accepted (verified for the function; the write itself was not sent). `teco`,
`tico` and their delegates hold this tool in every project.

The entry would be a `:KaizenEntry` node, not a `Document`, so pool search does not return it. It still
stores a project's text in the shared store, and the server's own instructions still describe writing
such entries, which an agent told "do not retry" could follow. §6 names only hand-made HTTP calls.

**Fix:** either add `mcp__cypher__query` to the matcher and, outside the team repository, deny calls
that carry `agent` (reads need none); or state the route in §6.

### S4 (minor): §6 is true about hostile repositories but omits ordinary ways past the guard

"The hook trusts the project's own `.work-items/project.json` ... not against a hostile repository" is
correct. These need no hostility and are not listed:

| Case | Result | Evidence |
|---|---|---|
| Session opened in a folder above an opted-out project (`CLAUDE_PROJECT_DIR` is the parent; `cwd` is then ignored) | allow, unlabelled | verified |
| A `project.json` copied from the team repository (key `GAL`), whatever the folder | allow, unlabelled | verified |
| `disableAllHooks: true` in any settings scope that applies | no hook runs | inferred: the reference says it disables hooks and does not name frontmatter hooks |

**Fix:** add these to §6, with "open the session in the project itself". A hostile repository can also
disable or redirect the hook through its settings; §6 could say that rather than only that the hook
trusts `project.json`. Probe `disableAllHooks` in U4.

### Registration shape (planned, not yet written)

`matcher`, `|| exit 2`, `timeout: 10` and `onFailure: "block"` are the right shape. The reference
confirms that a timed-out `PreToolUse` command hook lets the call through unless `onFailure` blocks.
Frontmatter hooks fire both for `--agent` main sessions and for spawned agents. Two points:

- **R1 (minor, theoretical):** U0's premises (plan §4) cover a delegate and a missing script, not a
  timeout in a frontmatter hook. That is the one failure only `onFailure` covers. Add a probe with a
  hook that sleeps past its timeout to U4.
- **R2 (nit):** quote the path: `"$HOME/.claude/agents/<agent>/hooks/<wrapper>.sh" || exit 2`. A space
  in `HOME` fails closed today.

The registration does not address S1.

## What is solid

- The decision table fails closed: unlisted key, unreadable or corrupt files, a non-boolean or missing
  `feeds_pool`, duplicate entries, odd bulk shapes, and `items` sent as a JSON string (which the server
  would parse) all deny.
- `python3 -I` with an absolute path, `keys.json` located from the script's own path, and
  `WI_KEYS_FILE` ignored.
- The test classifies every tool in `mcp.py` and fails on a new one; unknown names deny.
- In the reviewing user's `~/.claude.json` there is no user or project MCP server, and only `teco.md`
  and `tico.md` declare `mcpServers` among the agents, which supports the two-hook premise of §3.5.
- `ensure-environment.sh`: keys are restricted to `[A-Z]{2,6}` before entering the regex, so no
  injection; an unreadable key file skips nothing. No findings.

## Open questions

- For `teco`: should S3 be closed in the hook or recorded as a limit? Recommendation: close it, as it is
  one matcher alternative and one rule, and FR-5b says nothing from the project is written.

### Proposed REVIEW.md lines

Target `REVIEW.md`, "Always check" (addition; source S1, this review):

- A shell hook that decides by printing JSON is run with a planted `BASH_ENV` that prints one line; the
  decision must still be the only thing on stdout.

## Pass 2 (2026-12-27): fixes for S1, S2 and S3

**Verdict: approve with suggestions.** No blocker, no major. The hook is sound to register, with the
two-part matcher (N1).

### Dispositions

| Finding | Result | Rechecked by |
|---|---|---|
| S1 | fixed | printing and exiting `BASH_ENV`, exported `exec`, `SHELLOPTS=xtrace`, run as `sh -c '<wrapper> \|\| exit 2'`: each gives a clean deny |
| S2 | fixed | the suite's padded-core case; removing the check turns it red |
| S3 | fixed in the hook; in force only once registered (N1) | below |
| S4 | not fixed | the plan is unchanged |
| R1, R2 | open | registration not written yet |

S3 against `cypher-mcp/server.py`, on a throwaway FalkorDB of my own (`127.0.0.1:6417`, stopped
afterwards): 308 calls from an opted-out project (14 statements, among them data writes, index DDL, a
write procedure, `EXPLAIN` and `GRAPHS`; 11 values of `agent`; an existing and a missing graph). Each
call the hook let through (84, all with `agent` absent, null or empty) went through the server's own
tool, and none changed node, edge, index or constraint counts or created a graph. Positive control:
the same producer-write with `agent` is denied by the hook and, run unguarded, does change the
database. So the hook's rule "no `agent` means read" holds for every statement tried.

Suite on the shipped files: 498 of 498. Five mutants in scratch copies each turn it red: core shebang
without `-p` (10 failures), wrapper shebang without `-p` (4), no empty-program check (1), graph tool
never judged (116), any falsy `agent` taken as a read (24). The general review's G1 to G4 were not
re-reviewed here.

### N1 (minor, verified): the plan still carries the old matcher

`claude/docs/plans/team-engagement-in-other-repos.md` §3.5 names only
`mcp__falkor-chat-agent-team__.*` and has no row for `mcp__cypher__query`. U3b is written from the
plan, and the suite cannot see the registration, so following it would leave S3 open with every check
green. **Fix:** update §3.5 (matcher and graph row) before U3b, and have U3b's `audit-team.sh` check
(c) assert the exact matcher `mcp__falkor-chat-agent-team__.*|mcp__cypher__query` in `teco` and `tico`.
U4 should show one denied graph write from a live session.

## Pass 3 (2026-12-28): U3b hook wiring

**Verdict: approve with suggestions.** No blocker. One major (H1) rests on a harness behaviour nobody
has probed; settle it in U4, before the feature closes. The registration itself is right.

Scope: the uncommitted registration in `teco.md` and `tico.md`, `audit-team.sh` checks 3 and 23, and
the sentences that keep another project's lessons out of team-repository files. Lens: code security and
agent safety. CPG: not applicable (shell, prompts). Method: static reading, the registered command run
through `sh -c` with hook JSON, check 23's script run on mutated copies, the suite (498 of 498). No
live session, no server call, only this file changed. Checks 21 and 22 were read, not mutated.

### Dispositions

| Finding | Result | Rechecked by |
|---|---|---|
| S3, N1 | registered with the two-part matcher; check 23 pins it. Plan §3.5 text still shows the old one (close) | frontmatter read; mutants |
| S4 | not fixed | plan §6 unchanged; the ledger gives it to feature close |
| R1 | open: the timeout probe belongs to U4 | ledger |
| R2 | fixed | `"$HOME"` is quoted; a `HOME` with a space and no wrapper exits 2 |

### Can a delegate escape the hook?

Under `claude --agent teco` or `tico`, no route found. Of the 13 prompts only `teco.md` and `tico.md`
declare `mcpServers`; no other agent's hook matches a pool or graph tool, so none can answer `allow`
against the `deny`; a delegate's `tools:` or `permissionMode` does not remove a parent's hook. U0 (per
the ledger, not re-run here) showed the deny for a delegate and a delegate's delegate. That is not true
of every way `teco` can run: see H1.

### H1 (major, unverified): `teco` or `tico` spawned as a subagent, with delegates below it

A plain `claude` session, or any session that is not `teco` or `tico`, can dispatch `teco` in another
project (its `description` invites it). The subagent connects its own pool server and runs its own hook
for its own calls. Whether that hook also sees the calls of agents `teco` spawns, and whether those
agents get the pool tools at all, is not known. The hooks reference says subagent frontmatter hooks run
"only while that subagent is running" and says nothing about nested agents. The recorded observation
(`skills/agent-standards/claude-code.md`, "A custom main agent's frontmatter hooks") and U0's premise
are both for a main session.

If nested agents get the tools without the hook, an opted-out project reaches the pool through
`teco` to `architect`: FR-5b, AC-6.

**Fix:** add to U4, in a `--no-pool` scratch project: plain session, spawn `teco`, have it spawn a
delegate that captures a marked fact and sends a producer-write; both must be refused or the tool
absent. If either goes through, the fix needs a design decision (`architect`): the guard in every
prompt with a pool tool, or in user settings, which plan §3.5 rejected. `tico` is not meant to be
delegated, and the same probe covers its wrapper's shape.

### H2 (minor, verified): check 23 pins the hook, not the premise that two files suffice

Check 23 stays green when `teco.md`'s pool server is renamed (the matcher then matches nothing) or a
second entry for the same URL is added. Check 20 compares these two agents with `.mcp.json`, so it
covers a one-sided change (read, not run), not a rename in both places. A third prompt that gains
`mcpServers` with the pool or graph server is judged by neither: check 23's list is fixed at two.

**Fix:** in check 23, require that the prompts whose `mcpServers` name `falkor-chat-agent-team` or
`cypher` are exactly the keys of `EXPECTED`, that each names both, and that no other entry has the pool
URL.

Check 23 does fail on a missing `|| exit 2` and a missing `onFailure`. Check 3's new parsing extracts
both quoted commands correctly.

### H3 (minor, inferred): routes the guard does not see, to add to plan §6 with S4

- Captures made before `wi init` pass unlabelled, even when the answer will be "no feed"; so does a
  checkout without `.work-items/`. `project-kickoff` could say: capture nothing before step 2.
- The matcher goes by server name. A project `.mcp.json` that names the same server otherwise gives
  tool names the guard never sees, at least for an agent without a `tools:` list, if it gets that
  server.
- `redis-cli` against `ws:agent-team` from Bash, like the hand-made HTTP call §6 already names.

### H4 (minor, verified): team-repository files are protected by prompt only

From another project, a `Write` to `claude/graph-dba/falkordb-quirks.md` in the team repository gets
`ask` from `teco`'s and `tico`'s guard and `allow` from `cobb`'s doc guard. Under `teco` or `tico` the
`ask` should win (stated by `guard-repo-writes.sh`'s header, not re-probed); `claude --agent cobb` opened
directly in another project writes unprompted. Bash writes are unguarded everywhere. The new sentences
sit where the write instructions are (`graph-dba.md`, `falkordb-quirks.md`, `cobb.md`, the three
skills); a search of the other prompts found no further instruction to add to a team file. Nothing
pins these sentences, unlike the two in check 22.

**Fix:** state the limit in §6. No new hook is proposed: the doc guards allow by path in any project by
design.

### What is solid

The registration has the matcher, `|| exit 2`, `timeout: 10` and `onFailure: "block"`; the reference
confirms that `onFailure` covers timeouts and non-0, non-2 exits. The capture sentence, with its rule
for untrusted `Project:` entries in `agent-maintenance` §5, teaches the property, not a workaround.

No `REVIEW.md` line proposed: the existing harness-premise line covers H1. No document growth to report
outside this new pass.

## Pass 4 (2026-12-28): the delegation branch (D1)

**Verdict: approve with suggestions.** No blocker, no major. No call gets through the new branch in the
ordinary configuration. **H1 is not closed yet:** it was confirmed live (D1) and this pass is static,
so closure waits for the plan's §5 re-run.

Scope: `claude/docs/plans/team-engagement-in-other-repos2.md` §3 as implemented in
`guard-pool-capture.sh`, its test, the second registration in `teco.md` and `tico.md`, and check 23.
Lens: code security. CPG: not applicable (shell and prompts). Method: hook JSON through `sh -c` as
registered, the suite (932 of 932), check 23's script on mutated copies, the skills reference. No live
session, no server call; only this file changed.

### Dispositions

| Finding | Result | Rechecked by |
|---|---|---|
| H1 | confirmed as D1; fixed in code; **open** until the live re-run | own-call `Agent` is denied; harness premises are the plan's probes, not re-run |
| H2 | fixed | renamed server, second entry with the URL, a third prompt declaring the pool: each fails check 23 |
| H3, H4 | open, for feature close; plan 2 §4 adds only the same-name server | plan 2 read |
| S1 | holds for the new branch | printing and exiting `BASH_ENV` and an exported `exec` still give a clean deny |
| S2 | holds | padded core with no writable temp exits 2 |

### What was tried against the branch

- **Shapes:** `agent_id` false or `""` is judged; absent or null is a main session. `agent_type` missing,
  empty or not a string is denied. Any other name passes, a near-miss such as `teco:teco` included: that
  is the design, and it rests on the harness sending the frontmatter name (probed, plan 2 §3).
- **Tool names:** `Agent|Task|Skill` is an exact list. `Workflow` is in neither `tools:` line;
  `SendMessage` rests on the plan's probe that a resumed peer gets no server.
- **Skill names and links:** only `[a-z0-9-]+` with a `SKILL.md` and a link to the team's directory.
  The reference confirms personal wins over project (the plan had it as documented only), and nested
  and added-directory skills of the same name take a prefix, which the pattern refuses. No team skill
  forks.
- **Failing script:** both entries carry `|| exit 2` and `onFailure: "block"`; unreadable input or key
  denies.
- **The reason given to the denied agent** states what it may not do and hands the work back. It teaches
  no way round.

### M1 (minor; script behaviour verified, harness part inferred): `CLAUDE_CONFIG_DIR`

The skill row checks `~/.claude/skills/<name>`. With `CLAUDE_CONFIG_DIR` pointing elsewhere, a team
skill is allowed even when that directory does not have it. If Claude Code then takes its personal
skills from there, a project skill of the same name with `context: fork` wins and starts an unguarded
agent. It needs a setup where the coordinators load from that directory and the skills do not; the
variable is unset here.

**Fix** (run on a scratch copy: unset or `~/.claude` allows, another directory without the skill
denies): `personal = os.path.join(os.environ.get("CLAUDE_CONFIG_DIR") or
os.path.expanduser("~/.claude"), "skills", name)`, with a suite case.

### M2 (nit, verified): check 23's fork test is a line regex

It fails on `context: fork` and `context: "fork"` and passes a folded scalar (`context: >-`) and a flow
mapping, both of which YAML reads as `fork`. **Fix:** `yaml.safe_load(head).get("context")`; all nine
team skills parse with it today.

### Not covered, by design

A denied coordinator still has Bash. A `claude -p` it starts inherits none of its inline servers; one
started inside the team repository would load that repository's `.mcp.json` pool with no guard. That is
a deliberate act, the same class as the HTTP call in §6 (inferred).

### Re-check of M1, M2 and the general review's m7 (2026-12-28)

**Verdict: approve with suggestions.** All three are fixed. What stays open is unchanged: H1 until the
live re-run, H3 and H4 for feature close. Checked by execution on scratch copies; no live session.

| Finding | Result | Rechecked by |
|---|---|---|
| M1 | fixed; the rule is better than the one I suggested | suite 954 of 954; three mutants turn it red: the old `~/.claude` line (8 failures), an empty value read as unset (4), a relative value accepted (8) |
| M2 | fixed | `fork` as plain, quoted key, folded, flow, capitalised, CRLF, merge key and after `---` inside a value each fail check 23, as do unreadable or missing frontmatter; `context: inline` passes |
| m7 | fixed; no security effect | in a throwaway project, `wi headers sync` rewrote both of two requirements documents and named each, which is the case the new sentence covers |

On M1's difference: my `or` form read an empty value as unset. What the harness reads then is not
known, so denying is right, and so is denying a relative or literal `~` value. The cost is a team skill
refused to a coordinator subagent in another project under an odd setting. Against the shipped script:
unset, `~/.claude` and a link to it allow; empty, `.`, `.claude`, `~/.claude`, a directory without the
link and a missing one deny; a directory that links the skill allows. Which directory Claude Code reads
under the variable stays inferred.

## Pass 5 (2026-12-31): the live re-run for H1

**Verdict: approve with suggestions.** H1 is closed: every row of the plan 2 §5 run table passes on the
shipped files (test report, "Re-test of D1", commit `2d022e25`). The closure holds for Claude Code 2.1.358
and rests on `agent_id` in the hook input, so repeat §5 after an upgrade (plan 2 §4).

| Finding | Result | Rechecked by |
|---|---|---|
| H1 | closed | report read; session transcripts spot-checked for the guard's denials and for no delegate below a refused `teco` or `tico`; no diff from `92cc7719` in the guard, its test, check 23 or the two prompts. No session re-run |
| R1 | closed | ledger: a timeout blocking was shown by U0; not re-run here |

Not shown live, none of it a row of §5: a resumed `teco` or `tico` subagent making a call (that its hook
still runs rests on the plan 2 §3 probe); `claude --agent tico` delegating in another project; plugin and
built-in skill names and the `Task` name (test suite only); the limits of plan 2 §4.
