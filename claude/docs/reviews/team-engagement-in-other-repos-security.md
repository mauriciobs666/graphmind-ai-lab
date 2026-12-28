# Security review: shared-pool capture guard (unit U2)

> **Status:** active · **Owner:** `security-expert` · **Tracks:** `GAL-F0063`

## Scope and verdict

Code security review of the uncommitted U2 diff: `claude/scripts/guard-pool-capture.sh`, its test, the
two wrappers, the `claude/teco/hooks/ensure-environment.sh` change, and the registration shape planned
for U3b. Baseline: `claude/docs/plans/team-engagement-in-other-repos.md` §3.5 and §6, requirements
FR-5, FR-5a, FR-5b. Root `REVIEW.md` applied; `claude/` has none.

**Verdict: approve with suggestions.** No blocker. One major (S1), with a small fix that should land
before U3b registers the hook.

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
