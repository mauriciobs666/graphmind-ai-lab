# Environment start/stop command: coordination

> **Status:** active · **Owner:** `teco` · **Tracks:** `GAL-F0080` · **Reviews:** `docs/reviews/dev-environment-switch.md` · **Item:** `GAL-F0080`

Plan (units, order, tests, limits): `docs/plans/dev-environment-switch.md`. Requirements: `docs/requirements/dev-environment-switch.md`. Baseline sha: `3e6732ff`. Branch `dev-environment-switch`, worktree `/home/mauricio/prg/graphmind-ai-lab-dev-env`. Build approved by the stakeholder on 2026-12-24 up to the live gate; nothing live is approved.

This ledger is on the branch, so the coordination graph does not mirror it until the merge. It is not synced by hand: that would write to the live database.

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| U0a Claude Code probes | `cobb` | `a8dca391c8cb4ed08` | accepted | results below, plan §4.1 | `analyst` → Pass 5: approve | 202k / 53 |
| U0b Database and unit proofs | `devops` | `a94439fe268f73670` | accepted | `docs/reviews/dev-environment-switch-evidence/`, plan §4.2 | `analyst` → Pass 2: approve with suggestions, all settled | 303k / 82 |
| P Plan revision after the probes | `architect` | `a8e99c2584249d32e` | accepted | `docs/plans/dev-environment-switch.md` §3.2, §3.4, §3.5, §3.9, §5 | `analyst` → Pass 5: approve with suggestions, folded in; re-read at U6a | 171k / 25 |
| U1 No sample data | `tdd-engineer` | `aac03046d00d2e05b` | accepted | plan §3.8, `server_venv.sh` | `analyst` → Pass 1: approve with suggestions, m1, m2, m4 settled; M1 open for the stakeholder | 204k / 108 |
| U2 Drain and count | `tdd-engineer` | `a5e5c6a89dc25d03a` | in-flight | plan §3.5, after U1 | `analyst` + `devops` → — | — |
| U3 ccg | `tdd-engineer` | `af6c6458f20ee0dd1` | accepted | plan §3.6, beside U1 and U2 | `analyst` → Pass 2: approve with suggestions, settled | ~240k / 175 |
| U4 `start` and `status` | `tdd-engineer` | — | queued | `dev-env/`, after U0b, U1, U2, U3 | `analyst` + `devops` + `security-expert` → — | — |
| U5 `stop` | `tdd-engineer` | — | queued | `dev-env/`, after U4 | `analyst` + `devops` → — | — |
| U6a Agents | `cobb` | — | queued | plan §3.4, §3.7, §4.3, after U0a, U5 | `analyst` + `security-expert` → — | — |
| U7 Nothing by itself | `devops` | — | queued | plan §3.9, after U0b, U4 | `analyst` → — | — |
| R Rehearsal of the activation | `devops` | — | queued | plan §4.5, script beside U0b's evidence, after U5 | `analyst` → — | — |
| M Merge of `main` into the branch, all suites | `teco` | — | queued | plan §4.4 | `analyst` if conflicts or shared files → — | — |
| U6b Activation | `devops` | — | queued | live gate: the owner's yes needed | — → — | — |
| U8 Broker | `tdd-engineer` | — | queued | waits for U8 of `docs/plans/simple-hosted-key.md` | `analyst` → — | — |
| U9 Acceptance | `qa-engineer` | — | queued | live gate: the owner's yes needed | — → — | — |

## Standing limits, in every brief

- No running service is stopped, started, restarted, reset or written to: ports 6379, 8200, 6390, 8000, 8300, 3000. Tests use throwaways only; `ws:test` of the live database is not a test target.
- No code-loading variable is planted in the user manager. No real Anthropic key, no hosted or paid call, except U0a's few short Claude Code sessions, on Haiku.
- No `ingest_document`: it makes paid calls here. Learnings come back in the reports and are listed below.
- `~/.claude/settings.json` and the owner's other real settings stay unchanged.
- The main tree's `llm-gateway/` and `docs/plans/simple-hosted-key-coordination.md` belong to another `teco`.

## U0a results

Measured on 2026-12-24 with Claude Code 2.1.358, interactive sessions, mode `auto`. Raw evidence is temporary: `/tmp/claude-1000/s/806860039506/scratchpad/u0a/`. Used: 8 launches (6 sessions), about 228 model responses, at most 45 on Opus and the rest on Haiku. The temporary agent and the stub at `dev-env/` are removed; two entries for scratch folders stay in `~/.claude.json`, with their transcripts.

| Premise (plan §4.1) | Result | Branch |
|---|---|---|
| exit 2 of an `asyncRewake` hook wakes an idle session | pass, 3 of 3; with exit 0 it stayed silent | none |
| `additionalContext` of that hook arrives on the next turn | **fail**: the output of exit 0 is lost. A plain `async: true` hook did deliver its text on the next typed turn | to `architect`: a third hook for the success report, or `dev-env status` at the first turn |
| same server name in frontmatter and `.mcp.json` | pass: one process per server, the frontmatter one wins. A delegated agent uses the parent's servers, and its own also start, unused | none; `architect` rules on the extra processes |
| delegate of the main session, with and without `tools:` | pass, 11 of 11 calls each | none |
| delegate of a delegated agent | pass, 11 of 11 each; not documented, so FR-11's limit stays | none |
| no permission prompt in another project | pass, 121 of 121 calls, no refusal; repeated on Opus. The classifier is not deterministic | none |
| a failed HTTP server reconnects when its tool is called | **fail**: the tool is not offered or answers "no such tool". `/mcp reconnect <name>` works | the report names `/mcp` only |

## Open for the stakeholder

- **Badge on the agents' server (8200), from U1's gate, M1.** It says "Not ready" today and still will: that workspace has no `triage` and its workflow engine is off on purpose, so nobody there answers a mention. AC-4 speaks of falkor-chat started "by this command", which includes that server. Recommended: a neutral state "workflow engine off", and a sentence in AC-4 that mentions concern the main server. Alternatives: leave it, or treat `triage` as not required there, which would wrongly say "ready".
- **`headersHelper` (plan §3.4, option not built).** Would make the `/mcp reconnect` step rarer after a cold start. Needs two short paid Claude Code sessions on Haiku to measure.

## Learnings collected

- Claude Code 2.1.358: `asyncRewake` with exit 0 loses its output; `async: true` delivers context on the next typed turn; frontmatter `mcpServers` win over `.mcp.json` for the session's own agent; a failed HTTP server is not retried by a tool call, `/mcp reconnect <name>` works; `SessionStart` does not fire for a delegate; no time limit applies to `async: true` hooks.
- Ubuntu's AppArmor limit on user namespaces: a user unit with `ProtectKernelModules=`, `ProtectClock=` or `CapabilityBoundingSet=` fails with exit 218; settings that need a mount namespace are silently without effect.
- `docker wait` prints the container's exit code, its own status says nothing; `redis-cli` exits 0 on an error reply; a SIGSEGV sent to process 1 of a container often does not end it.
- A lock descriptor closed for the child loses the lock when the parent is killed while the child goes on; `flock` on the directory itself leaves no lock file.
- `timeout` on a mutation runner kills it before it restores the file: limit the test process instead, or mutate a copy.
- `ccg/gitsafe.py` refuses a linked worktree (its `.git` is a file), so ccg's staleness check and `test-ccg-refresh.sh` fail there.
