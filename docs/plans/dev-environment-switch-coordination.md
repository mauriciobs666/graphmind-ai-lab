# Environment start/stop command: coordination

> **Status:** archived · **Owner:** `teco` · **Tracks:** `GAL-F0080` · **Reviews:** `docs/reviews/dev-environment-switch.md` · **Item:** `GAL-F0080`

Plan (units, order, tests, limits): `docs/plans/dev-environment-switch.md`. Requirements: `docs/requirements/dev-environment-switch.md`. Baseline sha: `3e6732ff`. Branch `dev-environment-switch`, worktree `$HOME/prg/graphmind-ai-lab-dev-env`. Build approved by the stakeholder on 2026-12-24 up to the live gate; the activation (U6b) approved on 2026-12-27; U9 approved the same day.

On main since `8df60b05` (2026-12-27); mirrored in the coordination graph from then on.

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| U0a Claude Code probes | `cobb` | `a8dca391c8cb4ed08` | accepted | results below, plan §4.1 | `analyst` → Pass 5: approve | 202k / 53 |
| U0c `headersHelper` measurement | `cobb` | `a8dca391c8cb4ed08` | accepted | result below; into plan §3.4 and U6a only if it clearly works | `analyst` with U6a → approve with suggestions | — |
| U0b Database and unit proofs | `devops` | `a94439fe268f73670` | accepted | `docs/reviews/dev-environment-switch-evidence/`, plan §4.2 | `analyst` → Pass 2: approve with suggestions, all settled | 303k / 82 |
| P Plan revision after the probes | `architect` | `a8e99c2584249d32e` | accepted | `docs/plans/dev-environment-switch.md` §3.2, §3.4, §3.5, §3.9, §5 | `analyst` → Pass 5: approve with suggestions, folded in; re-read at U6a | 171k / 25 |
| U1 No sample data | `tdd-engineer` | `aac03046d00d2e05b` | accepted | plan §3.8, `server_venv.sh` | `analyst` → Pass 1: approve with suggestions, settled; M1 answered, built as U1b | 204k / 108 |
| U1b Badge: "workflow engine off" | `tdd-engineer` | `a236466368e43699d` | accepted | readiness reply, `falkor-chat/web/`, tests; after U2 (same files) | `analyst` → Pass 1: approve with suggestions, settled | 197k / 40 |
| U2 Drain and count | `tdd-engineer` | `a5e5c6a89dc25d03a` | accepted | plan §3.5, after U1 | `analyst` + `devops` → both approve with suggestions, settled, except devops m1 and two comments: the edits were denied by the permission check, question with the stakeholder | 314k / 78 + 151k / 42 |
| U2b Leftover drain is visible | `tdd-engineer` | `a07467002cd845e86` | accepted | warning, log line, refusal text name the file and `dev-env start`; edits approved by the stakeholder after a permission denial (relayed by the coordinator) | `analyst` → Pass 1: approve with suggestions, wording settled | +30k |
| U3 ccg | `tdd-engineer` | `af6c6458f20ee0dd1` | accepted | plan §3.6, beside U1 and U2 | `analyst` → Pass 2: approve with suggestions, settled | ~240k / 175 |
| U4a `start` | `tdd-engineer` | `afd66b0c3d4c25839` | accepted | `dev-env/`: config, identity, launch, lock, harness | `analyst` Pass 2, `devops`, `security-expert`: approve with suggestions; rest in U4c and U5b | 124k / 96 |
| U4b `status`, notes, rebuild, documents | `tdd-engineer` | `afd66b0c3d4c25839` | accepted | `dev-env/`, root `AGENTS.md`, registry, golden file, cold start time; after U4a | `analyst` `a2e869570b7359644`, `devops` `aad9fe443098380ee`, `security-expert` `a7daeb41b8518c6f6` Pass 2: approve with suggestions; rest in U4c (m4, m6, m7, S10 to S14) and U5b (m1, m2, m3) | 344k / 231 with U4a |
| U4c Review leftovers | `tdd-engineer` | `a11f1b521d234ea70` | accepted | findings of the U4 re-gate; missing image is pulled within the limit; public read-only check in `ccg.store.ready`; after the re-gate | combined review `analyst` `aecfc2094c8f4a47d` on `5b429067`: approve, no finding at the bar | 209k / 135 |
| U5a `stop`: list, question, drain | `tdd-engineer` | `a88be2b4b404ce536` | accepted | plan §3.5 steps 1 to 5, `cypher-mcp/docker-run.sh` label | combined review `analyst` `aecfc2094c8f4a47d` on `5b429067`: approve, no finding at the bar | 199k / 147 |
| U5b `stop`: services, databases, report | `tdd-engineer` | `a88be2b4b404ce536` | accepted | plan §3.5 steps 6 to 9, shutdown mark in `start`; same agent after U5a | combined review `analyst` `aecfc2094c8f4a47d` on `5b429067`: approve, no finding at the bar | 210k / 20, fixes 137k / 194 |
| U5c Database crash | `devops` | `a79ad7efe3953871d` (study), `a8e241513ca683dd0` (code) | accepted | `3b65ab88`: ended container's log proves the save, exited container replaced | combined review `analyst` `aecfc2094c8f4a47d` on `5b429067`: approve, no finding at the bar | study 280k / 51, code 257k / 247 |
| U5d Save every 5 minutes, crash log kept: plan and script | `architect` `a18c8962492793ec4`; `tdd-engineer` | `a18c8962492793ec4`, `a8152e843dd5662c0` | accepted | `3b65ab88`: `start_falkordb.sh`, 92 passed in my run, 5 mutants killed | combined review `analyst` `aecfc2094c8f4a47d` on `5b429067`: approve, no finding at the bar | architect 230k / 34, `devops` 223k / 69 |
| U6a Agents | `cobb` | `a12d72d9329f1460a` | accepted | plan §3.4, §3.7, §4.3, after U0a, U5 | `analyst` `a7e3301ef9e156d2d` Pass 2, `security-expert` `ac616cdc9ccb14fac` recheck: approve with suggestions, the six last points settled by `cobb` `aa5fa8d82ad3d690a`; audit checks 17, 18 to repeat on a quiet machine | 276k / 89 and 360k |
| U7 Nothing by itself | `devops` | `a6c44d5302e571c13` | accepted | plan §3.9, after U0b, U4 | `analyst` `a89cb4f1a596e4840` → Pass 1: approve with suggestions, settled | 277k / 60 |
| R Rehearsal of the activation | `devops` | `a323346215cdd4210` | accepted | `docs/reviews/dev-environment-switch-evidence/activation.py`; on `88d2e175`: good pass with restore, missing graph and real crash as expected; 115 s without services (257 s at load 58); repeat on the final commit | combined review `analyst` `aecfc2094c8f4a47d` on `5b429067`: approve, no finding at the bar | — |
| M Merge of `main` into the branch, all suites | `teco` | — | accepted | merges `35c5401d`, `3808550e`, `5b429067`, `5756a3a9`, last `1fb8d9b9` (main `f01f6a69`, 2026-12-27): falkor-chat 11,466 passed, dev-env 223, 330 and 29, all passed; cpg 83 of 84 on CPython 3.12, the last one loaded the main tree's `ccg`, and its call answers as expected since the merge; planted faults in `start_falkordb.sh`: control 92 passed, `--rm` back 4 failed, save rule dropped 4 failed; into main as `8df60b05` | `analyst` `aecfc2094c8f4a47d` and `aa0b2d4b1088a0caa` (last two merges): approve | — |
| U6b Activation | `devops` | `a323346215cdd4210` | accepted | done 2026-12-27, 12:37 to 12:42, merge `8df60b05`; first `dev-env stop --yes` 3.2 s, exit 0, save confirmed; first `dev-env start` 9.0 s, exit 0, all six services up, the broker with hosted use off; copies `before.rdb` and `after-stop.rdb` in `~/.local/state/graphmind-ai-lab/backup/20261227T123724/`, kept until U9 is accepted | `teco` repeated the main checks: 8 graphs, no count lower, both checksums, six services running; stop and start of the other five services by the shipped command still belong to U9 | 287k / 18 |
| U8 Broker | `tdd-engineer` | `a8e241513ca683dd0` | accepted | `9f737888`, broker in start, status, stop with a stand-in; the real one is never started before the owner's yes | combined review `analyst` `aecfc2094c8f4a47d` on `5b429067`: approve, no finding at the bar | 272k / 169 with U5b's M3, M4 |
| U9 Acceptance | `qa-engineer` | `aeed489a35947d124` | accepted | `docs/test-plans/dev-environment-switch.md`, `docs/test-reports/dev-environment-switch-report.md`: 2026-12-27, stop 4.1 s, start by opening `teco` 10.0 s, no count lower; AC-11 complete with a fifth session the owner agreed to; 5 sessions, 20 responses, all Haiku; left to the owner: the reboot and the dashboard from another device | `teco` checked copies, counts, transcripts and the six services: accepted | 201k / 45 |
| C Close | `tdd-engineer`, `cobb`, `teco` | `a8dc8b83c0dcb2f93`, `a188b0e0654be2e5a`, `a746f4a768d065705` | accepted | four live specs, `REVIEW.md` lines, history, statuses; the owner accepted the feature on 2026-12-28; worktree and branch removed (merged, last commit `7b74809f`); still open for the owner: the reboot and the dashboard from another device | `analyst` `ae2b4e12098c55294` → needs changes, then approve | 291k / 57, 263k / 41, 196k / 42, check 339k / 49 |

## Standing limits, in every brief

- No running service is stopped, started, restarted, reset or written to: ports 6379, 8200, 6390, 8000, 8300, 3000. Tests use throwaways only; `ws:test` of the live database is not a test target.
- No code-loading variable is planted in the user manager. No real Anthropic key, no hosted or paid call, except U0a's few short Claude Code sessions, on Haiku, and U0c's two.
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

**U0c, `headersHelper`** (two sessions on Haiku, 7 model responses): clearly works. With the helper, a server up 15 s and 20 s after the opening was connected without `/mcp`; the last attempt comes at about 23 to 24 s, so one up at 25 s still needs the reconnect. The control without the helper gave up at about 9 s. The session answered a typed message at 7 to 8 s while the server was down, and a server already up costs about 0.3 s more on that connection only. No owner step. Goes into plan §3.4 and U6a. Left behind: two more transcripts.

## Answered by the stakeholder

- 2026-12-24 — badge on the agents' server (U1's gate, M1)? → A neutral "workflow engine off" instead of "Not ready". Recorded in AC-4 on `main` by the coordinator, picked up with the merge; built as U1b.
- 2026-12-24 — measure `headersHelper` (plan §3.4)? → Yes, two short Claude Code sessions on Haiku and no more. If it does not clearly work, it is left out and the `/mcp reconnect` message stays.

## Learnings collected

- Claude Code 2.1.358: `asyncRewake` with exit 0 loses its output; `async: true` delivers context on the next typed turn; frontmatter `mcpServers` win over `.mcp.json` for the session's own agent; a failed HTTP server is not retried by a tool call, `/mcp reconnect <name>` works; `SessionStart` does not fire for a delegate; no time limit applies to `async: true` hooks.
- Ubuntu's AppArmor limit on user namespaces: a user unit with `ProtectKernelModules=`, `ProtectClock=` or `CapabilityBoundingSet=` fails with exit 218; settings that need a mount namespace are silently without effect.
- `docker wait` prints the container's exit code, its own status says nothing; `redis-cli` exits 0 on an error reply; a SIGSEGV sent to process 1 of a container often does not end it.
- A lock descriptor closed for the child loses the lock when the parent is killed while the child goes on; `flock` on the directory itself leaves no lock file.
- `timeout` on a mutation runner kills it before it restores the file: limit the test process instead, or mutate a copy.
- From 2026-12-25 on the hosted-key guard (GAL-F0079) may be active in the owner's settings and judge every agent's commands, `HOME=` on a command line included. A refusal is reported with command and text, never worked around.
- `ccg/gitsafe.py` refuses a linked worktree (its `.git` is a file), so ccg's staleness check and `test-ccg-refresh.sh` fail there.
