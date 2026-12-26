# Environment start/stop command: coordination

> **Status:** active · **Owner:** `teco` · **Tracks:** `GAL-F0080` · **Reviews:** `docs/reviews/dev-environment-switch.md` · **Item:** `GAL-F0080`

Plan (units, order, tests, limits): `docs/plans/dev-environment-switch.md`. Requirements: `docs/requirements/dev-environment-switch.md`. Baseline sha: `3e6732ff`. Branch `dev-environment-switch`, worktree `/home/mauricio/prg/graphmind-ai-lab-dev-env`. Build approved by the stakeholder on 2026-12-24 up to the live gate; nothing live is approved.

This ledger is on the branch, so the coordination graph does not mirror it until the merge. It is not synced by hand: that would write to the live database.

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| U0a Claude Code probes | `cobb` | `a8dca391c8cb4ed08` | accepted | results below, plan §4.1 | `analyst` → Pass 5: approve | 202k / 53 |
| U0c `headersHelper` measurement | `cobb` | `a8dca391c8cb4ed08` | delivered | result below; into plan §3.4 and U6a only if it clearly works | `analyst` with U6a → — | — |
| U0b Database and unit proofs | `devops` | `a94439fe268f73670` | accepted | `docs/reviews/dev-environment-switch-evidence/`, plan §4.2 | `analyst` → Pass 2: approve with suggestions, all settled | 303k / 82 |
| P Plan revision after the probes | `architect` | `a8e99c2584249d32e` | accepted | `docs/plans/dev-environment-switch.md` §3.2, §3.4, §3.5, §3.9, §5 | `analyst` → Pass 5: approve with suggestions, folded in; re-read at U6a | 171k / 25 |
| U1 No sample data | `tdd-engineer` | `aac03046d00d2e05b` | accepted | plan §3.8, `server_venv.sh` | `analyst` → Pass 1: approve with suggestions, settled; M1 answered, built as U1b | 204k / 108 |
| U1b Badge: "workflow engine off" | `tdd-engineer` | `a236466368e43699d` | accepted | readiness reply, `falkor-chat/web/`, tests; after U2 (same files) | `analyst` → Pass 1: approve with suggestions, settled | 197k / 40 |
| U2 Drain and count | `tdd-engineer` | `a5e5c6a89dc25d03a` | accepted | plan §3.5, after U1 | `analyst` + `devops` → both approve with suggestions, settled, except devops m1 and two comments: the edits were denied by the permission check, question with the stakeholder | 314k / 78 + 151k / 42 |
| U2b Leftover drain is visible | `tdd-engineer` | `a07467002cd845e86` | accepted | warning, log line, refusal text name the file and `dev-env start`; edits approved by the stakeholder after a permission denial (relayed by the coordinator) | `analyst` → Pass 1: approve with suggestions, wording settled | +30k |
| U3 ccg | `tdd-engineer` | `af6c6458f20ee0dd1` | accepted | plan §3.6, beside U1 and U2 | `analyst` → Pass 2: approve with suggestions, settled | ~240k / 175 |
| U4a `start` | `tdd-engineer` | `afd66b0c3d4c25839` | accepted | `dev-env/`: config, identity, launch, lock, harness | `analyst` Pass 2, `devops`, `security-expert`: approve with suggestions; rest in U4c and U5b | 124k / 96 |
| U4b `status`, notes, rebuild, documents | `tdd-engineer` | `afd66b0c3d4c25839` | accepted | `dev-env/`, root `AGENTS.md`, registry, golden file, cold start time; after U4a | `analyst` `a2e869570b7359644`, `devops` `aad9fe443098380ee`, `security-expert` `a7daeb41b8518c6f6` Pass 2: approve with suggestions; rest in U4c (m4, m6, m7, S10 to S14) and U5b (m1, m2, m3) | 344k / 231 with U4a |
| U4c Review leftovers | `tdd-engineer` | `a11f1b521d234ea70` | gated | findings of the U4 re-gate; missing image is pulled within the limit; public read-only check in `ccg.store.ready`; after the re-gate | one gate with U5b on `9cc59bcd`: `analyst` `ab12b73e2e1ed29c0`, `devops` `a30dd5725c9c89228`, `security-expert` `a7daeb41b8518c6f6` → — | 209k / 135 |
| U5a `stop`: list, question, drain | `tdd-engineer` | `a88be2b4b404ce536` | gated | plan §3.5 steps 1 to 5, `cypher-mcp/docker-run.sh` label | `analyst` `aa14fd41bd66553ae` Pass 1: needs changes (M1 to M3), fixed with U5b; `devops` with U5b → — | 199k / 147 |
| U5b `stop`: services, databases, report | `tdd-engineer` | `a88be2b4b404ce536` | gated | plan §3.5 steps 6 to 9, shutdown mark in `start`; same agent after U5a | Pass 1 needs changes, fixed in `88d2e175`; Pass 2 `analyst` `aa854fcbaf79aedbb` needs changes (M3, M4 new; all earlier fixed), fixes by U8's agent `a8e241513ca683dd0`, then Pass 3 | 210k / 20, fixes 137k / 194 |
| U5c Database crash | `devops` | `a79ad7efe3953871d` (study), `a8e241513ca683dd0` (code) | in-flight | cut to a version without a record file: the ended container's log proves a save | in the one combined review | 280k / 51 |
| U5d Save every 5 minutes, crash log kept: plan and script | `architect` `a18c8962492793ec4`; `tdd-engineer` | `a18c8962492793ec4`, `a8152e843dd5662c0` | in-flight | owner decision of 2026-12-25 (FR-12, AC-12): plan version 10; `falkor-chat/scripts/start_falkordb.sh` with its test; the `dev-env` half is U5c; measured: 2 of 50 saves above the 0.5 s limit at load 38 to 49, 5 minutes kept by the coordinator on the owner's decision | plan accepted; code in one combined review of U5b's last fixes, U5c, U5d, U8 and the merge (scope cut by the coordinator, 2026-12-25) | architect 230k / 34, `devops` 223k / 69 |
| U6a Agents | `cobb` | `a12d72d9329f1460a` | accepted | plan §3.4, §3.7, §4.3, after U0a, U5 | `analyst` `a7e3301ef9e156d2d` Pass 2, `security-expert` `ac616cdc9ccb14fac` recheck: approve with suggestions, the six last points settled by `cobb` `aa5fa8d82ad3d690a`; audit checks 17, 18 to repeat on a quiet machine | 276k / 89 and 360k |
| U7 Nothing by itself | `devops` | `a6c44d5302e571c13` | accepted | plan §3.9, after U0b, U4 | `analyst` `a89cb4f1a596e4840` → Pass 1: approve with suggestions, settled | 277k / 60 |
| R Rehearsal of the activation | `devops` | `a323346215cdd4210` | gated | `docs/reviews/dev-environment-switch-evidence/activation.py`; on `88d2e175`: good pass with restore, missing graph and real crash as expected; 115 s without services (257 s at load 58); repeat on the final commit | in the one combined review | — |
| M Merge of `main` into the branch, all suites | `teco` | — | in-flight | merges `35c5401d` and `3808550e` (main `5673fbb4`); after the first: falkor-chat 4,572 passed, its one failure fixed; dashboard 2 failures also on main; last merge before the gate | `analyst` at the last merge; after `3808550e` 7,412 passed, 17 failed, all from the storefront's half-committed order and shipping change on `main` (its test updates are uncommitted there) | — |
| U6b Activation | `devops` | — | queued | live gate: the owner's yes needed | — → — | — |
| U8 Broker | `tdd-engineer` | `a8e241513ca683dd0` | gated | `9f737888`, broker in start, status, stop with a stand-in; the real one is never started before the owner's yes | in the one combined review | 272k / 169 with U5b's M3, M4 |
| U9 Acceptance | `qa-engineer` | — | queued | live gate: the owner's yes needed | — → — | — |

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
