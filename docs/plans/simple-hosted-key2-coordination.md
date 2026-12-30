# Simple hosted key, third step (limits, agent-started runs): coordination

> **Status:** archived · **Owner:** `teco` · **Tracks:** `GAL-F0079` · **Extends:** `docs/plans/simple-hosted-key-coordination.md` · **Reviews:** `docs/reviews/simple-hosted-key.md`

Plan (units, tests, owner steps): `docs/plans/simple-hosted-key2.md`. Requirements: `docs/requirements/simple-hosted-key.md` FR-13, FR-14, AC-16. Go-ahead by the stakeholder on 2026-12-29. Baseline sha: `8ccbefa0`.

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| L1 Gateway limits | `tdd-engineer` | `adc9fa41e8763bb0a` | accepted | plan §4 L1 and impl Pass 20 m1; gateway suite 4051 passed, 3 failed (not L1); simple-key tests after the fix 1408 passed | `analyst` `a064cdaa0f8407c8e` → approve with suggestions (impl Pass 20); `security-expert` `acfcd55b050448dae` → approve with suggestions (security Pass 13) | 255k / 60; gates 146k, 131k |
| L2 ccg broker | `tdd-engineer` | `ab77a9d60830300cf` | accepted | plan §4 L2; simple-key, front and entry-code files 726 passed; whole cpg suite not run; broker restarted after the commit | `analyst` `a064cdaa0f8407c8e` → needs changes (impl Pass 22, M1 test-only), closed, gate final; m1 (status says hosted=on with no limits) open | 238k / 60 |
| L3 model-bench | `coder` | `a19d0ef0fd73d5cef` | accepted | plan §4 L3; `b86e785c`; model-bench 5121 passed after the fixes (one survivor: turn and ending of a kept reply fixed to constants stays green) | `analyst` `a064cdaa0f8407c8e` → approve with suggestions (impl Pass 21) | 178k / 25; gate 195k |
| L4 Agent-started runs, guard | `tdd-engineer` | `adab2a9fb3e6f9e22`, fixes `a245a778926ed8139` | accepted | plan §4 L4; model-bench 5127 passed; guard and owner-command files 1663 passed; full gateway run before the fixes: one known failure after a short-path rerun | `analyst` `ae118b77972a917c8` → approve with suggestions (impl Pass 23); `security-expert` `a94d5b42a8543fbb7` → approve with suggestions (security Pass 14), M1 and n3 closed; re-check: both fixed, commit allowed (one backlog nit); `cobb` `aa6fdf0dfd4d5a975` → approve with suggestions | 284k / 83; fixes 93k; gates 122k, 219k, 84k |
| C1 Live specs | `coder` | `a1f95338c700e9d6b` | accepted | `llm-gateway/docs/DESIGN.md`, `model-bench/docs/DESIGN.md`, `FORMATS.md` | `analyst` `aeb42d9bbd6b8358c` → approve with suggestions (impl Pass 24), findings fixed by `teco` | 339k / 54; gate 220k / 37 |
| C2 `REVIEW.md`, history, backlog, archived flips | `teco` | — | accepted | 16 + 3 lines added verbatim, none narrowing (compared by script); no prunes | none (mechanical) | — |

## Standing limits

In every brief: no hosted or paid call; no real key read, asked for or used; no paid model-bench run or paid ccg question; stubs only. Nothing under `~/.config/llmgateway/`, `~/.claude/settings*.json` or `~/.claude/hooks/hosted_guard.py` is read or edited; a guard refusal is reported, never worked around. No `simple-key setup|key|guard|limit|apply-ccg` or `confirm-content`. No default amount in code. No service stopped or restarted, except the broker after a committed and reviewed change. No learning is ingested (ingestion calls a paid model): learnings come back in reports. `BACKLOG.md` only with the Edit tool.

## After the close

Closed on 2026-12-30. Leftovers are in `docs/BACKLOG.md` and `llm-gateway/docs/BACKLOG.md`; the dashboard page is `GAL-F0083`. `docs/plans/simple-hosted-key.md` §5 step 6 (hosted runs are the owner's alone) is superseded by `docs/plans/simple-hosted-key2.md` and the live spec.
