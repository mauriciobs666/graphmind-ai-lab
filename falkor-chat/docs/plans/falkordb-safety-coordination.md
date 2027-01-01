# FalkorDB safety: coordination

> **Status:** active · **Owner:** `teco` · **Tracks:** GAL-I01-D0006, GAL-I02-K0004

Goal: close the database's network exposure and turn on durable writes without losing data, built from
`falkor-chat/docs/plans/falkordb-safety.md`. Build in the worktree
`/home/mauricio/prg/graphmind-ai-lab-falkordb-safety` (branch `falkordb-safety`); nothing reaches the
main checkout before the rehearsal, the `analyst` review and step 0. Nothing on the running database
changes without the stakeholder.

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| D1 design and runbook | `architect` | `aec0d8eb0ca228e90` | accepted | `falkor-chat/docs/plans/falkordb-safety.md` | `analyst` → Pass 3 approve with suggestions; n1 open for U4 | 264k / — |
| D2 design review | `analyst` | `aa6e10a323d70441c` | accepted | `falkor-chat/docs/reviews/falkordb-safety.md` (Passes 1–3) | — | 238k / — |
| U1 AOF checks on throwaways | `graph-dba` | `a1919232bf663eb20` | in-flight | worktree `falkor-chat/docs/reviews/falkordb-safety-evidence/u1-aof.md`. Check 2 failed (constraint DDL in the AOF aborts startup; teco reproduced it): §3.2 returns to `architect`. Newer engines (v4.24.1, 6.4.2) fix all three, but v4.18.11 cannot load their files | integration check (crash reproduced) → accepted findings | 249k / 34 (second run) |
| U2a network half of U2 (n2) and U3 MCP side | `devops` | `af7120c0c6c0dea6c` | delivered | branch `falkordb-safety` `fb9026ae`; teco re-ran 183 tests, one mutation red | `analyst` `ac40a025335b798cd` → needs changes (M1–M3, m1), `falkor-chat/docs/reviews/falkordb-safety-impl.md`; M1 ruled by `architect` `a9dc8a80efa099486` (compare content; `111827bb`). Fixing: M1/M2 `devops` `a7e88811c6f57f680`, M3 and `rehearse.sh` committed on the branch (`a95706c34c4350246`, 251k / 16). New inventory `73529407` (198k / 62; teco re-ran 323 tests); Pass 2 → approve with suggestions; M4, m1, n1 open | 264k / 43 |
| U1r revise the plan: network stage first, AOF options | `architect` | `ac0d71d8f13466640` | delivered | plan, in the worktree: stage 1 network, stage 2 AOF (owner's choice); fixing Pass 6 | `analyst` `afef15be0b59f089c` Pass 6 → needs changes (B2, M7, M8, M9, 6 minor); fixed; Pass 7 approve with suggestions (4 minor text points being applied) | 204k / 22 |
| U2b AOF and memory half of U2 | `devops` | — | paused | waits for U1r and the owner's choice | `analyst` → — | — |
| U4 rehearsal script, run after step 0 (n1, m11) | `devops` | `a95706c34c4350246` | delivered | worktree `falkor-chat/docs/reviews/falkordb-safety-evidence/rehearse.sh`; written, never run (waits for step 0); dev-env unit 223 and stub 332 OK, cypher-mcp live 11 passed; dev-env sandbox suite not run (no venvs in worktree). Two runbook points relayed to `a9dc8a80efa099486` | `analyst` → — | — |
| U5 step 0, merge, runbook | owner / `teco` | — | queued | plan §6 | — | — |
| U6 close | `coder` / `teco` | — | queued | plan §4 U6 | `analyst` → — | — |

## Handoff

2026-12-31: the stakeholder agreed to start `teco` on the build, stopping before anything touches the live
database. From here this ledger is `teco`'s.

## Where it stands (2027-01-01)

Stage 1 (network) is built and reviewed on branch `falkordb-safety`, worktree
`/home/mauricio/prg/graphmind-ai-lab-falkordb-safety`; nothing is merged. The current plan and reviews
are the worktree's copies, not this checkout's.

- Next: the stakeholder runs step 0 (worktree plan §6). Then `devops` runs `rehearse.sh` (never run),
  §6 is corrected from its transcript, `analyst` checks that, and `teco` merges.
- Open before the runbook's step 3: review M4 (`falkordb-safety-impl.md` Pass 2: relationship paging is
  slow on many edges; 10,000-row page for relationships; state the duration in §6).
- Open minor: review m1 (new-install marker follows the Docker context), n1 (`rehearse.sh` guard takes a
  relative or `~/.config` work folder). `dev-env` sandbox and dashboard live suites not run; one stale
  dashboard live test (`…_docker_unreachable_…`).
- Stage 2 (AOF): waits for the stakeholder's choice of A, B or C (worktree plan).
- At close: apply the reviews' proposed `REVIEW.md` lines; n2's never-revert rule goes with stage 2.

## Open (at handoff)

- Implementation (plan units U1–U6) is `teco`'s, on the stakeholder's word. It carries review nit n1: run the
  rehearsal script once against port 6379 to show that it refuses, and add
  `~/.local/state/graphmind-ai-lab/db-logs` to the values it refuses.
- Stakeholder approved the 2 GB memory ceiling (2026-12-31). No second computer at present:
  GAL-I01-D0006-T01.
- Stakeholder: the WSL2 computer is still in use and must be covered as well as this laptop (2026-12-31;
  no change to the plan). Its Docker setup is not yet reported.
- Stakeholder: a `git pull` on the WSL2 computer cannot be relied on not to happen (2026-12-31), so an
  unprepared pull must be harmless. D1 revised for it (`aec0d8eb0ca228e90`); `analyst` Pass 4
  → needs changes (M5, M6, 4 minor); revised; Pass 5 approve with suggestions.
- Carried to implementation from Pass 5: m11 (the runbook's resume test must ask whether `falkordb-dev` is on
  `graphmind-db`, not look for `172.17.0.1`; fix before the stakeholder runs the runbook) and n2 (compose
  overlay header "converted computers only"; the never-revert rule goes into `falkor-chat/AGENTS.md` with the
  code). n1 is in the plan.
- Stakeholder: the time of the runbook.
