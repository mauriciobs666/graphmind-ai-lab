# Dashboard — Coordination

> **Status:** active · **Owner:** `teco` · **Tracks:** `GAL-F0056` · **Reviews:** `docs/reviews/dashboard.md`

Requirements (Ready for design, stakeholder-confirmed 2026-12-19): `docs/requirements/dashboard.md`. Scope: design, build and QA of the new `dashboard/` component (FR-1..FR-11, AC-1..AC-9). Home `dashboard` declared in `.work-items/project.json` 2026-12-19.

Documentation-impact scan: root `AGENTS.md` (Structure + Component docs, rewritten at close), `dashboard/README.md` and `dashboard/AGENTS.md` (build units), `dashboard/docs/HISTORY.md`/`BACKLOG.md` (close), a live spec (owed at feature close, not by build units). No user manual flagged (view-only dashboard; revisit at close).

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| U1 design | `architect` | `a6fe4f21c20f5daed` | accepted (rev 4; plan buildable, Q1-Q5 open for stakeholder, defaults stated) | `docs/plans/dashboard.md` | `analyst` `ad1db6d1fb611ab9c` Pass 1 approve w/ suggestions (M1-M5), Pass 2 approve w/ suggestions (n1-n7), Pass 3 approve w/ suggestions, buildable (N1-N5 folded into rev 4; no Pass 4 run: the fold implements Pass 3's prescribed fixes, each carried by a gate check/mutant); `security-expert` `a4ceb6cea016bbefd` `docs/reviews/dashboard-security.md` approve w/ suggestions (M1-M4 folded) | 253k/59 + 271k/16 tok/tools (cumulative) |
| D1 foundation | `coder` | `aed93907eb30f3527` | accepted | `dashboard/` (pyproject, setup.sh, config, model, interfaces; 46 tests, teco re-ran green + 1 own mutant killed) | analyst `aeb7a168e66486818` `docs/reviews/dashboard-d1.md` Pass 1 approve w/ suggestions (M1 int parse, M2 pinned defaults) fixed (123 tests); Pass 2 approve; committed | 113k / 24 |
| D2 scheduler, compose | `tdd-engineer` | `adf6a4d0b5f1d2997` | accepted | `dashboard/dashboard/scheduler.py`, `compose.py` (44 tests, 21 mutants) | analyst `a5a72a7da88c96c75` `docs/reviews/dashboard-d2.md` Pass 1 approve w/ suggestions (M1 age clamp fail-open, M2 shared-budget), Pass 2 approve; committed. Proposed REVIEW.md line (a freshness check that clamps negative/non-finite age must be fed future stamp, NaN, inf, wrong-clock stamp) held for close; D3 must give each probe its own deadline < 12 s and return service-unhealthy, never raise | 102k / 16 |
| D3 health probes | `tdd-engineer` | `ae6516136f6f08ca3` | delivered | `checks/probe_*.py`, `tests/live/measure_cypher_probe.py` (100 + 8 live tests, 26 mutants; probe 1.6 s median; written implementation-first, proven by mutants) | analyst `afb30c00e0518d977` `docs/reviews/dashboard-d3.md` Pass 1 needs changes (M1 http no total deadline, M2 mcp 12.32 s path), Pass 2 approve w/ suggestions (N1 shutdown leak test, N2 flaky timing bounds: fixes requested); `Config.path` lands in D7 | 190k / 45 |
| D5 server | `coder` | `a5c23e5b5f06b5109` | accepted | `server.py` (125 tests, 20 mutants; note: it ran `ruff format .` across other units' files) | analyst `a1242a36ded3dddcb` `docs/reviews/dashboard-d5.md` Pass 1 needs changes (B1 no total deadline, M1 watchdog), Pass 2 approve; committed. Plan §4.2 needs one added sentence on /static rules (flat names, allowlisted extensions); D7 must pass monotonic start and the scheduler's clock | 130k / 19 |
| D6 web page | `frontend-engineer` | `a0c34a700c9ecfa78` | accepted | `web/*`, 4 fixtures, 22 tests | analyst `a20f20622e4b90e98` `docs/reviews/dashboard-d6.md` Pass 1 approve w/ suggestions (M1 validation fail-open, M2 focus scroll), Pass 2 approve; committed; D5 favicon 204 done | 126k / 44 |
| D4a waiting, read plumbing | `coder` | `af23d23d1aedf447a` | accepted | `readonly.py`, `identity_ro.py`, `checks/waiting.py`, `tests/live/measure_waiting.py` (130 tests, 22 mutants; real-tree: 13 needs-changes, 10 subjects found, 2 closed (kaizen-team-distillation-u1/u4 via cited path, doubtful), 11 shown; plan §2 numbers and §4/§3.4 INFO allowlist to restate) | analyst `a9008679282a609e3` `docs/reviews/dashboard-d4a.md` Pass 1 needs changes (B1 step-3 false closes, M1 plan claim wrong, M2 timeouts unpinned), Pass 2 approve w/ suggestions; committed. Real tree: 13 needs-changes reviews shown, all-clear reachable by owner action. Plan corrections owed (§2 counts, §3.1 step 3 keep-open-only, §3.4(c) INFO, §4.2 /static, Config.path) | 333k / 165 |
| D4b blocked, drift, assembly | `coder` | `aa8288b37e637257a` | accepted | `checks/blocked.py`, `drift.py`, `coordination.py` (full suite 644 passed; 12 mutants killed; empty-graph sentinel; one hand-restored mutation run) | analyst `a9008679282a609e3` `docs/reviews/dashboard-d4b.md` Pass 1 needs changes (B1 leftover `return []` mutation in drift.py found on disk; M1 Waiting clear over half-synced graph), Pass 2 approve w/ suggestions; committed | 215k / 59 |
| D7a wiring, ops (code) | `coder` | `ab8958241fc47d310` | accepted | `__main__.py`, `registry.py`, `run.sh` (`python -I`), `deploy/dashboard.service` (`RestartPreventExitStatus=2`), `Config.path` (realpath entries), golden = real compose, `tests/e2e/measure_latency.py`; 777 passed (re-run by me); e2e AC-1 15 s / AC-5 17 s to the API (analyst re-ran: 15.03 / 17.04); systemd verified on a transient copy; WSL-restart/linger left to owner | analyst `a158b2c671859ce0d` → Pass 1 + 2 approve w/ suggestions, fixes applied (`docs/reviews/dashboard-d7.md`); committed | — |
| D6b title align | `frontend-engineer` | `a0c34a700c9ecfa78` | accepted | page + fixtures say "Execution" (ruled by plan §11 and compose.AREA_TITLES), tied by two tests | in D7 gate | — |
| D7b docs | `coder` | `a741d81ae5bddcd54` | accepted | `dashboard/README.md`, `AGENTS.md`, `CLAUDE.md`, `docs/BACKLOG.md` (8 items, IDs owed), `docs/HISTORY.md` | analyst Pass 2 A approve w/ suggestions, fixed; committed | — |
| QA test plan | `qa-engineer` | `ab43d2c21b8ee19fb` | accepted | `docs/test-plans/dashboard.md` | analyst Pass 2 B approve w/ suggestions, fixed; committed | — |
| QA execution | `qa-engineer` | `a4d155a2b0cfb303b` | accepted | `docs/test-reports/dashboard-report.md` (26/28 pass; TP-071 owner-run, TP-091 owner-gated; defects D1-D3 fixed) | — | — |
| Security final pass | `security-expert` | `aded4db1aefbe4e39`, `abb399340a35c6c38`, `aa9a98932a572502e` (three overlapping runs; first two stalled) | accepted | `docs/reviews/dashboard-security.md` Pass 2: major M5 (quadratic redaction regex) found and fixed; hardening added | analyst re-gate Pass 3/4 → approve w/ suggestions | — |
| Close: live spec, REVIEW.md lines, root AGENTS.md, HISTORY | `coder` `a9edbfe394405ea78` + teco | — | accepted | `dashboard/docs/DESIGN.md`; `REVIEW.md` +3 lines (all widening); root `AGENTS.md` rows; `dashboard/docs/HISTORY.md` | `docs/reviews/dashboard-impl.md` Pass 4 approve w/ suggestions | — |
| D8 gates (done: QA, security; devops consult skipped, unit hardening verified by security/analyst, firewall is owner-run) | `qa-engineer` test plan + report vs AC-1..AC-9; `security-expert` final pass; `devops` narrow consult | — | queued | after D7b | — | — |

Paused 2026-12-19 before build: stakeholder questions Q1-Q5 (`docs/plans/dashboard.md` §11) relayed to the caller; Q2 (literal FR-6/FR-7 makes the all-clear state unreachable today) is to be answered before D4a, Q4 (Windows firewall + separate-device check) gates AC-7 and the feature close, Q5 (redaction of credential-shaped strings in question text) before D4a. D1, D2, D3, D5, D6 do not depend on the answers.

2026-12-19 stakeholder answers (relayed by caller, requirements commit 2acf221d): FR-6(c) narrowed to still-open documents; FR-7 coverage line required; FR-12 redaction added (AC proposed by plan, to be added to requirements by the requirements owner); Q3 alarm as specified; Q4 owner-run firewall check keeps AC-7 unverified. Plan revision relayed to architect `a6fe4f21c20f5daed`; D1 dispatched in parallel (unaffected).

Plan rev 5 accepted: analyst Pass 4 (FR-6(c) rule, coverage line, AC-10, owner checklist) approve with suggestions, M-A..M-C folded; no Pass 5 owed. Proposed AC-10 (FR-12) is in the plan for the requirements owner.

## Restyle round (GAL-F0056, FR-13/FR-14/AC-11/AC-12; plan `docs/plans/dashboard2.md`)

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| Requirements review | `analyst` | `a20f20622e4b90e98` | accepted | `docs/reviews/dashboard.md` Pass 3 (needs changes on wording; defaults taken provisionally) | — | — |
| Plan delta | `architect` | `a6fe4f21c20f5daed` | accepted | `docs/plans/dashboard2.md` | gate skipped: page-only delta, gated on the diff | — |
| R1 build | `frontend-engineer` | `a0c34a700c9ecfa78` | accepted | `web/*`, tests, generated fixtures, screenshots | `docs/reviews/dashboard-restyle.md` Pass 1-3 approve w/ suggestions | — |
| R2 QA | `qa-engineer` | `a4d155a2b0cfb303b` | accepted | report `## Restyle round` + re-run | pass, no defect | — |
| R4 sign-off | stakeholder | — | queued | screenshots in `docs/test-reports/dashboard-restyle-evidence/` | — | — |


## Guidance round (GAL-F0056, FR-15/AC-13/FR-3; plan `docs/plans/dashboard3.md`)

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| Plan delta | `architect` | `ac12c1f0048ebed90` | accepted | `docs/plans/dashboard3.md` (35-row guidance table; `Finding.paths` additive field; `sync --confirm coordination`) | analyst `a7f53b1620c329642` `docs/reviews/dashboard-guidance-plan.md` Pass 1 needs changes, Pass 2 approve w/ suggestions (N1-N5 folded) | — |
| AC-13 amendment | `tico` | `a321a755a65b660f8` | accepted | `docs/requirements/dashboard.md` (command text, received-whole rule; two decision-log entries to confirm with product owner) | — | — |
| G1 contract | `tdd-engineer` | `adce3c0dac026245b` | accepted | `Finding.paths`, `is_whole_path`, `drift.py` (984 tests) | analyst `a1e44c880972dbb2a` `docs/reviews/dashboard-guidance.md` G1 approve w/ suggestions, fixed | — |
| G2 page | `frontend-engineer` | `a9cfeb52c6fc099f2`, fixes `a2d15e382564b860f` | accepted | `web/guidance.js`, `app.js`, `style.css`, tests (1056 passed) | analyst `a92e2716c42316a44` G2 approve w/ suggestions (M1 backticks fixed); security m1/m2 fixed | — |
| QA | `qa-engineer` | `a3761ff5c4cde0152` | accepted | `docs/test-reports/dashboard-report.md` "Guidance round": pass; O-1 (caused routine row can precede an unrelated urgent one in Health) for product owner | — | — |
| Security look | `security-expert` | `a694f706592f82406` | accepted | `docs/reviews/dashboard-guidance-security.md` | Pass 2 approve | — |
| Close | spec `coder`-type writer `a2d15e382564b860f` + teco | — | accepted | DESIGN §2.2/§5.3/§12, HISTORY; dashboard restarted (pid 376464) | `docs/reviews/dashboard-impl.md` Pass 5-6 approve | — |

## Initiatives-page round (GAL-F0057; requirements `docs/requirements/dashboard-initiatives.md`; plan `docs/plans/dashboard4.md`)

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| Plan delta | `architect` | — | in-flight | `docs/plans/dashboard4.md` | — | — |
