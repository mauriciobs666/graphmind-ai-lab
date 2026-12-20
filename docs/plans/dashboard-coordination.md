# Dashboard — Coordination

> **Status:** active · **Owner:** `teco` · **Tracks:** `GAL-F0056` · **Reviews:** `docs/reviews/dashboard.md`

Requirements (Ready for design, stakeholder-confirmed 2026-12-19): `docs/requirements/dashboard.md`. Scope: design, build and QA of the new `dashboard/` component (FR-1..FR-11, AC-1..AC-9). Home `dashboard` declared in `.work-items/project.json` 2026-12-19.

Documentation-impact scan: root `AGENTS.md` (Structure + Component docs, rewritten at close), `dashboard/README.md` and `dashboard/AGENTS.md` (build units), `dashboard/docs/HISTORY.md`/`BACKLOG.md` (close), a live spec (owed at feature close, not by build units). No user manual flagged (view-only dashboard; revisit at close).

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| U1 design | `architect` | `a6fe4f21c20f5daed` | accepted (rev 4; plan buildable, Q1-Q5 open for stakeholder, defaults stated) | `docs/plans/dashboard.md` | `analyst` `ad1db6d1fb611ab9c` Pass 1 approve w/ suggestions (M1-M5), Pass 2 approve w/ suggestions (n1-n7), Pass 3 approve w/ suggestions, buildable (N1-N5 folded into rev 4; no Pass 4 run: the fold implements Pass 3's prescribed fixes, each carried by a gate check/mutant); `security-expert` `a4ceb6cea016bbefd` `docs/reviews/dashboard-security.md` approve w/ suggestions (M1-M4 folded) | 253k/59 + 271k/16 tok/tools (cumulative) |
| D1..D8 build | per plan §5 | — | queued | `dashboard/` | per-unit analyst gates | — |

Paused 2026-12-19 before build: stakeholder questions Q1-Q5 (`docs/plans/dashboard.md` §11) relayed to the caller; Q2 (literal FR-6/FR-7 makes the all-clear state unreachable today) is to be answered before D4a, Q4 (Windows firewall + separate-device check) gates AC-7 and the feature close, Q5 (redaction of credential-shaped strings in question text) before D4a. D1, D2, D3, D5, D6 do not depend on the answers.
