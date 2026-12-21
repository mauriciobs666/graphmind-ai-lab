# Dashboard initiatives page — coordination ledger

> **Status:** archived · **Owner:** `teco` · **Tracks:** GAL-F0057

State of record for the initiatives-page round (requirements `docs/requirements/dashboard-initiatives.md`, plan `docs/plans/dashboard4.md`). The first-page rounds are in `docs/plans/dashboard-coordination.md`.

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| Plan delta | `architect` | `ac31ef11da4061c4f` | accepted | `docs/plans/dashboard4.md` (U1-U7, strictly sequential) | analyst `a80f84e2412706b7b` `docs/reviews/dashboard-initiatives-plan.md` Pass 1 needs changes (B1 Delivered rule, M1-M7), Pass 2 approve w/ suggestions (P2-1..4 folded) | — |
| U1 contract | `tdd-engineer` | `a7cabe9d64d8c0d14` | accepted | `model.py`, `compose.py`, `registry.py`, fixtures (1113 passed, 42 mutants) | analyst `a19a313476ea68d72` `docs/reviews/dashboard-initiatives-impl.md` `## U1` in flight | — |
| U2 efforts | `tdd-engineer` | `a17c06fddd51da577` | accepted | `checks/efforts.py`, `waiting.py` kinds; gate fixes committed (1390 passed) | analyst `afc81de0853969da0` `docs/reviews/dashboard-initiatives-impl.md` `## U2` needs changes (B1 story refs, M1 history files, M2 bare legacy IDs), fixed; Pass 2 in flight | — |
| U3 git dates | `coder` | `ad3f18830ec2aaa06` | accepted | `checks/gitdates.py` (Pass 3 approve w/ suggestions; filter-driver blocker fixed) | analyst `a7fc13a1396b8252a` `## U3`..`U3 Pass 3` | — | `checks/gitdates.py` | analyst `a7fc13a1396b8252a` `## U3` approve w/ suggestions (M1 staged files, M2 replace refs, M3 vacuous tests) | — |
| U4 assemble | `tdd-engineer` | `ab06dc407d5ba16a6` | accepted | `checks/initiatives.py`, registry, guidance entries | analyst `a67473d8b67e06778` `## U4`/`U4 Pass 2` approve w/ suggestions; N1-N3 fixed | — |
| U5 shell | `frontend-engineer` | `aca4913398d8fe711` | accepted | analyst `a2d3cea8eb4a039a2` `## U5`/`U5 Pass 2` approve w/ suggestions | nav, hash route, controls, localStorage helper (no `initiatives.js`) | analyst `a2d3cea8eb4a039a2` `## U5` needs changes (M1 page 1 scrolls sideways under 412 px) | — |
| U6 view | `frontend-engineer` | `aca4913398d8fe711` | accepted (fixes committed) | `web/initiatives.js`, `tests/test_initiatives_page.py` | analyst `a2d3cea8eb4a039a2` `## U6` approve w/ suggestions; m1-m3 fixed | — |
| U7 guards + evidence | `frontend-engineer` | `ace0100dd01fbf988` | accepted (d7a7761d, 1984 passed) | allowlist scan, AC-13 both views, screenshots | analyst `ace6cff68e3b7abaa` `## U7` approve w/ suggestions; M1, m1-m4 fixed | — |
| Security pass | `security-expert` | `a5837e101e2549068` | accepted | `docs/reviews/dashboard-initiatives-security.md` | `docs/reviews/dashboard-initiatives-security.md` Pass 2 approve w/ suggestions; R2 fixed, R3 stated limit | — |
| QA | `qa-engineer` | `aa42ac5dcefb831c7` | accepted | `docs/test-reports/dashboard-report.md` `## Initiatives round` | qa `docs/test-reports/dashboard-report.md` `## Initiatives round`: pass, no S1-S3, AC-7 open (deferred) | — |
| Spec/docs close | `tdd-engineer` | `abb79e3faf1c3f2aa` | accepted | `dashboard/docs/DESIGN.md`, README, AGENTS | analyst `af3ded160090956de` `docs/reviews/dashboard-impl.md` Pass 7 needs changes, Pass 8 approve | — |

Requirements wordings (FR-2, FR-7) confirmed by the stakeholder 2026-12-21 (commit `ef63d652`); build unpaused. U2-U7 queued, strictly sequential per `docs/plans/dashboard4.md` §3.


Closed 2026-12-21: all units accepted (suite 1997 passed). Open items recorded, not blocking: AC-7 (reach the page from another device) deferred by the stakeholder; page-1 waiting paths unmasked and page-1 slug-only requirement-to-plan match (limits); registration of efforts is the stakeholder's (`docs/plans/dashboard4.md` §7).