# Dashboard initiatives page — coordination ledger

> **Status:** active · **Owner:** `teco` · **Tracks:** GAL-F0057

State of record for the initiatives-page round (requirements `docs/requirements/dashboard-initiatives.md`, plan `docs/plans/dashboard4.md`). The first-page rounds are in `docs/plans/dashboard-coordination.md`.

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| Plan delta | `architect` | `ac31ef11da4061c4f` | accepted | `docs/plans/dashboard4.md` (U1-U7, strictly sequential) | analyst `a80f84e2412706b7b` `docs/reviews/dashboard-initiatives-plan.md` Pass 1 needs changes (B1 Delivered rule, M1-M7), Pass 2 approve w/ suggestions (P2-1..4 folded) | — |
| U1 contract | `tdd-engineer` | `a7cabe9d64d8c0d14` | delivered, committed | `model.py`, `compose.py`, `registry.py`, fixtures (1113 passed, 42 mutants) | analyst `a19a313476ea68d72` `docs/reviews/dashboard-initiatives-impl.md` `## U1` in flight | — |
| U2 efforts | `tdd-engineer` | `a17c06fddd51da577` | accepted | `checks/efforts.py`, `waiting.py` kinds; gate fixes committed (1390 passed) | analyst `afc81de0853969da0` `docs/reviews/dashboard-initiatives-impl.md` `## U2` needs changes (B1 story refs, M1 history files, M2 bare legacy IDs), fixed; Pass 2 in flight | — |
| U3 git dates | `coder` | `ad3f18830ec2aaa06` | accepted | `checks/gitdates.py` (Pass 3 approve w/ suggestions; filter-driver blocker fixed) | analyst `a7fc13a1396b8252a` `## U3`..`U3 Pass 3` | — | `checks/gitdates.py` | analyst `a7fc13a1396b8252a` `## U3` approve w/ suggestions (M1 staged files, M2 replace refs, M3 vacuous tests) | — |
| U4 assemble | `tdd-engineer` | `ab06dc407d5ba16a6` | delivered, committed (c6c85c69 gate fixes, 1479 passed) | `checks/initiatives.py`, registry, guidance entries | analyst `a67473d8b67e06778` `## U4`/`U4 Pass 2` approve w/ suggestions; N1-N3 fixed | — |
| U5 shell | `frontend-engineer` | `aca4913398d8fe711` | accepted | analyst `a2d3cea8eb4a039a2` `## U5`/`U5 Pass 2` approve w/ suggestions | nav, hash route, controls, localStorage helper (no `initiatives.js`) | analyst `a2d3cea8eb4a039a2` `## U5` needs changes (M1 page 1 scrolls sideways under 412 px) | — |
| U6 view | `frontend-engineer` | `aca4913398d8fe711` | delivered, committed (c9c546b2, 1740 passed) | `web/initiatives.js`, `tests/test_initiatives_page.py` | analyst `a2d3cea8eb4a039a2` `## U6` approve w/ suggestions (m1-m3); fixes in flight `aba130922f85ebabd` | — |
| U7 guards + evidence | `frontend-engineer` | `ace0100dd01fbf988` | delivered, committed (U7 gate pending) | allowlist scan, AC-13 both views, screenshots | — | — |
| Security pass | `security-expert` | `a5837e101e2549068` | delivered | `docs/reviews/dashboard-initiatives-security.md` | delivered `docs/reviews/dashboard-initiatives-security.md` approve w/ suggestions (M1 history line, M2 deadline); fixes in flight `a2fb95691b46a4bdd` | — |

Requirements wordings (FR-2, FR-7) confirmed by the stakeholder 2026-12-21 (commit `ef63d652`); build unpaused. U2-U7 queued, strictly sequential per `docs/plans/dashboard4.md` §3.
