# ccg: four units that a rebuild could not build: coordination

> **Status:** archived · **Owner:** `teco` · **Tracks:** `C-1001` · **Reviews:** `docs/reviews/ccg-rebuild-unit-failures.md`

Goal (stakeholder approval 2026-12-27): the four units that the first full rebuild on CPython 3.12.16 left unbuilt can be built, a failed unit names its exception class and record type, and dev-env's rebuild time is worded honestly. One implementer, one review pass. No rebuild, `refresh`, preview, sandbox or Joern run in this work: the stakeholder chooses the time. Baseline sha: `2a2c3863`.

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| U1 Fixes A and B, failure detail, rebuild-time wording | `tdd-engineer` | `a415709a8898234fa` | accepted | `cpg/`, `dev-env/`, tests, documents that state the time | `analyst` (U2) → approve with suggestions; S5 settled, the rest in `docs/BACKLOG.md` C-1001 | 312k / 66 |
| U2 Review | `analyst` | `a1bb6bc4df67d10a0` | accepted | `docs/reviews/ccg-rebuild-unit-failures.md` | — | 148k / 26 |
