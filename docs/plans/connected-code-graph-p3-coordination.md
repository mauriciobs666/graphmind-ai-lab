# Connected code graph, phase P3 — Coordination

> **Status:** active · **Owner:** `teco` · **Tracks:** — (`docs/requirements/connected-code-graph.md`)

## Goal & definition of done

Phase P3 (data, tests, change, review) of `docs/plans/connected-code-graph.md` §4, started on the user's
approval 2026-12-17. P0, P1 and the P1 close-out are recorded in `docs/plans/connected-code-graph-coordination.md`.

Planning is done when the P3 phase plan is gated by `analyst` and its stakeholder questions are answered.
P3 is done when the plan's ACs are gated as it states.

Documentation-impact scan: `docs/BACKLOG.md` (C-1001), `docs/HISTORY.md` (entry per delivered change),
`cpg/README.md`, `skills/cpg-analysis/SKILL.md`, `claude/teco/teco.md` (teco v2 integration, `cobb`). Live
`cpg/` spec: at the feature close after P2.

## Ledger

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| P3-PLAN | `architect` | `abbbb621e971ded84` | accepted | `docs/plans/connected-code-graph-p3.md` (v3, fresh `architect` `ace5ab33262bcb323`); stakeholder questions Q1–Q10 open | `analyst` → pass 2 needs changes (0 blockers, 8 majors); pass 3 (narrow, `analyst` `a9b35d360be393f58`) needs changes, 3 majors 1 minor, each closable without review; done-conditions applied, checked by `teco` against the plan, no pass 4 (`docs/reviews/connected-code-graph-p3.md`) | architect 264k + 324k; analyst 246k + 300k (cumulative per agent) |
| P3-ANS | `tico` | `a0d765972a6711fcf` | accepted | `docs/requirements/connected-code-graph.md` (decision log, FR-8, AC-5); plan §6.2 folded by `teco` | skipped (two log entries and two one-line edits, diff checked by `teco`) → ok | 69k / 7 |
| E1 | `data-scientist` | `afd915816b9403a1e` | accepted | `docs/plans/connected-code-graph-p3-ml.md` (+ plan A3, A6 rows) | `analyst` `a7b0b807588b77c53` → pass 2 needs changes, 2 majors closed by exact text, applied by `teco`, no pass 3 (`docs/reviews/connected-code-graph-p3-ml.md`) | 169k; analyst 139k (cumulative) |
| A2 | `tdd-engineer` | `a700cfed697ef04a6` | delivered | `cpg/ccg/embedded.py`, `cpg/tests/test_embedded.py` (152 pass; full suite 3 known `test_no_network.py` failures, per the delegate) | `analyst` at A7 → —; A7 also judges the implementer's three calls beyond plan §3.1 (partial reads keep triples plus `data:unresolved`; `SET`/`REMOVE`/`DELETE` write bound labels and types; `db.idx.*` reads, `DROP`/`ALTER`/`TRUNCATE` writes) | 132k / 22 |
| E2 | `qa-engineer` | `af73a70da9929472c` | accepted | `cpg/eval/dev/ac5-data.jsonl` (90 items), `cpg/eval/heldout-manifest-p3.json` (93 items, 15 names); E = `afae5365`; spot 25 rows, 0 wrong | E2-SPOT → 0 wrong; isolation audit → one deviation, open: writer's first call listed file names in `cpg/eval` and `cpg/eval/dev` (no content; rule in `-p3-ml.md` §3 says a finding voids the key) — stakeholder 2026-12-17: "keep the answer key"; recorded as a harmless deviation | 260k / 44 |
| E2-SPOT | `general-purpose` | `a244b1d18159a819b` | accepted | 25 rows answered in `ROOT/work/spot.md`: 20 yes, 5 no, 0 cannot tell; its brief lacked the key's "test code is ignored" clause, told to the writer with `SPOT` (stakeholder 2026-12-17: an independent agent replaces their spot-check) | isolation audit → — | — |
| A1 | `coder` | `abd01229d444c73a2` | delivered | `cpg/extractors/joern/`, `cpg/tests/test_query_text.py`; `repository.py` calls giving text 4 → 122 of 124 (per the delegate); one known red: `test_self_audit_draw` "extract.sc changed" | `analyst` at A7 → — | 268k / 60 |
| A6 | `coder` | `a6bc3df2be92cb74e` | delivered | `cpg/eval/tools/data_score.py`, `cpg/tests/test_data_score.py` (32 pass); live `ask` path not run | `analyst` at A7 → —; A7 judges its "gate run" definition (`--gate-run` + a GO dev report on the same snapshot) | 199k / 29 |
| A3 | `tdd-engineer` | `ade0599b5faf0a0b8` | delivered | `cpg/packs/graph-clients/`, `cpg/ccg/packrt/`, `assemble/`, loader, registry, schema, tests; known reds: 3 `test_no_network.py`, `test_self_audit_draw`, `test_superset_dev_tool` (`embedded.py` unpinned) | `analyst` at A7 → — | 298k / 24 |
| A4a-1 | `tdd-engineer` | `a26a6115f051a26b2` | delivered | `cpg/packs/graph-clients-shell/`, heredoc sites, `execute_command` facts, `embedded.py` pin; expected scripts 27: 26 with a fact, 1 excepted; known reds: 3 `test_no_network.py`, `test_self_audit_draw` | `analyst` at A7 → — (incl. the exception list; `execute_command` with unreadable verb, `python -c` and piped `redis-cli` not read) | — |
| A4a-2 | `tdd-engineer` | `acf1aa36c1dc3ea82` | delivered | `cpg/packs/python-env/`, subscript reads in `extract.sc`, draw-record restamp (379 ids, per the delegate); `test_self_audit_draw` green again; known reds: 3 `test_no_network.py`; full suite not rerun after its last test fix | `analyst` at A7 → — (incl. `language: env-name` deviation; same literal-from-built-name check for A3 query text; `"X" in os.environ` and a passed mapping not read; Docker tier and JS live comparison not run) | 290k / 52 |
| A4b | `coder` | `a9613a46f04be4657` | delivered | `SchemaEntry` and `DEFINED_BY`, env `WRITES` (`rows.py`, `embedded.py`, `extractors/config/`, DDL, loader); `ccg/units.py` hunk (`.sql`, `.env`, `.Dockerfile`) commits with C2a (mixed file); its own suite shows 125 red, none its diff: 53 `test_gitscratch` (B3a unfinished), 69 `test_superset_dev_tool` (B2/C2a pins unfinished), 3 known | `analyst` at A7 → — (incl. bare compose `- NAME` now a write, changing a pinned P1 test expectation; lazy import in `packrt/run.py`) | 303k / 73 |
| A5 | `tdd-engineer` | `ac9a028607890e499` | delivered | data rows and doubt rules in the walk (algorithm 1.4, answer schema 1.3, `runtime-built-access` group, `two-unreadable-queries-not-followed` notice), `label X`/`relationship X`/`table x`/`env X` anchors; live parity 147 passed on its own throwaway; full suite 5 red (3 known, 1 load flake, 1 B1's `ClientError` grid); `answer.py`, `clients/common.py` hunks commit with B1 (mixed files) | `analyst` at A7 → — (incl. `DEFINED_BY` walking not built; depends-on of a CP anchor has no rows; V17 rule dropped; old P1 gate records pin 1.2/1.3 vs 1.4: stakeholder informed, records untouched, P2's re-gate takes a new record) | 145k+141k / 140 |
| B1 | `tdd-engineer` | `aca36bb51bc6231f0` | delivered | `ccg/change.py`, `anchors.resolve_change`, `answer.merge_answers`, `Client.ask_change`; 88 new tests, 17 mutants (3 survived, then killed); suite 5 red (3 known, 1 own table fixed, 1 load flake) | `analyst` at B6 → — | 211k / 66 |
| B3b | `tdd-engineer` | `a69c02954db6f5c75` | delivered | `ccg/overlay.py`, `store/loader.py` (`owned_overlay_key`, `expire`, `load_overlay`, flat overlay stamp); 51 offline + 5 live tests on its own throwaway, 4 mutants killed; suite 21 red, none its own | `analyst` at B6 → — | 88k / 25 |
| A7 | `analyst` | `a10fbdf356a4b6e94` | gated | `docs/reviews/connected-code-graph-p3-a-impl.md` (A1–A6 diff) | needs changes: 2 blockers (B1 no SQL query-site pack: `abffe8bf0ebaf1989` fixing; B2 noise bound unreachable with the unresolved group: stakeholder decision asked 2026-12-18), 4 majors (M1–M3 scorer: `a6bc3df2be92cb74e` fixing; M4 Python/shell/env shape sweep: after B1), 8 minors | 350k / 94 |
| C1 | `tdd-engineer` | `a1f580b6af1c3c5e1` | delivered | `packs/test-frameworks/`, `TestClient` lifting, fixture names, `Test`/`testKind` in `rows.py`; targeted 1798 pass; committed with the SQL pack | `analyst` at C6 → — | 131k / 65 |
| B3a | `tdd-engineer` | `a311a50e6bc9cc5ff` | delivered | `cpg/ccg/gitscratch.py`, `cpg/tests/test_gitscratch.py` (77 tests; 26 mutants, 24 killed, 1 hang, 1 equivalent survivor); no existing file edited | `security-expert` `aa2f95af623a2399c` → approve with suggestions, one major (M1 `gitsafe._git_dir` order), fixes M1/m1/m2 sent to the builder; m3 for B3b: symlink and gitlink tree entries are non-files, never check the tree out (`docs/reviews/connected-code-graph-p3-b3a-security.md`) | 5th report: B3b brief carries: `gitsafe._git_dir` refuses a bare scratch repo under a dir whose parent `.git` is a file (default work root `cpg/.ccg-work` is inside the monorepo) and `gitscratch` calls private `gitsafe._git_dir`; a bare repo has no `ls-files`, read trees by commit |
| B2 | `coder` | `ab18d6b69ad49d7c7` | delivered | `cpg/ccg/pipeline.py` (`assemble`, `assemble_and_load`), `refresh.py` re-exports; refresh tests unedited, 1093 passed in the targeted run, live refresh 5 passed; full suite 4 red (3 known + 1 flake) | `analyst` at B6 → — | 133k / 41 |
| C2a | `coder` | `a508d85d04cf20342` | delivered | TypeScript tests staged under real paths (`extractors/joern/run.py`, `skipped.py`, `ccg/units.py`, 30 tests, live Joern pass); mapping done in `run.py`, not the normalizer; full suite 4 red (3 known + 1 fixed); P1 fixture-gate rows `fixtures/system1/expected/fx-web.yaml` SK-1..4,6,8,14..17 still expect the old behaviour — being updated | `analyst` at C6 → — | 192k / 57 |

Stakeholder, 2026-12-17: all ten recommendations of plan §6.2 accepted (Q1–Q10; Q7 = data links first), and
part A approved to start. A1 waits for E2; E2 waits for E1's review.

A3 brief carries: `parse(text, "cypher"|"sql")` returns triples, `()` for a non-query, or `UNPARSED` (add both
`reads` and `writes` on `data:unresolved`). Known limits for A7: `DETACH DELETE n` reports no removed
relationship types; a fragment after `RETURN n ORDER BY n.x` lists both verbs.

A8 brief carries: the gate report states the writer's listing deviation (E2 row) and that the stakeholder kept the key.
A5 brief carries (from A6): keyNorm is the name (`label:X`), contract kind `data_entity`; unresolved members sit in a
`runtime-built-access` group, chained from `data:unresolved`.
A6 left unbuilt: the held-out "recall without a disputed key error" figure.

Stakeholder, 2026-12-17: "pause after part A and commit". Finish part A (through A8 and its exit docs), commit, and
start no unit of B, C or D.

Pin (A1): `cpg/tests/data/p1_05_5d_self_audit_draw.json` is a P1 record. Handled once, after A4a's `extract.sc` change:
fields unchanged, a `restamps` entry appended (new hash, reason, the same-ids check) and the test accepts original or
latest restamp. A7 reviews it. A1 limits for A7: base-class constants, locals and subclass `self.X` overrides not read.

A3 for A7: no import gate on `.query(x)` (may cost precision at A8); a helper given the query by keyword or appending
to it is left unresolved; a local set then replaced by a parameter loses the literal. A4a is split in two for size.
Stakeholder, 2026-12-17 (later): "no need to pause anymore, we already passed the limit and reset" — the pause after
part A is lifted; B, C and D proceed in the plan's order.
Stakeholder, 2026-12-17 (later): "do the entire phase if possible" — run A to D without stopping at increment ends;
stop only for a decision that is theirs or a blocker.

B1 for D2/B3b/B4: the change report (new, deleted, not mapped, "no preview used") comes back beside the answer from
`ask_change` until schema 1.4 exists: folding it into the answer is D2's (schema 1.4). The base match is derived from
`builtCommit` via git (reader has no `builtTree` query). A patch needs `a/` and `b/` prefixes; a branch is
`{base, head, mergeBase: true}`. `depthBound.unexplored` in a merged answer is a sum (upper bound).

2026-12-18 reboot: the four in-flight units were killed with no report. Fresh restarts from the partial work on disk (the stakeholder agreed):
A7-B1 SQL query-site pack `a51e2674a1d38eadf`; A7-M1/M2/M3 scorer fixes (+ the noise gate on census code) `ae5d6a359202406e5`;
C1 `a1f580b6af1c3c5e1`; B3b `a69c02954db6f5c75`; note revision (census-code noise gate) `data-scientist` `adf33b22080ef393b`.
Stakeholder decision (A7 B2): the noise bound is gated on census code only; plan §5 AC-5 row and a requirements decision-log entry updated.
Open after these: A7 M4 (Python/shell/env shape sweep, after the SQL pack), then A8.
Note revision delivered (`data-scientist`, 149 lines): gated noise = census code only, items reached through the unreadable-query group excluded from both counts, plus a gated cap of 28 census members of that group per answer (new, beyond the stakeholder's wording; relayed to the scorer `ae5d6a359202406e5`). Open question to the stakeholder: shell outside `docs/` and tests counts as census (22 unresolved shell scripts gated).
Scorer (A7 M1–M3 + noise gate) delivered by `ae5d6a359202406e5`: `data_score.py`, 51 tests, 5 mutants killed; gated by `analyst` at the A8 pre-check. SQL pack (A7 B1) awaits its live checks.
SQL pack (A7 B1, `a51e2674a1d38eadf`) delivered: 11 `embedded` sql rules, 34 tests, live re-record unchanged, the six dev items on `table:reservations` all have confirmed facts on a real extraction; committed with C1. Open: A7 M4 shape sweep, re-check of B1 by `analyst`, full-suite rerun.
Dispatched 2026-12-18: A7-M4 shape sweep `tdd-engineer` `ae28e4ada6a9e60f6` (in-flight); B4 preview access `coder` `a1e5afd84ea7c4004` (in-flight); C2b TS test facts `tdd-engineer` `afa60e885198f2221` (in-flight). Next: B5 after B4; C3 after C2b; analyst re-check of A7 B1/M1-M4 and the pre-A8 isolation audit after M4.
B4 preview access (`coder` `a1e5afd84ea7c4004`) delivered, committed `bc9d5b95`: `ccg/previews.py` (cap 2, LRU retire), CLI/MCP `preview create|drop`, `--overlay`, optional `recipe.overlay` in answer schema 1.3 (D2's 1.4 untouched), live 6 tests on its own throwaway, 9 mutants caught; left for D2: a change-anchor ask with an overlay returns `not-built`. `cpg/README.md` hunks (B4, M4, C2b) held uncommitted until those units land. B5 code half dispatched `coder` `aba6039fbd0228d76` (in-flight); the `devops` half follows.
C2b TS test facts (`tdd-engineer` `afa60e885198f2221`) delivered, committed `6dca7524`: two rules in `packs/test-frameworks/pack.yaml` (every function-like symbol in a test file is `unit`; `e2e`/`e2e-beta`/`cypress` paths `e2e`), 54 pack tests, 4 mutants caught, live Joern check 2 passed; TS tests are "mapped"; known gap: a unit root named like a test directory. C3 importer dispatched `tdd-engineer` `a4302f7b998c76ee8` (in-flight).
A7 M4 (`tdd-engineer` `ae28e4ada6a9e60f6`) delivered, committed `82e7fe1c`: `tests/test_query_sweep.py` (skips UNRUN without `CCG_SWEEP_BUNDLES`: a gate build must run it), 36 exception entries, starred/variable verb is `data:unresolved`, accepted limits named (alias, getattr, call_procedure, shell bash -c/ssh/python -c, env `in os.environ`/`dict(os.environ)`/`env=os.environ`). Re-check of A7 B1, B2, M1-M4 sent to the same analyst (`a10fbdf356a4b6e94`) on 2026-12-18 (Pass 2). Held for B5: uncommitted `refresh.py`, `staleness.py`, `clients/common.py`, `tests/test_refresh_triggers.py`.
2026-12-18 second reboot: B5 (`aba6039fbd0228d76`), C3 (`a4302f7b998c76ee8`) and the A7 analyst resumed by SendMessage; none lost work.
A7 Pass 2 (`docs/reviews/connected-code-graph-p3-a-impl.md`): approve with suggestions; N1 (the group cap is a hard-coded 28, Python-only, cannot fail when equal to the group's size, and does not bound recall bought through the group) must close before A8: `data-scientist` `a9e387ae29960621e` designing a computed rule; then the scorer builder implements it. Also owed before A8: N2 (three surviving scorer mutants: group sum vs max, item-vs-group order, confirmed-status upgrade), N4 (exception-list reasons: `RecordStore.columns` PRAGMA, depth-1 limit of pass-through helpers; 72 entries not 36; the A8 row must require the real-store sweep with `CCG_SWEEP_BUNDLES` on the gate build and the dev report at final `HEAD` with a clean `cpg/`).
C3 coverage importer (`tdd-engineer` `a4302f7b998c76ee8`) delivered, committed `995375cb`: 14 mutants killed, live 25 passed on its own throwaway, full suite not seen finishing (known reds only expected). C5a change count dispatched `coder` `a1aa1a6b9fc35ce75` (in-flight).
N1/N2 closed (`aac8ae83`): `data-scientist` `a9e387ae29960621e` replaced the cap by `20*g <= n` on group-only hits for non-runtime key items; scorer (`ae5d6a359202406e5`) implements it, 6 mutants killed; runner must pass `--group-census-size`. N4 closed (`43256c2d`). B5 code half (`coder` `aba6039fbd0228d76`) delivered, `886f6e09`: 30 trigger tests, 8 mutants killed (one full-suite run showed 15 reds: 3 known, 1 sweep, 1 flake, 10 caused by its report line, fixed; my rerun of its three files 224 passed twice, once 1 red flake). B5 devops half dispatched `devops` `a51a95f6018799d65` (in-flight). C5a `a1aa1a6b9fc35ce75` in-flight. A8 waits for C5a and a quiet window (no commit by anyone between the dev report and the held-out run).
B5 devops half (`devops` `a51a95f6018799d65`) delivered, `db53ed00`: `infra/ccg-refresh-{common,cron,ci}.sh`, 35 shell tests pass (I reran), lock exit 75, store guard 127.0.0.1:6390 only, nothing installed. B6 review dispatched `analyst` `a1276d2047517217b` (in-flight) -> `docs/reviews/connected-code-graph-p3-b-impl.md`; then the B6 `qa-engineer` gate (AC-19, AC-17 branch, AC-9a).
B6 review (`analyst` `a1276d2047517217b`) delivered `docs/reviews/connected-code-graph-p3-b-impl.md`: needs changes (1 blocker B-1, 7 majors M-1..M-7). Decision (teco): B-1 option (a), AC-19 answered from base and head sides before the B6 acceptance gate. Fix units dispatched 2026-12-18: B7 `tdd-engineer` `afa44d35b33fb5cad` (in-flight: B-1, M-1, M-2, M-6; owns `change.py`, `anchors.py`, `answer.py`, `overlay.py`, `previews.py`, `clients/*`); B8 `tdd-engineer` `aea2956f073879ab9` (in-flight: M-4 staleness read from live graph, M-5 lock inside `ccg.refresh`; owns `refresh.py`, `infra/`). M-3 and M-7 (`previews.py`, `clients/common.py`) follow B7 (same files). C5a (`a1aa1a6b9fc35ce75`) still in-flight. Cold start if ids die: brief from the review path plus this note. Then re-gate by the same analyst, then `qa-engineer` (AC-19, AC-17 branch, AC-9a).
