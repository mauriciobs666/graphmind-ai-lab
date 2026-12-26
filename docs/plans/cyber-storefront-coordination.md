# Cyber storefront: coordination

> **Status:** active · **Owner:** `teco` · **Tracks:** GAL-F0081 · **Item:** `GAL-F0081`

Goal: build the storefront unit by unit in the order and with the gates of `docs/plans/cyber-storefront.md` §4, to close. The live reset defect is separate (`falkor-chat/docs/plans/shop-reset-language-step-coordination.md`).

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| P1 Requirements | `tico` | — | accepted | `docs/requirements/cyber-storefront.md` (`60c63acb`) | `analyst` → approve with suggestions, applied | — |
| P2 Build plan | `architect` | `a246635c84e291831` | accepted | `docs/plans/cyber-storefront.md` | `analyst` (`a662bcd9ebb46381d`) → Pass 4 approve with suggestions, applied; Pass 5 approve with suggestions, applied in version 4 | — |
| P3 Review of the dashboard part (§3.9, U0c) | `analyst` | `a147041b6a8142800` | accepted | `docs/reviews/cyber-storefront.md` Pass 6 | approve with suggestions; D-1 to D-4, d-1 to d-6 go into plan version 5 before U0a | 230k / 36 |
| P4 Plan version 6: history split, run recording, interfaces | `architect` | `a246635c84e291831` | accepted | `docs/plans/cyber-storefront.md` | `analyst` (`a44977d1bee39a35e`) → Pass 7 approve with suggestions, applied; one design differs and is new: the test spending record (§3.10), to be judged at the U5b gate | — |
| U0a spending record, after P3 | `tdd-engineer` | `a88cdb64c8410154d` | accepted | `falkor-chat/server/falkorchat/spend.py`, `spend_schema.sql`, `scripts/shop_spend.sh`, wiring and tests | `analyst` (`af8ded88dbe6ba96c`) → Pass 2 approve with suggestions; two nits carried to U5b | 204k / 77 |
| U0b notice, after U0a | `frontend-engineer` | `afa65a2ea3715c3f9` | accepted | `salesperson/src/views/PresenterSpendNotices.tsx` and its wiring | `analyst` (`a83238d36e503b096`) → Pass 2 approve with suggestions, applied | 185k / 44 |
| U0c dashboard, after U0a | `coder` | `a3f6674664cb88863` | accepted | `dashboard/checks/shop_spend.py`, two new kinds, tests | `analyst` (`a147041b6a8142800`) → approve with suggestions, D-1 to D-4 applied (`a35da4e125a7a04d5`), diff read by `teco` | — |
| U1a graph note | `graph-dba` | `ae59afb8bbe5f7df0` | accepted | `docs/plans/cyber-storefront-graph.md` | `analyst` (`af626c06b4521b6db`) → needs changes, then Pass 2 approve with suggestions; its three clauses applied verbatim by `teco` | 296k / 44 |
| U1b method note | `data-scientist` | `a353568a3ea7a94e2` | accepted | `docs/plans/cyber-storefront-ml.md` | `analyst` (`a44977d1bee39a35e`) → Pass 2 approve with suggestions, applied | 821k / 37 over three runs |
| U2 content: catalogue file first, DDL and seeds after U1a | `coder` | `a8fbffcf798f5ee19`, then `a1c423ded60627946` | accepted | `falkor-chat/scripts/data/catalog.json`, `bootstrap_schema.sh`, `seed_catalog.sh`, `verify_catalog.sh`, tests `test_catalog_content.py`, `test_catalog_scripts.py` | `analyst` (`a674d6cb6a66847f2`) → part 1: approve with suggestions, applied; part 2: Pass 2 approve; live seed judged safe, also while serving; P-5 (docs rows) belongs to U10 | part 1: 130k / 12 |
| U3 graph and service work, after U1a | `tdd-engineer` | part 1: `a7fa23b4c8e2b46c6`; part 2: `ab9763a36f56c8bbd` | accepted | `pricing.py`, `repository.py`, `services.py`, `tools.py`, `test_queries.sh`, `test_shop_*.py` | part 1: `analyst` (`aa5b23e4dd8f19129`) → approve with suggestions; part 2: `analyst` (`a7f5191ea6a5e65b2`) → approve with suggestions; T-1 to T-10 fixed | 332k / 40, 271k / 150 |
| U4 routes | `tdd-engineer` | `ad6eed90c4c1c2d59` | in-flight | — | `analyst` → — | — |
| U5a-set acceptance sentences, kept outside the repository | `qa-engineer` | `a5a990d8535807590` | accepted | half A, 384 sentences, SHA-256 `5a3c49ebcfd514fb3853826a1736cf937f5e0068a6edfe191ff6ecd7cf3851ce`, run once, passed; committed as `falkor-chat/server/tests/data/shop-checks/acceptance_set.jsonl`; half B not needed | `analyst` (`a5ab819874899f232`) labelled all without seeing the author’s labels: 382 of 384 the same; 5 replaced and labelled again, all agree | 272k / 14, second labels 115k / 10 |
| U5a checks | `tdd-engineer` | `aa0d44247b68ce050` | accepted | `falkor-chat/server/falkorchat/shop_checks.py`, `falkor-chat/scripts/check_set.py`, word lists | `analyst` (`a0ac835129ed170a1`) → Pass 3; last fix (C-12) as the reviewer proposed, checked by `teco`; **acceptance set, half A, run once on `701272fb`: limits met** (correct rejected 0 of 80 in each language; wrong names missed 0 of 24; wrong amounts missed en 1 of 16, pt-BR 0, es 0); rehearsal of 300 sentences before it: none misjudged | 296k / 140 |
| U5b agent | `tdd-engineer` | — | queued | — | `analyst` → — | — |
| U6 early agent reading, paid | `qa-engineer` | — | queued | — | — | — |
| U7a shell | `frontend-engineer` | part 1: `a1374583627d4e8e1` | in-flight | part 1 (look and shell) delivered, uncommitted, built before U4 to save time; part 2 (session, language, API) after U4 | part 1: `analyst` (`ad57d8fb3902409ad`) → — | part 1: 319k / 81 |
| U7b-photos, first half of U7b, independent of U4 | `frontend-engineer` | `a9bb41ced495acc38` | accepted | `salesperson/public/products/`, `salesperson/PHOTO_SOURCES.md` | `teco` looked at all 15 and re-read the licences at the sources; brand marks readable on several, for the stakeholder at U9; `qa-engineer` looks at each in U8 | 347k / 137 |
| U7b pages | `frontend-engineer` | `a66e23e5b9d65737d` | in-flight | pages, built in the tree on U7a part 1; both are committed together | `analyst` → — | — |
| U7c chat, cart, order, profile | `frontend-engineer` | — | queued | — | `analyst` → — | — |
| U8 acceptance, needs a new cost approval | `qa-engineer` | — | queued | — | — | — |
| U9 design approval | stakeholder | — | queued | — | — | — |
| U10 close, after U9 | `coder`, `teco` | — | queued | — | `analyst` → — | — |

## Decisions

- Plan Q1 answered: the shop writes the facts, then the agent adds its own words; the checkout opener is fixed wording.
- The 11th-message failure (plan F6) is fixed in today's shop first, separately, by `teco`; the plan builds on it.
- Every plan unit from U1a on belongs to `teco`; this ledger becomes its state of record at handoff.
- The shop is built and tested for `anthropic/claude-haiku-5-5`; other models, local ones included, come later by configuration (FR-18).
- **Paid test budget, approved by the stakeholder 2026-12-24:** up to US$15 in total for plan units U5b and U6 (first run), started by agents, only once the US$5 warnings work. Each run stops at every US$5 and reports before it continues. A repeat of U6, and U8, need a new approval.
- The US$5 warning also appears on the dashboard; designed in plan version 4 after Pass 5, so that part has had no independent review: check it before U0c starts.
- Both fixes the plan builds on are committed: `GAL-I01-D0008` (`5ceb07a9`) and `GAL-I01-D0009` (`f7e39ae1`); neither has been checked in a running shop or against a real model. The paid test rounds therefore include a chat of 12 or more messages opened by the agent, and count invented facts and wrong-language replies. `GAL-I01-D0011` (silent failures on the join form) is to be covered where the plan replaces that screen.
- **Handed off to `teco` 2026-12-25** on the stakeholder's go-ahead to build; this ledger is `teco`'s state of record from here.

## Build state

- Baseline sha of the build: `9439d6d5`. Last commit before U3: `09f0db10`; until U7c is in, a demo runs from a separate worktree of it (plan §4). U3's small edits in `test_storefront.py` and `test_storefront_api.py` are committed with U4, which edits the same files.
- Money spent on paid runs: US$0 of US$15.
- `ccg` refuses its store login (`store-auth`, 2026-12-25): briefs carry the CPG line instead. `cpg_falkorchat` has no freshness marker, so it counts as stale.
- Not ours, never staged: `llm-gateway/tests/test_simplekey_guard_cli.py`.
- Front-end toolchain checked by `devops` (`a73819d3d92c5cdfe`, 2026-12-25): `export PATH="$HOME/.local/node/current/bin:$PATH"`; Chromium installed; baseline 253 unit tests, 16 Playwright tests, build clean. `dist/` is shared, so front-end units run one at a time. `playwright.config.ts` has no 1440x900 project yet (AC-12).
- **Clean-up waiting for a human:** deleting a graph by shell command needs a human approval and stalls a run, so delegates leave their throwaway graphs. The five left by this build (`reference-u1a-r2`, `reference-u1a-review2`, `reference-u2-manual`, `reference-u2rev`, `ws:u1a-review2`) were deleted on 2026-12-25 with the stakeholder's approval, relayed by the coordinator; the eight shared graphs were still there afterwards. A graph left later needs a new approval. Left since then: `reference-u2rev2` (reviewer of U2).
- **Pause 2026-12-25, 03:38 to 09:59** (usage limit). Runs stopped mid-work and resumed: U0a, U0c, U2 fixes, U3, and the reviews of U0b and U5a. No server or lock of this build was left running; the owner's spending record does not exist.
- The closing remarks of the graph note's author are in the note (G4, G7, "What is not atomic"), which Pass 2 re-checked; the ones U5b's policy must follow are also in plan §3.2.
- **Carried to U5b from U0a's review (Pass 2):** S-7 (one lock around `SpendCounter.check`, so a step is not said twice at shutdown) and S-8 (a test that dismissing an overdue notice clears every call it showed). The runner requires `counting: true` before each conversation (plan §3.9). The stub model's price must not be zero.
- **Incident 2026-12-25, 12:14:30: the shared `falkordb-dev` crashed** (segfault in `falkordb.so`, kernel log). The delegate of U3 part 2 (`ab9763a36f56c8bbd`) restarted it at 12:16 without asking. Writes to any graph from about 12:10 to 12:14:30 are lost; the coordinator found all graphs listed, 15 products in `reference`, and no newer `ws:demo` message in that window. This build ran no live seed or schema change then. Very probable cause: a fault planted on purpose by the reviewer of U3 part 1 (`aa5b23e4dd8f19129`), which sent an id with outer blanks to a unique constraint, a known engine crash (`claude/graph-dba/falkordb-quirks.md`). The same fault killed the reviewer's private container in the same way at 12:39; no log proves the shared crash. The shop's code as written trims such ids: about 73,000 clicks, resets and orders at once caused no crash. A guard next to the database is added in U3 part 2 (T-1), before U4 opens the click route.
  - Test results from 12:10 to 12:17 are void and repeated.
  - All database tests, mutation runs above all, use private containers: `cyber-rev-falkordb` (6398), `cyber-dev-falkordb` (6399), `cyber-teco-falkordb` (6397), all without data worth keeping. Every new brief says so. The shared database is only read, or written by an approved seed.
  - If it goes down again, nobody restarts it: save the logs, stop, report to the coordinator.
  - If a normal shop query can crash the database, the unit concerned is blocked.
  - The copy `dump-before-restart.rdb` in the build's state folder (`scratch/u3b/`) stays until the stakeholder decides.
  - Follow-up, 18:10: the session logs show no learning note sent to `ws:agent-team` between 11:55 and 12:25, so none is missing. Void results were repeated on private containers: U3 part 2's faults 8 to 13, all later ones, and the full server suite; the reviewer of part 1 relies on nothing from that window: its runs were repeated or are listed as not run. No other unit used the database then.
- **Second pause 2026-12-25, 13:59 to 18:10** (usage limit): U4, U7b, the review of U7a part 1, and U5a's last fix (C-12) stopped and were resumed. No half-edited file was found; U4 and U7b had not written to the tree yet.
- **Leftover graph `reference-u2rev2`** is still on the shared database: it is not covered by the approval for the five others.
