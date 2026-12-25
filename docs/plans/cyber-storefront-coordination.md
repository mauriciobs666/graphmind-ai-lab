# Cyber storefront: coordination

> **Status:** active · **Owner:** `teco` · **Tracks:** GAL-F0081 · **Item:** `GAL-F0081`

Goal: build the storefront unit by unit in the order and with the gates of `docs/plans/cyber-storefront.md` §4, to close. The live reset defect is separate (`falkor-chat/docs/plans/shop-reset-language-step-coordination.md`).

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| P1 Requirements | `tico` | — | accepted | `docs/requirements/cyber-storefront.md` (`60c63acb`) | `analyst` → approve with suggestions, applied | — |
| P2 Build plan | `architect` | `a246635c84e291831` | accepted | `docs/plans/cyber-storefront.md` | `analyst` (`a662bcd9ebb46381d`) → Pass 4 approve with suggestions, applied; Pass 5 approve with suggestions, applied in version 4 | — |
| P3 Review of the dashboard part (§3.9, U0c) | `analyst` | `a147041b6a8142800` | accepted | `docs/reviews/cyber-storefront.md` Pass 6 | approve with suggestions; D-1 to D-4, d-1 to d-6 go into plan version 5 before U0a | 230k / 36 |
| P4 Plan version 6: history split, run recording, interfaces | `architect` | `a246635c84e291831` | accepted | `docs/plans/cyber-storefront.md` | `analyst` (`a44977d1bee39a35e`) → Pass 7 approve with suggestions, applied; one design differs and is new: the test spending record (§3.10), to be judged at the U5b gate | — |
| U0a spending record, after P3 | `tdd-engineer` | `a88cdb64c8410154d` | gated | `falkor-chat/server/falkorchat/spend.py`, `spend_schema.sql`, `scripts/shop_spend.sh`, wiring and tests | `analyst` → — (also judges the points where plan version 5 overruled Pass 6) | 204k / 77 |
| U0b notice, after U0a | `frontend-engineer` | — | queued | — | `analyst` → — | — |
| U0c dashboard, after U0a | `coder` | — | queued | — | `analyst` → — | — |
| U1a graph note | `graph-dba` | `ae59afb8bbe5f7df0` | accepted | `docs/plans/cyber-storefront-graph.md` | `analyst` (`af626c06b4521b6db`) → needs changes, then Pass 2 approve with suggestions; its three clauses applied verbatim by `teco` | 296k / 44 |
| U1b method note | `data-scientist` | `a353568a3ea7a94e2` | accepted | `docs/plans/cyber-storefront-ml.md` | `analyst` (`a44977d1bee39a35e`) → Pass 2 approve with suggestions, applied | 821k / 37 over three runs |
| U2 content: catalogue file first, DDL and seeds after U1a | `coder` | `a8fbffcf798f5ee19` | gated | part 1: `falkor-chat/scripts/data/catalog.json`, `falkor-chat/server/tests/test_catalog_content.py`; part 2 (DDL, seeds) waits for U1a | part 1: `analyst` (`a674d6cb6a66847f2`) → approve with suggestions, applied; part 2: same reviewer → — | part 1: 130k / 12 |
| U3 graph and service work, after U1a | `tdd-engineer` | — | queued | — | `analyst` → — | — |
| U4 routes | `tdd-engineer` | — | queued | — | `analyst` → — | — |
| U5a-set acceptance sentences, kept outside the repository | `qa-engineer` | `a5a990d8535807590` | accepted | half A, 384 sentences, kept outside the repository; SHA-256 `5a3c49ebcfd514fb3853826a1736cf937f5e0068a6edfe191ff6ecd7cf3851ce`, not yet run | `analyst` (`a5ab819874899f232`) labelled all without seeing the author’s labels: 382 of 384 the same; 5 replaced and labelled again, all agree | 272k / 14, second labels 115k / 10 |
| U5a checks | `tdd-engineer` | `aa0d44247b68ce050` | in-flight | — | `analyst` → — | — |
| U5b agent | `tdd-engineer` | — | queued | — | `analyst` → — | — |
| U6 early agent reading, paid | `qa-engineer` | — | queued | — | — | — |
| U7a shell | `frontend-engineer` | — | queued | — | `analyst` → — | — |
| U7b-photos, first half of U7b, independent of U4 | `frontend-engineer` | `a9bb41ced495acc38` | accepted | `salesperson/public/products/`, `salesperson/PHOTO_SOURCES.md` | `teco` looked at all 15 and re-read the licences at the sources; brand marks readable on several, for the stakeholder at U9; `qa-engineer` looks at each in U8 | 347k / 137 |
| U7b pages | `frontend-engineer` | — | queued | — | `analyst` → — | — |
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

- Baseline sha of the build: `9439d6d5`. Last commit before U3 (for demos until U7c, plan §4): to be recorded.
- Money spent on paid runs: US$0 of US$15.
- `ccg` refuses its store login (`store-auth`, 2026-12-25): briefs carry the CPG line instead. `cpg_falkorchat` has no freshness marker, so it counts as stale.
- Not ours, never staged: `llm-gateway/tests/test_simplekey_guard_cli.py`.
- Front-end toolchain checked by `devops` (`a73819d3d92c5cdfe`, 2026-12-25): `export PATH="$HOME/.local/node/current/bin:$PATH"`; Chromium installed; baseline 253 unit tests, 16 Playwright tests, build clean. `dist/` is shared, so front-end units run one at a time. `playwright.config.ts` has no 1440x900 project yet (AC-12).
- **Clean-up waiting for a human:** two runs stand still on an approval to delete throwaway graphs they made (`ws:u1a-r2`, `reference-u1a-r2`, `reference-u2-manual`; also left: `ws:u1a-review2`, `reference-u1a-review2`). Nothing was deleted another way; delegates now leave such graphs and list them here.
