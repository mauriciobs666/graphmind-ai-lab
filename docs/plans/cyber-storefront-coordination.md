# Cyber storefront: coordination

> **Status:** active · **Owner:** `tico` · **Tracks:** GAL-F0081 · **Item:** `GAL-F0081`

Goal: take the confirmed requirements to a reviewed plan, then hand the whole build to `teco`. The live reset defect is separate (`falkor-chat/docs/plans/shop-reset-language-step-coordination.md`).

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| P1 Requirements | `tico` | — | accepted | `docs/requirements/cyber-storefront.md` (`60c63acb`) | `analyst` → approve with suggestions, applied | — |
| P2 Build plan | `architect` | `a246635c84e291831` | accepted | `docs/plans/cyber-storefront.md` | `analyst` (`a662bcd9ebb46381d`) → Pass 4 approve with suggestions, applied; Pass 5 approve with suggestions, applied in version 4 | — |

## Decisions

- Plan Q1 answered: the shop writes the facts, then the agent adds its own words; the checkout opener is fixed wording.
- The 11th-message failure (plan F6) is fixed in today's shop first, separately, by `teco`; the plan builds on it.
- Every plan unit from U1a on belongs to `teco`; this ledger becomes its state of record at handoff.
- The shop is built and tested for `anthropic/claude-haiku-5-5`; other models, local ones included, come later by configuration (FR-18).
- **Paid test budget, approved by the stakeholder 2026-12-24:** up to US$15 in total for plan units U5b and U6 (first run), started by agents, only once the US$5 warnings work. Each run stops at every US$5 and reports before it continues. A repeat of U6, and U8, need a new approval.
- The US$5 warning also appears on the dashboard; designed in plan version 4 after Pass 5, so that part has had no independent review: check it before U0c starts.
- Both fixes the plan builds on are committed: `GAL-I01-D0008` (`5ceb07a9`) and `GAL-I01-D0009` (`f7e39ae1`); neither has been checked in a running shop or against a real model. The paid test rounds therefore include a chat of 12 or more messages opened by the agent, and count invented facts and wrong-language replies. `GAL-I01-D0011` (silent failures on the join form) is to be covered where the plan replaces that screen.
- **Handed off to `teco` 2026-12-25** on the stakeholder's go-ahead to build; this ledger is `teco`'s state of record from here.
