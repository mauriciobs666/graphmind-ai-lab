# Cyber shop demo — Feature Requirements
> **Status:** archived · **Owner:** `tico` · **Tracks:** — · **Last updated:** 2026-12-24 · **Item:** `GAL-F0055`

## Intent
A trial of what `frontend-engineer` can design today, before its instructions are changed (`claude/docs/requirements/frontend-engineer-design-quality.md`). Design is what matters most.

## Problem & current state
`/shop` looks good on a phone but not on a PC. This demo is a new shop, separate from `/shop`, designed with PC users in mind.

## User stories
- As a visitor on a PC, I want to browse an attractive cyber shop, so that exploring its products feels like using a modern, real store.

## Functional requirements
- **FR-1** — A visitor can browse the shop: its front page, its products, one product's details and a cart.
- **FR-2** — It is designed for PC screens first and stays usable on a phone.
- **FR-3** — Its visual style suits the products of a cyber shop.
- **FR-4** — Images are not stretched or badly cropped at PC or phone size.
- **FR-5** — It runs with no backend; products and cart behaviour are sample data.
- **FR-6** — Product and decorative images may be taken from the web.

## Out of scope
- Any backend, agent chat, login, payment or real order.
- Changes to `salesperson/` (`/shop`) or `falkor-chat/`.

## Acceptance criteria
- **AC-1** (FR-1, FR-5) — With only the demo running, a visitor can go from the front page to a product, add it to the cart and see the cart.
- **AC-2** (FR-2, FR-4) — At 1440x900 and 390x844, every page is usable and no image is stretched or badly cropped.
- **AC-3** (FR-3) — The stakeholder looks at it on a PC and says whether the design is good enough.

## Assumptions (not yet confirmed by the stakeholder)
- "Cyber shop" means a shop selling technology products and accessories.
- The demo lives in a new folder, `cyber-shop-demo/`.
- Text is in English.
- Images are free to reuse, saved with the demo, with their sources listed.

## Open questions
None beyond the assumptions above.

## Decision log
2026-12-17 — How to proceed? → Test first: a new shop with PC users in mind, as a browsable demo (FR-1, FR-2).
2026-12-17 — Backend? → None is possible now (FR-5).
2026-12-17 — What matters most? → The design (AC-3).
2026-12-17 — Images and style? → Images from the web are allowed; it is a cyber shop, in a style compatible with its products (FR-3, FR-6).
2026-12-24 — Is the design good enough? → Yes, "looks good" (AC-3 met); the salesperson catalogue is to be replaced with it, as separate new work.
2026-12-24 — Is the trial closed? → Yes: the demo is delivered and approved; the new shop is `docs/requirements/cyber-storefront.md` (no FR/AC change).
