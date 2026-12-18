# Front-end engineer design quality — Feature Requirements
> **Status:** Interviewing · **Owner:** `tico` · **Tracks:** — · **Last updated:** 2026-12-17 · **Item:** `GAL-F0054`

## Intent
The stakeholder wants the `frontend-engineer` agent to produce beautiful, modern interfaces with the best possible user experience.

## Problem & current state
`/shop`, built by the agent, looks good on a phone but not on a PC, where images look stretched. Its catalog shows two columns with a fixed image height at any width (`salesperson/src/views/CatalogPanel.tsx`), and `docs/requirements/salesperson-ui.md` asks only for phone use (FR-6). The initial complaint was that screens are too simple. Its instructions (`claude/frontend-engineer/frontend-engineer.md`) ask for correct, accessible, fast and maintainable interfaces, and give no guidance on visual design. Its screenshot tooling is only proposed (`claude/frontend-engineer/kaizen/plan.md`, K-002).

## User stories
- As the stakeholder, I want the front-end engineer to build beautiful, modern screens, so that its interfaces are pleasant to use.

## Functional requirements
- **FR-1** — Screens the front-end engineer builds look right on both phones and PCs; images are not stretched or badly cropped at either size.

## Out of scope
Not yet defined.

## Acceptance criteria
- **AC-1** (FR-1) — Given a screen the agent built, when it is viewed at phone width and at PC width, then its images keep a natural-looking shape and framing at both.

## Open questions
1. What does "beautiful and modern" look like to the stakeholder (reference products or sites)?
2. How will the result be judged, and by whom?
3. Which screens does this apply to? falkor-chat's developer web page is currently minimal by design (`docs/requirements/web-api-coverage.md`, FR-9).

## Decision log
2026-12-17 — What prompted the request? → The screens the agent creates are too simple; the stakeholder wants beautiful, modern interfaces.
2026-12-17 — Can the agent use Playwright? → Suggested by the stakeholder; recorded as a preference for the design (no FR yet). Playwright 1.62.1 and Chromium already work from `salesperson/` (checked by taking a screenshot).
2026-12-17 — Reaction to the `/shop` screenshots? → "Actually this looks good now." Whether the request is dropped or only `/shop` needs no change is not yet confirmed.
2026-12-17 — What is wrong with `/shop`? → It looks good on a phone but not on a PC: the images get stretched (FR-1, AC-1).
2026-12-17 — Change the agent now or test it first? → Test first, with the demo in `docs/requirements/cyber-shop-demo.md`.
