# Dashboard — Restyle (FR-13, FR-14)

> **Status:** archived · **Owner:** `architect` · **Tracks:** GAL-F0056 · **Item:** `GAL-F0056` · **Extends:** `docs/plans/dashboard.md`

States only the change. Requirements: `docs/requirements/dashboard.md` (FR-13, FR-14, AC-11, AC-12); derivation of the questions below: `docs/reviews/dashboard.md` `## Pass 3`. Spec touched: `dashboard/docs/DESIGN.md` §12 (page contract) only; §2 (snapshot contract), §7 (redaction) and §8 (read-only layers) are unchanged and a test pins that.

CPG: considered, not relevant — page-side CSS/JS in a component with no loaded CPG.

## 1. Scope and fixed constraints

Page-side only: `web/style.css`, `web/app.js`, `web/index.html`. Not changed: the `/api/state` shape, redaction (FR-12/AC-10), the read-only layers, the CSP (`default-src 'self'`), the dependency list. Front end stays dependency-free: system font stack, no CDN, no web font, no inline style, `textContent` only; an icon is a Unicode glyph.

## 2. Design

**Provisional stakeholder defaults, flippable in these two tables.**

| Decision | Default |
|---|---|
| Theme | Always dark (no `prefers-color-scheme` branch; `color-scheme: dark`). |
| Unrecognised `kind` | Urgent (fail loud, never hidden). |
| Caused findings | Routine, muted, under their root as today. |

| Kind | Tier | Lead label (page table) | Secondary line (from `detail`) |
|---|---|---|---|
| `service-unhealthy`, `graph-drift`, `test-seams-enabled` | URGENT | the producer's title (short prose) | `detail.reason`/`hint`, or the file list |
| notice (unreadable source) | URGENT | `Cannot read <source>` | the closed reason text |
| `question` | URGENT | the question text from the title, clipped to 80 chars | `unit` and ledger path |
| `unplanned-requirement` | ROUTINE | `Requirement has no plan` | `detail.requirement` in full |
| `needs-changes` | ROUTINE | `Review needs changes` | `detail.review` in full |
| `blocked-unit`, `blocked-item` | ROUTINE | `Blocked work` | the title's unit or ref, and `waiting on` |

**Rules.**
- *Order:* within an area, urgent first, then routine, original order kept inside each tier; the 8-row cap applies after sorting, so routine rows never push an urgent one into "N more".
- *Severity is not colour alone:* every finding or notice row carries a text cue (`Urgent` with glyph `▲`, `Routine` with glyph `○`) plus its position. In a clear area no label, glyph or accent appears (FR-4 intact).
- *Lead/secondary:* the lead has no `/` and at most 80 characters (longer is clipped with `…`, full text in the drill-down); the path, slug or ref is shown **in full and unaltered** on the secondary line, wrapped, never truncated (FR-12). If the title or `detail` keys do not match the recognised shape, the row falls back to the full title as the lead with no secondary line and its kind's tier.
- *Colour reserved for problems:* neutral greys for background, text and rules; one warm hue family for problems (urgent stronger, routine softer); banners are problem-class but distinct by form (full-width bar, `⚠` glyph, `role="alert"`), never by hue alone from a row; a single non-problem accent (focus ring) is allowed.
- *Spacing and type:* one font-family value for the whole page; at most six distinct computed font sizes; padding, margin and gap values multiples of 4 px.
- *Density:* more whitespace, two-line rows; the 8-row summary with more than 8 findings scrolls, allowed by FR-2.

**Coupling and how it cannot drift.** The page now depends on title shape and on `detail` keys (`question`, `unit`, `ledger`, `requirement`, `review`, `waiting on`), which the contract does not promise. So fixtures are not hand-written: `tests/gen_fixtures.py` runs the real checks (the existing `graphfakes`/`coordfakes` doubles) through `compose` for every kind, writes `tests/fixtures/state_kinds.json`, and a test regenerates it and fails on any difference; the page tests render that file. A planted renamed `detail` key must reach the fallback row, not a blank one.

## 3. Steps

| Step | Scope | Owner | Done when |
|---|---|---|---|
| R1 Build | `web/style.css`, `web/app.js`, `web/index.html`, `tests/gen_fixtures.py`, `tests/fixtures/state_kinds.json`, extended `tests/test_web_page.py` | `frontend-engineer` | the two tables above implemented; generated-fixture drift test, tier/order/label/fallback tests, severity-without-colour test (computed text and order with colour removed), existing D6 tests and sink guards green; DESIGN.md untouched |
| R2 Verify | `tests/test_web_style.py`, `tests/qa/screenshots.py` | `qa-engineer` | contrast and chroma harness, typography oracle, screenshot recipe below; mutants: lighten secondary text below 4.5:1, an amber-tinted clear element, a second font-family, a routine row ahead of an urgent one |
| R3 Gate | `analyst` review of R1 and R2 | `analyst` | verdict not "needs changes" |
| R4 Sign-off | stakeholder reviews the screenshots; `tico` logs "approved screenshots <ids> on <date>" and acknowledges the 4.5:1 bound as the product owner's proposal | `tico` | decision-log entry exists |
| R5 Close | `dashboard/docs/DESIGN.md` §12 (rendering, tier and label tables, no-scroll and contrast contract) by a delegated writer, checked by `analyst`; `dashboard/docs/HISTORY.md` entry last | `teco` | spec matches the shipped diff; the live spec is not edited by R1 or R2 |

R1 then R2 (R2's tests need R1's classes); R3 to R5 are serial.

## 4. Tests (R2, in the existing headless-Chromium harness of `tests/test_web_page.py`)

- **Contrast (AC-11):** for every text-bearing element, computed colour against the effective background (alpha composited up the ancestors), ratio at least 4.5:1, **no large-text exemption**; non-text parts that carry meaning (chip edge, focus ring) at least 3:1. States: clear, problems (caused row, "N more" open, one finding open), unreadable, stale banner, failure banner, no-data, and keyboard focus on a row. Ratios are computed by the test from the real computed styles, with a planted 4.4:1 element as the positive control. Any stale dimming must not drop text below 4.5:1.
- **Dark and colour reserve:** background luminance below a bound under both emulated colour schemes; in the clear state no element has OKLab chroma above a small threshold (covers amber, not only red) except the focus ring on focus.
- **AC-12:** a mixed fixture: the urgent set differs from the routine set by text, glyph and order (colour channel removed); every finding and notice row has a lead without `/` of at most 80 characters and a secondary line holding the full path or ref.
- **FR-2:** the clear state still fits 1366x768 without a vertical scrollbar.
- **Unchanged-contract guard:** the generated fixture still passes the page `valid()` gate and the golden-schema test; no change under `dashboard/dashboard/` outside `web/`.
- **Screenshot recipe (human sign-off, no pixel baseline):** 1366x768, DPR 1, frozen clock (`Date` pinned before page load), fixtures only; four states (clear, mixed problems with one finding open, stale banner, unreadable); Chromium version and resolved platform font recorded in `manifest.json`; output `docs/test-reports/dashboard-restyle-evidence/`.

## 5. Risks

The tier table is a product call and the 4.5:1 bound is the product owner's proposal; both are flagged above for one-table flips. Titles are producer-owned text: a producer wording change is caught by the fixture drift test, not at runtime. No design fork needs the stakeholder beyond the screenshot approval.
