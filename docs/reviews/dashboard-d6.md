# Dashboard D6 (web page) — implementation review

> **Status:** archived · **Owner:** `analyst` · **Tracks:** GAL-F0056

## Scope & verdict

Scope: `dashboard/dashboard/web/{index.html,app.js,style.css}`, fixtures `dashboard/tests/fixtures/state_{clear,problems,unreadable,stale}.json` and `dashboard/tests/test_web_page.py` (all untracked), against `docs/plans/dashboard.md` §3.1 (alarm), §3.6, §4.3, §5 row D6, §6 and `docs/requirements/dashboard.md` (FR-1..4, FR-10..12, AC-2/3/4/8), `docs/reviews/dashboard-security.md` m3/m8. Read root `AGENTS.md` and `REVIEW.md` (no component `REVIEW.md` for `dashboard/`). Other units (D3/D4a/D4b) ignored.

**Verdict: approve with suggestions.** No blocker: against the real server and the real `compose`, the page never showed "Nothing to report" while data was stale, unreadable, failed or the server dead, and nothing hostile executed. Two majors: the page fails open on a snapshot the server contract forbids (M1), and focus restore on re-render scrolls the page and has no test (M2).

CPG: considered, not relevant — static JS/CSS/HTML plus a Python test; no `cpg_dashboard` graph exists.

Executed: `PYTHONDONTWRITEBYTECODE=1 .venv/bin/pytest -q tests/test_web_page.py` from `dashboard/`: **22 passed** (24 s). Own harness (scratchpad, not committed): real `DashboardServer` on a random loopback port, real `compose`/`Scheduler` over `FakeCheck` for the freshness paths, a pass-through `compose` returning hostile snapshots for the rest; headless Chromium 1234 over CDP, viewport 1366x600. Three mutants of `app.js` run through `DASHBOARD_TEST_WEB_DIR`.

## Findings

### M1 (major) — `valid()` accepts shapes that render no alarm and no banner (fail-open)

`app.js:176-178` checks only `schemaVersion === 1`, `Array.isArray(areas)`, `typeof stale === 'boolean'`. `renderArea` shows "Nothing to report" only for `state === 'clear'`, so no payload I tried produced a false "Nothing to report" on a non-clear area, but several give a **silent, indicator-free page with no banner** (probed in Chromium, `banner:null`):

| Snapshot (valid JSON, schema 1, `stale:false`) | Page |
|---|---|
| `areas: []` | empty `<main>`, no banner |
| only the `waiting` area present | one section; Execution and Health vanish, no banner |
| `state: "unreadable"`, `notices: []` | heading (+ chip) and nothing else: no notice, no "Nothing" |
| `state: "weird"` / unknown | heading only |
| `state: "problems"`, `findings: []` | chip "3" and nothing to open |
| `state: "clear"` plus a `notices` entry | notice row **and** "Nothing to report" in the same area |
| `count: 0` with findings present | rows shown, no chip (count and rows disagree) |

`compose` cannot emit these today (it always emits all three areas, `unreadable` iff a notice exists), so this is defence in depth, but FR-10 and plan §6 ("never an empty or all-clear state") are exactly the property a future `compose` regression would break, and the page is the last line. **Fix:** treat as `unexpected reply` (the existing failure path, banner + "No data"/"Status not current") any snapshot where the ids of `areas` are not exactly `AREA_ORDER` (each once), a `state` is outside `clear|problems|unreadable`, `state === 'unreadable'` has no notice, `state === 'problems'` has no finding, or `state === 'clear'` has findings or notices. Add fixtures (or in-test mutation of `state_clear.json`) for each row above; each must show the banner.

### M2 (major) — focus restore scrolls the page; focus retention is untested

`app.js:152-157` calls `summary.focus()` after every real re-render without `{ preventScroll: true }`. Probe: focus a Health summary, scroll the window to the top, change data, `visibilitychange`: `scrollY` 0 -> 136 and the view jumps to the focused row. A keyboard user who tabbed to a row, scrolled elsewhere with the wheel, then waits for the 10 s poll gets yanked back, on every data change. (When the focused row is in view, scroll stays put: 40 -> 40, verified.) Focus itself is retained, `:focus-visible` still matches, open `<details>` survive, and an unchanged snapshot leaves the DOM untouched (signature skip), all verified.

Mutant: deleting the whole focus-restore block (`if (focusKey) {...}`) leaves the suite **green (22 passed)**; the open-state mutants (`d.open = ...` removed; signature skip removed) are killed by `test_open_details_survive_...`. So the "focus retention across the re-render" behaviour has no test. **Fix:** `focus({ preventScroll: true })`; add a test: focus a summary, force a real re-render (change a different area's finding), assert `document.activeElement` is the same key's summary and `scrollY` unchanged after scrolling the focused row out of view.

### m1 (minor) — failure/stale display gaps

- **Silent window on a hung server:** measured 17.8 s from the server hanging to the banner (poll <= 10 s + 8 s abort), with "Nothing to report" visible throughout. Inside the 60 s bound only while §3.5's 38 s worst-case age holds (38 + 18 = 56 s). Acceptable; state it in D7's README/AC-5 note, or poll after a failure sooner.
- **Bad snapshot leaves old DOM:** a snapshot that throws in `renderArea` (`findings` an object: `findings.slice is not a function`) sets the banner, but `replaceChildren` is never reached, so the previous "Nothing to report" text stays on screen under the banner instead of "Status not current". Build the fragment in a try/catch and fall back to the failure rendering. Console shows `Uncaught (in promise)`.
- **`pollS` unclamped** (`app.js:155`): `0.01` gave 313 requests in 4 s; `1e9` overflows `setTimeout` (> 2^31 ms fires at once) and gave 10 832 requests in 25 s. Real `compose` always sends 10, so server-controlled only; clamp to e.g. 5..60.
- **`ageS` not validated:** `null` renders "0 s old", `-5` "-5 s old", a string "NaN s old" in the stale banner; and `stale:false` with `ageS: 99999` renders a clean all-clear (the page trusts `stale` alone). Use `Number.isFinite` and, if `ageS > 45` (`MAX_AGE_S`), treat as stale.
- **`updated` shows the fetch time**, also for a stale snapshot, so the header says "Updated 14:03:22" under "Data is out of date". Prefer "now minus ageS" or omit when stale.
- **`.is-stale` has no CSS rule** (`grep` over `web/` and `tests/`: only `app.js:140` and the test at `test_web_page.py:590`); the test asserts a class that does nothing. Either style the stale state or drop the class and assertion.

### m2 (minor) — plan §4.3 vs the implementation

§4.3 says each area is a `<details>` that opens to the full list; the page renders areas always open, 8 rows, then a "N more"/"Coverage" `<details>` per area, and per-finding `<details>`. FR-3/AC-3 are met per finding, but a notice row (unreadable area) has nothing to open, and plan §6 AC-3 says "each area and finding expands". Decide and fix the wording of whichever is wrong. Also: when an area has both overflow rows and coverage lines, the single `<details>` is labelled "2 more" and the Coverage text hides inside it (`app.js:96-100`); the owner will not know a coverage line exists.

### m3 (minor) — accessibility

Computed (WCAG): light/dark contrast fg/bg 16.6/14.6, muted 7.5/8.3, chip 6.5/8.9, problem notice 5.7/7.4, banner 9.3/9.2, focus ring 6.2/8.6: all pass 4.5:1. No animation or transition anywhere (`prefers-reduced-motion` emulated: 0 elements), so nothing to suppress. Heading tree is h1 > three h2 (AX tree checked), banner is `role="alert"`, 3 regions named by their h2. Gaps: (a) body font is `16px` (`style.css`, `body`) while headings use `rem`, so a user's browser default-font-size preference scales headings but not body text; use `font: 1rem/1.4`. (b) The chip's label "1 problems" is ungrammatical. (c) 200% zoom (683x300 CSS px): no horizontal overflow, with the problems fixture fully opened. (d) Border colour of finding rows is the only carrier of the "caused" distinction beyond indentation; fine.

### m4 (minor) — tests prove less than they name

- All browser tests run against the test file's own fake handler (`_Server`/`_Handler`) with a hard-coded CSP header, not `dashboard.server`; a drift in D5's headers or static routing would not redden anything. Add one integration test with the real `DashboardServer`, fixture-returning `compose`, asserting the page renders and `console_problems() == []` (what I did by hand; the CSP was in force with the real headers).
- No hostile-content fixture: the XSS defence is the regex guards plus `textContent`. My run with `<script>`, `"><img onerror>`, `javascript:`, BiDi override, `__proto__`/`constructor`/`toString` detail keys, 800-deep nested values, 100k-char strings and an area id of `../x" onmouseover="` executed nothing (`window.__pwn` stayed unset, no `img`/inline `script`/`iframe` created, console clean). Pin one such fixture so the guarantee is a test, not a one-off.
- The "no red" check (`test_clear_shows_no_alarm...`) tests only `r > g+60 and r > b+60` over `main *`; amber/yellow passes it. The banner (amber) is hidden in clear (verified `display:none` at the computed level), but the check would not notice an amber element in `main`. Widen to "hue outside neutral".
- The `.finding`/`.problem`/`.chip` absence in a clear area is also verified by me (computed colours of every element in the clear page: only neutral text/line colours; the only red, `rgb(179,38,30)` 2 px, belongs to the hidden banner).

### n1 (nit)

100k-char title: a single row grows the page to 21 532 px; opening a finding with 100k-char keys/values hung Chromium layout > 30 s (grid `max-content` column + `overflow-wrap:anywhere`). Production strings are clipped server-side (`_title`, `clip` to 600), so unreachable; a `minmax(0,max-content)` column would make it cheap defence. `setTimeout("string")` is not in the sink guards (the page uses a function; add `setTimeout\s*\(\s*['"\`]` for completeness). BiDi overrides are not stripped in the page; the paragraph boundary contains them per-row, and `waiting.py` strips controls (m8), so I treat that as server-owned.

## Answers to the brief's questions

1. **False all-clear.** Not reachable through real `compose`. Tested: poller stopped (clock +60 s) -> stale banner after 9.8 s, "Status not current" in clear areas, Health "Cannot read falkordb-dev: no fresh result"; recovery clears the banner in 10.6 s; hung fetch -> banner at 17.8 s ("no answer within 8 s"), no "Nothing" after; server killed after first load -> banner at 10.8 s ("Failed to fetch"); first-load failure and `schemaVersion: 2` -> banner + "No data". Count 0 with findings: findings still shown. Valid JSON with areas missing/empty or inconsistent state: **fail-open, see M1**.
2. **Alarm vs DOM.** Clear page: 0 `.problem/.chip/.finding`, 3 `.nothing` lines, coverage a collapsed muted `<details>` in Execution (a visible "Coverage" disclosure on a clear screen: plan-conformant, arguably an item under FR-4; leave unless the owner objects). Computed styles neutral.
3. **Fit.** Clear fixture content ends at 310 px; no vertical scroll at 1366x768, 640, 600, 560 and 520 (`scrollHeight == innerHeight`), so the real-chrome budget (~600) has 290 px spare. Problems fixture at 1366x600: 1 977 px (scrolling allowed by FR-2).
4. **Drill-down.** Enter on a focused summary opens it (test and mine), Space is native, focus ring 3 px, scroll retained when the focus is in view, open details survive re-render; see M2 for the scroll jump.
5. **Accessibility.** See m3.
6. **Favicon.** Chromium requests `/favicon.ico` once per origin; D5's 404 is logged as a console error. Verified: a **204 with the security headers** gives no console error; `<link rel="icon" href="data:,">` is **blocked by the CSP** (`default-src 'self'`) and logs an error, so do not use it. Recommend **D5 answers `GET /favicon.ico` with 204 (all headers)** and a test; it keeps the page's console clean (the test suite currently filters favicon errors, `console_problems`), no asset needed. If an icon is wanted, an `.svg` under `/static/` plus `<link rel=icon href=/static/...>` (`.svg` is already in D5's content types).
7. **CSP.** Real server headers on `/`, `/static/app.js`, `/api/state` and both 404s carry `default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'`, `nosniff`, `no-store`, `no-referrer`, `CORP same-origin`. In force: an injected inline `<script>` did not run, inline `style=` attribute was refused, cross-origin `fetch` refused (each logged as a CSP violation). (A CDP `eval` probe is not evidence either way; `Runtime.evaluate` bypasses CSP.) Console on the real page: only the favicon 404.

## What's solid

`textContent`-only rendering (`el()`), no `innerHTML`/`href`/`src` from data; fail-closed on non-2xx, timeout, bad JSON, wrong schema; stale handling hides "Nothing to report" and shows a `role=alert` banner; superseded-request guard (`seq`) and `finally`-scheduled next poll survive any failure; signature skip keeps DOM, focus and open state on unchanged data; sink-guard list matches security m3 with a planted positive per class; keyboard operation with visible focus; strong contrast in both schemes; the 1366x768 budget has wide margin.

## Open questions

1. M1 fix location: validate in the page only, or also pin the compose contract (a `compose` test that the three ids and the state/notice/finding invariants always hold)? I recommend both; the page check is the cheap one.
2. Favicon: D5 204 (recommended) versus a shipped `.svg`; the owner's taste on a browser-tab icon.

## Pass 2

Re-checked after the fixes, same method: `pytest -q tests/test_web_page.py` from `dashboard/` is **44 passed in 20 s** (was 22 in 24 s). Own harness again: the real `DashboardServer` with the real `compose` and real `Scheduler` over `FakeCheck`s (health pair with `depends_on`, a coordination check serving waiting and execution), plus the pass-through server for hostile and invalid shapes, in Chromium at 1366x600.

**Verdict: approve.** No blocker, no major open.

| Finding | Disposition |
|---|---|
| M1 fail-open `valid()` | **Fixed.** `areas: []`, only-waiting, `unreadable` without notice, unknown `state`, `problems` without findings, `clear` plus notice, count 0 with findings, `findings` an object, duplicate area, `ageS` null/-5, schema 2 each show the banner "unexpected reply" and "No data", never an all-clear. Mutant (count check removed) is killed by two cases. |
| M2 focus scroll, no test | **Fixed.** Health summary focused, window scrolled to 0, real re-render: focus kept, `scrollY` 0 (was 136). Mutants `preventScroll` removed and the focus block deleted are both killed by `test_focus_survives_a_rerender_without_scrolling`. |
| m1 `pollS` clamp | **Fixed**; mutant (clamp removed) killed. `ageS`: negative or non-finite is a contract violation; `stale:false` with `ageS` 99999 now shows the stale banner (verified). `updated` is now now minus `ageS`. Bad snapshot after good data replaces the old all-clear (test added; shape check runs before any render). `.is-stale` removed (grep: no hit in `web/` or tests). |
| m1 hung-server 17.8 s window | Not fixed, accepted (inside 60 s while the 38 s budget holds). |
| m2 plan §4.3 wording | Architect is correcting it to per-finding details; the page now labels the overflow block "N more and coverage". Not re-read here. |
| m3 `rem` body font, "1 problems" | **Fixed** (`font: 1rem/1.4`; singular label). |
| m4 real-server test, hostile fixture | **Fixed**: real-server and real-compose tests added; hostile-content test added. The amber blind spot of the "no red" check was not re-examined. |
| Favicon (Q6) | **Open, owned by D5/D7:** `console_problems` still filters `/favicon.ico` (`test_web_page.py:411`) and D5 still answers 404. Recommendation unchanged: 204 with the security headers. |

**The strict validator against the real server (the false-reject question).** Each state below came from the real `compose`/`Scheduler`; the page rendered it correctly with no "unexpected reply" and a clean console:

| State | API | Page |
|---|---|---|
| first cycle not complete (no results) | stale, age 46, three areas `unreadable`, counts 1/1/2 | stale banner, notices "no fresh result from ...", chips 1/1/2, no "Nothing" |
| clear (with coverage line) | all `clear` | no banner, 3 "Nothing to report", Coverage collapsed |
| problems with a caused finding (`chat down` caused by `falkordb-dev down`) | counts 1/1/1, health 2 findings | chips 1/1/1, caused row indented, caused not counted |
| coordination unreadable (count 1 in two areas) | waiting/execution `unreadable`, health `clear` | notices in problem style, 1 "Nothing" (health only) |
| coordination findings, other areas clear | waiting `problems` | one chip, two "Nothing" |
| poller dead (clock +60 s) | stale, age 60 | stale banner, all areas notices |
| check hung past its timeout | coordination `unreadable` | notices, no all-clear |

Shipped fixtures `problems`, `unreadable`, `stale`, `clear` render as in pass 1. A hostile but contract-shaped snapshot (`<script>`, `"><img onerror>`, `javascript:`, BiDi override, 100k-char string, `__proto__`/`constructor` detail keys in every area) executed nothing and created no `img`/inline `script`/`iframe`. Fixes against each other: the strict `count = findings-without-cause + notices` rule matches `compose` (`compose.py` counted formula) in every state above, and the `ageS` rule cannot reject `compose` output (`_age` is finite and non-negative, `NO_RESULT_AGE_S` is 46 s).

Residual (nit): the validator does not check finding-id uniqueness or `kind`/`cause` placement; harmless to render.
