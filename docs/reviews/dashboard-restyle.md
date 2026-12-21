# Dashboard restyle (R1) — gate review

> **Status:** archived · **Owner:** `analyst` · **Tracks:** GAL-F0056 · **Item:** `GAL-F0056`

## Scope & verdict

Scope: the uncommitted R1 build against `docs/plans/dashboard2.md` (spec) and `docs/reviews/dashboard.md` Pass 3: `dashboard/dashboard/web/{app.js,index.html,style.css}`, `dashboard/tests/test_web_page.py`, `tests/gen_fixtures.py`, `tests/fixtures/state_kinds.json`, `tests/qa/screenshots.py`, and the screenshots in `docs/test-reports/dashboard-restyle-evidence/` (viewed). Root `REVIEW.md` applied; `dashboard/` has none.

**Verdict: approve with suggestions.** No blocker. One major (a check that cannot fail: the disclosure-glyph contrast is unguarded) and a handful of minors. The look satisfies the brief: calm, dark, urgent/routine legible without colour, problems stand out (details in the product section).

CPG: considered, not relevant — page-side CSS/JS plus Python tests; no `cpg_dashboard` graph.

## Executed

- `pytest -q -m 'not live'` from `dashboard/`: **933 passed, 1 failed** (`tests/test_server.py::test_one_source_cannot_lock_out_another`, `ConnectionResetError`) while another agent's Chromium and my own were running. Re-run alone three times: passes (0.4 s). It is a D5 test the restyle does not touch, and it flakes under CPU load; the restyle did not cause it. `tests/test_web_page.py` alone: **63 passed** (44 s under contention; 20 s earlier for 44 tests). The first full run (889 passed, 45 errors) was my own harness colliding with the suite's Chromium, not a defect.
- **Scope of the diff:** `git status`/`git diff HEAD` under `dashboard/`: modified only `web/{app.js,index.html,style.css}` and `tests/test_web_page.py`; new only `tests/fixtures/state_kinds.json`, `tests/gen_fixtures.py`, `tests/qa/`. Nothing in `dashboard/dashboard/` outside `web/`, nothing in `dashboard/docs/`: contract, redaction, read-only layers, `server.py` (CSP) untouched. (Changes elsewhere in the tree belong to other work: `cpg/`, `docs/plans/dashboard.md`.)
- **No new dependency or inline code:** unfiltered grep over `web/` for `https?://`, `style=`, `<script`, `innerHTML`, `@import`, `url(`, `font-face`: the only hit is the existing `<script src="/static/app.js" defer>`. System font stack, glyphs as text and CSS `content`. Real-browser console clean on every state I loaded (CSP in force as in Pass 1; `Page` console empty; hostile run below).
- **Fixture drift:** `test_kinds_fixture_is_exactly_what_the_real_checks_produce_now` regenerates through `gen_fixtures.render()` and passed; the fixture covers all nine kinds (read the JSON).
- **My own instance on the real tree** (`run.sh`, 127.0.0.1:18399, never :8300, stopped after): real titles for the live repo render as intended (screenshot viewed): one urgent `Waiting list may be incomplete: the graph is behind 1 file it reads`, then `Requirement has no plan` and `Review needs changes` with the full path secondary; Execution drift; Health `ccg-falkordb is unhealthy: refused`.

## Independent measurements

**Contrast (my own JS, effective background composited up the ancestors, every text node and every `::before`/`::after` with content, fonts 14 and 16 px, no large-text allowance):** states clear, problems (closed, then all details/"N more" open, includes the caused row and the `▸`/`▾` glyphs), unreadable notices, stale banner over problems, stale clear ("Status not current"), no-data banner. 13 to 342 text items per state; **minimum 6.59:1** everywhere (muted secondary text 6.59, "Nothing to report" 7.28, disclosure glyphs 6.59), no ancestor opacity below 1. Non-text: focus ring 3 px `#8ab4ff` on the area surface 7.91:1; chip border 4.81:1; urgent bar 4.36:1, routine bar 4.39:1 (decorative: the label carries the tier; the caused row's grey bar is 1.34:1 and is also decorative); banner edge 10.19:1. There are no hover rules.

**Urgency without colour:** grayscale (CDP `achromatopsia`) screenshot of the mixed fixture viewed: `▲ URGENT` vs `○ ROUTINE` labels, order (urgent first), and a heavier lead colour for urgent still separate the tiers. Reduced motion: 0 elements with animation or transition.

**One screen:** clear fixture ends well inside 1366x768 and 1280x720 (`scrollHeight == innerHeight` in both, also with the stale banner over a clear page). Mixed state scrolls (allowed by FR-2).

**Hostile and extreme text (valid-shaped snapshot):** `<script>`, `"><img onerror>`, BiDi override in a review path and in a question title, a 3 000-char unbroken path, a 40 000-char question: `window.__pwn` unset, 0 `img`, no horizontal overflow beyond the existing 15 px scrollbar delta (1351 vs 1366), console empty.

**Keyboard:** Enter opens and Space closes a row summary; `:focus-visible` matches; 3 px ring.

**Mutants I ran on copies** (`DASHBOARD_TEST_WEB_DIR`): secondary text colour lowered to `#6a7380` -> killed (2 tests); tier sort removed -> killed (urgent/routine ordering test); every kind forced routine -> killed (3 tests); disclosure glyph colour set to `#3a4049` (about 1.3:1) -> **survived, suite green** (M1).

## Findings

### M1 (major) — contrast check cannot see pseudo-element glyphs

`test_contrast_meets_aa_in_every_state` walks text-bearing elements, so the `▸`/`▾` disclosure glyphs (`style.css`, `.finding summary::before, .drill > summary::before`) are outside it. The planned R2 mutant list covers a lighter secondary text, not this. Mutant above: glyph colour `#3a4049` leaves 63 passed. Today the value is 6.59:1 (I measured it), so the product is fine and the test is the gap: AC-11 says every text. **Fix:** in the harness, also read `getComputedStyle(el, '::before'|'::after')` where `content` is not `none`, composite against the element's background, and assert 4.5:1; keep the planted-4.4 positive control and add this mutant to it.

### m1 (minor) — the question-lead rule hides ordinary questions

`app.js` `present()`, case `question`: any `/` in the question text replaces the lead with `Question from <unit>`. The plan's "no `/`" test was meant to keep paths out of the lead (my Pass 3 wording), but "A/B", "and/or", "either/or" are common in human questions, and the owner then must open the row to read what is being asked. Narrow it to a path-shaped token (for example a `\S+/\S+\.\w+` match, or two or more slashes in one word) and adjust the AC wording accordingly. The fallback itself is correct and tested.

### m2 (minor) — the 8-row cap

Answer to the writer's flag: **acceptable, not a defect.** With 10 urgent and 2 routine in Waiting, 8 urgent rows show, the drill reads "4 more", the chip says 12, and no routine row is ever shown while an urgent one is hidden (checked). The cap was already in the previous design and FR-4 requires only that items be reachable, which they are. But "4 more" hides 2 urgent rows behind an unlabelled disclosure. Suggest "4 more (2 urgent)" (page-side, no contract change) when any hidden row is urgent.

### m3 (minor) — evidence screenshot is not real notice output

`tests/qa/screenshots.py` builds the unreadable state by hand (notice source `coordination graph`), so `unreadable-*.png` reads "Cannot read coordination graph". The real notice from `compose` has source `coordination` ("Cannot read coordination", secondary `coordination graph unreadable: graph-unreadable`, as in `state_kinds.json`). Generate the unreadable state from `compose` (the generator already does for Health) so the sign-off image shows the wording the owner will see.

### m4 (minor) — wording and density details

- A row whose lead differs from the title repeats it as a `title` row in the expanded detail (visible in `problems-1366x768.png`: `title` and `question` rows say the same); harmless, but it is the first thing in the drill-down. Show it only when the lead was clipped or rewritten.
- A graph-drift row puts the whole file list into the secondary line of the summary (8 files take five lines in the screenshot). Clip the summary line (CSS `line-clamp`) and leave the list in the detail.
- `tests/gen_fixtures.py` docstring names `tests/test_web_style.py` (R2, not yet written); the drift test lives in `test_web_page.py`. Fix the pointer when R2 lands.

### n1 (nit)

Plan R2 owns `tests/test_web_style.py`; the build already includes much of R2 (contrast, chroma, type scale) in `test_web_page.py`. Fine for the gate; R2 should say what remains. Text-zoom 200% and narrow phone widths were not re-measured (layout uses `minmax(0, 64rem)`; the detail list has a fixed left margin of 8.25 rem and would be tight below about 500 px); out of FR-2's laptop scope.

## Product reviewer's view

Looks good where it matters. Hierarchy is clear: a quiet near-black page, one raised surface per area, a small bold area title with a count chip, rows with a left bar, a small caps tier label, a normal-weight lead and a smaller grey path. Colour is rare and meaningful: warm coral for urgent, sand for routine, amber only for the full-width stale/no-data bar with a `⚠` glyph, which is unmistakable above the header. The clear state is almost empty and genuinely calm; "Nothing to report" is plain grey. Density is moderate: two-line rows with generous padding. On the real tree it is slightly monotonous: five identical bold "Requirement has no plan" leads and seven "Review needs changes", so the owner scans the grey path line for the distinguishing part; a lead that carried the document's short name would scan faster (a design choice for the architect, not a defect). The red "18" chip on an area with one urgent and 17 routine rows reads louder than the content warrants; consider colouring the chip by the highest tier only when more than half the rows are urgent, or showing "1 urgent" next to it. Would it satisfy "pleasant"? I judge yes for clear, mixed, stale and unreadable (the four screenshots); the stakeholder decides (R4).

## What's solid

Contract untouched and proven by diff and drift test; no new asset or dependency; `textContent` only and the D6 sink guards still pass; strict `valid()` from D6 retained; tier table, caused-row rule, fallback to full title and unrecognised kinds-as-urgent all implemented and killed by mutants; urgent-before-routine sort happens before the cap; contrast comfortably above AA in every measured state; banner and notices distinct by form and glyph, not hue alone.

## Open questions

None blocking. For R4: sign off the four screenshot states after m3 is regenerated from real output.

### Proposed REVIEW.md lines

Target: root `REVIEW.md`, "Always check". Source: M1.
- A computed-style audit (contrast, colour, size) over a DOM must also read pseudo-elements (`::before`, `::after`) that carry `content`; plant a low-contrast pseudo-element glyph as a mutant. An element walk alone is a bound, not proof.

## Pass 2 (fixed build, uncommitted)

Re-run: `pytest -q tests/test_web_page.py` from `dashboard/`: **71 passed** (21 s). Diff scope again: under `dashboard/` only `web/*`, `tests/test_web_page.py`, and new `tests/fixtures/state_kinds*.json`, `gen_fixtures.py`, `tests/qa/`; `dashboard/dashboard/` outside `web/` and `dashboard/docs/` untouched. Own instance on the real tree (127.0.0.1:18399, stopped; never :8300) and the pass-through harness in Chromium; collapsed `problems-1366x768.png` and my real-tree screenshot viewed.

**Verdict: approve with suggestions. No blocker and no major remains.** The round can close.

| Finding | Disposition |
|---|---|
| M1 pseudo-element glyph contrast | **Fixed.** My mutant (disclosure glyph colour `#3a4049`) now reddens 3 tests (`test_contrast_meets_aa_in_every_state`, `test_the_contrast_check_reads_pseudo_element_glyphs`, +1); was green. |
| m1 `/` hides questions | **Fixed.** `A/B testing or X/Y?`, `and/or`, `1/2 enough.` keep their text as the lead; `docs/plans/x.md`, `http://example.com/a`, `/etc/passwd` give `Question from U9`. Residual nit: a path with one slash and no extension (`docs/plans`) stays in the lead; harmless (question text, not a secret). |
| m2 hidden urgent rows | **Fixed.** Label is now `N more (M urgent)` when any hidden row is urgent (`app.js:225`). |
| m3 unreadable evidence | **Fixed.** `state_kinds_unreadable.json` is generated from real `compose`; notices read `Cannot read coordination` / `coordination graph unreadable: graph-unreadable` / `Cannot read cypher-mcp`, matching the live wording. |
| m4 duplicate `title` row, drift list, docstring | **Fixed.** `title` row only when the lead ends in `…`; drift row is `Open for the list of N files`, list in the detail; docstring now names `state_kinds_unreadable.json`. |
| Repetitive leads (product) | **Fixed and visibly better.** Real tree: `Requirement has no plan · agent-team-sandbox`, `Review needs changes · workflows` scan at a glance; the path stays on the second line. |
| Chip colour (product) | **Partly addressed, accepted.** The chip is still the urgent colour when one row is urgent (real tree: red "19" with 1 urgent, 18 routine) but its `aria-label` now reads `19 problems, 1 urgent`; no visible "urgent" count. Optional only. |

**New findings from the fixes (all minor/nit)**
- Leads are `label · subject`: subject empty or odd is handled (`docs/reviews/.md`, `docs/reviews/`, `.hidden` give the bare label; `x.md` gives `· x`); a 200-char slug clips to 80 characters **with the label kept** (label comes first); the subject is a substring of the path already shown, so nothing leaks that the secondary line does not; a planted `<script>`/BiDi path renders inert text, `window.__pwn` unset.
- `baseName` strips only the last extension: `a/b/c.tar.gz` leads with `c.tar`. Nit.
- `Blocked work · S2` is followed by `S2 waiting on ...`: the unit shows twice by design; fine.
- Two documents with the same file name in different components get the same lead; the secondary path disambiguates. Accepted.
- Collapsed `problems-1366x768.png` as a product reviewer: calm and clearly ranked; urgent coral rows first, sand routine rows, secondary grey paths, `4 more` at the bottom; the leads now carry the document name, so the list reads as a to-do list. The clipped `Requirement has no plan · connected-code-graph-egress-spec3-indexer-security-wi…` loses its distinguishing tail, but the full path is directly beneath. Would satisfy "pleasant"; the stakeholder decides at R4.
- Fixes against each other: the `…`-conditional `title` row and the 80-character clip agree (the full title appears exactly when the lead was clipped); the `N urgent` label and the urgent-first sort agree (hidden urgent rows only appear when urgent rows exceed 8); chip `aria-label`, `aria-describedby` on each area and the glyph contrast check are consistent; unreadable fixture and drift test pass together.

## Pass 3 (spec check)

Checked `dashboard/docs/DESIGN.md` §12 (the only section the diff changed; `git diff HEAD` shows 9 removed lines, all old §12 bullets), `dashboard/README.md` "Reading the page" and `dashboard/AGENTS.md` against the shipped `web/app.js`, `web/style.css`, `tests/test_web_page.py` and the fixtures, by reading and by Chromium probes on the pass-through harness.

**Verdict: approve with suggestions** (no blocker, no major; the close is not blocked).

| Claim | Check | Result |
|---|---|---|
| Banner above the header, `⚠ ` prefix, `ageS > 45` not trusting the flag, `Status not current`, `Loading`/`No data`, failure texts | `index.html`, `bannerText`, `render` | matches |
| Polling, abort, `pollS` clamp 5-60, `valid()` list, render exception drops data (`refresh` catch sets `app.data = null`, `unexpected reply`) | `app.js` | matches |
| Always dark, no `prefers-color-scheme`, system font, focus ring the one accent | `style.css`; no `@media` | matches |
| Tier table, unknown kind urgent, caused routine, every notice urgent, urgent-first order, caused under its root | `tierOf`, `ordered`; probe: `kind: "mystery"` renders `tier-urgent`, `▲ Urgent` | matches |
| Lead/secondary table for all kinds, fallback on a missing or empty key, `title` row only when clipped | `present()`, `findingItem` | matches except the 80-character claim (finding m5) |
| Question lead: path-shaped token only | probes: `docs/plans`, `.hidden`, `file.md alone`, `A/B` stay; `a/b/c` gives `Question from U9` | matches |
| `N more (K urgent)` plus ` and coverage`, `Coverage` | `renderArea` (`hiddenUrgent`, label order) | matches |
| Chip: sibling of the h2, `role="img"`, label `N problem(s), K urgent`, `aria-describedby`, coral iff urgent row or notice | code; probe earlier gave `12 problems, 4 urgent` | matches |
| One font family; at most six font sizes (four used); every margin, padding and gap a multiple of 4 px | my own measure on problems-open, clear and unreadable: sizes `12/14/16/20 px` (clear: three), 1 family, zero non-multiples | matches |
| Clear page near-neutral (OKLab chroma < 0.03) | computed from the clear page's greys: 0.003 to 0.022 | matches |
| Clear page fits 1366x640 | probe: `scrollHeight == innerHeight == 640` | matches |
| Contrast 4.5:1 incl. pseudo-elements; chip edge, tier bar, focus ring >= 3:1 | measured in the earlier passes (min 6.59; bars 4.4; ring 7.9) | matches; "tier bar" is the bar of a non-caused row (`test_web_page.py:1171`); a caused row's bar is grey at 1.34:1, decorative, and the spec does not claim otherwise |
| Fixtures and screenshot recipe, manifest fields | `gen_fixtures.py`, `qa/screenshots.py`; manifest keys `chromium`, `fontStack`, `resolvedPlatformFont` | matches |
| README "Reading the page" (dark, Urgent/Routine words, chip colour, `N more (K urgent)`, caused row under root) and `AGENTS.md` page-test note | read against code | matches |
| Spec form (root `AGENTS.md`): no history, no `Version:`, no change narrative | grep of DESIGN.md for `version:`, "no longer", "previously", "restyle", "as of": none; the one "now" is "now minus `ageS`" (a formula) | clean |
| Context-file bar | `awk 'length($0)>700'` over the three files: none; `AGENTS.md` 712 words | clean |

**Other spec parts the restyle could have changed and did not update:** none found. §2 (area titles `Execution`), §3 (CSP, static routes), §5 (producer titles and `detail` keys, which the page now depends on) and §7 are unchanged by the diff and still true; no remaining statement about indentation, "Execution and coordination", area-level `<details>` or light-theme colour (grep of DESIGN.md and README for `indent`, `muted`, `chip`, `light`, `Execution and`: only the new §12 and the corrected README lines).

**Findings**
- **m5 (minor, spec inaccuracy):** §12 "Rows" says the lead is at most 80 characters. A fallback row (a kind whose key is missing, or an unknown kind) uses the full title, unclipped: a 140-character title gave a 140-character lead (probe). Add "except a fallback row, whose lead is the whole title".
- **n2 (nit):** §12 does not say that a question whose `unit` is itself path-shaped falls back to the full title (`present()` re-tests the lead), nor where a caused finding whose root is absent sorts (after all roots; unreachable through `compose`, which attaches a cause only to an existing root). Harmless to omit; one clause each if the spec should be exhaustive.

### Proposed REVIEW.md lines

Target: root `REVIEW.md`, heading "Always check". Source: M1 of this review (Pass 1), recurring class: contrast/colour audits that walk elements only. **Not a narrowing**: it adds an obligation to an existing kind of check and removes none. Verbatim:

- A computed-style audit (contrast, colour, size) over a DOM must also read pseudo-elements (`::before`, `::after`) that carry `content`; plant a low-contrast pseudo-element glyph as a mutant. An element walk alone is a bound, not proof.

No line is made redundant by it, so no prune is proposed.
