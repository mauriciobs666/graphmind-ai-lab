# Dashboard — Initiatives page (GAL-F0057)

> **Status:** archived · **Owner:** `architect` · **Tracks:** GAL-F0057 · **Extends:** `docs/plans/dashboard.md`

States only the change. Requirements: `docs/requirements/dashboard-initiatives.md` (FR-1..FR-10, AC-1..AC-8); the first document's FR-1, FR-9 to FR-12, FR-15 and AC-13 as amended (`docs/requirements/dashboard.md`); data-availability findings: `docs/reviews/dashboard-initiatives.md` Pass 1 to 4; plan review: `docs/reviews/dashboard-initiatives-plan.md`. Live spec touched at close: `dashboard/docs/DESIGN.md` §1, §2, §4, §5 (new §5.6), §7, §8, §12 (§4 below). Unchanged and pinned: the CSP and every header (§3.3), the routes and methods (§3.1, §3.2), the Host allowlist, redaction rules (§7), the four read-only layers (§8), the poll pattern, the budget formula (§4.2), the dependency list.

CPG: considered, not relevant — `dashboard/` is not in `cpg/ccg/system.yaml`, so ccg has no impact answer; the evidence is files, git, the registry and the coordination graph, read directly.

## 1. Findings the design rests on

Verified on the real tree (2026-12-21) with throwaway scripts kept outside the repo (method in §5.4):

- Registry fold: 57 `F` items, 0 retired, 15 with a slug, **0 with an alias or `legacy`**; `ReadOnlyIdentity.load()` already exposes them as `identity.registry.state.items`.
- Documents under `<c>/docs/{requirements,plans,test-plans,test-reports,reviews,manuals}/*.md`: 988 on disk. Reading the 16 KiB heads takes 0.03-0.08 s; delivery headings of the 24 history files take 0.03 s. Both are redone every cycle, no cache.
- `waiting._docs_dirs` enumerates only `requirements, plans, test-plans, manuals` (`_SUBJECT_DIRS`): it needs a `kinds` parameter (one additive edit, same function reused).
- Plans, test documents and history are not in the graph: **documents and history come from files**, units, `Needs` and backlog items from the graph.
- Git (3,846 commits): per-path `git log -1` costs 13 ms; one `git log --name-only` over the six docs directories with `--literal-pathspecs` takes under 0.3 s (cost stated in §2.5); over 988 file paths it takes 3 to 6 s (rejected). `git ls-files -m -o --exclude-standard` over the same directories takes under 10 ms.
- `Unit.statusToken` in the graph (archived ledgers included): `accepted`, `delivered`, `gated`, `in-flight`, `paused`, `queued`, `abandoned`, `unknown`. `Unit.needs` is null when the cell is absent; no unit in the whole graph records one today.
- A `delivery_headings` match is not a delivery: `docs/HISTORY.md` carries 17 headings naming `C-1001` (phase and wave deliveries) while it is in progress (§2.3).
- 51 of 60 requirements documents match no registered feature (§7): the page lists registered features only (FR-1).

## 2. Design

### 2.1 One new source, `initiatives`, and an additive snapshot section

A new check `checks/initiatives.py:InitiativesCheck` (source `initiatives`) builds every row once per cycle and returns it in a new optional field `CheckResult.initiatives: InitiativesReport | None` (additive; existing `CheckResult(...)` calls unchanged; `scheduler._store` keeps it via `dataclasses.replace`). It has `areas = ()` and a class attribute `page = "initiatives"`; `registry.validate` accepts an empty `areas` only for `page == "initiatives"` (read with `getattr(check, "page", "summary")`). Reason: its failures belong to the page that shows its data, and a Summary notice would double the `coordination` notice a graph outage already raises. It is separate from `CoordinationCheck` so a git or document-scan failure degrades one fact on page 2 and never makes the Summary's Waiting and Execution unreadable. `ageS`, `stale`, the watchdog and the budget treat it as one more source.

`compose` adds a top-level key `initiatives` **only when the check is registered** (always in the service; absent in unit tests that register fakes, so every existing fixture stays byte-identical). `GET /api/state` stays the only data request; no new endpoint, route or static name beyond the file `initiatives.js` (the flat-`.js` rule of §3.1 serves it). `schemaVersion` stays 1 (additive, the `paths` precedent). The Summary's `valid()` ignores the key; page 2 validates it with its own gate (§2.6) and a malformed or absent section fails page 2 only. Payload: about 21 KB for 57 rows, paid by every poll (DESIGN §2 says so).

```
initiatives = { "state": "ok" | "unreadable",
                "notices": [Notice], "findings": [Finding],   # findings: copied graph-drift (below)
                "staleDays": 14,
                "coverage": { "total", "stage", "progress", "blocked", "changed" },  # ints over ALL non-retired features
                "rows": [Row] }                                 # [] when state is unreadable
```

| Row field | Type | Meaning and source |
|---|---|---|
| `id` | str | work-item ID (`plain`) |
| `title` | str | registry title, else slug, else ID; `waiting.free_text`, clipped to 140 (FR-12) |
| `slug` | str or null | `plain` |
| `component` | str | registry `home` (`repo` for the root), `plain` |
| `state` | `open` \| `delivered` \| `archived` | from `stage` (Delivered, Archived); anything else, null included, is `open` (FR-7) |
| `stage` | one of the six, or null | §2.3; null reads "not recorded" |
| `progress` | `{done, inFlight, notStarted, other}` or null | §2.4; null without unit rows |
| `blocked` | `{by: [str]}` or null | §2.4; null = no `Needs`/`Depends on` recorded; `by` may be empty (recorded, nothing unmet) |
| `waiting` | `[str]` | waiting-on-owner lines (§2.4), at most 5 |
| `changed` | UTC `YYYY-MM-DDTHH:MM:SSZ` or null | §2.5 |
| `ageDays` | int or null | `max(0, floor((now - changed)/86400))`, display only; null iff `changed` null |
| `stale` | bool | `state == open`, `changed` known and raw elapsed ≥ 14 × 86400 s (FR-4); never derived from `ageDays` |
| `flagged` | bool | `state == open` and (`blocked.by` or `waiting` non-empty, or `stale`) |
| `docs` / `docsMore` | `[str]` / int | whole repo-relative paths (`plain`), at most 12 shown |

Strings clip at 200 (title 140); lists at 5 (`by`, `waiting`) or 12 (`docs`). `stale` and `flagged` are server-side so the page needs no clock, timezone or `Date` arithmetic; the check takes `wall: Callable[[], float] = time.time` (tests inject it). `observed_at` stays monotonic.

**Drift and unreadable sources (FR-6, reuse).** `compose` copies into `initiatives.findings` the `graph-drift` findings of the `coordination` result when it is fresh and readable (progress, blocked and waiting are stale when the graph is behind). When `coordination` is not usable it adds that source's notice, but only while `initiatives` itself is readable (one notice per outage, not two). The source's own failure gives `state: "unreadable"` and the notice `initiatives unreadable: <reason>`; a missing or old result gives `no fresh result from initiatives`. A degraded git read is the notice `{source: "git", text: "git unreadable: <reason>"}`, the `compose._notice` shape, so the guidance parse and wildcard keys apply (§2.6); its rows keep `changed: null`. Reasons are members of `REASON_CLASSES` (§6.3); no class is added. A graph outage makes the whole section unreadable (simple, visible; per-fact degrade is rejected as not worth the second code path).

### 2.2 Efforts, documents and the link between them (`checks/efforts.py`, pure)

- **Efforts:** `identity.registry.state.items` with `type == "F"`, not retired: the fold of journal and tracked file that `wi` and the rest of the dashboard read ("as the work-item tooling reports them", AC-1). A degraded registry raises `SourceUnreadable("registry-unreadable")`.
- **Documents:** `scan_docs(root) -> list[Doc]` over `waiting._docs_dirs(root, kinds=ALL_KINDS)`, heads read with `waiting._read_head`, parsed with `parse_header`: `Doc(path, kind, status, ids)`; `ids` are the `Item:`, `Aliases:` and `Tracks:` ID tokens found by `coordgraph.history.find_id_tokens`, each resolved with `identity.candidates(token, <doc component>)` (scheme IDs exact; legacy names such as `C-1001` through the registry; unknown or ambiguous tokens ignored, never prefix-matched). Non-regular files and paths outside the root are ignored (`_safe_file`).
- **Link (narrows FR-7's "slug, then header"; wording proposed in §6):** a document whose header names one or more registered features belongs to **exactly those efforts**; a document naming none belongs to the effort whose slug it shares (`slug_matches`: file stem, with at most one role suffix of `-ml -graph -rca -impl -report -coordination -security` removed, with or without trailing digits, equals the slug). This is what lets the dashboard's two rounds resolve apart: `docs/plans/dashboard-coordination.md` (Tracks `GAL-F0056`) is F0056's ledger and `docs/plans/dashboard4-coordination.md` (Tracks `GAL-F0057`, created by `teco` for this round; the F0057 section leaves the first ledger) is F0057's, although slug `dashboard` would also match the stem `dashboard4`. A document may belong to several efforts.
- A **ledger** is a matched `plans/*-coordination.md`; its units come from the graph by path.
- **History files:** `docs/HISTORY.md`, `<top>/docs/HISTORY.md`, `<top>/kaizen/history.md` and `claude/<agent>/kaizen/history.md`, found by `scandir` (24 here; the corpus test enumerates them independently with `git ls-files`).

### 2.3 Stage: furthest ever reached, and what the files can prove

`stage_of(...)` returns the highest signal present, in the order Requirements < Design < Building < Testing < Delivered < Archived.

| Stage | Signal | Why it does not regress | Stays unrecorded |
|---|---|---|---|
| Requirements | a matched `requirements/` document | archived documents stay in place; only deletion loses it | requirements kept in prose only |
| Design | a matched `plans/` document that is not a `-coordination` ledger | same | design outside a plan file |
| Building | a matched ledger with a unit whose token is `in-flight`, `paused`, `delivered`, `gated` or `accepted` | a started unit never returns to `queued`; finishing the last unit keeps it (the AC-2 regression case) | units only `abandoned`/`unknown`; work with no ledger |
| Testing | a matched `test-plans/` document; a test report neither adds nor removes it | the plan stays | testing with no plan |
| Delivered | a delivery-shaped heading (`coordgraph.history.delivery_headings`) with a token whose `identity.candidates(token, scope)` meets the effort's candidates (scope from `backlog_path_for(history path)` and `scope_of(.., load_legacy_paths(root))`) **and** no open backlog item for the effort **and** no live unit | headings are append-only; "open" is read now, so reopening an item moves it back (accepted, §6) | delivery recorded under an ID the registry does not tie to the effort |
| Archived | at least one matched document is `archived` and every matched document is `archived` or `superseded` | the one signal that is not monotone: a new active document returns the effort to its earlier stage (accepted, §6) | none |

**Open backlog item (exact reading):** a graph `Item` with `open = true`, a marker word other than `rejected` (the `blocked.FINISHED_WORD` rule), and `ref` in `identity.candidates(effort.id, "")`. **Live unit:** a unit of a matched, non-archived ledger with token `queued`, `in-flight` or `paused`. Either keeps the effort at its pre-Delivered stage, so partial-delivery headings (`C-1001` phase waves, `GAL-F0056`'s sub-deliveries, F0057's first close entry while its round is running) never hide an open effort. Corpus test (§5.2 item 4): every real heading and backlog item, a planted partial-delivery heading, a minted `C-1001` and the two dashboard efforts.

`state`: `Delivered` -> `delivered`, `Archived` -> `archived`, else `open`; null stage is open (FR-7).

### 2.4 Progress, blocked, waiting on the owner

- **Progress:** over every unit of every matched ledger (one query over all ledgers, archived included): `done` = `accepted`; `inFlight` = `in-flight`, `paused`, `delivered`, `gated`; `notStarted` = `queued`; `other` = `abandoned`, `unknown`. Null without unit rows.
- **Blocked** is recorded when any unit of a matched ledger has `needs` not null, or an open backlog item for the effort has `dependsOn` not null. `by` = the `waiting on` details of the `blocked-unit` findings on those ledger paths and of the `blocked-item` finding for that item, from `blocked.collect_blocked(graph, identity)` (reused), attributed by detail keys `ledger` / `backlog` + `ref`, passed through `free_text` (`blocked.py` builds them with `plain`).
- **Waiting on the owner** (first page's FR-6 on the effort's documents): `waiting.collect_waiting(graph, root)` reused unchanged; a finding is attributed by its path detail (`ledger`, `requirement`, `review`) to the efforts that include that path; the line is the finding's own redacted title. It is not a "blocked recorded" fact.
- The check repeats the two collectors `CoordinationCheck` runs: measured 0.035 s and 0.013 s per run (whole coordination check 0.13 s), so the independence of the two sources is kept.

### 2.5 Last changed: commit date, or file time for uncommitted work (proposed FR-2 wording in §6)

Per document: the **commit date** of its newest commit; for a document that is modified or untracked in the working tree, the **file modification time** (the newer of the two when both exist). Effort = newest over its documents. Rejected: mtime alone (reset by checkout); `Source.syncedAt` (sync time); header `Last updated:` (optional); a commit-only rule (active uncommitted work would read stale). `git ls-files -m -o --exclude-standard` is the read-only detector: it reads the index and writes nothing; a `touch`ed but unchanged file must not be listed (verified in U3 by test, not assumed).

`checks/gitdates.py:last_changes(root, doc_paths, git, wall, timeout_s)` (the second and only other module allowed to import `subprocess`):

- Calls (`--show-toplevel` is compared with the root after `resolve()` on both sides, so a symlinked root passes), each argv-list, no shell, stdin `DEVNULL`, own process group, `--literal-pathspecs` (a `[1]` in a file name is not a glob), a `--` before the directory pathspecs (the six docs directories, filtered to the matched documents in Python): (1) `rev-parse --is-shallow-repository --show-toplevel`; (2) `log --no-renames --format=%x00%cI --name-only` (with `-c core.quotePath=false -c core.fsmonitor=false -c log.showSignature=false`); (3) `ls-files -m -o --exclude-standard`. One timeout for all three, `min(5, check timeout / 2)` s; stdout capped at 4 MiB (over: failure). Cost today 0.26 s, growing with commits that touch docs.
- Environment from scratch like the cypher probe: `PATH` (`DASHBOARD_PATH`), `HOME`, `LC_ALL=C`, `GIT_OPTIONAL_LOCKS=0`, `GIT_TERMINAL_PROMPT=0`, `GIT_CONFIG_NOSYSTEM=1`, `GIT_CONFIG_GLOBAL=/dev/null`; never `os.environ`. `git log` and `ls-files` write nothing; the read-only check is the **argv pin** (the subcommand is one of `rev-parse`, `log`, `ls-files`, no other verb or flag that writes); an unchanged-index assertion is a smoke test only, because `GIT_OPTIONAL_LOCKS=0` already stops `status` writing.
- Not recorded, never a silent wrong date: no `.git` entry at the root (file or directory; a worktree's is a file and works) -> null dates, no notice; shallow repository -> null dates (a depth-1 clone would date everything with one commit); `--show-toplevel` not equal to the real root after `resolve()` (a copy nested in another repository; a symlinked root still passes) -> null dates; no `git` on `DASHBOARD_PATH` -> `invalid-config`; timeout -> `timeout`; non-zero exit (including git's ownership refusal, since the global config that could hold `safe.directory` is disabled) or over-cap -> `unexpected`; each failure adds the `git` notice and raw text goes to the log.
- Stamps: a commit date must be timezone-aware, parse with `datetime.fromisoformat`; a file modification time is a float epoch from `os.stat`. **Both** go through the same bounds: not before 2000-01-01 and not more than 3600 s after `wall()`, finite; anything else (future, naive, implausible, NaN, unparsable) is "not recorded" for that document, never clamped to "now" (root `REVIEW.md` clamp rule).
- `%cI` is the committer date: a rebase or amend re-dates the commit; stated in DESIGN as a bound.

### 2.6 The page

**Two views, one document.** `index.html` gains a `<nav aria-label="Pages">` with two static links, `<a href="#summary">Summary</a>` and `<a href="#initiatives">Initiatives</a>`, inside `<header class="top">` (outside `<main>`, outside every `<details>`; the existing header row is reused so the Summary does not grow and keeps fitting 1366x640). Empty or unknown hash = Summary (AC-3). `app.js` listens to `hashchange`, shows `#areas` or `<section id="initiatives-view" hidden>`, sets `aria-current="page"`, and moves focus to the view's heading (`tabindex="-1"`). The nav precedes the rows in tab order, so the first Tab target becomes the Summary link; the contrast and first-Tab tests are adapted to that order (U5). Nav links and controls use the neutral tokens and the 3 px `--focus` ring; no UA link colour (it breaks the near-neutral chroma invariant). Rejected: a second HTML file at `/initiatives` (a new §3.1 route, duplicated banner and poll logic); a hash route adds no server surface and no link can leave the origin. All `href`s are static HTML; no JS assigns one.

**Render path.** `app.js` stays the single poller and owner of `refresh()`. (a) `signature()` covers `d.areas` **and** `d.initiatives` (a row change between two polls must redraw page 2; tested). (b) `app.js` passes its closure-private helpers to the view as one object, `Initiatives.render(section, view, prefs, ctx)` with `ctx = {el, details, findingItem, noticeItem, guidanceFor, clip, open}`; `initiatives.js` duplicates none of them. Copied drift findings keep `area: "execution"`; `validFinding` is called with `f.area` for them. The copied-finding rows and the notices render as on the Summary, expandable, with guidance (keys `finding:coordination|graph-drift`, `notice:git|<reason>`, `notice:initiatives|<reason>`; the `graph-unreadable`, `registry-unreadable` and `invalid-config` reasons have no wildcard today, so U4 adds entries, §3). (c) the `git` notice text has the `<source> unreadable: <reason>` shape `guidance.js` parses. (d) Open state and focus survive the 10 s rebuild with the Summary's mechanism: row keys `init:<id>`, the section `<details>` key `init:section`, the focus restore searches `document`.

`web/initiatives.js` is a plain script loaded before `app.js` (like `guidance.js`), one global `Initiatives` (`valid`, `render`); `app.js` calls it as `typeof Initiatives !== 'undefined'` inside `try/catch`, so a missing or throwing module costs page 2 only. `textContent` only; no markup from data; nodes are built through the `ctx.el` helper.

**Controls are static HTML**, outside rows, never rebuilt (focus and an open dropdown survive polls): `<select id="init-sort">` (Default, Stage, Component, Last change), `<select id="init-stage">` (`With a recorded stage` default, `Everything`, the six stages, `No recorded stage`), `<select id="init-component">` (`All components` + data-driven options, repopulated only when the component set changes), `<input type="checkbox" id="init-attention">` with a `<label>` "Blocked or waiting on me". No button, form or reset: the "All" values reset.

**Order, sections, counts.** Default: flagged first, then `changed` newest first, undated last, tie on `id`. An explicit sort applies inside each section: Stage = pipeline order, null last; Component A-Z; Last change newest first, undated last. Open efforts are the main list; delivered and archived efforts sit in one collapsed `<details>` "Delivered and archived (N)", never opened by the page. The checkbox filters `blocked.by` or `waiting` non-empty (FR-5), not `stale`. With Stage = default, efforts with null stage are hidden and the line reads `N efforts with no recorded stage hidden`, plus `(K flagged)` when K > 0; `Everything` and `No recorded stage` show them and remove the line. A second sentence `M more hidden by your filter` counts every other hidden effort (with any explicit Stage value, the null-stage efforts count in M, not N). Invariant, pinned by a test: shown (the section included) + N + M = registered. The coverage line reads `Recorded for N of M efforts: stage ..., progress ..., what blocks it ..., last change ...` with each fact's own count over all non-retired features.

**Missing facts** read `not recorded` in the same slot, never blank or zero (a recorded zero reads `0`). Row summary = marker, lead (title), secondary line `stage · progress · blocked · changed`; expanded `<dl>`: ID, component, documents, progress breakdown, `by`, `waiting`, changed date. Expanding makes no request; the DOM rebuilds only when the signature (rows plus prefs) changes.

**Markers.** A flagged row uses the Summary's routine look: text label `○ Routine` plus a reason (`Blocked`, `Waiting on you`, `Stale: N days`), glyph, tier bar, sand family; never colour alone; flagged sort first. Delivered and archived rows carry none. At least 4.5:1 text, dark only, system sans only (no monospace: no commands), 4 px multiples, no new colour. The laptop one-screen rule is for the clear Summary only; page 2 scrolls. The Summary shows nothing about efforts ("only problems" is untouched).

**Remembered choice.** `localStorage` key `dashboard.initiatives.view.v1`, value `{"v":1,"sort","stage","component","attention"}`. Read: access to `window.localStorage` itself, `getItem` and `setItem` are each inside `try/catch` (blocked storage = in-memory defaults). A raw string over 512 characters, non-JSON, a non-object or `v !== 1` gives all defaults; an out-of-enum field falls back alone; `component` must equal a current component, else `all` (checked after data arrives, kept unrendered before); `Object.hasOwn` reads only; the stored string is only a lookup key into the fixed option set, never put in the DOM. Written only on a control's `change`. Per origin: another Host name or IP has its own value.

**Strict gate** `Initiatives.valid`: known `state`; every row field with the right type and enum; `state` consistent with `stage`; `stale` and `flagged` false for non-open rows; `ageDays` null iff `changed` null; `changed` matching the UTC pattern; list caps; `coverage` five non-negative ints each ≤ `total`; `findings` and `notices` as the Summary's. Otherwise page 2 shows `Cannot show initiatives: unexpected reply`.

### 2.7 Trade-offs that decided it

- Stale and flagged server-side (injectable clock, no browser clock): one definition, fixed-clock tests.
- Files for documents and history, graph for units and needs: the only way to see plans, test documents and history.
- One directory-scoped git pass per cycle over per-file calls (3 to 6 s) and over mtime alone (wrong after checkout); file time only for uncommitted work.
- Reuse the two collectors over forking their rules, at a measured 0.05 s per cycle.
- Header names win over slug family (narrowing FR-7) because slug family alone mis-files numbered successors (`dashboard4*` under F0056).

## 3. Step-by-step implementation

Strictly sequential: units share test files (`test_guards_readonly.py`, `test_guidance.py`, `test_web_page.py`, `registry.py`), and each ends with the whole suite green (`.venv/bin/pytest -q` in `dashboard/`, `ruff check` on touched files) and its own gate. Each unit carries the existing-test edits its change breaks.

| Unit | Owner | Files (incl. existing tests it must edit) | Done when |
|---|---|---|---|
| **U1 contract** | `tdd-engineer` | `model.py` (`InitiativeRow`, `InitiativesReport`, `STAGES`, `STALE_DAYS`, JSON converters, `CheckResult.initiatives`, `Snapshot.initiatives` `NotRequired`), `compose.py`, `registry.py` (`validate`), `tests/gen_fixtures.py` + `tests/fixtures/state_initiatives*.json` (from a hand-built report), `tests/test_model.py` (the golden-shape test lists `initiatives` as optional), `test_compose.py`, `test_registry.py` | §2.1 emitted from a fake result; absent when unregistered; existing fixtures byte-identical |
| **U2 efforts** | `tdd-engineer` | `checks/efforts.py`, `checks/waiting.py` (`kinds` parameter), `tests/test_efforts.py`, `tests/effortfakes.py`, `tests/test_guards_readonly.py` (only if its allowlist names the new `coordgraph` submodules) | matching, link rule, stage signals and the Delivered rule pass on planted trees and the corpus (§5.2) |
| **U3 git** | `coder` | `checks/gitdates.py`, `tests/test_gitdates.py`, `tests/test_guards_readonly.py` (allow `subprocess` here, deliberately) | §2.5 pins, clock and failure tests pass |
| **U4 assemble** | `tdd-engineer` | `checks/initiatives.py`, `registry.py` (`build_checks`: one `ReadOnlyIdentity` shared by both coordination checks), `tests/test_initiatives.py`, `tests/graphfakes.py`, `web/guidance.js` + `tests/test_guidance.py` (`MODULE_SOURCES` gains `checks/initiatives.py: {"initiatives"}`; new guidance entries for `notice:initiatives|graph-unreadable`, `notice:initiatives|registry-unreadable` and `notice:git|invalid-config`, wording owned by `tico` as the first page's was; the enumeration also derives from code every notice reason page 2 can produce, i.e. `initiatives` and `git` crossed with `REASON_CLASSES`, plus the copied coordination notices, and a **new assertion fails on the fallback block for any such pair that has no exact or wildcard key**, unlike the existing check which accepts the fallback), `tests/live/measure_initiatives.py`, fixture parity test | rows, coverage, drift and degraded paths pass; the live run (§5.4) is recorded; the check finishes well inside `DASHBOARD_CHECK_TIMEOUT_S`; security look (a), (b), (d) |
| **U5 shell** | `frontend-engineer` | `web/index.html` (nav, hidden view, static controls), `web/app.js` (route, `hashchange`, signature, `ctx`), `web/style.css`, `tests/test_web_page.py` (first-Tab target, contrast, chroma; `index.html` has no `<script>` for `initiatives.js` yet), `tests/test_guidance.py` (the `CONTROLS` count scoped to `details *`) | Summary pixel-identical in behavior with an empty hash; nav and controls pass contrast, chroma, focus-ring tests; whole suite green |
| **U6 view** | `frontend-engineer` | `web/initiatives.js`, `web/index.html` (the `<script src="/static/initiatives.js" defer>` tag, loaded before `app.js`), `web/style.css`, `tests/test_web_page.py` (`ASSETS` gains `initiatives.js` in the same unit that creates it), `tests/test_initiatives_page.py` | the view renders from the fixtures; §5.2 items 7 and 8 pass |
| **U7 guards** | `frontend-engineer` | `tests/test_web_page.py` (scan rewrite and mutants), `tests/test_guidance.py` (AC-13 over both views), `tests/qa/screenshots.py` | §5.2 items 9 to 11 pass; security look (c), (e) |

Notes. U1: the row classes validate at construction like `Finding` (unknown stage, negative count, over-cap list raise). U4 call order: connect graph, identity, `collect_waiting`, `collect_blocked`, units query (all ledgers, status and `needs`), open-items query, `scan_docs`, history, `last_changes`; any exception outside git maps through `coordination.reason_for`. New `coordgraph` imports (`history`, `scope`, `parse.header`) stay under `checks/`.

## 4. Live-spec and doc changes at close (not now)

`dashboard/docs/DESIGN.md`: §1 (seven sources; `initiatives` has no area), §2 (new 2.5: section, row table, payload size), §4 table row, §5 new 5.6 (efforts, link rule, stage signals and bounds, Delivered rule, last-changed source and its bounds), §7 (effort titles and `by` through `free_text`), §8 (layer 2 gains the git read; layer 3 and the "no form, button or mutating fetch" statement rewritten to "no control that changes data"; layer 4 gains the second `subprocess` module), §12 (nav and hash route, static controls, `localStorage` key; the statements "no control ... (no button, form, link, input)" and "no form, button or inline script" rewritten to the allowlist). `dashboard/README.md` (the page, remembered view, "not recorded", git needed for last change) and `dashboard/AGENTS.md` (layout, second `subprocess` module, the view key).

## 5. Test strategy

### 5.1 Oracles independent of the code under test

Registry count: a script folds `.work-items/registry.jsonl` with `wilib.events.fold` (57 today); planted registries use a tmp `.work-items`. Stage: tmp trees written literally by `effortfakes.py`. Dates: tmp git repos with `GIT_COMMITTER_DATE` fixed; the expected `changed` is the literal passed in. Corpus expectations come from independent regex and `git ls-files` passes.

### 5.2 Behaviours, red to green

1. U1: section present iff the check is registered; unreadable, old and missing results give the §2.1 notices; coordination drift copied; coordination notice added only while `initiatives` is readable; an invalid row (unknown stage, negative count, over-cap list) raises; `validate` refuses empty `areas` without `page`.
2. U2 link: slug `dashboard` matches `dashboard.md`, `dashboard2.md`, `dashboard-coordination.md`, not `dashboard-initiatives.md`; a document naming `GAL-F0057` belongs to F0057 only even when its stem is `dashboard4-coordination`; **the real two rounds** (`dashboard-coordination.md` -> F0056, `dashboard4-coordination.md` -> F0057, `dashboard4.md` -> F0057) resolve apart; a ledger tracking two efforts belongs to both; `GAL-F0056` never matches `GAL-F00560`; a legacy name in `Tracks:` (`C-1001`) matches only after the effort is minted; symlinks and out-of-root paths are ignored.
3. U2 stage (AC-2): one planted effort per stage; **regression mutants**: complete every unit of the Building effort (stays Building); add a test report to the Testing effort (stays Testing); an `abandoned`-only ledger is not Building; one superseded plan with one archived plan is Archived; an added active document drops Archived back (the stated bound); no documents and no history gives `stage: null`, `open`, never stale.
4. U2/U4 Delivered corpus: over all 24 real history files and the real backlog items, the set of efforts read Delivered equals an independent expectation; planted: a partial-delivery heading for an effort with an open backlog item stays open; a heading plus a queued unit stays open; a minted `C-1001` (tmp registry, with the real histories and backlog) stays open; a heading with a closed item and no live unit is Delivered; the dashboard's own two efforts do not read Delivered while the F0057 ledger has a live unit.
4b. U2 link corpus: over all 988 documents with a tmp registry minting `cpg:C-1001` and `cobb:K-030`, per-effort document counts equal an independent pass (expected today: F0056 23, F0057 5, F0046 9, F0053 10, F0002 11, `C-1001` 253, `K-030` 15; re-derive at test time, the tree moves) and every document is listed under at most the efforts its header names, or under its slug family only when its header names none. F0056 reads **open** while its ledger has `queued` rows, so the live Delivered expectation is F0036 and F0039 (2).
5. U2/U4 facts: progress from a planted unit table; none -> null; `Needs` recorded gives `blocked` non-null and an unmet need lists `by`; none recorded gives null while a paused-unit `question` still gives `waiting`; a planted credential in an effort title, in a question and in a `Needs` reason never reaches `/api/state` (AC-6).
6. U3: fixed clock: exactly 14 × 86400 s is stale, 13 d 23 h 59 min is not (AC-4); delivered and archived at 30 days never flagged; stamps future (+3600 s boundary and +3601 s), NaN-like text, `inf`, naive, year 1970, a monotonic-sized number are "not recorded", never clamped; no `.git` -> null, no notice; shallow clone, a copy nested in another repository -> null, no wrong date; `git` missing -> `invalid-config`; a sleeping fake `git` -> `timeout` while rows survive; an untracked and a modified document use file time, a `touch`ed unchanged one does not; a dirty document with a future mtime (+3601 s) or an mtime before 2000 is "not recorded"; a repo reached through a symlinked root is dated, a nested copy is not; a file `a[1].md` is not confused with `a1.md`; a fake `git` records argv and environment: only `rev-parse`/`log`/`ls-files`, `--literal-pathspecs`, `--`, no shell, and a parent planted with `GIT_DIR`, `GIT_INDEX_FILE`, `GIT_CONFIG_COUNT`/`GIT_CONFIG_KEY_0`/`GIT_CONFIG_VALUE_0`, `GIT_CONFIG_PARAMETERS`, `GIT_EXEC_PATH`, `GIT_EXTERNAL_DIFF`, `GIT_SSH_COMMAND`, `GIT_TRACE`, `LD_PRELOAD`, `PAGER` shows none of them.
7. U4: coverage equals an independent count over all non-retired features, hidden ones included; drift shows on page 2; an unreachable graph shows the notice and no rows; fixtures from the real check over a planted tree equal the committed `state_initiatives*.json` (parity test).
8. U5/U6 page (Chromium): AC-3 landing and menu both ways (hash, keyboard, `aria-current`); AC-8 and FR-9 order incl. undated last and explicit sort inside each section; hidden-count sentences and `shown + N + M = registered` for combinations of Stage, Component and checkbox; `Everything` and `No recorded stage` remove the line (AC-1); marker present only on flagged open rows; "not recorded" never blank; coverage over all 57; a row that changes between two polls redraws; after three polls a focused row summary, the focused section summary, an open row, the open section and an open select keep focus and state; the checkbox changes only the view.
9. `localStorage` matrix (AC-5): not JSON, `null`, an array, `{"v":2}`, `{"stage":"nope"}`, a vanished component, 1 MB, `{"__proto__":{}}`, an HTML string as the component, `getItem` throwing, `setItem` throwing, and **the `window.localStorage` access itself throwing** (`SecurityError`): each falls back per field, no console error, no stored text in the DOM, the page still renders. Per-field write-site mutants: stored `sort`, `stage`, `component` and `attention` are each broken in a scratch copy and a named test reddens.
10. Static scan (AC-7), `test_web_page.py`: `ASSETS` includes `initiatives.js`; the `form element` and `button element` rules become an **allowlist** over `index.html` (exact interactive set: the two `#summary`/`#initiatives` links inside `nav`, outside `details`; the three `select` ids; the one checkbox); in every `.js` asset no `createElement`/`el(...)` of `a, button, form, input, select, textarea` (including helper-routed `el('button')`), no `innerHTML`, no `.href/.src =`, no network call outside `app.js`'s one GET. Planted mutants in a scratch copy of `web/`, each red: an extra `<button>`; `<a href="https://example.com">`; a second `<select>`; a `<form>`; `createElement('button')`; **`el('button')` through the helper**; `a.href = x` and `innerHTML` in `initiatives.js`; a `fetch` in `initiatives.js`.
11. AC-13 inside rows (the runtime net for helper-routed controls): after expanding every row on **both** views, `CONTROLS` over `details *` is 0 and the page-wide controls equal the allowlist; the planted-button-in-a-row mutant stays red. Request check: switching views, sorting, filtering and expanding make only the static requests (the exact allowlist gains `/static/initiatives.js`) and repeated `GET /api/state`. AC-6 on page 2: the stale banner above both views, host and no-login tests reused, masked title, drift and unreadable sources as problems with no empty list.
12. Per-field write-site mutants (server): break `stale`, `flagged`, `ageDays`, each `coverage.*` and each hidden-count term at its write site in a scratch copy; a named test reddens for each.

### 5.3 Fixtures

`gen_fixtures.py` builds `state_initiatives.json` (every stage, flagged, stale, undated, hidden) and `state_initiatives_unreadable.json` through `compose`; U1 from a hand-built report, U4 adds the parity test against the real check over a planted tree.

### 5.4 Real-tree measurement (2026-12-21; scripts in the session scratchpad, read-only)

`measure.py` folds the registry with `wilib.events.fold`, scans all documents with `parse_header`, reads every history file with `delivery_headings`, and applies §2.2 to §2.3 (without the Delivered narrowing and the header-wins link, which the review's recompute replaces); unit signals read from the `coordination` graph with read-only Cypher.

| Measurement | Result |
|---|---|
| Registered features | 57 (15 slugged, 0 aliases, 0 retired) |
| Stage known (documents) | 13 of 57 (10 by slug, 3 more by a `Tracks:` header); 44 hidden by default |
| By stage, review's recompute including this plan | Requirements 3 (F0047, F0054, F0055), Design 2 (F0003, F0057), Building 1 (F0046), Testing 1 (F0053), Delivered 3 (F0036, F0039, F0056), Archived 3 (F0001, F0002, F0028); F0056 and F0057 move once the Delivered rule and the ledger split apply, so U4's live run is the reference |
| `Needs` recorded | 0 units in the graph; `blocked` is "not recorded" for all 57 today |
| Cost per cycle | scan 0.03-0.08 s, history 0.03 s, coordination reads 0.05 s, git as §2.5 |

U4's `tests/live/measure_initiatives.py` repeats it against the live service (check wall time over 20 cycles, row and coverage counts); those numbers, not these, go in the unit report.

## 6. Security scope, QA, risks and proposed requirements wordings

- **QA (`qa-engineer`, after U7):** AC-1..AC-8 black-box; regression of the first page's AC-2, AC-3, AC-4, AC-6, AC-10, AC-11, AC-12, AC-13; the owner step "page 2 from another LAN device" with the Summary's AC-7 (not automated); keyboard order, 4.5:1 contrast and dark theme on page 2.
- **Security look (`security-expert`):** after U4: (a) the git subprocess (argv, environment, `--literal-pathspecs`, hostile file names in output, output cap), (b) document-read surface (16 KiB heads, symlinks, hostile `Item:`/`Tracks:` values), (d) redaction of titles, aliases, `by`, `waiting`; after U7: (c) `localStorage`, (e) `initiatives.js` cannot send data.
- **Gates:** `analyst` per unit; the close follows the root rule.
- **Risks.** Stage is known for 13 of 57 and 44 are hidden by default; 51 requirements documents belong to no registered feature (§7). Archived is not monotone. A reopened backlog item moves a Delivered effort back. `%cI` is re-dated by a rebase. Unmeasured: how many efforts record `Needs`/`Depends on` (none in units today). Not verified from source: the exact `coordgraph.discover` chain for `load_legacy_paths` (U2 confirms with a minted legacy ID). Rollback is additive: removing the check from `registry.build_checks` returns the delivered behaviour and page 2 shows its unexpected-reply line.
- **Proposed requirements wordings (for `tico`; the plan does not edit requirements):**
  1. FR-2, last change: "When it last changed is the newest of the commit dates of its documents and the file modification time of any of its documents with uncommitted changes or not yet committed."
  2. FR-7, Archived: "Archived: at least one of its documents is archived and every one is archived or superseded, read now; the other stages are never lost."
  3. FR-7, Delivered: "Delivered: a delivery heading under its work-item ID or an alias is recorded in the component's history, it has no open backlog item and none of its ledger's units is queued, in flight or paused."
  4. FR-7, documents: "An effort's documents are those whose header (`Item:`, `Aliases:` or `Tracks:`) names its work-item ID or an old ID of it; a document that names no registered effort belongs to the effort sharing its slug."

## 7. Efforts to register to appear on the page

The page lists registered features only. **Cut rule:** a requirements document that is not archived or superseded, **and** no delivery evidence (no heading, kaizen entry or shipped artifact for it, and no closed item in its owner's history), **and** not already registered. Evidence below was read from the file listing, `HISTORY`/`history.md` greps and the registry; it is not an audit of each document.

| Slug | Old ID and legacy home | Component | Command |
|---|---|---|---|
| `connected-code-graph` (in progress; P0 and P1 delivered) | `C-1001`, home `cpg` | root `docs/` | `wi mint-legacy cpg:C-1001 --type F --title ...` then `wi set <ID> slug=connected-code-graph` |
| `workflow-dependence-overlay` (Interviewing) | `K-032`, home `falkor-chat` | `falkor-chat` | `wi mint-legacy falkor-chat:K-032 --type F ...` then `wi set <ID> slug=workflow-dependence-overlay` |
| `agent-reading-cost`, `agent-team-sandbox` | none | `repo` | `wi new F --slug <slug> --title ... --home repo` |
| `cobb-implementation-boundary`, `team-engagement-in-other-repos` | none | `claude` | `wi new F --slug <slug> --home claude` |
| `agent-import`, `deliverable-provenance`, `summary-nodes`, `workflow-composition` | none | `falkor-chat` | `wi new F --slug <slug> --home falkor-chat` |
| `kiro-vision-followups` | none | `kiro` | `wi new F --slug kiro-vision-followups --home kiro` |

The `mint-legacy` homes were verified by the review (`cpg:C-1001` and `falkor-chat:K-032` minted in a scratch clone); `claude:K-030` is refused (the home is `cobb`). Each is followed by `wi flush`. After minting `C-1001`, its documents join through `Tracks: C-1001` (the link rule resolves legacy names, §2.2), not through the slug alone (only about 5 of its ~80 documents share the slug).

**Excluded, with the reason:** `agent-knowledge-base-strategy` (`K-030` closed, `claude/cobb/kaizen/history.md:539`, 2026-09-19), `document-size-discipline` (plans and a ledger shipped; the growth-stops rule is in force in root `AGENTS.md`), `python-web-quirks-kb` (11 plans, test plan and report; `skills/python-web-quirks` exists). Backlog items with old IDs (`C-310`, `C-507`, `K-016`, `K-018`, `K-029`, `K-060`, `K-062`, ...) fail the cut rule (no requirements document of their own); `K-016` and `K-018` are feature-shaped proposals and the stakeholder's call.

## Ready to implement

Implement the plan at `docs/plans/dashboard4.md`, strictly in the order of the §3 table (U1 to U7), after the stakeholder has seen the four wordings in §6.
