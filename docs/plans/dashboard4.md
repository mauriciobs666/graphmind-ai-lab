# Dashboard — Initiatives page (GAL-F0057)

> **Status:** active · **Owner:** `architect` · **Tracks:** GAL-F0057 · **Extends:** `docs/plans/dashboard.md`

States only the change. Requirements: `docs/requirements/dashboard-initiatives.md` (FR-1..FR-10, AC-1..AC-8); the first document's FR-1, FR-9 to FR-12, FR-15 and AC-13 as amended (`docs/requirements/dashboard.md`); data-availability findings: `docs/reviews/dashboard-initiatives.md` Pass 1 to 4. Live spec touched at close: `dashboard/docs/DESIGN.md` §1, §2, §4, §5 (new §5.6), §7, §8, §12 (see §6). Unchanged and pinned: the CSP and every header (§3.3), the routes and methods (§3.1, §3.2), the Host allowlist, redaction rules (§7), the four read-only layers (§8), the poll pattern, the budget formula (§4.2), the dependency list.

CPG: considered, not relevant — `dashboard/` is not in `cpg/ccg/system.yaml`, so ccg has no impact answer; the evidence is files, the registry and the coordination graph, read directly.

## 1. Findings the design rests on

Verified on the real tree with throwaway scripts (kept outside the repo; method in §5.4):

- The registry folds to 57 `F` items, 0 retired, 15 with a slug, **0 with an alias or `legacy`**. `wilib` `Item` carries `id`, `type`, `home`, `slug`, `title`, `aliases`, `legacy`, `retired`; `ReadOnlyIdentity.load()` already exposes them as `identity.registry.state.items`.
- Documents under `<c>/docs/{requirements,plans,test-plans,test-reports,reviews,manuals}/*.md`: 987 files; reading 16 KiB heads of all of them takes 0.03 s. Delivery headings of the 23 history files (3.7 MB): 0.03 s. Both are cheap enough to redo every cycle with no cache.
- `waiting._docs_dirs` only enumerates `requirements, plans, test-plans, manuals` (`_SUBJECT_DIRS`), not `reviews` or `test-reports`: it needs a `kinds` parameter (one additive edit, same function reused).
- Plans are not in the graph, history is never mirrored, test documents are not mirrored: **documents and history come from files**, units and dependencies from the graph.
- Git: `git log -1 -- <path>` costs 13 ms per path (100 calls, 1.26 s); one `git log --name-only` over all docs directories takes 0.06 s. One call per cycle, not per path.
- Ledger `Unit.statusToken` counts in the graph (all ledgers, archived included): `accepted`, `delivered`, `gated`, `in-flight`, `paused`, `queued`, `abandoned`, `unknown`. `Unit.needs` is `null` when the Needs cell is absent, `[]` for `none`.
- 51 requirements documents match **no** registered feature (§8): the page lists registered features only (FR-1), so most of the repo's real efforts are off it until registered.

## 2. Design

### 2.1 One new source, `initiatives`, and an additive snapshot section

A new check `checks/initiatives.py:InitiativesCheck` (source `initiatives`) builds every row once per cycle and returns it in a new optional field `CheckResult.initiatives: InitiativesReport | None` (additive; `CheckResult(...)` call sites unchanged). It has `areas = ()` and a class attribute `page = "initiatives"`; `registry.validate` accepts an empty `areas` only for `page == "initiatives"` (read with `getattr(check, "page", "summary")`, so existing checks and fakes are untouched). Reason: the source's failures belong to the page that shows its data, and a Summary notice would double the `coordination` notice a graph failure already raises. It is a separate check, not part of `CoordinationCheck`, because a git or document-scan failure must degrade one fact on page 2 and never make the Summary's Waiting and Execution unreadable. `ageS`, `stale`, the watchdog and the budget treat it as one more source.

`compose` adds a top-level key `initiatives` **only when the `initiatives` check is registered** (always in the real service; absent in unit tests that register fakes, which keeps every existing fixture byte-identical). `GET /api/state` stays the only data request; there is no new endpoint, route or static name beyond the file `initiatives.js` (the flat-`.js` rule of §3.1 already serves it). `schemaVersion` stays 1 (additive, the `paths` precedent). The page-1 `valid()` ignores the key; page 2 validates it with its own strict gate (§2.6) and an absent or malformed section fails page 2 only ("unexpected reply" line), never the Summary.

```
initiatives = { "state": "ok" | "unreadable",
                "notices": [Notice],            # source unreadable, or a degraded fact (git)
                "findings": [Finding],          # the graph-drift finding(s), copied by compose (below)
                "staleDays": 14,
                "coverage": { "total", "stage", "progress", "blocked", "changed" },   # ints over ALL non-retired features
                "rows": [Row] }                 # [] when state is unreadable
```

| Row field | Type | Meaning and source |
|---|---|---|
| `id` | str | work-item ID (`plain`) |
| `title` | str | registry title, else slug, else ID; `waiting.free_text` clipped to 140 (FR-12, same redaction as backlog titles) |
| `slug` | str or null | `plain` |
| `component` | str | registry `home` (`repo` for the root), `plain` |
| `state` | `open` \| `delivered` \| `archived` | from `stage` (Delivered, Archived); anything else, including a null stage, is `open` (FR-7) |
| `stage` | one of the six, or null | §2.3; null reads "not recorded" |
| `progress` | `{done, inFlight, notStarted, other}` or null | §2.4; null when no matched ledger has a unit row |
| `blocked` | `{by: [str]}` or null | §2.4; null = no `Needs`/`Depends on` recorded for the effort; `by` may be empty (recorded, nothing unmet) |
| `waiting` | `[str]` | waiting-on-owner lines (§2.4), at most 5 |
| `changed` | UTC `YYYY-MM-DDTHH:MM:SSZ` or null | §2.5 |
| `ageDays` | int or null | `floor((now - changed)/86400)`, computed server-side |
| `stale` | bool | `state == open` and `changed` known and elapsed ≥ 14 × 86400 s (FR-4) |
| `flagged` | bool | `state == open` and (`blocked.by` non-empty or `waiting` non-empty or `stale`) |
| `docs` / `docsMore` | `[str]` / int | whole repo-relative paths (`plain`), at most 12 shown |

Strings are clipped at 200 characters (title 140); lists at 5 (`by`, `waiting`) or 12 (`docs`). The marker is computed on the server because the page then needs no clock, no timezone and no `Date` arithmetic; tests inject the clock into the check (`wall: Callable[[], float] = time.time`). The check's `observed_at` stays monotonic.

**Drift and unreadable sources (FR-6, reuse, no duplicate detection).** `compose` copies into `initiatives.findings` the `graph-drift` findings of the `coordination` result when that result is fresh and readable (a graph behind the files makes progress, blocked and waiting stale on this page too), and, when `coordination` is not usable, adds that source's notice (`no fresh result from coordination` or `coordination graph unreadable: <reason>`, built by `compose._notice`). The `initiatives` source's own failure gives `state: "unreadable"` and the notice `initiatives unreadable: <reason>`; a missing or old result gives `no fresh result from initiatives`. Reasons are only members of `REASON_CLASSES` (§6.3); no new class is added. A degraded fact is a notice with text `last-change history unreadable: <reason>` (`timeout`, `invalid-config` for no `git` on `DASHBOARD_PATH`, `unexpected`); its rows keep `changed: null`. A checkout with no `.git` is not a failure: every `changed` is null, no notice, and the coverage line says so by counting 0.

### 2.2 Efforts, documents and the link between them (`checks/efforts.py`, pure)

- **Efforts**: `identity.registry.state.items` with `type == "F"` and not retired, the same fold of journal and tracked file the rest of the service reads ("as the work-item tooling reports them", AC-1; an allocated but unflushed ID is therefore listed). A degraded registry raises `SourceUnreadable("registry-unreadable")` (as `blocked.py` does).
- **Documents**: `scan_docs(root) -> list[Doc]` over `waiting._docs_dirs(root, kinds=ALL_KINDS)` (the extended function), reading each head with `waiting._read_head` and `parse_header`: `Doc(path, kind, status, ids)` where `ids` are the `Item:` token, the `Aliases:` tokens and every ID-shaped token of `Tracks:` (exact tokens, never prefixes). Files that are not regular files inside the root are ignored (`_safe_file`).
- **Match** (FR-7): a document belongs to an effort when, first, `slug_matches(effort.slug, path)`: the file stem, with at most one role suffix of the closed set (`-ml -graph -rca -impl -report -coordination -security`) removed and with or without trailing digits, equals the slug (`dashboard`, `dashboard2`, `dashboard-coordination` all match slug `dashboard`; `dashboard-initiatives` does not); or, second, its `ids` contain the effort's ID or one of its aliases. A document may belong to several efforts.
- A **ledger** is a matched `plans/*-coordination.md`; its units come from the graph by path.

### 2.3 Stage: furthest ever reached, and what the files can prove

`stage_of(docs, units_started, delivered) -> str | None` returns the highest of the FR-7 order that has a signal; the order is Requirements < Design < Building < Testing < Delivered < Archived.

| Stage | Signal | Why it never regresses | What stays unrecorded |
|---|---|---|---|
| Requirements | a matched `requirements/` document exists | archived documents stay in place; a deleted file is the only loss | an effort whose requirements live in prose only |
| Design | a matched `plans/` document that is not a `-coordination` ledger | same | a design done outside a plan file |
| Building | a matched ledger with a unit whose `statusToken` is `in-flight`, `paused`, `delivered`, `gated` or `accepted` | a unit never goes back to `queued`; a ledger whose units all finish keeps them (the regression case of AC-2) | units only `abandoned` or `unknown`, a ledger with no unit table, work with no ledger |
| Testing | a matched `test-plans/` document exists; a `test-reports/` document does not remove it and does not by itself count | the plan stays (FR-7) | testing with no test plan |
| Delivered | a delivery-shaped heading in a history file carrying the effort's ID or an alias or legacy ID (`coordgraph.history.delivery_headings`; each token resolved by `identity.candidates(token, scope)` against the effort's own candidates; scope from `backlog_path_for(history path)` and `scope_of(..., load_legacy_paths(root))`) | history is append-only | delivery recorded under an ID the registry does not tie to the effort (migrated items F0004-F0045 have no alias, so an old `K-` heading does not match them) |
| Archived | at least one matched document and every matched document has header `Status: archived` | **the one non-monotone signal**: a new active document for an archived effort moves it back to its earlier stage (accepted, stated in DESIGN §5.6) | an effort with a mixed set of statuses stays at its earlier stage (FR-7 as written) |

`state` follows (`Delivered` -> `delivered`, `Archived` -> `archived`, else `open`). "Not recorded" is `stage: null`, and for ordering and filtering it is open (FR-7).

### 2.4 Progress, blocked, waiting on the owner

- **Progress**: over every unit of every matched ledger (one query over all ledgers, archived included, because archived ledgers carry the history): `done` = `accepted`; `inFlight` = `in-flight`, `paused`, `delivered`, `gated` (built, not yet accepted); `notStarted` = `queued`; `other` = `abandoned`, `unknown`. Null when there are no unit rows.
- **Blocked**: recorded when any unit of a matched ledger has `needs` not null, or a backlog `Item` whose `ref` is in `identity.candidates(effort.id, "")` has `dependsOn` not null. `by` = the `title`-free `waiting on` details of the `blocked-unit` findings on those ledger paths and of the `blocked-item` finding for that item, obtained by calling `blocked.collect_blocked(graph, identity)` (reused, not forked) and attributing by detail key `ledger` / `backlog` + `ref`.
- **Waiting on the owner** (FR-2: the first page's FR-6 applied to the effort's documents): `waiting.collect_waiting(graph, root)` reused unchanged; each finding is attributed by its path detail (`ledger` for `question`, `requirement` for `unplanned-requirement`, `review` for `needs-changes`) to the efforts whose matched documents include that path; the line is the finding's own already-redacted title. Not a "blocked recorded" fact.
- Cost: the check repeats `collect_waiting` and `collect_blocked` that `CoordinationCheck` already runs (a few read-only queries each, in parallel with it). Accepted over a cross-check cache to keep the two sources independent; to be measured in U4 and revisited only if the check approaches its timeout.

### 2.5 Last changed: committed date of the newest matched document

Source: `git log` commit time (`%cI`) of each matched document, newest per path, newest over the effort. Rejected: `mtime` (reset by checkout, a clone makes everything "today"); `Source.syncedAt` (sync time, not edit time); header `Last updated:` (optional, `tico` only); ledger row dates (not in all ledgers). Consequence, stated in DESIGN: an uncommitted edit or an untracked new document does not count until it is committed (at the 14-day granularity this is immaterial); the history file itself is not the effort's document.

`checks/gitdates.py:last_commit_dates(root, paths, git, timeout_s) -> dict[str, float]` (the second and only other module allowed to import `subprocess`):

- One invocation per cycle: `[git, "-C", root, "-c", "core.quotePath=false", "-c", "core.fsmonitor=false", "log", "--no-renames", "--format=%x00%cI", "--name-only", "--", *paths]`; argv list, no shell, stdin `DEVNULL`, own process group, `timeout` of `min(5, check timeout / 2)` s, stdout read to a 4 MiB cap (over it: treated as failure); `git` resolved with `shutil.which("git", path=DASHBOARD_PATH)`.
- Environment built from scratch like the cypher probe: `PATH` (`DASHBOARD_PATH`), `HOME`, `LC_ALL=C`, `GIT_OPTIONAL_LOCKS=0`, `GIT_TERMINAL_PROMPT=0`, `GIT_CONFIG_NOSYSTEM=1`, `GIT_CONFIG_GLOBAL=/dev/null`; never `os.environ` (no `GIT_DIR`, `GIT_INDEX_FILE`, `GIT_EXTERNAL_DIFF`, `GIT_SSH_COMMAND`, `PAGER`). `git log` takes no index lock and writes nothing; `git status` and anything that refreshes the index are never called (a test pins the subcommand to `log`).
- Parse: a `\x00<iso>` line sets the current stamp, following non-empty lines are paths; per path keep the maximum. Stamps are accepted only when timezone-aware, parse with `datetime.fromisoformat`, year ≥ 2000 and not more than 3600 s after `wall()`; otherwise that stamp is "not recorded" (never clamped to "now": a clamped future date would read as changed just now and sort first; REVIEW.md clamp rule). A path git does not list (untracked, quoted oddly) has no date.
- Failure classes: no `.git` -> silent null dates; no `git` binary -> `invalid-config`; timeout -> `timeout`; non-zero exit or over-cap -> `unexpected`; each sets one partial notice (§2.1); raw text goes to the log only.
- Freshness: the call runs each cycle, so `changed` is at most one worst-age (38 s) old, inside the 60 s bound (FR-6); no cache, because a 0.06 s call does not need one.

### 2.6 The page

**Two views, one document.** `index.html` keeps one document and gains a `<nav aria-label="Pages">` with two static links `<a href="#summary">Summary</a>` and `<a href="#initiatives">Initiatives</a>` inside `<header class="top">` (outside `<main>`, outside every `<details>`; the header row is reused, so the Summary's height does not grow and the 1366x640 clear-page invariant holds). A hash route: empty or unknown hash = Summary (AC-3 landing); `app.js` listens to `hashchange`, shows `#areas` or the new `<section id="initiatives-view" hidden>`, sets `aria-current="page"` on the active link and moves focus to that view's heading (`tabindex="-1"`). Rejected: a second HTML file served at `/initiatives` (a new §3.1 route, a duplicated header and banner logic, two pollers); the hash route adds no server surface, no link can leave the origin, and the poll, the banner, the `ageS` and 45 s rules are shared by construction. All `href` values are static HTML; no JS assigns one (the `href/src assignment` guard stays).

**`web/initiatives.js`** is a plain script loaded before `app.js` (same pattern as `guidance.js`), exposing one global `Initiatives` with `valid(section)` and `render(section, view, prefs)`; `app.js` calls it only as `typeof Initiatives !== 'undefined'` inside `try/catch`, so a missing or throwing module costs page 2 only. Every string is `textContent`; no markup from data; no `createElement` of anything but `div`, `p`, `span`, `details`, `summary`, `dl`, `dt`, `dd`, `ul`, `li`, `option`.

**Controls are static HTML** in the view (outside rows, never rebuilt, so focus and an open dropdown survive the 10 s re-render): `<select id="init-sort">` (`Default`, `Stage`, `Component`, `Last change`), `<select id="init-stage">` (`With a recorded stage` = default, `Everything`, the six stages, `No recorded stage`), `<select id="init-component">` (`All components` + options set from the data; repopulated only when the component set changes), `<input type="checkbox" id="init-attention">` + `<label>` "Blocked or waiting on me". No button, form or reset control: "All" values are the reset.

**Order and sections.** Default: flagged first, then `changed` newest first, then efforts with no date last, tie on `id`. Explicit sort applies inside each section: Stage = pipeline order, null last; Component A-Z; Last change newest first, undated last. Open efforts are the main list; delivered and archived efforts are one collapsed `<details>` ("Delivered and archived (N)") that is never opened by the page. FR-10: by default efforts with `stage: null` are hidden and the page says `N efforts with no recorded stage hidden`, adding `(K flagged)` when K > 0 so a blocked effort is not silently folded away; `No recorded stage` or `Everything` shows them and removes the line. While any other filter is active a second sentence says `M more hidden by your filter`. The coverage line reads `Recorded for N of M efforts: stage, progress, what blocks it, last change` with each fact's own count, over all non-retired features.

**Missing facts** read `not recorded` in the same slot, never blank or zero (a recorded zero reads `0`). Row summary = marker (when flagged), lead (title), secondary line `stage · progress · blocked · changed`; the expanded body is a `<dl>` with ID, aliases (none), component, documents, progress breakdown, `by` and `waiting` lines, changed date. Expanding makes no request; open state is keyed `init:<id>` and survives a rebuild like the Summary's rows; the DOM is rebuilt only when the content signature (rows plus prefs) changes.

**Markers.** A flagged row uses the Summary's routine look: text label `○ Routine` plus a reason (`Blocked`, `Waiting on you`, `Stale: N days`), glyph, tier bar and sand family, so the cue is never colour alone; rows sort first by default. Delivered and archived rows carry none (server-side `flagged`/`stale` are false). Every text is at least 4.5:1, dark theme only, system sans only (no monospace here: no commands), 4 px multiples, no new colour. The laptop one-screen rule applies to the clear Summary only; page 2 scrolls. The "only problems" principle of page 1 is untouched: the Summary shows nothing about efforts.

**Remembered choice.** `localStorage` key `dashboard.initiatives.view.v1`, value `{"v":1,"sort","stage","component","attention"}`. Read: if the raw string is over 512 characters, not JSON, not an object, `v !== 1`, or a field is outside its enum, that field (or all of it for the first three cases) falls back to the default; `component` must equal one of the current data's components, else `all` (checked after data arrives; before then the stored value is kept unrendered); `Object.hasOwn` reads only; the stored string is never placed in the DOM, only used as a key into the fixed option set. Every `getItem`/`setItem` is inside `try/catch` (storage disabled = in-memory defaults). Written only on a change event of a control. Per-origin: a different Host name or IP is another origin with its own value.

**Strict gate** `Initiatives.valid`: `state` known; `rows` array; each row has every field of the table with the right type, a known `stage` or null, `state` consistent with `stage`, `stale` and `flagged` false for non-open rows, `ageDays` null iff `changed` null, `changed` matching the UTC pattern, lists of strings within the caps; `coverage` five non-negative ints each ≤ `total`; `findings`/`notices` as the Summary's. Anything else: page 2 shows `Cannot show initiatives: unexpected reply`.

### 2.7 Trade-offs that decided it

- Stale and flagged computed server-side (injectable clock, no browser clock) over page-side from `now`: one definition, testable with a fixed clock, no timezone risk.
- Documents and history from files, units and needs from the graph: the only way to see plans, test documents and history, which the graph does not hold; the graph's drift is surfaced, not hidden.
- Git, one call per cycle, over per-file calls (13 ms x 987 paths) and over mtime: correct after a clone, bounded, read-only.
- Reuse `collect_waiting` and `collect_blocked` over forking their rules, at the price of repeated queries per cycle.

## 3. Step-by-step implementation

Units are sequentially dependent where marked; each ends green (`.venv/bin/pytest -q` in `dashboard/`, `ruff check .` only on touched files) and goes through its own gate.

| Unit | Owner | Files | Done when |
|---|---|---|---|
| **U1 contract** | `tdd-engineer` | `model.py` (`InitiativeRow`, `InitiativesReport`, `STAGES`, `STALE_DAYS`, JSON converters, `CheckResult.initiatives`), `compose.py` (the `initiatives` section, drift copy, notices), `registry.py` (`validate` empty-`areas` rule), `tests/gen_fixtures.py` (+ `tests/fixtures/state_initiatives*.json`), tests `test_model.py`, `test_compose.py`, `test_registry.py` | §2.1 contract emitted from a fake `CheckResult`; absent when the check is not registered; existing fixtures byte-identical; the golden and drift tests pass |
| **U2 efforts** (after U1) | `tdd-engineer` | `checks/efforts.py`, `checks/waiting.py` (`_docs_dirs(root, kinds=...)` additive), `tests/test_efforts.py`, `tests/effortfakes.py` | slug and header matching, stage precedence and the six signals pass on planted trees (§5) |
| **U3 git** (after U1, parallel to U2) | `coder` | `checks/gitdates.py`, `tests/test_gitdates.py`, `tests/test_guards_readonly.py` (allowlist `subprocess` for this module, deliberately) | clock-injected parse and clamp tests, real temp repo, fake `git`, argv and environment pins |
| **U4 assemble** (after U2, U3) | `tdd-engineer` | `checks/initiatives.py` (`InitiativesCheck`), `registry.py` (`build_checks` builds one `ReadOnlyIdentity` and passes it to both coordination checks), `tests/test_initiatives.py`, `tests/graphfakes.py`, `tests/live/measure_initiatives.py` | rows, coverage, drift and degraded paths pass; live measurement (§5.4) recorded; check finishes well inside `DASHBOARD_CHECK_TIMEOUT_S` |
| **U5 page** (after U1; parallel to U2-U4) | `frontend-engineer` | `web/index.html`, `web/initiatives.js`, `web/app.js` (route, `hashchange`, hook only), `web/style.css` | both views render from `state_initiatives.json`; controls static; Summary unchanged when the hash is empty |
| **U6 page tests** (after U4, U5) | `frontend-engineer` | `tests/test_web_page.py` (scan rewrite), `tests/test_initiatives_page.py`, `tests/test_guidance.py` (the `CONTROLS` oracle scoped to rows), `tests/qa/screenshots.py` | AC-1..AC-8 page-side checks and the mutants of §5 are red when planted and green otherwise |

Contract notes for U1: `FindingJson`/`Snapshot` gain the optional `initiatives` key; `CheckResult.__post_init__` leaves the new field unvalidated beyond type (the rows validate themselves at construction like `Finding`: unknown stage, a negative count or an over-cap list raises). U2: `scan_docs`, `slug_matches`, `docs_of`, `stage_of`, `delivered(effort, history_index)`. U4 wiring: call order graph connect, identity, `collect_waiting`, `collect_blocked`, one units query, one backlog-items query, `scan_docs`, `last_commit_dates`; any exception outside git maps through `coordination.reason_for`; the git failure only adds a partial notice. Confine new imports (`coordgraph.history`, `coordgraph.scope`, `coordgraph.parse.header`) to `checks/` and extend the import-guard tests only for those.

## 4. Live-spec and doc changes at close (not now)

`dashboard/docs/DESIGN.md`: §1 (seven sources, `initiatives` has no area), §2 (new 2.5 `initiatives` section and the row table), §4 table row, §5 new 5.6 (efforts, stage signals and their bounds, last-changed source), §7 (effort titles through `free_text`), §8 (layer 2 gains the git read, layer 3 and the "no button, form or mutating fetch" statement rewritten to "no control that changes data", layer 4 gains the second `subprocess` module), §12 (nav and hash route, controls, `localStorage` key, and the two sentences that say "no control ... (no button, form, link, input)" and "no form, button or inline script" rewritten to the allowlist). Also `dashboard/README.md` (the page, remembered view, what "not recorded" means, git needed for last change) and `dashboard/AGENTS.md` (layout list, second `subprocess` module, the `localStorage` view key).

## 5. Test strategy

### 5.1 Oracles are independent of the code under test

- Registry count: a separate script folds `.work-items/registry.jsonl` with `wilib.events.fold` and counts `F` not retired (57 today); planted registries in tests use a tmp `.work-items` with a known count (AC-1).
- Stage: planted tmp trees built by `effortfakes.py`, one effort per stage, files written literally (no helper shared with the production matcher).
- Dates: tmp git repos created with `GIT_COMMITTER_DATE` fixed; the expected `changed` is the literal date passed in.

### 5.2 Behaviours, in red-to-green order

1. U1: snapshot with the check registered has `initiatives`; unregistered has none; a fresh-but-unreadable result gives `state: unreadable`, notice `initiatives unreadable: <reason>` and no rows; old or missing gives `no fresh result from initiatives`; coordination drift is copied into `initiatives.findings`; `coordination` unusable adds its notice; a row with an unknown stage, a negative count or an over-cap list raises at construction; `validate` refuses empty `areas` without `page` and accepts it with `page == "initiatives"`.
2. U2 matching: slug `dashboard` matches `dashboard.md`, `dashboard2.md`, `dashboard-coordination.md`, not `dashboard-initiatives.md`; a document whose `Item:`, `Aliases:` or `Tracks:` names the ID matches, `GAL-F0056` never matches `GAL-F00560`; precedence slug-then-header; a symlink or out-of-root path is ignored.
3. U2 stage (AC-2): one effort each at Requirements, Design, Building, Testing, Delivered, Archived shows exactly that stage; **regression mutants**: complete every unit of the Building effort (stays Building); add a test report to the Testing effort (stays Testing); add an unarchived plan to the Archived effort (documented bound: drops back); a Delivered heading in `HISTORY.md` under an alias or a minted legacy ID is Delivered; a unit `abandoned` only is not Building; no documents and no history reads `stage: null`, `state: open`, never stale.
4. U2/U4 facts: progress counts from a planted unit table with known tokens; no ledger gives null; `Needs` recorded gives `blocked` non-null and an unmet need lists `by`; none recorded gives null while the same effort's `question` finding gives `waiting` (AC-2 "not recorded" with a document present); a planted credential in the effort title and in a paused-unit question never appears in `/api/state` (AC-6, FR-12).
5. U3: fixed clock, `changed` exactly 14 x 86400 s old is stale and 13 days 23 h 59 min is not (AC-4); delivered and archived 30 days old are never stale or flagged; future stamp (+1 h and +1 s boundary), NaN-like text, `inf`, a naive stamp, a year-1970 stamp and a monotonic-clock-sized number each yield "not recorded", never clamped; a tmp checkout without `.git` gives null dates and no notice; fake `git` that sleeps gives `timeout` and a notice while the rows survive; a fake `git` that records argv and environment proves `log`, the `--` separator, no shell, and that a planted `GIT_DIR`, `GIT_INDEX_FILE`, `PAGER` in the parent never reaches it; the repo's `.git/index` is byte-identical after a run.
6. U4: coverage counts equal an independent count over all non-retired features, including hidden ones; drift test: graph behind the files shows the drift finding on page 2; an unreachable graph shows the notice and no rows.
7. U5/U6 page (Chromium, existing harness): AC-3 landing and menu both ways (hash, keyboard, `aria-current`); default order and sections (AC-8, FR-9) including undated last and an explicit sort inside each section; hidden-count sentence with and without flagged; `Everything` and `No recorded stage` show them and remove the line (AC-1); marker text label present on flagged rows and absent on delivered and archived; "not recorded" never blank; coverage line over all 57; an open `<details>`, the focused select and an open dropdown survive three poll cycles; a chosen sort and filter survive a poll and a reload (AC-5).
8. `localStorage` matrix (AC-5): not JSON, `null`, an array, `{"v":2}`, `{"stage":"nope"}`, a component absent from the data, a 1 MB string, `{"__proto__":{}}`, `<img src=x onerror=...>` as the component: each falls back to the default for that field, no console error, no stored text in the DOM (`innerHTML` of the view contains none of it), and `setItem` throwing (storage disabled) still renders.
9. Static scan rewrite (AC-7), `tests/test_web_page.py`: the `form element` and `button element` rules are replaced, not removed, by an **allowlist**: parse `index.html` and require the exact set of interactive elements (`a#`/href pair `#summary`, `#initiatives` inside `nav` outside `details`; the three `select` ids; the one `input type=checkbox`) with every `href` static and same-document; in `app.js`, `guidance.js`, `initiatives.js` no `createElement` of `a, button, form, input, select, textarea`, no `.href/.src =` assignment, no second `fetch` outside `app.js`'s one GET of `/api/state`; `initiatives.js` has no network call. **Planted mutants** (scratch copy of `web/`, each turns it red): an extra `<button>` in `index.html`; an `<a href="https://example.com">`; a second `<select>`; `createElement('button')` in `initiatives.js`; a `<form>`; a `fetch` in `initiatives.js`. `PLANTED`/`GUARDS` entries for the unchanged rules stay.
10. AC-13 inside rows (`test_guidance.py`): the `CONTROLS` count is taken over `details *` after expanding every row on **both** views and is 0; the page-wide menu and controls are asserted separately against the allowlist; the existing planted-button-in-guidance mutant stays red.
11. Request check: while switching views, sorting, filtering and expanding rows the only requests are the existing static ones plus `/static/initiatives.js` and repeated `GET /api/state` (the exact-request allowlist at `tests/test_web_page.py` gains the one file).
12. AC-6 on page 2: age (a stale snapshot shows the same banner above both views), no-login from another origin (existing host test reused), masked title, drift shown as a problem on page 2, unreadable `initiatives` and `coordination` shown as notices with no empty list.

### 5.3 Fixtures

`gen_fixtures.py` builds `state_initiatives.json` (rows of every stage, flagged, stale, undated, hidden) and `state_initiatives_unreadable.json` from real check output over a planted tree through `compose`; the drift test fails when they differ from a fresh run.

### 5.4 Real-tree measurement (measured 2026-12-21; scripts in the session scratchpad, throwaway, read-only)

`measure.py` folds the registry with `wilib.events.fold`, scans all 987 documents with `parse_header`, reads every history file with `delivery_headings`, and applies §2.2 and §2.3; the unit signal for the two ledger-bearing efforts without a clear stage was read with a read-only Cypher query on `coordination`.

| Measurement | Result |
|---|---|
| Registered features | 57 (15 slugged, 0 aliases, 0 retired) |
| With at least one document | 13: 10 by slug, 3 more by a header naming the ID (F0028, F0036, F0039) |
| Stage known | **13 of 57**; hidden by default: 44 (the requirements review estimated 10) |
| Per stage | Requirements 4 (F0047, F0054, F0055, F0057); Design 1 (F0003: its ledger has no unit rows); Building 1 (F0046: 5 `delivered`, 1 `accepted`); Testing 1 (F0053); Delivered 3 (F0036, F0039, F0056); Archived 3 (F0001, F0002, F0028) |
| With a matched ledger file | 8 |
| `Needs`/`Depends on` recorded per effort | not measured (the first page's coverage line counts them) |
| Cost per cycle | headers 0.03 s; history 0.03 s; one `git log` over docs 0.06 s |

U4 repeats it against the live service (`tests/live/measure_initiatives.py`: check wall time over 20 cycles, row counts, coverage) and records the numbers in the unit report; the plan's numbers are re-derived, not copied.

## 6. Units' QA and security scope

- **QA (`qa-engineer`, after U6, on the running service):** AC-1..AC-8 black-box; regression of the first page's AC-2, AC-3, AC-4, AC-6, AC-10, AC-11, AC-12, AC-13; the owner step "reach page 2 from another LAN device" with the Summary's AC-7 (not automated); a browser pass for keyboard order (menu, selects, rows), 4.5:1 contrast and the dark theme on page 2.
- **Security look (`security-expert`, after U4):** (a) the git subprocess: argv, environment scrub, repo-controlled config (`core.fsmonitor` is overridden, no hook runs for `log`), output cap, a hostile file name in the log output; (b) the new file-read surface: `Doc` heads capped at 16 KiB, symlinks and out-of-root paths ignored, a hostile `Item:`/`Tracks:` value cannot reach a path or the DOM; (c) `localStorage`: hostile or oversized value, no use as markup or key outside the fixed enum; (d) redaction of titles, aliases and `by`/`waiting` strings; (e) that `initiatives.js` cannot send data anywhere.
- **Gates:** `analyst` per unit; the close follows the root rule (spec updated by a delegated writer, `analyst` checks it against the diff, then `HISTORY.md`).

## 7. Risks and open questions

- **Stage is known for 13 of 57**; 44 efforts are hidden by default and 51 requirements documents belong to no registered feature (§8). The page is honest about this (coverage line, hidden count), but the stakeholder should see it before sign-off.
- **Archived is not monotone** (a new active document returns an archived effort to its earlier stage); FR-7 says "ever reached"; the closest derivable rule is stated in §2.3. Proposed requirements wording if the stakeholder wants it exact: "Archived: all its documents are archived at the time of reading; the other stages are never lost."
- **Last change is the committed date**: an uncommitted edit, or an untracked document, is invisible until committed. Proposed FR-2 wording: "When it last changed is the newest commit date among its documents; an uncommitted or untracked document does not count." Not a blocker.
- **Registered = the tooling's fold**, so an allocated but unflushed ID is listed (the brief's "flushed events only" is not what `wi` or the rest of the dashboard reads). If the stakeholder wants flushed-only, U4 filters on the tracked copy.
- **Unmeasured:** the repeated `collect_waiting`/`collect_blocked` cost (U4 measures it); how many efforts have `Needs`/`Depends on` recorded (expected near zero, like the first page).
- **Not verified from source:** the exact `coordgraph.discover` call chain for `load_legacy_paths` use in the delivered match (read `history.py` and `scope.py`, not `discover.py`); U2 confirms against a minted legacy ID in a tmp registry.
- **Rollback:** the change is additive (one optional key, one static file, one source); removing the check from `registry.build_checks` returns the service to the delivered behaviour, and page 2 then shows its unexpected-reply line.

## 8. Efforts to register to appear on the page (`wi mint-legacy`)

The page lists registered features only. **Cut rule:** an effort of feature size is one that has its own requirements document that is not archived or superseded (still open work), or a backlog item that names such a document as its own; defect-sized items (they cite a test report or a plan as evidence) and archived or superseded efforts are left off. Each needs `wi mint-legacy <home>:<name> --type F [--title T] [--home C]` when it has an old ID, then `wi set <ID> slug=<slug>` so its documents match (a document `Item:` header also works), then `wi flush`; one with no old ID is `wi new F --slug <slug>`. Check the `legacy_namespaces` home in `skills/work-items/docs/SPEC.md` before minting.

| Old ID | Name | Component | Slug to set |
|---|---|---|---|
| `C-1001` | Connected code graph (in progress; P0 and P1 delivered) | `cpg` (backlog `docs/BACKLOG.md`) | `connected-code-graph` |
| `K-032` | Workflow data-dependence overlay (requirements Interviewing) | `falkor-chat` | `workflow-dependence-overlay` |
| `K-030` | Agent knowledge-base strategy (requirements Ready for design) | `claude` (`claude/cobb/kaizen/plan.md`) | `agent-knowledge-base-strategy` |

Open requirements with **no** old ID (register with `wi new F`): `agent-reading-cost`, `agent-team-sandbox`, `document-size-discipline`, `python-web-quirks-kb` (root `docs/`); `cobb-implementation-boundary`, `team-engagement-in-other-repos` (`claude`); `agent-import`, `deliverable-provenance`, `summary-nodes`, `workflow-composition` (`falkor-chat`); `kiro-vision-followups` (`kiro`). Other backlog items with an old ID (`C-310`, `C-507`, `K-016`, `K-018`, `K-029`, `K-060`, `K-062`, ...) fail the cut rule: no own requirements document, or evidence-only citations; K-016 and K-018 are feature-shaped proposals with no document and are the stakeholder's call.

## Ready to implement

Implement the plan at `docs/plans/dashboard4.md`, in the order of the §3 table (U1 first; U2, U3 and U5 may run in parallel after it; U4 then U6).
