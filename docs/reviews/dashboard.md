# Review: Dashboard requirements

> **Status:** archived · **Owner:** `analyst` · **Tracks:** — · **Item:** `GAL-F0056`

## Scope & verdict

Scope: `docs/requirements/dashboard.md` (Status `Interviewing`, untracked), read in full against root `REVIEW.md`, root `AGENTS.md` conventions, and the repo's real signal sources (`skills/coordination-graph/SKILL.md`, `coordination-graph/README.md`, `falkor-chat/docs/SERVER.md`, `cypher-mcp/README.md`, `cpg/infra/ccg-falkordb.sh`, `.work-items/registry.jsonl`). Static review; nothing run except greps. Question: fit for `Ready for design`?

**Verdict: needs changes** (2 blockers). Fix these and the stakeholder questions below, then it is fit to flip.

CPG: not applicable — a requirements document review with no code-level component.

## Findings

### Blockers

**B1. "Waiting on the owner", "blocked" and "stalled" are undefined, and "stalled" has no signal source.** (FR-4, FR-2; verified by grep.)
`coordgraph inflight --waiting` returns only stakeholder questions on ledgers (`coordination-graph/README.md:68`). `inflight` also lists open "needs changes" verdicts and unpicked requirements. Whether those count as "waiting on the owner" is undecided. `skills/coordination-graph/SKILL.md:102` says "There is no `blocked`: it is derived from `Depends on`". `unit --needs` gives `blocked` per unit (README:69). Neither says what "blocked" means for the owner, and nothing in `coordination-graph/` defines or measures "stalled": grep for stall/age/days finds no hit. The architect cannot design FR-4 or write AC-4 without these definitions.
Fix: add an FR (or a short definition list) naming each class counted as waiting (ledger question, requirement awaiting confirmation, `proposed` backlog item awaiting approval, "needs changes" verdict, etc.). Define blocked (e.g. unmet `Depends on`/`Needs`). For stalled, either give a stakeholder-confirmed rule (no state change for N days) or drop it from FR-4 and AC-4. Ask the stakeholder; do not invent N.

**B2. FR-5's service list is ambiguous, and one service has no observable "stopped" state.** (FR-5, AC-5; verified in docs.)
- `cypher` MCP server: it is a stdio server that runs as a per-session container (`cypher-mcp/README.md:3`, root AGENTS). It is not an always-on endpoint with a health probe. "Stopped" is undefined, and a dashboard cannot observe a process that exists only while a client session runs. Decide what "healthy" means here (e.g. can run a read-only query through the same path an agent would) or drop it from v1.
- "FalkorDB" versus "the ccg store": the ccg store is itself a separate FalkorDB instance (`ccg-falkordb`, `127.0.0.1:6390`, `cpg/infra/`). There is also the shared dev instance and the host-published port `cypher-mcp` uses. Say which instance(s) "FalkorDB" means.
- falkor-chat server: `GET /health` exists (`falkor-chat/docs/SERVER.md:261`). Note that it reports 503 when FalkorDB is down, so the two signals are not independent. Say whether that is wanted.
Fix: name each service by instance and state, in business terms, what "unhealthy" means for it. AC-5 then needs a checkable stop procedure per service.

### Majors

**M1. A failed data source reads as "all clear".** FR-4 says an empty area "shows no items and no alarm". If the `coordination` graph or a health probe is unreachable, the dashboard would show nothing. That is a false all-clear on the one screen meant to be trusted. Add an FR: when a source cannot be read, or its data is older than the FR-1 bound, the area says so. AC-4 must then separate "nothing wrong" from "cannot tell".

**M2. FR-1's one-minute bound conflicts with how the coordination graph is fed.** The graph is mirrored from files by a post-edit hook registered in `.claude/settings.json` (README:82-86, 99-102). Files are the truth, and the sync header can show `drift`/`stale-parser`/`Hook disabled` (README:89-113). An edit made outside a Claude Code session, or with the hook disabled, never reaches the graph. AC-1 ("when a coordination item changes state, the page shows it within a minute") is therefore not achievable end to end. State what "item changes state" means (graph row changed vs. file edited) and whether graph drift is itself something to surface. Ask the stakeholder.

**M3. AC-4 and AC-2 have unmeasurable terms.** "No alarm" is undefined: colour, banner, count, or the absence of any problem marker. "One screen" has no viewport (the earlier phone use was retracted, so presumably a desktop browser; say so). AC-4's second clause ("exactly those two appear") is checkable. AC-5 "within about a minute" is checkable only if a number is fixed. Suggest a hard bound (e.g. 60 s, or 90 s with probe interval plus refresh) so a test has a pass/fail line. The same applies to AC-1.

**M4. The GAL-F0056 item is not registered.** `.work-items/registry.jsonl` ends at `GAL-F0055` (line 161); no `GAL-F0056` event exists. The header carries `Item: GAL-F0056`, which `wi headers sync` and the coordination mirror cannot resolve. Verified by grep. Mint it with `wi new` (or confirm it is pending an uncommitted registry write) before the flip.

### Minor

- **m1. Exposure is unspecified.** The audience retraction leaves "only the repo owner, a tab on the local machine", but nothing says the dashboard is not reachable from other hosts. It surfaces internal state of every component. Add one line to scope or an NFR (local only, no authentication needed because of it) so the architect does not have to guess. Open question for the stakeholder.
- **m2. AC-6 is thin.** "Offers no control" checks the UI only. If view-only matters, the intent is also that the dashboard has no write path to the graphs (read-only access). Add that to AC-6; it is cheap and testable.
- **m3. Mild solution language.** FR-1 "the open page" and "reload", and the FR-2 "landing view", presume a web page. The user's own wording ("a tab in a browser") supports it, so acceptable, but say "browser" once as a stated constraint rather than leaving it implied.
- **m4. Decision-log dangling references.** The 2026-12-19 entries on "Only the repo owner" and "Audience, revised" cite "Open question 1" and "user stories 4-5", which no longer exist. This is a consequence of the append-only log and correct as history; no change needed beyond B1/B2-style clarity. (Noted, not a finding to act on.)

### Checks passed

- **Decision log / audience pair:** append-only holds. The "revised" entry names the entry it overturns. The "retracted" entry names "Audience, revised", and restates that the earlier entry "stands again". User stories 4-5 and the access question are absent, consistent with the retraction. No defect.
- **Header:** header block is directly under the H1, bolded labels, ` · ` separator, `Status:` first token `Interviewing` (valid for requirements), `Owner:` `tico` backticked, `Tracks:` `—`, optional `Last updated:`/`Item:` follow. Conforms, apart from M4.
- **Growth-stops:** a first draft, no prior revision or review pass, so all text is new scope; no rework growth, restated history or restated facts found. Facts cited (three deferring docs exist; no OTel/Prometheus emission) check out: the three docs exist, and the only hits for opentelemetry/prometheus are in `cpg/spikes/frontend-fitness`, not emitters.
- **FRs vs. solution language:** FR-1..FR-5 are otherwise behavioural and free of tooling; "architect chooses" is stated.
- **Signal sources that do exist:** `coordgraph inflight [--waiting]`, `unit --needs`, falkor-chat `GET /health`, ccg-falkordb authenticated `PING` (`cpg/infra/ccg-falkordb.sh:262`). Missing: cypher-mcp health (B2), stalled (B1).

## What's solid

Intent and priority order are crisp; scope is well fenced (view-only, current state, three later items named); each AC maps to one FR; the decision log is well formed and traceable.

## Open questions (for the stakeholder, via `tico`)

1. What counts as "waiting on you" (ledger questions only, or also verdicts, requirements to confirm, backlog items to approve)?
2. What do you call "blocked" and "stalled", and how long without change is "stalled"?
3. Which FalkorDB instance(s), and what does a healthy `cypher` MCP server mean given it runs per session?
4. Is the dashboard local to this machine only?
5. Should the dashboard say so when the coordination graph is behind the files (drift)?

### Proposed REVIEW.md lines

None.

## Pass 2

Revised requirements re-read in full (FR-1..11, AC-1..9, log entries 10-17). Registry checked directly.

**Verdict: approve with suggestions.** No blockers remain; the doc can flip to `Ready for design` once M-a and M-b below are folded in (or the flip is made with them handed to the architect as stated constraints).

Growth-stops check: all growth is new scope (FR-6..11, AC-7..9, the stakeholder's answers). FR-4, FR-5 and FR-1 were reworked in place (stalled dropped, instances named, 60 s) with no stacked revision text. History sits in the decision log only. One duplicated fact: "stalled is not flagged" appears in both FR-7 and Out of scope (minor, m-d).

### Dispositions of Pass 1

- B1: fixed. FR-6 names the three waiting classes, FR-7 defines blocked, stalled is out of scope. New wrinkle in M-b.
- B2: fixed. FR-5 names both FalkorDB instances, FR-8 defines healthy per service including the `cypher` query-through path. "The main one" is still a descriptor, not an instance name (m-b).
- M1: fixed (FR-10, AC-8). New overlap in m-c.
- M2: fixed (FR-11, AC-9). AC-1 still says "coordination item changes state" (M-a).
- M3: partly fixed. 60 s is set; "no alarm" and "one screen" remain undefined (M-c).
- M4: fixed. `GAL-F0056` is now in `.work-items/registry.jsonl` line 162 (checked).
- m1: resolved by stakeholder decision (FR-9, local network, no login); judged only for testability below.
- m2: not fixed. AC-6 still checks "no control" only, not a read-only data path.
- m3: not fixed, accepted. "Page"/"reload" stay implied-browser; harmless.
- m4: no action needed. Log entry 12 still cites an "Open question" that now reads "None" (history, acceptable).

### Stakeholder answers folded in (question -> answer -> where)

- What counts as waiting? -> questions, unpicked requirements, reviews needing a call -> FR-6. Matches the classes `coordgraph inflight` already lists (README:68; inferred, not re-run).
- Blocked/stalled? -> blocked from dependencies only -> FR-7.
- Healthy? -> trivial request; query through `cypher` -> FR-8.
- Reachable from? -> local network -> FR-9, AC-7.
- Login? -> none -> FR-9. Stated testably in part (M-d).
- Unreadable source? -> problem notice -> FR-10, AC-8.
- Graph behind files? -> show as problem -> FR-11, AC-9.
- Freshness? -> 60 s -> FR-1, AC-1, AC-5.

### New and remaining findings

**Major**
- **M-a. AC-1 versus FR-11.** "A coordination item changes state" is ambiguous between the file edit and the graph row. With the hook-fed graph, a file edit may never reach the graph (README:82-102). Say AC-1 is measured from the change reaching the graph, and that a file change the graph misses is AC-9's case. Also state whether 60 s is end to end (probe or query plus render) so AC-1 and AC-5 are a single pass/fail number.
- **M-b. "Unit" in FR-7 is ambiguous.** Backlog items use `Depends on` (SKILL.md:102), ledger units use `Needs` (README:69, `blocked` from `--needs`). Name which one(s) FR-7 covers, and what "not finished" means (not delivered / ledger status not done). AC-4 says each definition is checked with one example, which is only checkable once this is fixed. FR-6(b) "Ready for design with no plan yet" needs the same precision: how is "no plan" determined (no `docs/plans/<slug>.md`)?
- **M-c. "No alarm" and "one screen" are still untestable.** Define "alarm" (any marker or count beyond the area heading, e.g.) and the viewport for AC-2. Carried from Pass 1 M3.
- **M-d. AC-7 does not test "no login".** It checks only that the summary loads from another device. Add: and no credential prompt is shown. Keep the exposure note out of the AC, per the stakeholder decision; the log entry (63) leaves "the architect notes the exposure" as an instruction not present in the body. Either move one line into the doc body (an Out-of-scope or constraint line: no authentication, local network only) or drop the log's implied duty.

**Minor**
- m-a. AC numbering: AC-6 sits after AC-9. Reorder, or note the numbering is intentional.
- m-b. FR-5 "the main one": name it (e.g. the shared dev FalkorDB instance) so AC-5 can stop a specific instance.
- m-c. FR-10 "health check failing" overlaps FR-8/AC-5 (a probe that returns "not healthy" versus a probe that cannot run). Say a failed probe result is unhealthy (AC-5) and an unreadable data source (graph, probe machinery) is FR-10.
- m-d. Duplicate fact (stalled not flagged) in FR-7 and Out of scope; keep one and cite it.
- m-e. Log entry 16 (60 s) refines entry 5 ("about a minute") without naming it; the rule requires a reversing entry to name what it overturns. Treat as a refinement, or add the pointer.
- m-f. AC-6 unchanged (Pass 1 m2): add that the dashboard has no write access to the graphs.

### Proposed REVIEW.md lines

None.

## Pass 3 (FR-13, FR-14, AC-11, AC-12; requirements commit f9596855, log entries of 2026-12-20)

Read: the four new lines, the two log entries, FR-2/3/4/5/7/9/11/12, AC-2/3/4/10, `dashboard/docs/DESIGN.md` §§2 and 5, the shipped check code (`checks/waiting.py`, `blocked.py`, `drift.py`, `probe_resp.py`, `registry.py`) and the fixtures. Requirements not edited. CPG: considered, not relevant (requirements review).

**Verdict: needs changes** (requirements wording only; four majors, none needs a back-end change). The intent is sound and consistent with FR-2/3/4/5/9/11/12; as written, AC-11's "pleasant" half and all of AC-12 cannot be tested.

### Majors

- **M-e. "Urgent" and "routine" are undefined (FR-14, AC-12).** The snapshot has no severity field (`DESIGN.md` §2: `kind`, `cause`, `area`). It does not need one: `kind` is a closed set of nine (`model.FINDING_KINDS`) and every finding carries it, so urgency is derivable page-side with no contract change, and the fixtures already carry `kind`. Which kinds are urgent is a product call, not an engineering one: stakeholder question Q1. Notices (an unreadable source, FR-10) are not findings and have no kind; say whether they are urgent (recommended: yes, they mean the page cannot be trusted). A `cause`-carrying finding is already muted: say it takes its root's tier or is routine (recommended: routine, it is a consequence). Without the table, AC-12 "a mix of urgent and routine" has no oracle.
- **M-f. "Short title, path/slug secondary" does not hold for today's titles (FR-14, AC-12).** Real titles (read from the producers): `question` = `<unit>: <question text, up to 140 chars>` (not short); `unplanned-requirement` = `<path up to 120>: Ready for design, no plan` and `needs-changes` = `<path>: needs changes` (path-led, the opposite of FR-14); `blocked-unit`/`blocked-item` = `<unit or ref>: blocked by <names>`; `graph-drift` and `service-unhealthy` are short prose. Notices render as `Cannot read coordination: coordination graph unreadable: graph-unreadable`. The page can meet FR-14 with no contract change: a per-kind lead label held in the page ("Review needs changes", "Requirement has no plan", "Blocked", "Waiting on you: <question>") with the title's path/ref part and `detail` as the secondary line. Cost to state in the requirement or plan: the page then depends on the title shape and on specific `detail` keys (`question`, `unit`, `ledger`, `backlog`), which `detail: {str: str}` does not promise. So the design must pin it with one fixture per kind **generated from the real checks' output**, not hand-written (REVIEW.md: a validator or consumer of a later producer's field must be round-tripped), and fall back to the full title when the shape is not recognised. The alternative, changing the producers' titles, is a data-contract change and is outside your constraint. Say "short" in a measurable way (for example "the lead text contains no `/` and is at most 80 characters, longer text is clipped with the full text in the drill-down") and say that the path is shown **in full** and unaltered somewhere visible (FR-12: paths and slugs never altered).
- **M-g. AC-11 contrast scope is too narrow and "dark" is ambiguous.** (a) "body text and problem text" omits muted secondary text (the new FR-14 secondary path line, "Updated", coverage, "Nothing to report"), chip text, both banner states, notice rows, `Loading`/`No data`, caused rows and the focus ring. Measurable form: every text-bearing element, computed colour against the effective background (composite alpha up the ancestors) at 4.5:1, **no large-text exemption** (otherwise the secondary line gets argued down to 3:1), and 3:1 for non-text parts that carry meaning (chip edge, focus ring; WCAG 1.4.11). Run it on the states clear, problems (including caused and "N more" open), unreadable, stale banner, failure banner, with keyboard focus on a row. This is automatable in the existing CDP harness. (b) "uses a dark theme": the page today follows `prefers-color-scheme`, so an OS set to light gets a light page. FR-13 says a calm dark theme; say **always dark**, or follows the OS (Q2, recommend always dark: the stakeholder chose one look for a tab left open all day). Test either way under both emulated schemes. (c) The 4.5:1 bound is the product owner's proposal (log entry 83); keep it labelled so, and have the stakeholder acknowledge it once.
- **M-h. Severity must not rely on colour alone (FR-14).** AC-12 says "tell which are urgent", not how. State that urgency is carried by text or shape (an "Urgent" label, a marker glyph, or position: urgent first) in addition to colour; testable as "the urgent set differs from the routine set in at least one non-colour property (text, position, glyph)", checked with the colour channel removed (computed text and order). This also keeps FR-4 intact: in a clear area no label, glyph or colour appears.

### Minors and interactions

- **FR-13 "colour reserved for problems" vs existing colour use.** Today the focus ring is blue and the stale/failure banner amber. Decide: banners count as problems (recommended), the focus ring is the one allowed non-problem accent. Then AC-4 gets a testable form: in a clear state no element has chroma above a small threshold except the focus ring on focus (the current "reddish" test misses amber; Pass 3 of the D6 review).
- **"Spacing and type are consistent, not browser defaults" has no oracle.** Either drop it from the AC and leave it to the stakeholder sign-off, or define it: one font family (not the UA serif), at most six distinct computed font sizes, spacing in multiples of a stated unit. Recommend the second, cheaply automated, plus the human look.
- **"Less dense" vs FR-2/AC-2/AC-4.** More whitespace costs height. The clear page ends at 310 px of about 600 available (D6 review), so one-screen holds with margin; the problems state may scroll (FR-2). Add to AC-11: clear state still fits 1366x768 after the redesign (re-run AC-4's fit check), and problem rows stay at the 8-row cap. Two-line rows (title plus secondary) double row height; the 8-row summary with 10 findings will scroll at 1366x768; acceptable by FR-2, say so.
- **Stale and no-data states in a dark theme (FR-1, FR-10, FR-11).** AC-11 and AC-12 are silent on them. Add: the stale banner, failure banner and `No data`/`Status not current` are visually distinct from a problem row and from the clear page, keep the banner `role=alert`, and meet 4.5:1; and any "stale" dimming of the page must not take text below 4.5:1 (the dead `is-stale` idea would). Testable on the existing fixtures.
- **Screenshot determinism ("stakeholder agrees pleasant").** No pixel-baseline test: headless Chromium resolves `system-ui` to whatever font the host has, "Updated hh:mm:ss" changes each run, and scrollbar and antialiasing differ across hosts. QA **can** assert: dark computed backgrounds, the contrast table, the urgent/routine distinction, one-screen fit, absence of unstyled UA defaults (font family, margins), no console error. QA **cannot** assert "pleasant" or "calm"; it can only produce the evidence: screenshots at 1366x768, DPR 1, one each for clear, problems (urgent and routine mix, one finding opened), stale banner and unreadable, from fixtures with a frozen clock, recording Chromium version and the resolved font, for the stakeholder to approve. Make the sign-off a decision-log entry ("stakeholder approved screenshots <ids> on <date>"), and say which states AC-11 means (recommend the four).
- **FR-12/AC-10 unaffected** provided the lead/secondary split only re-arranges bytes the server already redacted and never truncates a path; keep `textContent` and the D6 sink guards.
- **No back-end, contract, read-only-layer or dependency change is required** by FR-13/14 as recommended: the tier and label tables live in the page; fonts are the system stack (a web font would be a new asset and is not needed; the CSP `default-src 'self'` forbids a CDN); an icon, if wanted, is a Unicode glyph or a same-origin `.svg` under `/static/` (D5 already serves `.svg`), no inline style. The one cost is the page-side coupling of M-f, which needs the real-output fixtures.
- AC-12 "each row leads with a short title" should say "each finding row and each notice row".

### Questions for the stakeholder (with recommendations)

1. **Q1 Which problems are urgent?** Recommend: urgent = a stopped or unhealthy service, an unreadable source, a graph behind the files, test seams on, and a question an agent is waiting on; routine = a requirement with no plan, a review that needs changes, blocked work. Caused findings follow their root's tier shown muted.
2. **Q2 Always dark, or follow the computer's light/dark setting?** Recommend always dark.
3. **Q3 Which screenshots do you sign off?** Recommend clear, problems with a mix, stale banner, and unreadable, at laptop size.
4. **Q4 Is the 4.5:1 contrast bound acceptable for all text, including grey secondary text?** Recommend yes, all text.

### Proposed REVIEW.md lines

None (the "unmeasurable adjective in an AC" finding is already covered by the existing "check that cannot fail" rule).

## Pass 4 (FR-15, AC-13; requirements commit 0925d83a, log entries of 2026-12-20 "What should an expanded problem tell you" and "How much should the dashboard offer")

Read: the whole requirements document, root `REVIEW.md`, `dashboard/docs/DESIGN.md` §§2, 5.1, 5.3, 5.4, 6 (urgency/rows), `checks/probe_resp.py` (`HINTS`), `model.FINDING_KINDS`, `cpg/infra/README.md`, `cpg/README.md` (kill/recover paragraph), `skills/coordination-graph/SKILL.md`, `coordination-graph/README.md`. Requirements not edited; no service run. CPG: considered, not relevant (requirements review).

**Verdict: needs changes** (wording only; no back-end change implied by the intent). Two blockers: the worked examples are not copy-ready as written, and "who is responsible" has no source of truth. Growth-stops: the four added lines are new scope (FR-15, AC-13, two log entries, each one question to one answer); no rework growth, no restated history. Prior Pass 1-3 findings: not re-argued; FR-13/14 majors M-e to M-h were folded in (DESIGN.md §6 states urgency, labels, always-dark), checked by reading, not re-run.

### Blockers

- **B-a. The two commands are not copy-ready (AC-13, FR-15) — verified.**
  1. `coordgraph sync <file>`: there is no `coordgraph` on PATH. `coordination-graph/README.md` line 22-23: the CLI is `coordination-graph/coordgraph.sh`, and "`coordgraph <sub>` means exactly that" (the skill uses the short form as shorthand). Run from the repo root it must read `coordination-graph/coordgraph.sh sync <path>`. "Copy-ready" then fails in a pasted terminal; state the exact string, working directory (repo root) and that it needs `setup.sh` done once.
  2. "the listed file filled in": the drift detail `files` is one string of `path (state)` entries, up to 20, clipped at 600 characters, then `+N more` (DESIGN §5.3). So (i) there may be many files: one command per file, or `sync --changed`? Not decided; (ii) the state suffix must not enter the command; (iii) the clip can cut a path mid-name, so the command would name a file that does not exist, and files past the clip or the 20th are absent; (iv) state `gone` is not healed by `sync <path>` (README: `--all` prunes sources no longer on disk; not run, so inferred for the single-path form) and `stale-parser` is healed by sync of that file only if the parser is current. The requirement must say which command per state, or fix the whole case with one stated command (`sync --changed`, README line 64: "changed (hash moved)", which would not cover `unsynced`/`gone` either; `sync --all` covers all and prunes, and is heavier). Decide and say it; AC-13 then tests a drift list with a changed, an unsynced and a gone file.
  3. `cpg/infra/ccg-falkordb.sh up`: correct for a stopped/absent container (`up` is a no-op when running, `cpg/infra/README.md` Commands). It is wrong for most other `service-unhealthy` reasons on that source: `timeout`, `loading`, `bad-reply`, and a container restarted behind `up`'s back (`TIMEOUT_MAX` 0) where "`up` on the running instance fails too" and the remedy is `down --force`, then `up` (same README; `cpg/README.md` line 278-279). The reason classes are in the detail (`HINTS`), so guidance can key on `(source, reason)`, not on the source. The AC names only the `refused` case implicitly; say so ("for reason `refused`") and give the other reasons the generic line or their own text. Also "the store has no persistence, so it needs a rebuild afterwards" is accurate (`save ""`, no volume), but the rebuild is not one step: `create_users` (rotates secrets) then `refresh` (`cpg/README.md` line 279). Name the rebuild command or say "then run refresh" explicitly, else "needs a rebuild" is a how-to with no how.
- **B-b. "Who is responsible" is untestable: no source of truth (FR-15, AC-13) — verified by listing the kinds.** The nine kinds (`model.FINDING_KINDS`) and a knowable owner today:
  | Kind | Knowable owner from data the dashboard already reads |
  |---|---|
  | `question` | the repo owner (the question is to them); the asking unit/agent is in the detail |
  | `unplanned-requirement` | none in data; by convention the architect (a doc-kind owner table is in root `AGENTS.md`, not in the graph) |
  | `needs-changes` | the review's subject `Owner:` header, only if the document under review resolved (`subject`, `found by` exist; unresolved subject = no owner) |
  | `blocked-unit` / `blocked-item` | the ledger unit's assignee or the backlog item's owner, only if the graph carries it (not checked; DESIGN lists `waiting on` only) |
  | `graph-drift` | none (tooling; whoever edited the file) |
  | `service-unhealthy` | none per service; no owner registry exists |
  | `source-unreadable` (notice) | none |
  | `test-seams-enabled` | the repo owner who set the env var |
  Decide the rule: either a fixed per-kind table (state it in the requirement, with "the repo owner" as the answer where no role is knowable, and the agent role named only where the repo's doc-kind table already assigns it), or "owner header of the affected document, else the repo owner". Without that, "who is responsible" cannot fail, which is root `REVIEW.md`'s "a check that cannot fail". The same holds for "why it matters": give a per-kind, fixed, reviewable sentence, or drop it from the AC.

### Majors

- **M-i. The generic fallback and the kind coverage are unspecified (FR-15, AC-13).** AC-13 tests two named titles and one unnamed "kind with no specific guidance". With nine kinds plus notices, say which kinds have specific guidance in the first version (the first version of the table is the requirement, not the design's discretion) so the AC can plant a kind outside it. Axis for the coverage probe: kind x reason class x area (the `graph-drift` kind occurs in both Execution and Waiting with different titles, DESIGN §5.3; AC-13 names only "Coordination graph is behind the files", while the stakeholder's own pasted example was the Waiting variant "Waiting list may be incomplete: the graph is behind 1 file it reads"). Require guidance per (kind, reason) cell and a planted unknown kind and unknown reason that must show the generic line. The generic line is also newly specified here with no stakeholder wording: confirm it (see Q below).
- **M-j. Notices cannot expand (FR-3, FR-15) — verified.** DESIGN §6: "A notice row has nothing to expand". An unreadable source (e.g. "Cannot read coordination") is the problem where the owner most needs the fix, and FR-15 says "when the owner expands a problem". Either scope FR-15 to findings and say notices are out (then the stakeholder example class `source-unreadable` gets no guidance), or extend expansion to notices; this is a stakeholder-visible scope call.
- **M-k. Copy-ready text and FR-12 / the open network (FR-9, FR-12).** (a) FR-12 says paths and slugs are never altered; a path with a space, quote, `;`, `$(`, or a newline in a file name is shown verbatim, and FR-15 puts it into a command the owner pastes into a shell: a hostile or odd file name becomes command injection by copy-paste, on a page every LAN device can open without login. The control-character strip (AC-10) removes newlines and BiDi but not `;` or backticks. Require shell-quoting of the interpolated path (single quotes, with embedded quote handling) and a planted file name with `;`, a space and a `'` in AC-13; or restrict the command to names matching a safe pattern and fall back to the generic text. (b) A command is built from a path; the secret-masking in FR-12 applies to ledger text, not paths, so a credential-looking path component is shown as before; no new leak, but say the command text is built from the already-masked values and is not itself a free-text sink. (c) A new displayed fact, "who is responsible", must come from the same masked fields (an `Owner:` header is free text of a document; run it through the sink guards).
- **M-l. "Never runs a fix" is not testable as written (AC-13 last clause, AC-6).** "The dashboard offers no control that runs the fix" is a negative over a UI; the existing AC-6 form ("no control that changes any item or service, and its access cannot modify") is the testable one. Give AC-13 the same oracle: in the expanded DOM of every kind, no `button`, `form`, `a` with a non-fragment `href`, `[onclick]`, or `role=button`; no request other than `GET /api/state` and static assets leaves the page after expansion (a network log on the existing CDP harness); the only interactive element permitted is a copy control that writes to the clipboard, if the stakeholder wants one (FR-15 says "ready to copy" but not whether a copy button exists, and a clipboard button is itself a control; recommend: plain selectable text only, so the assertion stays strict). A mutant that adds a button must turn it red.

### Minors

- **m-e. Freshness and the 600-character clip.** FR-1's 60 s is unaffected (the guidance is static per kind). The clip is the real constraint, see B-a(2)(iii); any command built from `detail` text inherits it, and a clipped value must never be put into a command: say that a command is shown only when the value is whole.
- **m-f. "Solution language" in FR-15.** Mostly clean ("shown ready to copy" is user-facing). "With the affected file or service filled in" is acceptable. "A generic line saying so" is untested wording: define it (e.g. a line that says no specific guidance exists for this kind).
- **m-g. FR-14 interaction.** The expanded content adds four items per row; FR-14's lead/secondary, the 8-row cap and the one-screen fit (FR-2) are unaffected since expansion is on demand, but AC-11's contrast audit must include the new expanded text (and the command in a monospace block) at 4.5:1. Add to AC-13 or AC-11.
- **m-h. AC-13's "ccg-falkordb is unhealthy" example title.** The real title is `ccg-falkordb is unhealthy: <reason>` (DESIGN §5.4), and the expanded content in the stakeholder's paste had reason `refused`; write the AC against the real title shape and a named reason, otherwise an implementer may match the exact string.

### Unconfirmed by the stakeholder

The stakeholder chose the four items and "text plus copy-ready command, never runs it". Not confirmed and now in the text: (1) the generic fallback line; (2) that notices are included or not (M-j); (3) the concrete content: who is responsible per kind and the "why it matters" sentences (the stakeholder asked for the fields, not these answers; recommend a one-time readback of the kind table); (4) the rebuild statement for `ccg-falkordb`; (5) whether a copy button is wanted (M-l). AC-13's example commands were proposed by the product owner; flag them as such in the log entry, as was done for the 4.5:1 bound.

### Solid

FR-15 keeps the view-only scope (AC-6, Out of scope) intact; the data it needs (kind, source, reason class, files list) already exists in the snapshot, so guidance can live page-side or in a fixed server table without a read-only-layer change; the log entries are correctly one question to one answer.

### Questions for the stakeholder (with recommendations)

1. Who is "responsible" for each kind? Recommend the fixed table in B-b, "you" where nothing else is knowable.
2. Should an unreadable-source notice also expand with guidance? Recommend yes.
3. Select-and-copy text only, or a copy button? Recommend text only.
4. Is "no specific guidance for this kind yet" the wording you want for the generic line?

### Proposed REVIEW.md lines

None.

## Pass 5 (FR-15, AC-13 reworked in place, uncommitted; log entries 91-95)

Read: `git diff` of the requirements, `coordination-graph/coordgraph/sync.py` (`sync_paths`, `_delete`), `drift.py`, `coordination-graph/README.md`, `checks/probe_resp.py` (`classify_reply`, `HINTS`), DESIGN §§5.3, 5.4, 6. Not edited; no service run. CPG: considered, not relevant.

**Verdict: needs changes** (two majors, wording only). The rework is sound in intent and removes the Pass 4 blockers' substance; the reason-class coverage is still not testable and one of its named cases cannot occur.

### Dispositions of Pass 4

- B-a (commands): fixed in part. Real path and quoting are in; verified `sync '<path>'` is correct for **`gone`**: `sync_paths` deletes a stored path whose file is missing (`sync.py` 111-114, `_delete`); and for **`stale-parser`**: the skip test at line 120 compares `(sha, PARSER_VERSION)`, so a stale parser re-syncs (README line 139-140). `unsynced` and `changed` are plain syncs. So one command is correct for all four states; AC-13 should say so and plant each state. Open: see M-m, M-n.
- B-b (who is responsible): superseded by the stakeholder dropping it; no trace remains in FR-15 or AC-13 (grep of both lines).
- M-i (coverage): not fixed, see M-m.
- M-j (notices): fixed in FR-15 text; see M-o for what "stale-data notice" is.
- M-k (quoting, whole value): fixed in wording; oracle still vague, see m-i.
- M-l (no controls): fixed; AC-13 now names `button`, `form`, `onclick`, and the single request. Add `role=button`/`a href` and a planted-button mutant (m-j).
- Minors m-e (clip) folded as "only when whole"; m-f generic line fixed (wording given); m-g contrast fixed (AC-13 last sentence); m-h real title shape: not addressed, AC-13 now speaks of `ccg-falkordb` refused, which is fine.

Stakeholder answers folded: drop "who is responsible" -> yes, dropped; notices expand -> yes; selectable text only -> yes; fallback wording -> confirmed verbatim. All four match the text.

### Findings

- **M-m. "Matching remedy" is still untestable, and "restart behind the script's back" cannot happen (AC-13, FR-15).** The reason classes are `timeout, refused, bad-reply, loading, http-5xx, image-not-built, docker-unreachable, command-changed, invalid-config, unexpected` (`HINTS`), across four sources (`falkordb-dev`, `ccg-falkordb`, falkor-chat, `cypher-mcp`) plus coordination. AC-13 names only refused and one vague case, and no oracle says what "the matching remedy" is. Verified: a container restarted behind `up`'s back still answers `+PONG`/`-NOAUTH`, which `classify_reply` reports healthy, so the dashboard shows no finding for it; that case has no row to carry guidance. Remove it from the AC. Fix: put the guidance table in the requirement as (source, reason) -> fix in words or command, at least for `ccg-falkordb` x {refused, timeout, loading, bad-reply} and a stated default for every other cell ("fallback line"), and AC-13 plants one finding per row of the table plus one unlisted (source, reason). If the owner will not write the table, state that every cell outside `ccg-falkordb`/`refused` and the drift case shows the fallback line, which is testable as written.
- **M-n. The drift command's input is not well defined (AC-13).** The `files` detail is one string `path (state)` entries, at most 20, clipped at 600, `+N more` (DESIGN §5.3): (a) several files: one command per file, one command listing all quoted paths, or `sync --changed`? (b) how the page decides a path is "whole": a final entry cut by the clip, or the `+N more` tail; a path containing ` (` or `, ` makes the split ambiguous; (c) the Waiting variant ("Waiting list may be incomplete...") is the same kind with the same list. Say: one command lists every whole path in the list, shell-quoted, none if any entry is clipped, and the +N more case shows the command for the shown ones plus words for the rest; and plant a 25-file and a 700-character list. The "Given a clipped or missing path, no command" clause is otherwise not exercisable: clipping happens server-side and the page sees a shorter string.
- **M-o. "Stale-data notice" is ambiguous (FR-15, AC-13).** In the design stale data is a page banner (`role="alert"`, DESIGN §6), not a notice row; a timed-out probe is a notice (§2.3). Name which one(s) FR-15 means. If the banner, it needs an expand control or inline guidance, which is a design change against "nothing to expand" and FR-3/AC-3's "problem shown in an area"; say so, and amend FR-3 if notices now expand.

### Minors

- m-i. "Shell-quoted and safe to paste" needs an oracle: round-trip the shown command through a POSIX shell word-splitter (`shlex.split`, then `sh -c 'printf %s\\n "$@"'` style) and require the argument equals the original path byte for byte, for `;`, `'`, `$(`, space, backtick and a leading `-`. Also decide a path starting with `-` (quoting does not stop option parsing): show no command or say `--` if the CLI supports it (unchecked).
- m-j. The no-control clause: add `role=button`, `a[href]` not a fragment, `input`, and require the check to go red when a button is planted. "A page has no button" could be read as the whole page (FR-4's alarm-free state) and is already true; scope it to the expanded rows.
- m-k. FR-15 carries design vocabulary ("shell-quoted", `onclick`, "GET /api/state" in the AC): acceptable in an AC, but "shell-quoted" in the FR is solution language; "safe to paste into a terminal" is the requirement.
- m-l. Growth-stops: FR-15 and AC-13 were reworked in place (acceptable; FR-15 shrank in intent as "who" left, AC-13 grew by new scope only). Log entry 95 is a finding->resolution disposition ("analyst Pass 4 technical findings ... folded") with an open "to be confirmed at build"; that is not one question -> one answer and is what the growth-stops rule excludes. Remove it, or recast as "Are the commands right? -> product owner's proposal, to be verified at build (FR-15, AC-13)". Entry 89 correctly stays with the overturning entry 91; entries 92-94 are fine.

### Still unconfirmed by the stakeholder

The content of "what it means" and "why it matters" per kind (the stakeholder chose the fields, not the sentences; suggest one read-back of the table in M-m); whether stale-data banner means the banner (M-o); the commands themselves (marked as product-owner proposal, acceptable if stated in the log as above).

### Proposed REVIEW.md lines

None.

## Pass 6 (FR-15, AC-13 revised in place after Pass 5; log entry 95 replaced)

Read: the current FR-3, FR-15, AC-3, AC-13, AC-6 and the log tail; DESIGN §§5.4, 6 and `probe_resp.py` as in Pass 5. Not edited; no service run. CPG: considered, not relevant.

**Verdict: needs changes** (one major, two minors; wording only). Everything else from Pass 5 is closed.

### Dispositions of Pass 5

- M-m (reason coverage): partly fixed. The "restart behind the script's back" case is gone, and the rule "every producible pair has a table entry or the fallback" is the right shape. The AC that tests it is circular, see M-p.
- M-n (drift command input): fixed. One command per file, one file per state (`changed`, `unsynced`, `gone`, `stale-parser`; correct per Pass 5), a 25-file list and a clipped list. Add one oracle to AC-13 (m-m).
- M-o (stale banner): fixed in scope: the banner expands. No conflict with FR-3/AC-3 as a gate, but FR-3 reads "each problem shown in an area", and the banner and notice rows are not findings in an area; reword FR-3 to name "problem, notice and the stale-data banner" (m-n).
- m-i (shell oracle): fixed except for the leading `-`, see m-m.
- m-j (no controls): fixed; planted button and `role=button`/`a[href]` are in. A conflict is new, see m-n.
- m-k (solution language): fixed ("safe to paste").
- m-l (growth-stops, entry 95): fixed. Entry 95 is one question to one answer. Growth in FR-15/AC-13 is new scope only; no finding-to-resolution text remains.

### Findings

- **M-p. AC-13's coverage test is built from the table it checks, so it cannot fail (FR-15, AC-13; root `REVIEW.md` "a check that cannot fail").** "One planted finding for every row in the guidance table, plus one pair not in the table" proves each *listed* row renders; a producible pair that nobody put in the table is never planted, and the claim "every pair the dashboard can produce has an entry or the fallback" is untested for it. Also the "live spec's table" does not exist until the feature's close (root `AGENTS.md`: spec updated once at close), so during build and gate the AC points at nothing. On your question: keeping the table's *content* in the plan then `dashboard/docs/DESIGN.md` is fine; I disagree only that the AC may be anchored on it. Anchor AC-13 on the producers instead: the set of pairs is enumerated from the check code (the registry's sources, `ReasonClass` in `probe_resp.py` and each check's `reason_for`, plus the finding kinds of `model.FINDING_KINDS`), a test asserts each producible pair renders either its table entry or the fallback (never blank, never another pair's text), and a planted pair outside the enumeration shows the fallback. Mutant: delete one table row and expect the fallback for that pair; add a producible reason without a row and expect the fallback, not an error. State what a "pair" is for kinds that have no reason (`question`, `needs-changes`, blocked, drift): (source, kind), not (source, reason).
- **m-m. Two oracle gaps in AC-13.** (a) A leading `-` round-trips through a word-splitter intact yet is still read as an option by the CLI, so the check passes while the pasted command is unsafe. State the intended outcome: no command for such a path (words instead), or `--` before the path if the CLI accepts it (not checked); the round trip alone does not test it. (b) "Received whole" needs a criterion the page can apply: an entry is whole only when it carries its ` (<state>)` suffix and is not the clipped last entry; the `+N more` tail never yields a command. Plant a path containing ` (` as the near-miss.
- **m-n. FR-15 "no control of any kind" contradicts expandability.** A `<details>`/`<summary>` and a focusable banner are controls in the interactive sense. Say "no control that changes anything or leaves the page" (matches AC-6's wording), keep the AC's concrete list, and let expand/collapse be the one allowed interaction.

### Still unconfirmed by the stakeholder

The sentences for "what it means" and "why it matters" per pair; they will be authored in the plan, so a one-time read-back of the table (or an explicit "your call") should be logged before close. The command text is labelled the product owner's proposal (entry 95), which is sufficient.

### Proposed REVIEW.md lines

None.

## Pass 7 (FR-3, FR-15, AC-13 after Pass 6; uncommitted)

Read: the current FR-3, FR-15, AC-13. Not edited; no service run. CPG: considered, not relevant.

**Verdict: approve with suggestions.** Nothing blocks a hand-off to design/plan. Two small wording points below are worth folding in at the same pass; neither needs a re-review.

### Dispositions of Pass 6

- M-p (circular coverage): fixed. AC-13 now enumerates the pairs from the producers, with (source, kind) for reason-less kinds, and the three mutants (deleted entry, new reason, pair outside the enumeration) expect the fallback without an error. See s-a for how the enumeration must be obtained.
- m-m (leading `-`; "whole"): fixed. A leading-`-` path yields words, not a command; "whole" is defined as the `(state)` suffix and not the clipped last entry, `+N more` never gives a command, and the path containing ` (` is planted.
- m-n (no control vs expandable): fixed. FR-15 says "no control that changes anything or leaves the page (expanding and collapsing aside)"; FR-3 now names problem, notice and the banner and the coverage line, consistent with AC-3 ("expands a problem"; AC-3 can stay).

### Suggestions

- **s-a. Say the enumeration is derived, not typed.** "Taken from its registered sources, the reason classes its probes can report and its finding kinds" can be satisfied by a hand-written list in the test, which is the same circularity one level up (a new reason class would never enter it). Add "derived by the test from the code (registry sources, `ReasonClass`, `FINDING_KINDS`), not listed by hand", and state that a producible pair shows either a table entry or the fallback and never an empty block.
- **s-b. FR-15 still points at the "live spec's guidance table".** That table does not exist until the feature closes (root `AGENTS.md`). The AC no longer depends on it, so reword the FR to "an entry in the dashboard's guidance table" and let the plan place it.

### Still open (not a blocker)

The per-pair wording read-back with the stakeholder (you are asking separately). No new unconfirmed item: the fallback wording, notice/banner expansion, selectable text and dropping "who is responsible" are all logged answers; the command text is labelled the product owner's proposal (entry 95).

### Proposed REVIEW.md lines

None.
