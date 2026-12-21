# Dashboard — Feature Requirements

> **Status:** archived · **Owner:** `tico` · **Tracks:** — · **Last updated:** 2026-12-21 · **Item:** `GAL-F0056` · **Extended by:** `docs/requirements/dashboard-initiatives.md`

## Intent
One shared place where a human can see, at a glance, everything relevant that the repo's graphs and components know: first what is waiting on them, then how project execution and coordination are going, then whether the graph and services are healthy. It is a new component meant to serve every other component, not just one.

## Problem & current state
Today the answers live in separate places: coordination state in the `coordination` graph (read through `coordgraph` on the command line), model call records in the llm-gateway, chat history in falkor-chat, code-graph state in the ccg store. Several earlier requirements docs deferred a dashboard as out of scope (`docs/requirements/llm-gateway-usage-stats.md`, `docs/requirements/cpg-agent-adoption.md`, `mcp-monitor/docs/requirements/mcp-monitor.md`). Nothing in the repo emits OpenTelemetry or Prometheus metrics today.

## User stories
- As the repo owner, I want to see what is waiting on me, so that I never block the team without noticing.
- As the repo owner, I want to see project execution and coordination state across components, so that I know what is in flight, blocked or done.
- As the repo owner, I want to see whether FalkorDB and the MCP servers are healthy, so that I notice a broken environment before an agent hits it.

## Functional requirements
- FR-1: Data shown is never more than 60 seconds old, and the open page updates itself without a manual reload.
- FR-2: The landing view is a single summary screen with three areas in priority order: waiting on the owner, project execution and coordination, health of the graph and services. With nothing needing attention it fits a laptop-sized browser window (about 1366x768) without scrolling; when many items need attention, scrolling is allowed.
- FR-3: Each problem, each notice and the stale-data banner can be expanded to show the detail behind it, and so can the dependency-coverage line.
- FR-4: The summary shows only what needs attention: items waiting on the owner, blocked work, and unhealthy services. An area with nothing to report shows no items and no visual problem indicator (alarm).
- FR-5: The first version covers only: the `coordination` graph, and the health of both FalkorDB instances (the shared `falkordb-dev` and the ccg store, `ccg-falkordb`), the falkor-chat server and the `cypher` MCP server.
- FR-6: An item counts as waiting on the owner when it is (a) an open stakeholder question on a coordination ledger, (b) a requirements document that is Ready for design with no plan yet (no `docs/plans/<slug>.md`), or (c) a document that is still open (not archived or superseded) whose latest review verdict is "needs changes".
- FR-7: Work counts as blocked when the coordination tooling derives it as blocked: a ledger unit with an unmet `Needs`, or a backlog item whose `Depends on` is not finished (finished as the coordination graph records it). The drill-down states how many items record dependencies, so an empty blocked list is never read as \"nothing is blocked\".
- FR-8: A FalkorDB instance or the falkor-chat server is healthy when it answers a trivial request; the `cypher` MCP server is healthy when a query sent through it succeeds.
- FR-9: The dashboard is reachable from other devices on the owner's local network, not only from the machine it runs on, with no login.
- FR-10: When a data source cannot be read (graph unreachable, health check failing), its area shows a problem notice naming the source, never an empty or "all clear" state.
- FR-11: When the coordination graph has fallen behind the coordination files, the summary shows that as a problem.
- FR-12: Credential-shaped strings (keys, tokens) in ledger question and status text are masked before display, best-effort; paths and slugs are never altered.
- FR-13: The page has a deliberate visual design, an always-dark calm theme suited to a tab left open all day. Colour is reserved for problems, so they stand out against a muted background; text keeps comfortable contrast; and spacing and type are consistent, not browser defaults.
- FR-14: Each finding row and each notice row is easy to scan: its urgency (urgent or routine) is visible without opening it, and it leads with a short title, with a long path or slug shown secondary. Urgent: a service unhealthy, an unreadable source, the graph behind the files, and a question waiting on the owner. Routine: a requirement with no plan, a review needing changes, and blocked work. A kind not listed counts as urgent.
- FR-15: Every problem row, every notice row and the stale-data banner can be expanded, and shows beside the facts: what it means in one plain sentence, how to fix it, and why it matters. Where a command fixes it, the exact command is shown as selectable text, to run from the repo root, safe to paste into a shell, one per affected file, and only for a value the server states was carried unaltered (an additive snapshot field `paths`: printable, at most 200 characters, not a parse-error file); otherwise the fix is described in words. Guidance depends on the problem's source and reason: every (source, reason) pair the dashboard can produce has either an entry in the dashboard's guidance table or the fallback, and never renders an empty block "No specific guidance for this kind of problem yet. See dashboard/README.md." The page has no control that changes data, and expanding a row makes no request other than the regular state fetch. (Relaxed by `docs/requirements/dashboard-initiatives.md`, FR-8, which allows the top menu and sort and filter controls.)

## Out of scope
- Acting from the dashboard: answering or dismissing a waiting item, restarting services, triggering refreshes. The first version is view-only; acting may come later.
- History and trends: the first version shows current state only, with nothing remembered over time. Telemetry protocol and display tool are not stakeholder requirements; the architect chooses them.
- Access control: no login in the first version, so the architect should note that coordination details are visible to the whole local network.
- Flagging stalled work (in flight but unchanged for some time).
- LLM cost and speed (llm-gateway), code-graph freshness, and agent activity: wanted, but after the first version.

## Acceptance criteria
- AC-1 (FR-1): Given the dashboard open in a browser, when a coordination file changes and the change reaches the `coordination` graph, then the page shows it within 60 seconds of reaching the graph, without a reload.
- AC-2 (FR-2): Given a fresh load, then the landing view is one screen showing the three areas in the order waiting on the owner, execution and coordination, health.
- AC-3 (FR-3): Given the summary, when the owner expands a problem, then they see the detail behind it.
- AC-4 (FR-4): Given nothing needs attention, then the summary lists no items and shows no problem indicator. Given one open stakeholder question and one stopped FalkorDB instance, then exactly those two appear. Each definition in FR-6 and FR-7 is checked with one example.
- AC-5 (FR-5, FR-8): Given either FalkorDB instance or the falkor-chat server is stopped, or a query through the `cypher` MCP server fails, then the health area reports that service as unhealthy within 60 seconds.
- AC-7 (FR-9): Given the dashboard is running, when it is opened from another device on the local network, then the summary loads and no login or credential prompt appears.
- AC-8 (FR-10): Given the `coordination` graph is unreachable, then its areas show a notice naming it as unreadable, and no area looks empty or healthy.
- AC-9 (FR-11): Given a coordination file was changed and the graph was not updated, then the summary shows the graph as out of date.
- AC-10 (FR-12): Given a ledger question containing an AWS-style key id, an `sk-` token, a PEM `-----BEGIN` line and a 40-character mixed token, in the same text as a 50-character review path and slug, then the secrets are absent from every byte of `/api/state` and from the rendered page, the path and slug appear unchanged, and a planted control character and BiDi override are stripped.
- AC-11 (FR-13): Given the page open on a laptop-sized window, then it uses a dark theme, and body text and problem text meet WCAG AA contrast (4.5:1) against their background. The stakeholder reviews a screenshot and agrees the look is pleasant.
- AC-12 (FR-14): Given findings of both urgency kinds, then each urgent row is labelled and sorted before routine rows, except that a problem caused by another problem is shown grouped under its cause, and each row leads with a short title with its path or slug in a secondary style, in every state (problems, stale, unreadable).
- AC-13 (FR-15): Given every (source, reason) pair the dashboard can produce (derived by the test from the code, not hand-listed: its registered sources, the reason classes its probes can report and its finding kinds; for a kind with no reason, the pair is (source, kind)), when each is expanded as a row, notice or the stale banner, then each shows what it means, how to fix it and why it matters, or the fallback line when it has no guidance entry. Given a pair outside that enumeration, a deleted guidance entry, or a new reason with no entry, then the fallback line is shown and nothing errors. Given `ccg-falkordb` refused, the fix names `cpg/infra/ccg-falkordb.sh up` and that a rebuild follows. Given the graph behind the files with one file in each state (`changed`, `unsynced`, `gone`, `stale-parser`), then each gets `coordination-graph/coordgraph.sh sync --confirm coordination '<path>'` for that file. A file gets a command only when the server states its path was carried unaltered (`paths`); the `+N more` tail and a clipped entry never give a command, and a path containing ` (` that arrived whole does; given a list of 25 files, a list clipped at 600 characters and a path that itself contains ` (`, then commands appear only for files in `paths`. Given a file name containing `;`, `'`, `$(`, a backtick or a space, then the command, passed through a shell word-splitter, yields exactly the intended arguments; given a path starting with `-` or `/`, or containing a control or bidi character, then no command is shown and the fix is given in words. Given any expanded row, then inside that row it contains no `button`, `form`, `onclick`, `role=button` or `a[href]` (a planted button turns this check red), and expanding makes no request other than `GET /api/state`. The expanded text also meets the 4.5:1 contrast bound of AC-11.
- AC-6 (Out of scope): The first version offers no control that changes any item or service, and its access to the graphs and services cannot modify them.

## Open questions
None.

## Decision log
2026-12-19 — What do you want to know first when you open it? → "What is waiting on me?" first; then project execution and coordination; then health of the graph and services (FalkorDB, the MCP servers); the other candidates (LLM cost and speed, code-graph freshness, agent activity) are also of interest, lower priority (user stories 1-3, FR scope).
2026-12-19 — Who looks at it, how often? → Only the repo owner, in a browser tab left open all day (user stories; Open question 1 narrowed to freshness; no multi-user needs recorded).
2026-12-19 — Audience, revised: also a once-or-twice-a-day check, phone use, and other people and agents, not only you → Overturns the entry above ("Only the repo owner, in a browser tab all day"); adds user stories 4-5; opens Open question 1 on access.
2026-12-19 — Audience, retracted: stakeholder withdrew the extra uses (daily check, phone, other people and agents) → Overturns the previous entry ("Audience, revised"); the 2026-12-19 "Only the repo owner, in a browser tab left open all day" entry stands again; removes user stories 4-5 and the access open question.
2026-12-19 — View only, or can you act from it? → View only for the first version; acting is out of scope for now (Out of scope; removes the open question).
2026-12-19 — How fresh must the data be? → Near-live, about a minute is fine (FR-1; removes the open question).
2026-12-19 — What does "at a glance" mean? → One summary screen with drill-down; shows only problems (FR-2, FR-3, FR-4; removes the open question).
2026-12-19 — Which components feed the first version? → Coordination graph plus health of FalkorDB, the cypher MCP server, the falkor-chat server and the ccg store; LLM cost/speed, code-graph freshness and agent activity later (FR-5, Out of scope; removes the open question).
2026-12-19 — History over time, and tooling preference? → Current state only for now; the architect decides the tooling (Out of scope; AC set; removes the open questions).
2026-12-19 — What counts as waiting on you? → Questions to the owner, requirements not picked up, reviews needing a call (FR-6; analyst B1).
2026-12-19 — How are blocked and stalled defined? → Blocked from dependencies only; stalled dropped (FR-7, Out of scope; analyst B1).
2026-12-19 — What does healthy mean per service? → Answers a trivial request; for the cypher MCP server, a query through it succeeds; both FalkorDB instances count (FR-5, FR-8; AC-5; analyst B2).
2026-12-19 — Where should it be reachable from? → Local network (FR-9, AC-7; opens Open question 1 on access).
2026-12-19 — Should anything limit who on the network can open it? → No login (FR-9, AC-7; the architect notes the exposure of coordination details on the local network).
2026-12-19 — What shows when a source cannot be read? → A clear problem notice, never an empty state (FR-10, AC-8; analyst M1).
2026-12-19 — How to handle a graph behind the files? → Show it as a problem on the summary (FR-11, AC-9; analyst M2).
2026-12-19 — How strict is the freshness bound? → Within 60 seconds (FR-1, AC-1, AC-5; analyst M3).
2026-12-19 — What should the landing view fit without scrolling? → A laptop browser window, about 1366x768, when nothing needs attention (FR-2; analyst M3). Wording clarified per analyst Pass 2 (FR-4 to FR-7, AC-1, AC-4, AC-6, AC-7).
2026-12-19 — Readback confirmed? → Confirmed by the stakeholder; analyst Pass 2 verdict approve with suggestions, suggestions folded in; status flipped to Ready for design.
2026-12-19 — Should the needs-changes rule narrow to open documents? → Yes, only still-open documents, so the summary can reach all-clear (FR-6 (c); overturns the FR-6 wording in the "What counts as waiting on you?" entry).
2026-12-19 — Blocked reads empty today; acceptable with a coverage line? → Yes (FR-7).
2026-12-19 — A stopped ccg-falkordb: alarm or neutral? → Alarm as specified (FR-5, FR-8; AC-5 unchanged).
2026-12-19 — Redact credential-shaped strings in ledger text on the open network? → Yes, best-effort (FR-12).
2026-12-20 — AC for FR-12? → AC-10 added from the delivery's QA proposal; redaction stays best-effort (FR-12, AC-10).
2026-12-20 — Is the built behaviour (areas always visible, each finding expands) what FR-3 meant? → Yes (FR-3 reworded to match; AC-3 unchanged in intent).
2026-12-20 — What is unpleasant about the delivered page? → Looks unstyled, too dense and noisy, problems don't stand out, colours and contrast are poor (FR-13, FR-14, AC-11, AC-12).
2026-12-20 — What look do you want? → Calm dark theme (FR-13). The contrast bound in AC-11 is proposed by the product owner, not stated by the stakeholder.
2026-12-20 — Which problems are urgent? → Teco's split: urgent for unhealthy service, unreadable source, graph behind files, a question waiting on the owner; routine for requirement with no plan, review needing changes, blocked work; unknown kinds urgent (FR-14, AC-12; analyst Pass 3).
2026-12-20 — Always dark, or follow the system setting? → Always dark (FR-13).
2026-12-20 — Is the look pleasant (AC-11 sign-off)? → Not yet answered: the stakeholder has not looked at the page (AC-11 stays open).
2026-12-20 — What should an expanded problem tell you besides what is wrong? → What it means, how to fix it, who is responsible, why it matters (FR-15, AC-13). Examples given: the unsynced-file finding and the ccg-falkordb refused finding.
2026-12-20 — How much should the dashboard offer for the fix? → Text plus a copy-ready command; it never runs the fix (FR-15; AC-6 unchanged).
2026-12-20 — Should "who is responsible" be shown? → No; dropped (FR-15). Overturns the part of the entry "What should an expanded problem tell you besides what is wrong?" that listed who is responsible; the other three stand.
2026-12-20 — Should notices expand with the same guidance? → Yes (FR-15; analyst Pass 4 M-j).
2026-12-20 — Command as a copy button or selectable text? → Selectable text only; the page has no controls (FR-15, AC-13; analyst M-l).
2026-12-20 — Fallback wording for a kind with no guidance? → "No specific guidance for this kind of problem yet. See dashboard/README.md." (FR-15).
2026-12-20 — Do the fix commands in AC-13 match the repo? → They are the product owner's proposal, checked against the cpg and coordination-graph docs; the stakeholder confirmed the behaviour, not the command text (FR-15, AC-13).
2026-12-20 — Read the per-problem "what it means" and "why it matters" sentences before close? → No read-back; the product owner approves the wording (FR-15).
2026-12-20 — Is the graph-behind-the-files fix command plain `sync '<path>'`? → No: `coordination-graph/coordgraph.sh sync --confirm coordination '<path>'`, the plain form being refused on the shared instance (FR-15, AC-13). Engineering correction, product owner to confirm; overturns the command text of the entry "Do the fix commands in AC-13 match the repo?".
2026-12-20 — What does "received whole" mean for a path? → The server states the path was carried unaltered (snapshot field `paths`), not the `(state)` suffix / unclipped-entry rule, which page-only parsing cannot verify (FR-15, AC-13). Engineering correction, product owner to confirm; reverses the earlier page-parsing definition in AC-13.
2026-12-20 — Product owner confirms the two engineering corrections above (command text `sync --confirm coordination`; "received whole" decided by the server) → Confirmed; the behaviour the stakeholder approved is unchanged (FR-15, AC-13). Note: both entries and the matching FR-15/AC-13 rewording were committed by teco (bdbe789f), not by the product owner.
2026-12-20 — Guidance wording in `dashboard/dashboard/web/guidance.js` (the flagged rows included) → Approved by the product owner under the stakeholder's "your call, no read-back" (FR-15).
2026-12-20 — Group a caused problem under its cause, or sort urgent first everywhere? → Keep grouping; AC-12 amended with the exception (AC-12; QA observation O-1).
2026-12-20 — Sign off the look (AC-11)? → Not yet; the stakeholder has not finished looking (AC-11 stays open).
2026-12-20 — Sign off the look (AC-11)? → "looks nice", after viewing the restyled page with guidance; AC-11 met (FR-13, AC-11). Overturns the "Not yet" entry above.
2026-12-20 — May the no-control rule of FR-15 relax for the second page's menu and view controls? → Yes: no control that changes data; the controls are allowed outside expanded rows (FR-15, AC-13; successor `docs/requirements/dashboard-initiatives.md` FR-8). Narrows the earlier FR-15 clause "no control that changes anything or leaves the page".
2026-12-21 — Verify reachability from another device (AC-7) now? → Skipped for now by the stakeholder after the first attempt from a phone did not load; AC-7 stays unverified and open (FR-9, AC-7).
2026-12-21 — Freeze the first feature's documents with AC-7 still open? → Yes ("do all"); delivered and accepted, AC-7 stays a known open owner step recorded here and in `dashboard/docs/HISTORY.md` (AC-7).
