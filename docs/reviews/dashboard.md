# Review: Dashboard requirements

> **Status:** active · **Owner:** `analyst` · **Tracks:** — · **Item:** `GAL-F0056`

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
