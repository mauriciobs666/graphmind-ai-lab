# Review: Dashboard initiatives page (requirements)

> **Status:** archived · **Owner:** `analyst` · **Tracks:** GAL-F0057

## Scope & verdict

Reviewed `docs/requirements/dashboard-initiatives.md` (Status Interviewing, Extends `docs/requirements/dashboard.md`) against that document, `dashboard/docs/DESIGN.md` (live spec), `skills/coordination-graph/SKILL.md`, `skills/work-items/SKILL.md`, root `REVIEW.md` and the real files (registry `.work-items/registry.jsonl`, backlogs, ledgers, test docs). Static; nothing run except read-only scripts over the files.

**Verdict: needs changes.** Not fit for `Ready for design`. The intent is clear and the FRs are mostly readable, but FR-1 and FR-7 rest on data the repo does not record in the shape they assume, three first-page rules are overturned without being named, and several ACs cannot fail. "Open questions: None" is wrong; at least five questions remain for the stakeholder.

CPG: considered, not relevant — a requirements document; the evidence is registry, backlog and ledger files, not code structure.

Growth-stops check: the document is a first draft (no earlier revision), so there is no rework growth to report. It adds scope only. Fine.

## Findings

### B1 (blocker) — FR-1's "every registered feature" is mostly not an effort, and "large effort" has no operational definition
Verified: the registry holds 57 `F` items, but F0004–F0045 (42 of them) are backlog items migrated by `coordgraph migrate`: titles such as "BOM-unsafe direct text reads", "Per-label `minConfidence`", "`retry-failed` exits 0 on a guard refusal"; none has a `slug`. Only 15 have a slug; 5 of those (F0048–F0052) and some others have no requirements/plan/review document at all (script over `**/docs/{requirements,plans,reviews,test-plans,test-reports}/<slug>*.md`: requirements 8, plans 6, test-plans 3, test-reports 3, none 5). The problem statement says "about 56 features"; 42 of them are minor items, and the page as specified would show ~42 defect-sized rows beside a handful of real efforts. FR-1's second clause (efforts "still tracked in a component backlog under an older ID") then double-lists them, since the same backlog items are those registry features, and the backlog holds about 112 `###` items (`docs/BACKLOG.md` 13, `falkor-chat` 42, others 1–16) with no field marking "large".
Fix: ask the stakeholder, and write down, a membership rule that is checkable: e.g. "a feature that has a requirements document, a plan or a ledger" plus an explicit list or marker for backlog efforts (C-1001 is the only one named). State what happens to the 42 minor items (excluded / listed under "Backlog items"). Say how an item is kept from appearing twice.

### B2 (blocker) — FR-7 stage rules are not derivable from what the repo records
Verified against the real files:
- **Mapping effort to documents.** Only 9 of 60 requirements documents carry `Item:`; the registry `slug` field (which is how family documents are linked) exists for 31 of 162 items, and C-1001 is not in the registry at all (no `cpg` home or `C-1001` alias; `wi mint-legacy` not run). Slug-family matching is the only link, and the requirements doc does not say so. Ledgers and test docs mostly cite `Tracks:` free text (`C-201…C-208`, `GAL-F0056`, `—`).
- **"Test plan or test report is open".** The closed `Status` set is `Interviewing | Ready for design | active | superseded | archived`; there is no "open"/"closed". Every test plan/report seen is `active` (checked headers). So either every effort with a test document is "Testing" until archived, or the rule needs a different signal. Same ambiguity for "plan exists".
- **"Delivery recorded in the component's history".** Delivery is a `HISTORY.md` heading carrying `<ID> delivered|closed` (`skills/coordination-graph/SKILL.md`, "Deliver with a heading"), with a documented match rate below 100% (`coordgraph history-coverage`). A feature with no ID in a heading (most slug-only ones) cannot be matched.
- **Order and gaps.** "Shows the latest one reached" has no ordering that puts Testing/Delivered/Archived against the others, and some states fall in no stage: plan exists, all units delivered, no history entry; units started and all abandoned; a ledger without a plan.
- **Source.** `dashboard/docs/DESIGN.md` §5 reads the `coordination` graph (ledgers, reviews, requirements, backlogs) and, for plans, the filesystem. `HISTORY.md` and test plans/reports are not in the mirror (`skills/coordination-graph/SKILL.md` lists what is mirrored). The requirements need not choose the source, but the doc should say which of these facts are acceptable to be "unknown".
Fix: add a stage "Unknown / not tracked" as legitimate, define each stage by a recorded, testable fact (name the status token or heading), and state the order. Have the stakeholder confirm the Testing rule, since the stage list they approved assumed it was readable.

### B3 (blocker) — "Progress", "what blocks it" and "last changed" are not recorded for most efforts; no FR says what the page shows then
- **Progress.** Ledgers record unit status words (`queued … accepted`, 71 ledgers with the 6/7-column table) so units done / in flight / not started is obtainable for efforts that have a ledger, and only those (about 75 ledgers, many for old work). Backlog items carry a single status marker, no progress. Nothing says "no ledger → no progress".
- **Blocked.** First page already found `Needs` recorded in 9 of 75 ledgers and `Depends on` essentially unused (two items with prose "a requirement for it"). So blocked is empty for nearly everything here too, and the page marker of FR-4 (and the "blocked or waiting on me" filter) would mostly be empty. FR-7 of the first page solved this with a coverage line; this document has no equivalent, so an empty marker reads as "nothing is blocked". "Waiting on me" is available (open stakeholder question, unplanned requirement, needs-changes review, first page FR-6), but it attaches to documents, not efforts: the same mapping problem as B2.
- **Last changed.** Possible sources: git (not necessarily reachable from the dashboard's process or container), file mtime (reset by checkout, so wrong after a clone or pull), `Source.syncedAt` in the graph (the sync time, not the edit time). None is stated acceptable. FR-4's 14-day stale rule rests on it. Also "last change" of what: the newest of the effort's documents, or its ledger only?
Fix: add FRs that (a) define each of the four facts by a named recorded source, (b) require an explicit "not recorded" value per fact, never blank or zero, and a coverage line on the page ("progress recorded for N of M efforts"), mirroring first page FR-7, and (c) pick the date definition. These are the requirement-level answers; the mechanism is the architect's.

### M1 — Unannounced overturning of first-page rules (FR-6, AC-6 are only an inheritance claim)
FR-6 says the page "follows" first-page rules, but the dependencies conflict:
- First page FR-15 and `dashboard/docs/DESIGN.md` (guidance section): "the page has no control that changes anything or leaves the page ... no button, form, link, input"; AC-13 checks that no expanded row contains `button`, `form`, `a[href]`. A top menu (FR-3) is links that leave the page; sort/filter (FR-5) is inputs. The new "Out of scope" sentence permits only controls "that change only the view", which does not cover the menu and leaves FR-15's page-wide sentence contradicted. Name that the no-control rule changes, and to what, or the AC-13 oracle must be rewritten (scoped to the problem rows).
- First page FR-4 ("the summary shows only what needs attention") applies to the first page; fine, but FR-4 here must say Summary is unchanged.
- Persisting choices in the browser (FR-5): first page is "nothing remembered over time" (server-side) and `credentials: omit`, no storage. Browser storage is new; the interaction with a persisted filter that hides blocked items on a future day is a hazard the first page's "never an empty or all-clear state" (FR-10) forbids: a stored filter can make the page look clear. Needs a visible "N hidden by filter" line and a reset, and a statement of what is stored (no free text from ledgers).
- FR-6 omits first page FR-10 (unreadable source shows a notice) and FR-11 (graph behind files): this page reads the same graph and files, so the cited FR list is incomplete.
- **AC-6 is not checkable as written.** "Each holds on this page too" names no input, oracle or negative case. Replace with the checks the first page uses: a planted credential-shaped string in an effort title never appears in `/api/state` or the page (FR-12 applies to titles of backlog items already: `free_text`); a stale result shows the banner here as there; an unreadable `coordination` shows a notice and no empty list; no write method exists.

### M2 — AC-4, AC-5 and AC-2 do not verify their FRs as stated
- **AC-4 (13/15 days).** The boundary 13 vs 15 is fine as a pair but leaves day 14 undefined ("has not changed for 14 days": at exactly 14 days 0 h?) and does not say what clock or timezone, or whether a delivered/archived effort is exempt (it should be: a delivered effort unchanged for a year would be flagged on the page, in the "problem" colour, FR-4). A fixed-clock input is needed, otherwise the test depends on the date.
- **AC-5.** "The choice is kept when the page updates itself or is reloaded" is testable, but there are no cases for filter producing no rows, for a stored value naming a stage or component that no longer exists, or for stored garbage; "no effort or item changes" is vacuous for a page with no write path. Add the failing inputs (stored `{"stage":"nope"}` degrades to defaults).
- **AC-2** says "each shows the stage, its progress counts ..." with no oracle for the numbers; derive from a planted ledger with known unit statuses.
- **AC-1** "lists every ... effort" cannot be checked until B1 gives a list definition; one example per FR-7 stage (compare first-page AC-4's "one example each") is the cheap fix.

### M3 — Sort order versus "open first" and FR-14 urgency are undefined
FR-1 puts open efforts first; FR-5 sorts by stage, component and last change. Does a sort override the open/delivered split, or sort within it? Default order is not stated at all. Flagged efforts (FR-4) have no precedence either. Also decide whether delivered/archived efforts can carry markers (see AC-4).

### m1 — FR-5 "blocked or waiting on me" filter is two facts under one control
Blocked and waiting differ in what the owner can do. Fine if intended, but then the marker (FR-4) and the filter are the same set; say so, or the AC could pass with different sets.

### m2 — Stale-data banner and "nothing remembered" on this page
First page FR-1 bounds all data to 60 s; with mixed sources (filesystem, graph, perhaps git) the bound is on each, and the worst-age arithmetic in `dashboard/docs/DESIGN.md` §4.1 needs a new source in it. Requirement level: state that a source that cannot be read in time makes that column show "unavailable", not the last value.

### n1 — Housekeeping
The line before FR-7 is blank, splitting the FR list; "Open questions: None" must list the items below; the product-owner header carries `Last updated` but not `Reviews:` (add after this review).

## What's solid
The decision log is one question → one answer with FR references and no rework history. Lifecycle stage names match what the stakeholder approved. The feature stays view-only and separate from the Summary, so the first page's urgent/routine model is untouched. The staleness threshold and sort/filter dimensions are stakeholder-decided, and FR-3 (menu, Summary landing) is simple and testable once M1 is settled.

## Open questions (for the stakeholder, via `tico`)
1. Which things count as an "effort": all 57 registered features, or only those with a requirements doc/plan/ledger? What of the 42 migrated backlog items (B1)? Is C-1001 the only older-ID effort, or should any backlog item with a given marker (say 🟡 in-progress) count?
2. When a fact is not recorded (progress, blocked, last change, stage), is "not recorded" an acceptable display, and may the owner expect most rows to read so today (B2, B3)?
3. Does "last changed" mean the last edit of any of the effort's documents, the last commit touching them, or the last sync of the mirror? And is it acceptable that this is only as accurate as the source (B3)?
4. Should a delivered/archived effort ever carry the stale marker (AC-4)?
5. The page will now contain links and filter inputs: may the first page's "no control, no input, no link" rule be relaxed to "no control that changes data" (M1)? Should a stored filter show how many rows it hides?

## Gate to flip
Requirements address B1–B3 with named facts, M1's rule change is stated, AC-4/AC-5/AC-6 get oracles, and the stakeholder confirms the questions above. Then re-review (`## Pass 2`), including growth-stops, before the flip to `Ready for design`.

### Proposed REVIEW.md lines
None.

## Pass 2

Revised in place (uncommitted). **Verdict: needs changes**, narrower: one blocker (B2 remainder) and four majors, all about FR-7 and its consequences. Static; files read, nothing run.

**Growth-stops check:** growth is new scope (FR-8, FR-9, AC-7, tightened FR-1/FR-2/FR-4/FR-5/FR-7, six decision-log entries) or a fold-in of Pass 1 answers; the decision log stays append-only, one question -> one answer. No restated history or restated facts found. FR-8 restates the first document's FR-15 clause by citation only. Pass.

### Dispositions of Pass 1
- **B1** (membership): resolved by the stakeholder, all registered features; FR-1 and AC-1 now name the registry as the list. Consequence in N1.
- **B2** (stage derivation): partly fixed. Order and a "not recorded" fallback exist; the signals still do not work, see N1, N2.
- **B3** (facts not recorded): fixed in form (FR-2 "not recorded" plus coverage line; last changed defined as any document). The 14-day rule for an unknown date is open, N3.
- **M1** (first-page rules): FR-6 now lists FR-10/FR-11; FR-8 and AC-7 added; AC-6 now names five checks. Remainder in N4.
- **M2** (ACs): AC-4 now has the 14/13 pair with "counted against the current date"; AC-5 has garbage, vanished and hidden-count cases; AC-2 has the "not recorded" case. AC-4 still needs a fixed clock (N3).
- **M3** (order): fixed by FR-9; open/delivered split versus an explicit sort still unstated (N5).
- **m1**: not fixed, not needed beyond N3's check that the marker and the filter are the same set.
- **m2**: not fixed; FR-6 keeps 60 s for a page whose last-change source is unnamed. Architect matter, accepted.
- **n1**: fixed (FR-7 spacing is still a blank line before it, cosmetic). "Open questions: None" is acceptable only once N1 is confirmed.

### Stakeholder answers folded in (question -> answer)
- Which things are efforts? -> all 57 registered features (FR-1). Which fact missing? -> "not recorded" plus coverage line (FR-2). Last changed? -> latest change to any of its documents (FR-2). Relax no-control rule, show hidden count? -> yes (FR-8, FR-5). Delivered/archived stale? -> no (FR-4). Default order? -> flagged first, then most recent (FR-9). All carried faithfully.
- **Not confirmed:** the FR-7 re-definition. The decision log says the stakeholder "approved" the six stages, but FR-7 now differs from the approved wording (Testing "test plan exists and no test report", Archived "all documents archived", Building "a ledger"), flagged "stakeholder to be told in the readback". That is a change to an approved definition, not a precision; it needs a recorded answer.

### New findings

**N1 (blocker) — FR-7 will read "not recorded" for most of the 57, and the stakeholder has not been shown how many.** Verified from the registry: 42 features (F0004-F0045) have no slug and no document, so none of the six signals can fire (and a delivery heading carrying their IDs is not found in the histories checked). Of the 15 slugged, 5 (F0048-F0052) have no requirements, plan or review under their slug; about 10 have any document. So stage is derivable for at most about 10 of 57. The decision log says "most rows will read not recorded", but that is a word, not the number; the stakeholder chose "all 57" over the narrower rule while Pass 1 said 42 are small items, not knowing the figure of rows with a stage. Also, FR-7 never says how a feature is tied to its documents (slug family? `Item:` header, present on 9 of 60 requirements? `Tracks:`?). Without that, "its requirements document exists" is not testable. Fix: state the link (slug family, then `Item:`/`Tracks:` header) and record the stakeholder's confirmation after being told "stage known for roughly 10 of 57 today". Coverage line must give stage coverage too (FR-2 says "each fact"; it should say stage explicitly).

**N2 (major) — the signals are states, not "reached" milestones; the stage regresses.** FR-7 says "latest of these it has reached", but Building needs units "in flight", Testing needs "a test plan and no test report". When the last unit is delivered the effort drops back to Design; when a test report is written it drops out of Testing back to Building or Design, until a history heading exists. Test plans and reports carry only `active` (closed status set), so "no report" is the only signal, as written. Fix: define each stage as "has ever": Building = any unit in a non-queued state in its ledger; Testing = a test plan exists (report presence does not remove it); Delivered = history heading; and keep precedence. Add per stage the signal in the AC: AC-2 needs one planted effort per stage, not a "given efforts at each stage" sentence. Also "Archived: all its documents archived" with a plan and a report where only one is archived stays at the earlier stage; say whether that is intended.

**N3 (major) — rules over an unrecorded date or fact are undefined.** FR-4: an open effort with last changed "not recorded" is neither stale nor not; FR-9 sorts by it with no rule; FR-1 puts "open" first but an effort with stage "not recorded" is neither open nor delivered. Fix: say that unknown stage counts as open, unknown date is never stale and sorts last, and add one AC case each. AC-4 needs a fixed clock input (otherwise the 14/13 pair depends on today).

**N4 (major) — FR-8 relaxation: the first document needs an amendment, and a code guard needs a decision.** Checked: first document FR-15 still says "no control that changes anything or leaves the page"; its AC-13 oracle is scoped to "any expanded row" (`button, form, [onclick], [role=button], a[href], input, select, textarea`, `dashboard/tests/test_guidance.py:801`), so a top menu outside rows does not break it, provided the menu is not inside a `<details>`. Two other guards do apply page-wide and would turn red: the static source scan in `dashboard/tests/test_web_page.py:54-87` (bans `<button`, `<form`, `href`/`src` assignment and `setAttribute('href')`), and the live spec `dashboard/docs/DESIGN.md` (guidance section: "no control ... (no button, form, link, input)"), which is updated at close, not now. So: (a) yes, tico should amend the first document's FR-15 sentence now to match FR-8 (AC-7's second clause is a check that fails until then, which is right); and its AC-13 should say "inside an expanded row" explicitly; (b) AC-7's first clause "the only controls are the menu and sort/filter" is a good oracle but needs a planted extra control that reddens it; (c) tell the architect that `test_web_page.py`'s guard must be rewritten, not deleted, to allow only the menu links and the sort/filter elements. Also, FR-8 allows a link that leaves the page, so "exposure": the link target must be same-origin; add "and no link leaves the dashboard".

**N5 (minor) — AC-1 oracle and the sort/section split.** AC-1 "exactly the registered features" does have an independent oracle: the count of `new` events of type `F` in `.work-items/registry.jsonl` (57 today, including this one), minus any retired or moved. State that a retired item is excluded, and that "registered" means the flushed registry the dashboard reads (an allocated-but-unflushed item is not registered). Add the 57 as a cross-check against a count taken by a script independent of the page. Still undefined: whether an explicit sort reorders across the open/delivered split (FR-1 versus FR-5); say that it sorts within each section.

### Still to ask of the stakeholder
1. Confirm the FR-7 stage definitions as changed (N1, N2), after being told stage is known for about 10 of 57 today.
2. Confirm that this is acceptable: roughly 47 rows with "not recorded" for stage, progress and blocked, and every such row shown among the open efforts (N1, N3).

### Gate to flip
N1 and N2 resolved in FR-7 with named signals; N3 rules added; first document's FR-15 amended; stakeholder confirmation recorded. Then Pass 3 including growth-stops.

### Proposed REVIEW.md lines
None.

## Pass 3

Re-read `docs/requirements/dashboard-initiatives.md` (66 lines) and the uncommitted diff of `docs/requirements/dashboard.md`. Static; nothing run. **Verdict: approve with suggestions.** There is no blocker left. Two small majors (P3-1, P3-2) should be fixed before the flip; the rest can be done at the flip or by the architect.

**Growth-stops check:** FR-7, AC-2, AC-1, AC-4, AC-7 and AC-8 were replaced in place, not stacked; FR-10 and AC-8 are new scope, FR-3 and the coverage clause are fold-ins. The decision log stays append-only. One residue: entry 63 (Testing = "test plan with no test report yet", "stakeholder to be told in the readback") is now false, and entry 65 does not name it. The rule is that a reversing entry names the entry it overturns; entry 65 should cite entries 56 and 63. Nit, not a gate.

### Dispositions
- **N1** (stage unknowable for most, link undefined, stakeholder unaware of the figure): fixed. FR-7 states the link (slug, then a header naming the work-item ID); FR-10 folds away the efforts with no documents with a stated count; the stakeholder was told "about 47 of 57" and chose. My own check: slug or `Item:` header finds documents for 10 of 57 features, which matches "47". The coverage line now counts all four facts. Residue in P3-2.
- **N2** (stages regress): fixed. "Furthest ever reached" with order in FR-7; AC-2 plants one effort per stage and names the two regressions (last unit completes, test report written). Those regressions give mutants that turn it red. Stakeholder confirmed.
- **N3** (unknown rules): fixed. Unknown stage counts as open, no date is never stale and sorts last (FR-7); AC-4 has a fixed clock, the 14/13 pair and the delivered/archived case; AC-2 covers the no-documents effort. Sort of unknown dates is not in an AC; minor, add to AC-8.
- **N4** (first doc and guards): amendment checked. First doc FR-15 now reads "no control that changes data", with a pointer to FR-8; AC-13 now says "inside that row"; the new log entry names the clause it narrows. All three agree with FR-8, and AC-13's oracle (scoped to the row, `dashboard/tests/test_guidance.py:801`) is unaffected by a menu outside rows. FR-3 and AC-7 now say outside any expandable row, no link leaves the dashboard, and a planted extra control reddens the check. Not done, correctly: the static page-wide scan in `dashboard/tests/test_web_page.py` and `dashboard/docs/DESIGN.md`'s "no button, form, link, input" are still to change; the architect plans the first, the spec update at close does the second. Say so in the architect hand-off. Note: the first document is Ready for design and has been executed against, so under collision rule 5 an in-place edit of its AC is arguable; it has precedent in that document's own log (earlier FR-15 and AC-13 rewrites) and the stakeholder agreed to the change, so I accept it.
- **N5** (AC-1 oracle, sort split): fixed. AC-1 is "listed + hidden = registered features, less retired", an oracle independent of the page. AC-8 sorts within each section. Residue in P3-3.

### Stakeholder answers folded in (question -> answer)
- 47 of 57 would read "not recorded": how to show them? -> hide by default with a count (FR-10, AC-1; log entry 64).
- Stage as furthest ever reached, with the tightened definitions? -> yes (FR-7, AC-2; log entry 65).

### New findings

**P3-1 (major) — FR-2 gives no signal for "progress" and "blocked", so "not recorded" cannot be planted for them.** FR-7 names the signals for stage; progress ("units or items done, in flight, not started") and blocked ("including anything waiting on the owner") have none. What exists (checked in Pass 1): unit status words in the effort's ledger; blocked from `Needs`/`Depends on` (recorded on 9 of about 75 ledgers, so almost always absent); waiting on the owner from the first page's FR-6 definitions attached to the effort's documents. Without a sentence for each, AC-2's "given a fact with no record" has no input, and an effort with documents but no `Needs` could read either "not blocked" or "not recorded". The first page solved the same case with "Needs recorded on N of M"; do likewise. Fix: one sentence each: progress is recorded when the effort has a ledger (counts of its unit statuses); blocked is recorded when a `Needs` or `Depends on` is recorded for it, and is then the first page's FR-7 derivation, otherwise "not recorded"; waiting-on-owner uses the first page's FR-6 on the effort's documents; last changed is the newest date among the effort's documents (the source, git or file date, is the architect's, but the doc should say a deleted or never-committed document does not count).

**P3-2 (major) — Delivered has no stated signal, and FR-10's hidden set differs from FR-7's "not recorded" set.** FR-7 defines documents by slug or header, but "delivery recorded in the component's history" is a heading in `HISTORY.md` carrying the item ID and `delivered`/`closed` (`skills/coordination-graph/SKILL.md`, "Deliver with a heading"), not a document sharing the slug. Say so, because a feature with only such a heading is Delivered yet has "no recorded documents", so FR-10 would hide a delivered effort. Fix: FR-10 hides efforts whose stage is "not recorded" (one set), or states that a history heading counts as a record. Also say whether the coverage line counts all 57 or only the shown ones.

**P3-3 (minor) — wording and small gaps.**
- FR-10 says the owner "can show them from the filter", but FR-5 lists only stage, component and "blocked or waiting on me". Name the control (for example a stage value "not recorded"), and add one AC: given the stored choice "show them", then they are listed and the hidden count is zero.
- AC-1 speaks of "flushed `new` events"; that is a mechanism. Say "registered, not retired, as the work-item tooling reports them", and keep the 57-count cross-check as the planted-registry oracle. Retire/move event shapes are not in today's registry file, so I did not verify them.
- Problem section says "about 56"; the registry has 57 features including this one (the decision log says 57). Align.

### What still blocks the flip to Ready for design
Nothing blocks on design grounds. Before the flip: (1) fix P3-1 and P3-2 (two short edits); (2) tico runs the readback to the stakeholder on the final text, since the flip needs their explicit confirmation (entry 63's readback promise is still open for FR-7's final wording) and the first document's amendment. Then a short Pass 4 on the edits only.

### Proposed REVIEW.md lines
None.

## Pass 4

Checked only the edits for P3-1 to P3-3 in `docs/requirements/dashboard-initiatives.md` (FR-2, FR-7, FR-10, AC-1, Problem section, last log entry). Static. **Verdict: approve with suggestions. Nothing blocks the flip to `Ready for design`** except the stakeholder's explicit confirmation of the final text, which is `tico`'s step and not a document defect. Growth-stops: the edits replaced FR-2, FR-7, FR-10 and AC-1 in place; the one new log entry is append-only and names the entries it overturns. Pass.

- **P3-1** (recorded-signals): fixed. FR-2 states for progress (the effort has a ledger), blocked (a `Needs` or `Depends on` is recorded; waiting on the owner by the first page's FR-6 over the effort's documents) and last changed (newest date among its documents). Coverage line is over all registered features, stage included.
- **P3-2** (Delivered signal, one hidden set): fixed. FR-7 names a history entry under the work-item ID; FR-10 is one set (stage "not recorded"), and a delivered or archived effort is never in it.
- **P3-3** (minor): the "show them" option is now in FR-10 and covered by AC-1; "56" is now "57"; the log entry names the two entries it overturns. Not done and still minor: the AC-1 "less retired ones" wording keeps its mechanism-free form (accepted), but FR-5's filter list does not mention the show-option, which FR-10 adds; harmless.

**New, minor, fix at the flip edit (neither blocks):**
1. AC-2 says "an effort with no documents ... its stage reads 'not recorded'", and FR-7's last sentence says "an effort with none of these". An effort with no documents but a history entry under its ID is Delivered (and FR-10 says it is never hidden). Reword both to "no documents and no history entry". The "none of these" is ambiguous between stages and documents.
2. FR-7's Delivered signal names "its work-item ID" only; a feature migrated from a backlog item may be delivered under its old ID (a `K-`/`C-` alias, `skills/work-items/SKILL.md`, "Aliases"). Say "its work-item ID or one of its aliases", or accept that such efforts read "not recorded".

### Gate to flip
Satisfied apart from the stakeholder's readback and explicit confirmation of the final FR-2, FR-7, FR-10 text and of the first document's amendment. The two minor items may be folded into that same edit; no Pass 5 is needed for them.
