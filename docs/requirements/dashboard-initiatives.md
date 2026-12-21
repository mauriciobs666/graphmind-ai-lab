# Dashboard: initiatives page — Feature Requirements

> **Status:** Ready for design · **Owner:** `tico` · **Tracks:** — · **Extends:** `docs/requirements/dashboard.md` · **Last updated:** 2026-12-20 · **Item:** `GAL-F0057`

## Intent
A second page of the dashboard where the owner sees each feature or large effort in the repo, with its status, to understand where the whole body of work stands, not only what needs attention today.

## Problem & current state
The dashboard's first page shows only problems (`docs/requirements/dashboard.md`, FR-4). It cannot answer "where does each effort stand?". That is spread over requirements, plans, coordination ledgers and backlogs, read today by hand or through `coordgraph`. In the work-item registry the formal initiative level holds only the reserved Defects and Kaizen; every feature (57) sits directly under the project.

## User stories
- As the repo owner, I want to see each feature or large effort with its lifecycle stage, progress, what blocks it and when it last moved, so that I know where all the work stands at a glance.

## Functional requirements
- FR-1: A second page lists every registered feature (every work item of type feature in the work-item registry). An effort still under an older ID, such as the connected code graph, appears once it is registered. Open efforts are listed first; delivered and archived ones are in a collapsed section.
- FR-2: Each entry shows its lifecycle stage and three more things. Progress (units or items done, in flight, not started) is recorded when the effort has a coordination ledger. What blocks it is recorded when a dependency (`Needs` or `Depends on`) is recorded for it, and includes anything waiting on the owner, found by applying the first page's FR-6 to the effort's documents. When it last changed is the newest of the commit dates of its documents and the file modification time of any of its documents with uncommitted changes or not yet committed. A fact that is not recorded reads "not recorded", never blank or zero, and a coverage line states how many of all registered features (not only those shown) have each of the four facts, stage included.
- FR-3: A visible menu at the top of both pages links Summary and Initiatives, outside any expandable row, and no link leaves the dashboard. The Summary stays the landing page.
- FR-4: An open effort (not delivered, not archived) that is blocked, is waiting on the owner, or has gone 14 days or more without a change (counted against the current date) carries a visible marker, in the look the first page uses for problems. A delivered or archived effort carries none.
- FR-5: The owner can sort by lifecycle stage, component and last change, and filter by lifecycle stage, component, and "blocked or waiting on me". These controls change only what is shown, never any data; an automatic update does not reset the owner's choice; the choice is remembered in the browser across reloads, and a remembered value that is no longer valid falls back to the default. While a filter is active the page says how many efforts it is hiding.
- FR-6: This page follows the first page's rules for freshness (data never more than 60 seconds old), audience (the owner only), exposure (local network, no login), credential masking, view-only behaviour, unreadable sources shown as a problem and a graph behind the files shown as a problem (`docs/requirements/dashboard.md`, FR-1, FR-9 to FR-12 and Out of scope).

- FR-7: An effort's lifecycle stage is the furthest of these it has reached, in this order, and a stage once reached is never lost except Archived, which is read now: Requirements (a requirements document exists), Design (a plan exists), Building (a coordination ledger for it has had units started), Testing (a test plan exists), Delivered (a delivery heading under its work-item ID or an older alias is recorded in the component's history, it has no open backlog item, and none of its ledger's units is queued, in flight or paused), Archived (at least one of its documents is archived and every one is archived or superseded). An effort's documents are those whose header (`Item:`, `Aliases:` or `Tracks:`) names its work-item ID or an old ID of it; a document that names no registered effort belongs to the effort sharing its slug. An effort with no documents and no history entry reads "not recorded"; for ordering and filtering it counts as open, and with no known change date it is never stale and sorts last.
- FR-8: The first page's rule "no control that changes anything or leaves the page" (`docs/requirements/dashboard.md`, FR-15) is relaxed for both pages to: no control that changes data. The top menu and the sort and filter controls are allowed; expanding a row still makes no request other than the regular state fetch.
- FR-9: The open list, before the owner chooses a sort, is ordered flagged efforts first, then by most recent change.
- FR-10: Efforts whose lifecycle stage reads "not recorded" are folded away by default, and the page states how many are hidden ("N efforts with no recorded stage hidden"). The filter has an option to show them. A delivered or archived effort is never in this set.

## Out of scope
- Changing any effort, its stage or its items from this page. Sort and filter controls are allowed because they change only the view.
- Everything already out of scope for the dashboard's first page that is not overturned here: acting from the page, history and trends.

## Acceptance criteria
- AC-1 (FR-1, FR-10): Given the work-item registry, then the listed efforts plus the hidden ones equal the registered features, less retired ones, open ones first and delivered and archived ones in a collapsed section; given an effort that was not registered and then is, then it appears; given the filter option to show efforts with no recorded stage, then they appear and the hidden count disappears.
- AC-2 (FR-2, FR-7): Given one planted effort at each stage (Requirements, Design, Building, Testing, Delivered, Archived), then each shows that stage and does not fall back when a later state changes (for example when its last unit completes or a test report is written); given a fact with no record, then it reads "not recorded"; given an effort with no documents and no history entry, then its stage reads "not recorded", it counts as open and it is never marked stale; and the coverage line counts the efforts that have each of the four facts.
- AC-3 (FR-3): Given either page, then the top menu links to the other, and loading the dashboard lands on the Summary.
- AC-4 (FR-4): Given a fixed clock, an open effort whose last change was 14 days ago, one blocked and one waiting on the owner, then each carries a marker; given one changed 13 days ago and not blocked, then it has none; given a delivered or archived effort unchanged for 30 days, then it has none.
- AC-5 (FR-5): Given a chosen sort and filter, when the page updates itself or is reloaded, then the choice is kept; given a stored value that is garbage or names something that no longer exists, then the default is used; given an active filter, then the page states the number of efforts hidden; given any control, then no effort or item changes.
- AC-6 (FR-6): Given this page, then each first-page rule named in FR-6 is checked against it: data no older than 60 seconds, no login prompt from another device on the local network, a planted credential masked in an effort's title, an unreachable source shown as a problem and a graph behind the files shown as a problem.
- AC-7 (FR-8, FR-3): Given either page, then the only controls are the top menu (outside any expandable row, with no link leaving the dashboard) and the sort and filter controls, and none sends a request that changes data; given a planted extra control, then this check turns red. Given `docs/requirements/dashboard.md`, then its FR-15 and AC-13 wording agrees with FR-8 here.
- AC-8 (FR-9): Given the open list before any sort, then flagged efforts come first and the rest follow by most recent change; given an explicit sort, then it applies within the open section and within the delivered section.

## Open questions
None.

## Decision log
2026-12-20 — What should the page list as "initiatives"? → Features and big efforts, not the formal initiative level (which holds only Defects and Kaizen today) (FR-1).
2026-12-20 — What does "status" mean? → Lifecycle stage, progress through the work, what blocks it, and when it last moved (FR-2).
2026-12-20 — Which efforts are listed? → Open ones first, delivered and archived folded away (FR-1).
2026-12-20 — Should older backlog efforts (such as C-1001) appear? → Yes, include them (FR-1).
2026-12-20 — How does the owner move between pages? → A visible menu at the top (FR-3).
2026-12-20 — Should problems stand out on this page? → Yes, blocked, waiting-on-owner or stale efforts are marked (FR-4).
2026-12-20 — Sort or filter? → Sort and filter freely; the controls change only the view (FR-5, Out of scope).
2026-12-20 — Same freshness, audience and exposure? → Yes, same rules (FR-6).
2026-12-20 — How long makes an effort stale? → 14 days (FR-4, AC-4).
2026-12-20 — What can you sort and filter by? → Lifecycle stage, component, last change, and blocked or waiting on me (FR-5).
2026-12-20 — Remember the sort and filter after a reload? → Yes, in this browser (FR-5).
2026-12-20 — Do these lifecycle stages match your thinking? → Yes: Requirements, Design, Building, Testing, Delivered, Archived as defined (FR-7).
2026-12-20 — Which things count as an effort? → All 57 registered features (not the recommended narrower rule); older-ID efforts appear once registered (FR-1; analyst B1). Expected consequence: most rows will read "not recorded" for most facts.
2026-12-20 — How should a missing fact be shown? → "not recorded" plus a coverage line (FR-2; analyst B3).
2026-12-20 — What does "last changed" mean? → The latest change to any of its documents (FR-2).
2026-12-20 — May the no-control rule relax, and show a hidden count? → Yes: no control that changes data; the page states how many efforts a filter hides (FR-5, FR-8; supersedes the clause of the first document's FR-15).
2026-12-20 — Can a delivered or archived effort be stale? → No, only open efforts (FR-4).
2026-12-20 — Default order of the open list? → Flagged efforts first, then most recently changed (FR-9).
2026-12-20 — Stage definitions, tightened after analyst B2 → Precedence order and signals made explicit in FR-7; "Testing" now means a test plan with no test report yet; where no stage can be told it reads "not recorded". Product owner's precision of the confirmed stage list; stakeholder to be told in the readback.
2026-12-20 — How to handle the efforts with nothing recorded? → Fold them away by default with a count; the owner can show them (FR-10, AC-1).
2026-12-20 — Is a stage the furthest ever reached? → Yes, stage never goes backwards; this overturns the "current state" reading and tightens the stage list (FR-7, AC-2; analyst N1, N2).
2026-12-20 — Which facts count as recorded, and what is hidden by default? → Recorded signals stated per fact in FR-2; one hidden set, the efforts with no recorded stage (FR-2, FR-10, AC-1; analyst Pass 3 P3-1, P3-2). Overturns the "no recorded documents" wording of the entry "How to handle the efforts with nothing recorded?" and the "Testing = a test plan with no test report" wording of the entry "Stage definitions, tightened after analyst B2" (FR-7 stands as in the entry "Is a stage the furthest ever reached?").
2026-12-21 — Readback confirmed, including the FR-7 stage rule and that only about 10 of 57 efforts have a stage today? → Confirmed by the stakeholder; analyst Pass 4 approve with suggestions, minor wording folded in; status flipped to Ready for design.
2026-12-21 — Does "last changed" count uncommitted work? → Yes: the newest of the commit dates and the modification time of documents with uncommitted changes (FR-2). Narrows the entry "What does "last changed" mean?".
2026-12-21 — Is Archived permanent? → No: Archived is read from the current state; every other stage is never lost (FR-7). Overturns "never goes backwards" for Archived in the entry "Is a stage the furthest ever reached?".
2026-12-21 — What makes an effort Delivered? → A delivery heading under its ID or an alias, no open backlog item, and no ledger unit queued, in flight or paused (FR-7).
2026-12-21 — How are an effort's documents found? → By header (`Item:`, `Aliases:`, `Tracks:`) naming its ID or an old ID; a document naming no registered effort goes to the effort with the same slug (FR-7). Overturns the "slug first, then header" order in the entry "Is a stage the furthest ever reached?".
