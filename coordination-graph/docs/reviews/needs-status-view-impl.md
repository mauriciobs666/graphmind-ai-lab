# Review: `unit --needs` feature close, spec check (GAL-F0036)

> **Status:** active · **Owner:** `analyst` · **Tracks:** GAL-F0036

## Scope & verdict

Feature-close check (root `AGENTS.md`, live-spec close step 3): U3's uncommitted edits to `coordination-graph/docs/DESIGN.md` (§3, §5, §6.2), `coordination-graph/README.md`, `skills/coordination-graph/SKILL.md`, `coordination-graph/docs/BACKLOG.md` and `coordination-graph/docs/HISTORY.md`, checked against the shipped `coordgraph/needs_view.py` and `coordgraph/views.py` by execution. Root `REVIEW.md` and `coordination-graph/AGENTS.md` applied. The unit review is `coordination-graph/docs/reviews/needs-status-view.md`.

**Verdict: approve with suggestions.** No blocker: every behavioural statement in the spec held when run. F1 (the new backlog item understates what GAL-F0003 still lacks) should be fixed before close. F2 and F3 are wording and figure fixes.

CPG: considered, not relevant — docs checked against a small Python read-side module in a component with no loaded `cpg_*` graph; grounded by execution.

Checks run:
- Offline suite from `coordination-graph/`: **1296 passed, 111 deselected**. `tests/test_needs_view.py` collects **33**. Both match HISTORY.
- Live `tests/test_needs_view_live.py` on the ephemeral container only: **15 passed**.
- A scratchpad live probe (`/tmp/claude-1000/s/138383276419/scratchpad/probe_needs.py`, deleted nothing in the repo) drove `main([...])` on the ephemeral engine:
  - All-units `unit p --needs`: the `needs:` block sits under each unit. `unit p` without the flag prints no `needs:` line.
  - A malformed cell `a,,b` prints `needs: not-recorded` then `needs not recorded: empty token in Needs cell 'a,,b'`.
  - An archived ledger's unit prints `needs: not-recorded` and `needs not recorded`, before the "archived ledger" note.
  - A forced read failure (`NeedReads._ro` raising) prints exactly `unit: engine down` on stderr and returns 1; stdout is empty.
  - `file_cell_reader` against `../out/l.md`, a symlink to an outside file and an absolute outside path all return None. An in-root path returns the cell. The "must resolve inside the repo root" claim holds.
- The SKILL.md row's invocation `coordgraph unit <slug> [<unit>] --needs` ran as written. The README row describes the same call.
- `coordgraph lint`: 1 error (`falkor-chat/docs/BACKLOG.md:169`), 1 warning (`docs/plans/cross-initiative-coordination.md`). Both are the known pre-existing ones. `wi check` exits 1 on `llm-gateway` family and `GAL-F0046` duplicate findings only; none concern `coordination-graph` or GAL-F0003/F0036.
- `wi` entry point: `python3 skills/work-items/scripts/wi.py` (no `show` subcommand; the registry was read directly).
- Backlog history claim: `git log -S'GAL-F0003' -- coordination-graph/docs/BACKLOG.md docs/BACKLOG.md claude/docs/BACKLOG.md` is empty, and a repo-wide grep of `*.md` and the registry finds no earlier backlog item for GAL-F0003. The implementer's claim holds: GAL-F0003 lived only in the registry (`"title":"Cross-initiative coordination"`, `home: repo`) and `docs/plans/cross-initiative-coordination.md`.

## Findings

### F1 (major) — the new GAL-F0003 item narrows the feature and understates what remains

`coordination-graph/docs/BACKLOG.md` titles the item "`coordgraph ready`: the ready-now list and the overlap flags" and says "What remains: the ready-now list across ledgers and the overlap flags." The registry's GAL-F0003 is the whole feature "Cross-initiative coordination", and `docs/plans/cross-initiative-coordination.md` §3.2–§3.5 plan more than `ready`: ledger `Touches` parsing (`parse/touches.py`, `Unit.touches`), `overlap.py`, `coordgraph overlaps`, the *Coordinations* block in `inflight`, and the `lint` additions. I ran the check: `coordgraph/parse/` has no `touches.py`, `parse/ledger.py` has no `touches`, there is no `overlap.py`, and `--help` lists neither `ready` nor `overlaps`. The overlap flags cannot be built without the Touches parse, so a planner reading this item would size the work wrong.

Fix: retitle (keep the registry title or `GAL-F0003 — Cross-initiative coordination: ready view, overlaps, coordinations block`) and make "What remains" cite plan §3.2–§3.5, not only the two views. Keep the 2026-12-18 precedence line; it is a finding of the revisit and is correct.

### Judgement: creating the item here (not a stakeholder decision)

Acceptable for U3 to create; it needs no stakeholder approval:
- The prior review (F2, open question 2) asked for exactly this record so GAL-F0036 would not read as completing GAL-F0003.
- The status is `🔵 proposed — defaulted; owner confirms status`, the file's standard defaulted marker, shared by every sibling. It asserts no approval.
- `Priority`, `Depends on` and `Touches` are absent, as in every other item in this file. Per `skills/coordination-graph/SKILL.md`, absent means "not recorded; not plannable", and the skill forbids backfilling a fact not established. Absent is therefore correct; filling them without grounds would not be. `Milestone` is stakeholder-fixed and rightly absent.

Handing off only the scope decision in F1 (whether the item is the whole feature or the `ready` slice) to the owner; it is not blocking.

### F2 (minor) — HISTORY figures and "applied" claim are not all current

- "Live file … passed on the ephemeral container in the review (9 passed)": the file now has 15 tests (F5 added cases) and **15 passed** when I ran it. The 9 was true at the time of my first pass, not a current figure. Replace with the observed 15.
- "F3-F6 applied": F3 (containment, verified above), F4 (`ORDER BY`, in `needs_view.py`), F5 (live item-join cases, present) and the dead `calls.clear()` are applied. Two F6 nits are not: the archived wording is still `needs not recorded` (DESIGN §6.2 documents it as such) and the reason still repeats the token (`y:U1<TAB>unmet<TAB>y:U1: queued`, documented as the format). F6 was "take or leave", so say "F3-F5 applied" or name the nits left.

The entry does not claim AC-3/AC-4 closed: it says the per-unit part is delivered, the ready-now list and overlap flags are open under GAL-F0003, "the ACs are not closed as a whole". Correct. The heading carries `GAL-F0036 delivered`, per the delivery-heading convention.

### F3 (minor) — DESIGN §6.2 describes the scope rule more broadly than the code runs it

§6.2: "A bare unit label, a task ID and a feature ID are looked up within the referring unit's **component** scope." Traced in `identity.resolve_need` and `needs_view.py`:
- component scope feeds `identity.resolve` (which decides how a token is read) and the `Source.component` reads for task/feature IDs;
- a bare label is read by the referring ledger's **path** (`units_in_ledger`), not by component;
- a `<slug>:<unit>` token is read by ledger slug with no component filter. Probe: ledgers `b/…/q-coordination.md` and `d/…/q-coordination.md` both slug `q`; `q:Q1` from component `a` printed `unresolvable  ambiguous: b/docs/plans/q-coordination.md#Q1, d/docs/plans/q-coordination.md#Q1`.

The behaviour matches DESIGN §3 and the cross-component ambiguity is listed, never guessed, so only the sentence needs correcting: say a bare label anchors on the referring ledger, a task or feature ID is resolved in the referring unit's component scope, and a slug-qualified token matches every ledger of that slug (several is `ambiguous`).

## Verified as true (spec statements run against the code)

- Four states and precedence (§3, §6.2): unmet beside unresolvable reads `blocked` (live test and unit pin); absent or malformed is `not-recorded`.
- Reason line format `token<TAB>state<TAB>reason`, no reason when `met`: observed.
- `not-recorded` lines, archived behaviour, read failure as one `unit: <reason>` line with exit 1, default output unchanged: observed above.
- §5 exit codes: `unit --needs` shares `unit`'s exit 0/1 (`0 if lookup.hits else 1`; a failure goes through `_run`, which printed exit 1).
- Containment of the archived-cell read: observed for `..`, a symlink and an absolute path.
- Live-spec rules: §3, §5 and §6.2 keep their numbering. They carry no history language and no dated clause. The sentence "no CLI command calls it" was replaced rather than appended. An unfiltered grep for `resolve_need`, `needs_status`, "no CLI", "no command", "library" and "not built" across the spec set, README and SKILL leaves no sentence saying need status has no CLI or view. What remains is `skills/coordination-graph/references/ids-and-units.md`, which describes lookup rules only.
- Growth-stops: DESIGN grew by new scope (the `--needs` paragraph) plus an in-place rewrite of the §3 paragraph. The BACKLOG item is a rewrite. Nothing is restated from another section: README and SKILL each carry a one-line pointer, not a copy of the precedence rule's reasoning.
- Absolute words: "`GRAPH.RO_QUERY` only" in §6.2 is qualified by the next clause, which names the one file re-read, so the pair is not contradictory. The `grep` of `RO_QUERY` in `needs_view.py` finds only `ro()` calls.

## What's solid

- The spec matches the shipped behaviour on every point I could execute, including the failure paths. The earlier unit review's open decisions (precedence, scope of AC-3/AC-4) are recorded as the stakeholder settled them.
- The HISTORY entry states only figures I reproduced (1296 / 111 / 33), apart from the stale live count in F2.

## Open questions

1. F1: is GAL-F0003's backlog item the whole feature or only the `ready` slice? The suggested fix assumes the whole feature, with the item's body naming plan §3.2–§3.5.

### Proposed REVIEW.md lines

None. The recurring class (a "what remains" line that names the next visible slice rather than the unbuilt prerequisites) is covered by the evidence-bar and "no X remains" rules already in root `REVIEW.md`.
