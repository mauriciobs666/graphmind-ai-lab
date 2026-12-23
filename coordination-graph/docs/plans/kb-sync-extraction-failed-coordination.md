# kb-sync keeps an embedded document whose extraction failed: coordination

> **Status:** archived · **Owner:** `teco` · **Tracks:** GAL-I01-D0005

Goal (stakeholder, 2026-12-23): `coordgraph kb-sync` must not delete a newly submitted document that is fully embedded when only entity extraction failed. Baseline commit: `7c6cb0c4`.

Cause, read in the code: `_wait_embedded` and `_finish_one` (`coordgraph/kbsync.py`) test `failed` before `ready`. No recorded decision conflicts: `degraded` for a mapped document is settled (`claude/docs/reviews/coordination-graph-impl.md`, "KB failed-retry" B1), and GAL-F0038 is adjacent, not covering.

## Behaviour contract (U1's done-condition)

1. A new document whose chunks are all embedded is kept and mapped whatever its `status`; the section's outcome is `degraded` when any submitted document is `failed`, else `synced`. Same rule in `kb-sync`, `kb-finish` and `kb-reconcile`.
2. A document that is `failed` and not fully embedded, or vanished, is a failure: its submission is deleted. Repeated failures of the same section text are bounded by the existing `COORDGRAPH_KB_RETRY_*` limits (attempts, doubling backoff, per-run cap), also for a section that never had a document; an edit or a success starts over.
3. A later sync of a `degraded` section makes no POST and creates no duplicate.
4. A replaced section's old document is deleted only once the new one is searchable.

Documentation impact: `docs/DESIGN.md` §9, `docs/FORMATS.md` §9, `README.md`, `AGENTS.md` (KB retry bullet), `docs/HISTORY.md`; GAL-F0038 in `docs/BACKLOG.md` if an edge of it is settled. The live spec, README and AGENTS wait for U2.

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| U1 fix, offline and live (ephemeral) tests | `tdd-engineer` | `a0938e8f6e19f4424` | accepted | `coordination-graph/coordgraph/`, `coordination-graph/tests/` (reworked) | `analyst` `a04cb87db14170811` → Pass 2 approve with suggestions (Pass 1 needs changes; `coordination-graph/docs/reviews/kb-sync-extraction-failed.md`) | 229k / 56, then 315k / 49 |
| U2 feature close: Pass 2 leftovers, spec, README, AGENTS, backlog | `tdd-engineer` | `a2374e60b47c022a1` | accepted | `coordination-graph/docs/`, `README.md`, `AGENTS.md`, `coordination-graph/coordgraph/` messages | `analyst` `ac1276cb1aa84c980` → Pass 2 approve with suggestions (Pass 1 needs changes; `coordination-graph/docs/reviews/kb-sync-extraction-failed-impl.md`) | 211k / 26, then 307k / 21 |
| U3 Pass 2 leftovers m5, m6, n3 (`kb-finish` names the working command) | `tdd-engineer` | `ae3bdd0d7f96d2ce5` | accepted | `coordination-graph/coordgraph/kbsync.py`, `coordination-graph/tests/test_kbsync.py`, `coordination-graph/docs/DESIGN.md` §9 | teco: every named command run on the fakes per state; surviving `mode` mutant led to one more fix | 133k / 36 |

## Notes

- Offline baseline at `7c6cb0c4`: 1297 passed, 1 failed (`test_migrate.py`, `dashboard/docs/BACKLOG.md` GAL-F0069 `Depends on` wording): pre-existing, not this work.
- U1 integration check: offline suite re-run, 1387 passed and the same one failure. Mutating which ids a `degraded` outcome names survived twice (`_wait_embedded`, `_finish_one`): tests owed by U1, sent with the gate's findings.
- Two older losses U1 reproduced at the baseline too, outside this contract: an edit during an embedded but pending first submission, and a renamed heading, each when the new embed fails. Backlog item owed at U2 if the gate agrees.
- Decided by teco on the gate's two questions: a 4xx or refused connection does not consume the retry budget (nothing was stored), every other POST error does; the attempt limit stays hard, as already recorded for mapped documents, and the message names the operator route (`COORDGRAPH_KB_RETRY_*` for one run). A slow automatic retry remains an option for the stakeholder.
- Backlog item owed at U2: three older losses (the two above, and two headings exchanging claims while embeds fail). The gate agrees none breaks contract point 4.
- U1 rework check: offline 1420 passed and the same one failure; the two surviving mutants are now killed, and so is the run-cap one.
- Left for U2 from Pass 2: m4, n2, n3, n4 (tests, the hook's closing line, wording), and the older losses to record in the backlog.
- U1 committed (`d9e65cb2`).
- Held out of commits until the owner has seen them: `coordination-graph/docs/BACKLOG.md` and `skills/agent-maintenance/SKILL.md`. U2 edited both through a script, so the `tdd-engineer` write guard's approval prompt never fired (teco's brief had routed them there). Reported 2026-12-23; the coordinator session relayed the owner's go-ahead to commit both exactly as shown (43 and 4 changed lines). Any later change to either needs a new look first, through the normal edit prompt.
- Older wrong text left for its owners: `claude/AGENTS.md` ("runs `coordgraph sync <file>` itself", `cobb`) and `claude/docs/manuals/agent-team.md` (`tico`), which omit `kb-sync` for KB files.
- U2 committed (`7797e20f`), the two held files included, unchanged since the owner's go-ahead (checksums compared).
- Close: the two proposed `REVIEW.md` lines applied to root `REVIEW.md` (additions, no narrowing, no prune proposed); `HISTORY.md` entry written.
- Follow-up candidate, not filed: `kb-reconcile` prints `non-current` for a document that the same run has just replaced, so by reading it exits 2 although all is repaired.
