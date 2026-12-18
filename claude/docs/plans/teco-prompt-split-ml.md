# teco prompt split: measurement decision rules

> **Status:** active · **Owner:** `data-scientist` · **Tracks:** — · **Item:** `GAL-F0053` · **Extends:** `claude/docs/plans/teco-prompt-split.md`

This note replaces the decision rules in item 3 of section 11 of the plan, and changes the sample, denominators and counting of items 1 and 2. The rest of section 11, item 4 included, stands. Item 4 is a report with no threshold.

## Sample

- **Coordination:** one ledger (`*-coordination.md`) and every `teco` session or delegated `teco` that worked it. A delegated `teco`'s calls are in `<session>/subagents/agent-*.jsonl`.
- **Start:** the first call in any transcript that creates the ledger. It must be later than the date of commit `adfff7dc`.
- **Closed:** every ledger row is `accepted` or `abandoned`, or `gated` with no further revision round scheduled.
- Fix the measurement date. Take the first three coordinations, in order of start, that are closed on that date; list any earlier-started open one passed over. Name them before counting anything.
- Keep adding the next one until the sample holds at least 40 executed `coder` plus `tdd-engineer` dispatches, and at least three coordinations with such a dispatch.

## Counting

- Dedupe by `tool_use` id. Events and hook selectors are the rows of `claude/teco/playbooks/selectors.tsv`.
- **Denied call:** its `tool_result` is an error that *starts with* `PreToolUse:<tool> hook error: teco playbook ` or with `teco playbook `. A **counted** denial carries the playbook; a sibling one says `sibling of a denied call`.
- **Executed call:** one that ran. Exclude playbook denials, and calls refused by another guard or the user.
- **First attempt:** the first call issued for a dispatch, denied or not. Its reissue is the next `Agent` call of that `subagent_type` in the same context after the denial result, and is not a first attempt. In a denied batch, match by `description`; list every pair matched by hand.
- **Attribution (clause rates only):** where a session worked one ledger, all its dispatches belong to it. Otherwise use the ledger row recording the delegate's `agentId`, else the ledger the `description` or `prompt` names. List the unattributed ones and leave them out.
- **Compaction:** `compact_boundary` / `isCompactSummary` records, and `/clear`.

## Decision rules

### 1. Delivery, hook playbooks (`integration-commit`, `ledger`, `delegate-recovery`)

- **Occasion:** each pair of context (session or delegated agent) and playbook with at least one executed event, plus one for each compaction in that context that is followed by an event.
- An occasion is delivered only if a counted denial carrying that playbook precedes its first executed event.
- Report k of n (occasions delivered of occasions due), never a percentage.
- On any miss, find the cause (selector, guard, fail-open, marker) and fix it. Fall back to resident plus pointer only if it cannot be fixed.
- A delegated `teco` has no compaction re-arm (plan section 2), so it gets no compaction occasion. Report its deliveries separately.
- **Selector misses are invisible to the selectors.** For `ledger`, hand-read the Bash calls naming `coordination` that no selector matched, and compare the ledger's changes in git with the matched writes.

### 2. Clause rates

Denominator: `coder` plus `tdd-engineer` dispatches. Report `frontend-engineer` separately (no baseline). Each floor is 10 points under its baseline (plan section 11 item 2).

| Clause | Regex | Calls counted | Baseline | Below floor when under |
|---|---|---|---|---|
| kill | `incrementally` | executed | 106/140 = 75.7% | 65.7% |
| mutation | `mutat`, case-insensitive | first attempts | 136/140 = 97.1% | 87.1% |
| fork | `guessing wrong would change scope` | executed | 73/140 = 52.1% | 42.1% |

- **Trigger:** the pooled rate is below the floor, and at least ceil(2/3 of the coordinations with a counted dispatch) are below it too (2 of 3; 3 of 4). Both parts use raw regex matches on the brief, as the baselines were counted.
- **On a trigger:** the drop is confirmed. Restore the fuller resident text for that clause from `git show 738e5ec8:claude/teco/teco.md`.
- **Hand reading, reported beside the rates:** read every miss and mark paraphrases that carry the clause and briefs it did not apply to (no code change; for fork, a unit classed mechanical). It informs the reader and never changes a rate or cancels a trigger.
- The quoted fork clause in `claude/teco/teco.md` reads as it did at `738e5ec8` (only the text around it was shortened), so do not expect its restore to move the rate.
- **`ccg`/CPG conforming, report only (no baseline):** the `predicate` column of the `ccg-impact-brief` row, which holds the accepted phrases and supersedes the regex in item 2. First attempts, over `architect`, `coder`, `tdd-engineer`, `frontend-engineer`.
- The floors are not significance tests. At this sample size only a gross drop is visible: passing does not show "no regression".

### 3. Text where no event occurred

- Any playbook denial in a delegate's transcript (not a delegated `teco`) is a guard failure. Fix it at once, without waiting for the sample to complete.
- A `teco` call denied although it is not really an event (for example an `echo` of `git commit`) is listed. Fix the selector if it recurs, or if the call was lost or altered.

## Pointer playbooks (`integration-verification`, `review-gates`)

These have no transcript event, so rule 1 is undefined for them and "fall back to resident plus pointer" is already their state.

- No threshold. Identify the qualifying occasions by hand from the plan's section 3 and the pointer lines in `claude/teco/teco.md`.
- Per occasion, record whether the file was read first (`Read`, or a Bash command printing it).
- Where it was not, check whether the resident rule was followed. Report each skipped rule to the stakeholder; the measurement changes no text on its own here.
- Treat `delegate-recovery`'s pointer events the same way; its `SendMessage` event falls under rule 1.

## Report shape

The named coordinations and any passed over; rule 1 k of n per playbook with each miss and its cause; rule 2 raw counts per coordination and pooled, with the hand reading beside them; unattributed dispatches and hand-matched pairs; rule 3 and pointer occasions as lists; item 4's share.
