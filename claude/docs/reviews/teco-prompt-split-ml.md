# Review: teco prompt split measurement decision rules

> **Status:** active · **Owner:** `analyst` · **Tracks:** — · **Item:** `GAL-F0053`

## Scope and verdict

Reviewed: `claude/docs/plans/teco-prompt-split-ml.md` (uncommitted) against section 11 of `claude/docs/plans/teco-prompt-split.md`, `claude/teco/playbooks/selectors.tsv`, `claude/scripts/inject-playbook.sh`, `claude/teco/teco.md` and the coordination ledger. Baselines (106/140, 136/140, 73/140) were taken from the plan and not recounted. Statistical soundness was not re-judged beyond the arithmetic.

**Verdict: needs changes.** The three stakeholder choices are all present. A measurer would still have to guess at the sample and the counts, and the note changes three outcomes that the choices as given to me do not cover.

CPG: not applicable — documentation-only review of a measurement protocol.

## Findings

### Major

**M1. The fork clause loses its trigger.** Plan section 11 items 2 and 3 put fork among the clause rates that restore resident text on a drop. The note moves it to "Report only, no trigger". None of the three stated choices does that, so a fall in the high-stakes-fork clause can no longer change `teco.md`. The stated reason ("swings too widely between coordinations") cites no figures, and the 2-of-3 condition already addresses swing.
Improve: give fork the same trigger (73/140 = 52%, floor about 42%), or put its removal to the stakeholder with the per-coordination figures.

**M2. The kill floor does not match its baseline.** 106/140 = 75.7%, so 10 points under is 65.7%, not 64% (11.7 points). At 26 of 40 dispatches (65.0%, a drop of 10.7 points) the accepted "more than 10 points" rule triggers and the note does not. The mutation floor (136/140 = 97.1%, floor 87%) is consistent.
Improve: state the trigger as "more than 10 points below baseline, that is, under 65.7%".

**M3. A trigger can end in no action.** The stakeholder chose "cause repaired first" for delivery misses, and a two-part condition for a clause drop. The note adds a further filter to the clause drop: discard paraphrases and non-applicable briefs, compare the resident sentence with `738e5ec8`, and restore only lost content. "If nothing was lost", nothing changes. The accepted remedy was to restore the fuller text. The filter also does not say whether the rate is recomputed after discards, or whether one remaining real omission is enough.
Improve: recompute the rate and the 2-of-3 votes after the discards, and restore the fuller text if the trigger still holds. If the diagnose-only exit is wanted, ask the stakeholder.

**M4. Delivery occasions are counted per coordination, but the hook delivers per session.** The note also says a coordination is "all the sessions that worked its ledger". The marker is keyed on `agent_id`, else `session_id` (`inject-playbook.sh`, `who`), so each new session is due its own delivery. Under rule 1 ("in every coordination ... and again after every compaction"), a second session that commits without a delivery is not an occasion, and the miss never enters k of n.
Improve: an occasion is each (session or delegated agent, playbook) with at least one executed event, plus one for each compaction in it that is followed by an event. Only a counted denial satisfies it.

**M5. The sample and the reissue rule cannot be applied without judgment.**
- "Closed" is undefined. It could mean all units done, the close's `HISTORY.md` entry, or `Status: archived`, which waits for a milestone close.
- "Next three ... started after `adfff7dc`" does not say what starts a coordination, or whether the order is by start or by close.
- One session can work two ledgers, and nothing says which one its dispatches belong to.
- "Same unit and `subagent_type`" identifies a reissue, but an `Agent` call has no unit field. A wrong match moves the mutation numerator and denominator.

Improve: closed = every ledger row is `done` or `abandoned`; start = the ledger file's first commit, after the date of `adfff7dc`; order by start. Attribute a dispatch to the ledger whose unit ID its `description` or `prompt` names, and list the unattributed ones. A reissue is the next `Agent` call of that `subagent_type` in the same context after the denial result; list any pair matched by hand.

### Minor

**m1. "Denied call" matches quoted text.** An error result "carrying `teco playbook <name>`" also matches a failed Bash command that printed the plan or the note. Transcripts already hold three such results starting `Exit code 2`. Real denials start `PreToolUse:<tool> hook error: teco playbook ` or, in some results, bare `teco playbook `.
Improve: require one of those two prefixes at the start of the result.

**m2. The pointer remedy is new.** "If it was skipped, strengthen the resident sentence" lets a single skip edit `teco.md` with no threshold. The plan had a delivery threshold here, and the note rightly says its fallback is empty.
Improve: make it "report to the stakeholder", or have the replacement remedy confirmed.

**m3. "Two thirds, if more were needed" has no rounding.** With four voters, 2.67 could be read as 3 or as "most". A coordination with no vote also leaves two voters. Improve: "at least ceil(2/3 of the voting coordinations)".

## What is solid

- k of n with the cause repaired first, the pooled-and-2-of-3 condition and the 40-dispatch minimum are all stated plainly.
- Separating first attempts from executed calls handles held calls correctly for the mutation row.
- The playbooks named under rule 1 and the `scope` and `predicate` columns cited match `selectors.tsv`. Using the live `ccg-impact-brief` predicate matches the ledger's ruling on the `Snapshot` line.
- The note says that the floors are not significance tests, and that the mutation baseline is not scope-filtered.

## Open questions

For the stakeholder, if the author keeps them: dropping the fork trigger (M1), and letting a confirmed clause drop end with no text restored (M3).

## Pass 2 (2026-12-17)

Re-checked the note as revised, under the caller's ruling: where the three stakeholder choices are silent, plan section 11 stands.

**Verdict: needs changes.** One major remains (M6). Everything else is closed.

| Finding | Outcome |
|---|---|
| M1 fork trigger | Fixed: trigger restored, floor 42.1% (73/140 = 52.1%). |
| M2 kill floor | Fixed: 65.7%. Mutation 87.1% and fork 42.1% also check. |
| M3 extra diagnosis exit | Partly fixed: a confirmed drop now restores text. The hand discards before confirmation remain, see M6. |
| M4 delivery occasions | Fixed: per context, plus one per compaction, counted denial only. |
| M5 sample and reissue | Fixed. The departures are sound: closed and start follow facts a measurer can read, passed-over ledgers are listed, and requiring three coordinations with a dispatch makes the 2-of-3 test possible. |
| m1 denied-call prefix | Fixed. |
| m2 pointer remedy | Fixed: a skipped rule is reported and no text changes. |
| m3 rounding | Fixed: ceil(2/3). |

### Major

**M6. Hand discards are applied to the new rate and not to the baseline.** "On a trigger" credits paraphrases and removes non-applicable briefs, while the baselines and floors are raw regex counts. Both adjustments can only raise the measured rate, so they can cancel a trigger and never create one. Example: kill at 24 of 40 (60%, 15.7 points down) passes once three paraphrases are credited (27 of 40, 67.5%). The plan has no such step, and the note's own "report before and after" shows the two figures can differ. It does need a fix.
Improve: decide the trigger on the raw regex rates alone, pooled and per coordination, and report the hand reading beside them as information. Correcting both sides instead would mean re-reading every baseline miss under the same written rule, which is more work and more judgment.

### Note, no change required

A confirmed fork drop has little to restore: the quoted fork paragraph in `claude/teco/teco.md` reads the same as at `738e5ec8`, and only the sentences around it were shortened. The author may say so, so that a measurer does not expect the restore to move the rate.

## Pass 3 (2026-12-17)

**Verdict: approve.** No open finding.

| Item | Outcome |
|---|---|
| M6 hand discards | Fixed: both parts of the trigger use raw regex matches, and the hand reading "never changes a rate or cancels a trigger". The report shape says the same. |
| M3 (remainder) | Fixed with M6: a trigger now leads straight to the restore. |
| Mutation row `scope` filter | Removed: every `coder`/`tdd-engineer` first attempt counts, matching the unfiltered 136/140 and the floor of 87.1%. |

The whole note was re-read for contradictions with the two changes and none was found. The first-attempt and reissue rules are still needed, since mutation and `ccg` count first attempts. Item 4's share does not depend on the removed filter.
