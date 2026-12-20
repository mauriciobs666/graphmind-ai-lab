# Review: connected code graph P3 evaluation method (step E1)

> **Status:** archived · **Owner:** `analyst` · **Tracks:** C-1001 (`docs/requirements/connected-code-graph.md`)

## Pass 1 (2026-12-17)

**Verdict: needs changes.** Two blockers, four majors, two minors. The frame is sound; what must change is
what "real" means and what the key writer is told. All fixes are text in the note, plus two plan rows.

CPG: considered, not relevant — the artifact is a method note, and no store was queried (off limits for this review).

**Scope.** `docs/plans/connected-code-graph-p3-ml.md` (untracked, 146 lines) against plan v3 (§2.3, §3.1, §4, §5,
§6), AC-3/5/6/14, the cited parts of the eval protocol ("EP"), `claude/qa-engineer/qa-engineer.md` and root
`REVIEW.md`. There is no `cpg/REVIEW.md`. Not read: `cpg/eval/` (tools included, so A6's reuse of
`gate.py`/`match_keys.py` is unchecked), held-out data, the gate-r4 triage review. Nothing was run but reads and
one `git archive | tar -t`.

**The 150-line cap (plan E1) leaves 4 lines.** The closing text below has to replace text or use long lines.

## Blockers

### B1. "Real" does not fit what an impact answer lists
*Verified: note §2 and §4; plan §3.1 (calls continue under the depth bound); EP §11.4.*

The key holds only the functions that supply a query. An `impact` answer at default depth also lists their callers
and what is reached over further readable data hops (§4 itself reports distance bands 1, 2, 3+). All of those are
outside the key, so each is wrong unless a labeller says it "reads or writes the name".

- Read strictly, a `confirmed` caller of a reader is wrong: a faithful build fails 0.95.
- Read loosely ("in some execution"), a generic executor (one that runs any text it is given) reads every label,
  so `data:unresolved` noise is labelled real for every name, adds to the denominator, and the noise bound cannot
  bite. §2 excludes the same function from the key.
- The dev omission rule counts "real items absent from the key". Callers, tests and `docs/` code are absent by
  construction, so the 5 percent trigger fires on things the writer can never add.

EP §11.4 has the two-band rubric that this replaces with one line.

**Closes when** §4 says all of:
1. Distance 1: real only if the function is an item under §2 for that name. A function that only passes on text or
   a name it was given is wrong. This holds in census, test and `docs/` code alike.
2. Distance 2 or more: real if some execution exists in which renaming the name changes the item's inputs or
   whether it runs (EP §11.4).
3. Every "real" label records the `path:line` where the name enters; no witness, no "real". The labeller gets
   items and sites without their `confirmed`/`possible` status, and is its own dispatch.
4. Confirmed precision covers every listed `confirmed` item, all code sets and distances. Delete the ambiguous
   "(census, ...)" or say it means "all labelled, not sampled".
5. The dev omission count and its 5 percent are distance-1 census items only.

### B2. The section 7 block is not a sufficient whole brief
*Verified: the block; `claude/qa-engineer/qa-engineer.md`; root `AGENTS.md`; EP B.0.*

- **Leak.** The writer's own definition tells it to write learnings into the shared `ws:agent-team` base
  (`ingest_document`), which every agent searches, and to write a test plan and a test report under `docs/`. The
  block forbids neither, and "reply with counts only" does not cover them.
- **Conflicts it does not resolve.** The definition and the auto-loaded `AGENTS.md` say to read component docs and
  use a code graph; the block says not to read the working tree, yet writes two files into `cpg/`.
- **Names cannot match.** H1 needs exact `qname` equality. The block gives only `path::Class.method`. Nested
  functions, lambdas, callbacks, TS arrows and repeated names are undefined, and the grammar is under the excluded
  `cpg/` and `docs/`. A wrong format is a miss against a faithful build.
- **One item case is undefined.** A function holds the template and its caller passes the label: is the item the
  holder, the caller, or both? "add each [run-time site] to every name it can take" suggests the holder only, which
  "supplies the query text" does not settle.
- **The second dispatch has no brief.** A new agent given the same block would redo the key. The dev-omission
  re-check of §4 has none either.

**Closes when** the block contains all of:
1. "This brief overrides your agent definition and the auto-loaded context. Do not read component docs. Write no
   test plan, report, memory or learning (`ingest_document`), search no knowledge base, spawn no agent. In the
   repository, write only the two files named below."
2. EP B.0's naming rule, copied: `qname` is path + `::` + enclosing named scopes joined by `.`; code in a lambda,
   callback, arrow or anonymous class belongs to the nearest enclosing named one, else `<module>`/`<script>`;
   never `<anon>` or `#N`; always give lines.
3. One sentence deciding the template-holder case, the same in §2 (recommended: the holder is the item; a caller
   that only passes a name is reached as its caller, at distance 2).
4. The second dispatch: `teco` continues the same writer (`SendMessage`), and the block says what that message
   carries, for the spot answers and for a §4 re-check; or a second fenced block for each.
5. "`names`" in the manifest stated to be a count.

## Majors

### M1. One wrong key item fails the gate, with no way to rule on it
*Verified: §3, §4; EP §12.1 is not among the cited parts.* "Zero dev misses" against a single-writer key has no
path for a miss that is the key's error: a faithful build cannot pass dev unless someone edits the key, and nothing
stops that being a builder. On held-out it is simply "not met".
**Closes when** §4 says: a disputed dev miss goes to the key writer as that one item, with no engine output; only
the writer edits `ac5-data.jsonl`; corrections are counted in the report. Held-out follows EP §12.1 step 2
(stakeholder confirms a key error; recall shown both as run, which is the verdict, and without it).

### M2. Nothing checks the isolation
*Verified: §3, §7; root `REVIEW.md` (subagent transcript-audit line).* The writer's "must not read" list and the
builders' non-access to `~/.local/share/ccg-eval/p3-*` are prose. The writer holds the `ccg` and `cypher` tools;
this note, which A6's builder reads, gives the root path. EP had `audit.py` (§13.3).
**Closes when** §3 names an audit `teco` runs before A8: the writer's transcripts (spawn prompt equals the hashed
block, `agentType`, injected instructions and `gitStatus`, every read under `ROOT/src` or `ROOT`, no graph,
`ingest_document` or search call), and a search of every A-step transcript for `ccg-eval/p3-`; with what a finding
does (writer: key void before use; builder: held-out void).

### M3. The note changes A6 and A3 and no plan step says so
*Verified: plan A3, A4a, A6 rows; `coordination-graph/coordgraph/views.py:106`.*

- **A6.** Its done-condition is "scores a synthetic key; held-out paths refused". A scorer without the
  `READS`/`WRITES` replay, the `data:unresolved` chain start, or precision and noise from labels passes it.
- **Python wrappers.** §2 credits the function that sends "directly or through a helper". The plan asks wrapper
  lifting only under **Shell** (§3.1, A4a). In `coordination-graph`, `views.py` alone has over ten reads through a pass-through
  `ro(graph, query)`; a build that meets A3 as written can list `ro` as unresolved and miss its callers. The dry
  run would catch it, late.

**Closes when** (architect) the plan's A6 done-condition reads: a synthetic answer scores a fabricated `READS` hop
as a miss; a grouped item chained from `data:unresolved` as a hit and an ungrouped one as a miss; and returns
confirmed precision and pooled noise from a labels file. And A3's done-condition adds: a planted Python
pass-through helper given a module-constant query lists its caller, `confirmed`, and not itself.

### M4. The spot-check is doable, but not as handed over
*Verified: §7 "Spot-check"; inferred: how a person answers.*

- A row is name, path, line, function. The rule the answer is judged against is not given, so an excluded
  pass-through helper, index creation or module constant will honestly be marked "yes", and one such mark forces
  the full re-check. An excluded occurrence may have no function at all.
- The path must be the frozen export, not the moved working tree. There is no "cannot tell".
- If answers are typed into the coordinator chat with names, `teco`, which writes builder briefs, holds held-out
  names.
- After a full re-check nothing is checked again, by the same writer, and the stakeholder is not told so.

**Closes when** the block requires `spot.md` to carry: the item rule with its exclusions in five lines; per row the
`ROOT/src` path and line and about ten lines of code; yes / no / cannot tell (counted as wrong for nothing, listed
in the count reply); answers written **in the file**, which `teco` does not open. And §7 states that a re-check is
final and unverified, and that `teco` tells the stakeholder when one happened.

## Minors

- **m1.** "Dev output shows dev names only" (§3) has no owner; A8's dry-run output to builders includes unresolved
  sites of held-out names. **Closes when** §4 says builders receive only dev misses, dev-name false items and
  counts.
- **m2.** Test functions that really read a label count in the noise denominator, as AC-5's "every real impact
  listed" asks, and can swamp it. The note already reports the breakdown. **Closes when** the dry-run and held-out
  reports also give the census-only ratio, reported and not gated.

## What is solid

- One run, a stated spend rule, and a dry run that leaves the list unspent on failure.
- A missed run-time site is a miss under every name it can take, and hits are split "asked name" against
  "unresolved group only", so silent drops of keyed sites and recall bought with noise both show.
- Text-occurrence dispositions screen a single writer's omissions; the claims the numbers can carry are honest.
- The writer is neither builder nor labeller, and no held-out name or function reaches a committed file.
- The AC-14 mutation truth sample is independent of the importer and coverage.
- The export command the block implies works: `git archive HEAD` with `:(exclude)cpg`, `:(exclude)deprecated`,
  `:(exclude,glob)**/docs/**` gave 1511 entries, none under those paths.

**Growth-stops check.** First version, untracked: no earlier revision, so no rework growth to judge; no finding
table or change history in it.

## Open questions

- Not a defect of the note: with B1's strict rule, the unresolved group and its callers may well break 4:1 for a
  faithful build (plan §6.1 names the risk). The dry run protects the held-out list; the stakeholder should expect
  that outcome as possible.

### Proposed REVIEW.md lines

Target root `REVIEW.md`, *Always check* (source: B2):

- A brief pasted as a subagent's whole prompt is read against that agent type's definition and the auto-loaded
  context; every instruction there that the brief's limits forbid (documents to write, knowledge-base capture,
  graph or doc reads) is overridden by name in the brief.

## Pass 2 (2026-12-17)

**Verdict: needs changes** (0 blockers, 2 majors, both new). Each is closed by the text below, with no further
review. Checked: the revised note (149 lines), the plan diff, the §7 block read as a whole brief.

- **B1: fixed.** §4 has the two distance rules, the witness, a blind separate labeller, full confirmed precision,
  census-only distance-1 omissions.
- **B2: fixed.** The block has the override, the naming rule, the holder case, the later messages and counts. One
  item case remains (P2-1).
- **M1: fixed.** §4 disputed dev miss and EP §12.1 step 2.
- **M2: fixed in substance.** §3 names the audit; "tool call, not a mention" is the right test. Its pass rule is
  wrong (P2-2).
- **M3: fixed.** Plan A3 and A6 done-conditions, `lift.py` added to A3's files.
- **M4: fixed.** `spot.md` contents and the final, unverified re-check.
- **m1, m2: fixed.** §4 go/no-go and Noise.
- **Proposed `REVIEW.md` line:** stands, for `teco` to apply at close.
- **Author's choice, a function that only builds query text is not an item:** accepted with P2-1.

### P2-1 (major). No item is defined for text that one function builds and another sends
*Verified: §2 and the block's ITEM.* The item "supplies the query text and sends it"; the builder is now excluded,
and the sender did not supply the text. A writer can record neither, so a rename lists nobody for that query and
a build that drops it passes.
**Closes when** both §2 and ITEM say, after the builder exclusion: "The item is then the function that takes that
text from the builder and sends it, directly or through a helper."

### P2-2 (major). The audit voids a clean key, and running it can expose held-out names
*Verified: §3 against the block.*

- The block lets the writer read its two repository files (needed to rewrite them, and for `DISPUTE`). §3 allows
  "reads only under `ROOT`", so a writer that obeys is void.
- Writer transcripts hold held-out items in tool inputs and results. §3 does not stop `teco`, who briefs
  builders, from reading them.
- `RECHECK` and `DISPUTE` run during A8, after the one audit.
- A recursive search from `~` or `~/.local/share` reaches `p3-*` without naming it.

**Closes when** §3 says all of: reads only under `ROOT` and of the writer's two repository files; the audit is run
so that it prints only tool names, path arguments and counts, and `teco` never opens a writer or labeller
transcript; it is run again after any later writer message, before the held-out run; in A-step transcripts a
recursive search or list rooted at or above `~/.local/share/ccg-eval` is a finding too.

**Growth-stops check.** 1810 to 2294 words. The growth is method content the first version lacked (labels, audit,
naming, later messages); the item rule appears twice because the block has to stand alone. No finding table,
revision note or history. No finding. One line is left under the 150 cap.
