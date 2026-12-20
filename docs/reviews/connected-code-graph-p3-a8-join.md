# Review: ccg P3 A8, isolating false data-chain joins (walk 1.6), plan

> **Status:** archived · **Owner:** `analyst` · **Tracks:** C-1001 (P3 A8)

## Scope and verdict

Reviewed `docs/plans/connected-code-graph-p3-a8-join.md` against the code it cites (`cpg/ccg/embedded.py`, `cpg/ccg/packrt/run.py`, `cpg/ccg/packrt/lift.py`, `cpg/ccg/assemble/rows.py`, `cpg/ccg/store/loader.py`, `cpg/ccg/engine/bfs.py`, `cpg/ccg/engine/reader.py`, `cpg/eval/tools/data_score.py`, `cpg/eval/tools/gate.py`, `cpg/eval/tools/gate_run.py`), the "Stage 2a" section of `docs/plans/connected-code-graph-p3-a8-diagnosis.md` and `docs/reviews/connected-code-graph-p3-a8-flow-impl.md`. Root `REVIEW.md` applied; there is no `cpg/REVIEW.md`. No store, no labelled data and none of the forbidden paths were read. The census counts of §2/§3.3 were therefore **not re-derived** (the labels live in the custodian area); everything below is read from source or run on planted worlds with the existing `tests/engine_walk_helpers` harness and on the real statement text through `ccg.embedded.parse`.

**Verdict: needs changes.** The rule's Cypher reasoning is mostly careful and fails closed in its defaults, but the plan's central claim, that dropping the join move removes the items from the answer and brings the census under 4, is contradicted by a replay (F1). Two further defects would make an implementation either unsound (F2) or unable to meet its own fixture (F3).

CPG: considered, not relevant — the questions are about the walk's behaviour over planted worlds and the scanner's reading of query text, which a Joern CPG of this repository does not model.

## Findings

### F1 (blocker, verified): dropping the join move does not remove items from a site that also writes `data:unresolved`; the 4590 projection (86 of 115 drops) fails

Evidence. `parse` of `_RESET_PARTICIPANT_CYPHER` (`falkor-chat/server/falkorchat/repository.py:4144`, run offline) returns, besides the named writes (Thread, User, HAS_THREAD), `('data_entity', 'data:unresolved', 'writes')`. Source: `FOREACH (v IN victims | DETACH DELETE v)`: `v` has no label, and `_Cypher.finish` emits `UNRESOLVED_KEY` for a target with no bound key (`embedded.py:finish`). In the graph that is a `WRITES` edge from the same `CallSite` to the `data:unresolved` point (`rows.py:_accesses`, key `None`; `run.py:_query_site` keeps it for a write call). The plan keeps it linked ("a key on `data:unresolved` is never isolated").

The walk then reaches `data:unresolved` through the same `writes_out:CallSite` row, and `_Doubt.seeds` (`bfs.py`, `name == UNRESOLVED[kind]`) roots **every other point of the kind** at the arrival's distance, with a possible first hop. Those roots reach B's readers at the same distance (2) as the join chain. I ran a planted world (site reads A, writes B and `data:unresolved`; `RB` reads B; impact of `cpA`) with the join move present and with it removed (the effect of 1.6):

```
writeB=1 writeUnresolved=0   RB: possible/flow-dependent d2
writeB=0 writeUnresolved=0   RB: not listed
writeB=1 writeUnresolved=1   RB: possible/flow-dependent d2
writeB=0 writeUnresolved=1   RB: possible/runtime-built  d2     <- still listed
```

The census counts a listed `possible` item whatever its reason, so every 4590 item stays a wrong-possible. The plan's counting method ("the best chain of each item is the join chain", Stage 2a) shows only that the item *is* listed through the join, not that it is listed *only* through it; the plan never asks for the second-best chain. Redoing §3.3 with 4590 ineffective and the rest ideal: (771 − 29)/177 = 4.19, still over 4. The same reasoning applies to any of the 14 join sites, and to any anchor whose walk reaches an unresolved write at equal or shorter distance by another site: the doubt route already lists B's readers there.

Why it matters. The rebuild (about 33 min, plus labelling) would be spent on a rule whose headline projection is false, and the stakeholder chose this route on that projection.

Suggested improvement. (a) Make the pre-flight a **walk replay**, not a pair count: assemble the stored bundles to `GraphRows` offline and walk the 10 dev anchors over a `MemoryReader` with the rule off and on, comparing the listed items per item (the harness in `tests/engine_walk_helpers.py` takes `GraphRows`; whether the real rows can be fed is unverified, QA should settle it first). A pair count that matches §3.3 is no evidence for the census. (b) Add the planted world above as a walk test so the limit is documented. (c) If 4590 still fails the replay, the rule has nothing to offer there and the plan's own instruction applies (§3.3, last paragraph: stop, return to the stakeholder). Note the unresolved write is not noise: `victims` contains `steps` and `traces`, so `DETACH DELETE v` really does write A's own nodes; resolving it to the bound labels would be an extractor decision, out of this plan's scope.

### F2 (major, verified): the walk filter is evaluated after dominance, so an arbitrary arrival decides whether B is dropped

`_expand` keys the drop on `e.pred.key[1]`, the read point of the one arrival kept for the call-site state. `_keep` discards an arrival with equal cost (`_dominates` is `<=` on both components), and the survivor is the first by `_stable(frm.key)` (hash ids). Planted world: `W` writes A and C, one site reads A and C and writes B; the kept arrivals at the site are one entry (`cpA`, cost `(0,1,3,0)`), `cpC`'s is gone. If the surviving read is isolated from B and the discarded one is linked, B's readers are dropped although a linked chain exists; if the order is reversed they stay. The result depends on cp id hashes. 1.5 had no such dependence because it demoted rather than dropped. Plan fixture 13 ("one item reachable by an isolated and a linked chain stays listed") does not say the two chains arrive at the **same site state**, which is the failing case.

Suggested improvement. Require a walk test with two read points at one site (equal cost, and also unequal cost), isolated one sorting first, expecting B listed. The design choice (keep the arrival that is not isolated in `_keep`, or decide at the site over all READS points that reached it) is the architect's; the second weakens the rule at 4590 (Channel and User reads are linked to the Thread and User writes), so say which is chosen and re-run F1 with it.

### F3 (major, read): the taint and grain definitions contradict fixtures 3 and 12 as written

- §3.1 I.2: "Tainted = any variable appearing in `A`'s clause pattern". Fixture 3, `MATCH (u:U) OPTIONAL MATCH (u)-[:X]->(a:A) WITH u, collect(a) AS xs CREATE (:B {k: u.k})`, has `u` in A's pattern and the write uses `u`, so the literal rule links it while the fixture expects "isolated". The sound reading is *newly bound* variables (an anchor already bound is unchanged by an OPTIONAL MATCH); say so, and add a fixture where the anchor is used by the write and one where a newly bound variable is.
- §3.1 I.3: "a later aggregating WITH is grain-preserving: keys include all of the current grain ... keys that drop part of the grain: linked". Statement 4590 has `WITH u, ch, threads, msgs, runs, steps, traces, tcur, collect(DISTINCT CASE WHEN oc ... END) AS ocur` after `UNWIND ... AS oc`; its keys drop `oc`, `liveT`, `allOwn`. Read literally that is linked and 4590 is not isolated. The sound invariant is: the row count after each clause is a function of untainted values only. A WITH that drops variables whose multiplicity is untainted is fine; keys that include tainted aggregate outputs are fine when the keys also contain the untainted determinant set. Restate the rule that way. Left as written, the implementer must loosen it until fixture 12 passes, which is fitting to dev.
- Rows can also be multiplied, filtered or selected downstream of the collapse and the plan names only part of that: `UNWIND` of a tainted list with a write that does not use the element (`WITH u, collect(a) AS xs UNWIND xs AS x CREATE (:B)` creates B once per element); `WITH ... ORDER BY <tainted> LIMIT/SKIP n` (which rows survive depends on A, yet the surviving variables look untainted); a mandatory `MATCH` or `WHERE` mentioning a tainted variable *between* A and the write (the text puts "mandatory" under A's own clause only); `WITH *`/`RETURN *` (every variable is used). Each needs a clause in §3.1 and a fixture; `LIMIT 1` over an uncollapsed OPTIONAL MATCH is already linked by the missing collapse, but `LIMIT` after an untainted-key collapse with a tainted `ORDER BY` is not.
- `DISTINCT` in "an aggregate function call or `DISTINCT` among its items": say `WITH DISTINCT` (the modifier). `collect(DISTINCT x)` contains the token and is an aggregate anyway.

### F4 (major, read): the fail-closed guarantee is an enumerated list, not a construction

§3.1 lists unreadable constructs (marker, unterminated quote, `CALL {`, procedure, `LOAD CSV`, comprehension "it cannot place", `UNPARSED`). That is a blacklist: the next construct (`FOREACH` forms, `CASE` in a pattern property, `[x IN ... | ...]` nested, `shortestPath`, quantified paths, a keyword used as an alias) is "isolated" by default if no one listed it. Require the opposite shape: `isolations` accepts a clause grammar by whitelist, any token sequence it does not consume to the end of a statement returns `None`, and the whole function sits in a catch that returns `None`. Then require the coverage probe over the axes the artifact varies on, run before the rebuild: every Cypher alternative text in the stored bundles (all units, not only the 14 join sites) through `isolations`, asserting (1) it never raises, (2) the count of texts with a claim and the count with `None`, (3) a **hand read by someone who has not seen the labels of every distinct statement that yields a claim** (the number is small, a few dozen). A mutation-style fixture set (§5 mutants) checks the rule's clauses, not its coverage of unseen text; this probe does.

### F5 (major, read): the dev projection is circular, and the stopping rule allows tuning on the figure it is meant to test

Judgment on circularity. The semantics (an `OPTIONAL MATCH` whose output never reaches a write, a write that precedes the read) are independently sound and I found no case where a true dependence is dropped (see "What is solid"). But the rule's levers (grain tracking, scoping of `FOREACH` headers, ordering) are exactly the features of three statements the architect had already read with their labels; the plan itself notes a literal-idea rule would drop about 6 items, and 86 of ~115 drops sit on one statement (and F1 puts that one in doubt). The dev figure after the rebuild is therefore a post-hoc fit check, not evidence; and the gain on held-out data may be near zero (§7), which would leave the held-out figure at or above the dev baseline of 4.356 and the same gate failed on a larger sample. Ask the stakeholder, before spending the rebuild, whether the limit applies to held-out unchanged.

Required before a rebuild, in order:
1. The F1 walk replay with expected result per item written to a committed file (per join site: items expected to vanish, items expected to stay, predicted census range).
2. The F4 coverage probe and hand read.
3. A differential check on a throwaway FalkorDB (QA, not run by me) for every distinct statement for which `isolations` claims a pair: run it on a small graph with A populated and A absent, compare the write effects on B; they must be equal. This is the independent oracle (Cypher behaviour, not labels or the scanner's own reading).
4. The `data-scientist` validity opinion the plan already asks for (§5 last paragraph), on counting the dev figure; state it before step 5.

Falsifiable stopping condition, written and committed before the build: one rebuild at the committed HEAD. Pass = recall 90/90, confirmed precision 207/208, group check, census < 4 **and** the set of items that left the answer equals the committed prediction (any extra or missing item is an unexplained result and stops the work). On failure: no scanner change that widens the rule (more isolated pairs); only changes that narrow it for soundness, each with its planted input; and return to the stakeholder. The plan's "budget at least two iterations" (§7) and "fixes repeat steps 5 to 7" (§6.7) invite widening against the dev figure; delete the first and bound the second as above.

### F6 (major, verified): sequencing traps in the rescore and held-out steps

- `eval/tools/data_score.py:fingerprint` records `git rev-parse HEAD` of the **whole repository** plus `cleanTree` for `cpg/` only, and the held-out step refuses unless the fingerprint equals the dev report's (`require_dev_result`). So **no commit anywhere** (this review, the closure report, `HISTORY.md`, the plan) may be made between the final dev score and the held-out run, not only none in `cpg/`. Plan §6.7 "nothing after step 7" says it; add that the review and test-report documents are written to the working tree and committed only after the held-out gate. (The tree is dirty outside `cpg/` today, which is allowed.)
- `gate.py:run_context` refuses a gate run if any file under `cpg/` outside `cpg/eval/` and `*.md` changed after the preregistration record's commit. The plan marks preregistration out of scope; the record's commit therefore has to land **after** the last code commit and **before** the final dev score (HEAD must not move afterwards). Whether a held-out record exists today is unknown to me; if it does, the A8 commits already break the rule and a new one is needed. Add this as a step between 3 and 5.
- The held-out run also needs the same `snapshotId` (`require_dev_result`). The store has no persistence (`cpg/infra/`), so the throwaway store built in step 5 must stay up through the held-out run, or be rebuilt (another 33 min) and verified equal. State which.
- Tests that pin 1.5 and are not in the plan's list: `tests/test_engine_data_walk.py:386`, `tests/test_engine_flow.py:621,624`, `tests/test_engine_data_answer.py:91`, `tests/test_engine_answer_v18.py:105,172` (besides `tests/test_engine_bfs_guards.py:334-338`). The reader query text is duplicated in `tests/test_engine_reader.py:83` and changes with `e.isolatedFrom`. `lift_text` (`packrt/lift.py`) takes the `names` closure and treats its return as a set (`if not found`, `found = doubt`); carrying isolation to the leaf site needs a change there too, which §4.1 does not list.
- `eval/superset_dev.py`: its committed `-tool` pins are already stale on nine files (including the three tool files themselves) and nothing gates on them; `cpg/ccg/embedded.py` is a pinned file and will join them. No action; not a blocker.
- Snapshot id: `ASSEMBLY_CODE` (`ccg/assemble/snapshot.py`) includes `embedded.py`, `assemble/**`, `packrt/**`, so a rebuild gets a new `snapshotId` with `GRAPH_MODEL_VERSION` unchanged; keeping 1.1 is consistent with the plan's reasoning. The loader copes with a list value (`SET e = r.p`, `loader.py:edge_statement`); I did not run it against FalkorDB.

### F7 (minor): recall risk and the alternatives rule

- Key-item recall: Stage 2a showed no key item is `confirmed` through a join chain. A key item listed `possible` through a join chain only (not checked there) would be lost silently by a drop. The replay of F1 should list, per key item, its best and second chains with the rule on and off, so 90/90 is known before the rebuild, not discovered after it.
- §3.1 "alternatives" paragraph: "at least one alternative holds both names and every alternative that holds both isolates them" and "a pair whose names sit in different alternatives stays linked" disagree when one alternative holds both and others hold one name each. Pick the second (more linked) and fixture it.

## What is solid

- The isolation semantics for the three shapes the plan accepts (order, `OPTIONAL MATCH` whose newly bound variables never reach the write and whose multiplicity a keyed collapse removes, untainted aggregation keys) are right, and `MATCH (a:A) CREATE (:B)` correctly stays linked. I traced statements 4590 and 592 by hand: Thread/User/HAS_THREAD writes consume `ch`, `u` and parameters only; in 592 the `FOREACH (seed IN seeds | CREATE ... EMITTED ...)` header is tainted but the enclosing `FOREACH (_ IN CASE WHEN ok ...)` is not, so the nested-header scoping is the right grain. `MERGE`, `SET`, parameters, `;`, `UNION` and `CALL {}` are handled safely (conservative or whole-unit linked).
- Dropping rather than keeping a `possible` row is the right call for the census and for honesty about a proved isolation.
- Additive edge property, no `NORMALIZER_VERSION` or bundle change, the 1.5 pin kept as a record, and an absent property meaning "linked" make rollback trivial.
- The plan states its own caveats (labels known to the author, concentration on one statement, no tuning) plainly.

## Open questions

1. (stakeholder) Does the census limit of 4 apply unchanged to the held-out run? If yes, a rule that helps three dev statements should be weighed against the chance it helps none there.
2. (architect) After F1: is a walk replay over offline-assembled rows feasible for the pre-flight, and if 4590 stays listed through the doubt route, is the plan still worth building for 592 and 1449 alone (about 4.19)?
3. (teco) Does a held-out preregistration record exist, and at which commit (F6)?

### Proposed REVIEW.md lines

Target: root `REVIEW.md`, heading "Always check" (source: F1 and F5 of this review).

- A plan that removes listed items by dropping a walk move is checked by walking the world with and without the move, item by item, including the other routes to the same item (the doubt roots, a second read at the site). A projection that counts items whose *best* chain is the dropped one is a bound, not proof.

## Pass 2 (2026-12-18): the uncommitted, unwired isolation scanner

Scope: `git diff -- cpg/ccg/embedded.py` (append of `isolations`, `isolations_across`, `import sys`), `cpg/eval/tools/isolation_preflight.py`, `cpg/tests/test_embedded_isolation.py`, `cpg/tests/test_isolation_preflight.py`, the README clause. Not reviewed: the dry-run statistics. CPG: considered, not relevant — the question is a static diff of one module plus offline execution.
Verdict: **needs changes** (one blocker: a false isolation, F8).

Prior findings: the plan-level findings F1-F7 are not re-judged here; the scanner is the A8 closure's retained capability, not the walk 1.6 they gated.

### F8 (blocker): a literal `SKIP`/`LIMIT` on rows still multiplied by the read is called isolated

`_iso_with` (`cpg/ccg/embedded.py` ~1125-1165) marks a selection broken only when `rec.select_uses & reach` (the limit expression names a tainted variable). A `WITH ... LIMIT 5` before the collapse keeps `many = True` but selects by row count, and the row count is the read's multiplicity. Run offline:

- `MATCH (u:U) OPTIONAL MATCH (u)-[:X]->(a:A) WITH u, a LIMIT 5 WITH u, collect(a) AS xs CREATE (:B {k:u.k})` returns `{(label:A,label:B),(rel:X,label:B)}` (isolated). Same for `SKIP 1`.
- It is wrong: if the first `u` has five `A` neighbours, the limit is spent on it and the second `u` never reaches the `CREATE`. Which `B` rows are written depends on the `A` data.
- `LIMIT` after the collapse, `WITH DISTINCT u LIMIT 3` and `ORDER BY ... LIMIT` over tainted keys came out right (isolated, isolated, linked).
- Fix: in `_iso_with`, a `SKIP`/`LIMIT` (any, literal or not) while `many` is true and the WITH does not collapse first sets `broken`. Add the two texts above as `linked` tests, and run a coverage probe: for each of `WITH`/`RETURN` x `{no collapse, collapse by untainted key, DISTINCT}` x `{SKIP, LIMIT, ORDER BY..LIMIT, WHERE}` x `{literal, tainted, untainted expression}`, assert the verdict by the rule "a row-selecting modifier while `many`, or naming a tainted value, is linked", so the next shape is generated, not listed.

### F9 (minor): the mandatory-`MATCH` break is untested

Mutating `_iso_sweep`'s `if used and not rec.optional: broken = True` to a no-op leaves all 119 tests green (copy of `embedded.py`, scratch directory). I could not construct a text where it changes the verdict (`... WITH u, collect(a) AS xs MATCH (z:Z {id: size(xs)}) CREATE ...` is linked either way), so it is shielded or dead; add a test that needs it, or drop it. The other two mutants (drop `select_uses & reach`; drop the `language != "cypher"` guard) are killed (4 and 1 failures).

### F10 (major, process): committing `embedded.py` changes the `snapshotId` of any later build

`ccg/embedded.py` is in `ASSEMBLY_CODE` (`ccg/assemble/snapshot.py:30-32`), hashed by `code_hash` (called at `ccg/assemble/rows.py:573`), so a rebuild after this commit gets a new `snapshotId` with `GRAPH_MODEL_VERSION` unchanged. `data_score.require_dev_result` (`eval/tools/data_score.py:216-221`) refuses a held-out run whose `snapshotId` differs from the dev report's. So the held-out run must read the already-built dev store (still up, no persistence), never a rebuild. State that in the plan/closure text; the `FINGERPRINT_PATHS` (line 190) do not include `embedded.py`, so the fingerprint itself is unchanged by this file except through `HEAD`/`cleanTree`, which any commit moves (as the Pass 1 finding on fingerprints already says).

### Answers to the four questions

1. **Unwired: yes, with the F10 caveat.** `git diff` of `embedded.py` is a pure append plus `import sys` (stdlib, no side effect; `sys._getframe` only runs on a failed check). Nothing references `isolations`, `isolations_across` or `isolation_preflight` outside the new tests (grep over `*.py`, `*.yaml`, `*.toml`). `parse` and the `_Cypher` reader are untouched (`test_isolations_never_changes_what_parse_returns` passes). The scanner subclasses `_Cypher` as `_Located`, which does not alter the base class. Engine files, `FINGERPRINT_PATHS`, the bundle and normalizer versions are not touched; the only identity input that moves is `ASSEMBLY_CODE` (F10).
2. **Fail-closed: one hole (F8).** 50 adversarial texts run offline. Linked or `None` as they must be: `MERGE ... ON CREATE SET` reading `a`; `UNWIND` of a collected list; `WITH DISTINCT a`; `OPTIONAL MATCH` feeding `SET` or a `WHERE`; `CALL {}` and `CALL proc` (`None`); `FOREACH` over the collection; f-string holes (`None`); rename/shadow of `a`; keyless counts; tainted `WHERE` before the collapse; two optionals. Isolated and right: collapse by an untainted key, `DISTINCT u`, trailing `//` and `/* */` comments, `UNION` branches, `;` statements, `DETACH DELETE u`. Only F8 produced a false isolation.
3. **Tests:** `280 passed` in one pytest process (isolation 119, preflight, `test_embedded`). Two of three mutations killed (F9).
4. **Docs:** the README clause is true (the preflight applies the scanner to a commit's join sites and counts texts read; tests named; the scanner is not wired). Not verified: the preflight's site-to-text recovery against a real commit (needs the held-out-adjacent labels I was told not to read).

### Proposed REVIEW.md lines

Target: root `REVIEW.md`, "Always check": a scanner that proves independence is checked over the product of the axes it reasons about (here: modifier x collapse x tainted/untainted x literal), because a hand-written shape list misses the row-selecting modifier whose argument names nothing.
