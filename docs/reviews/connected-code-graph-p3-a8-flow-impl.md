# Review: ccg P3 A8 stage 2a, the `flow-dependent` demotion (implementation)

> **Status:** archived · **Owner:** `analyst` · **Tracks:** C-1001 (P3 A8)

## Scope and verdict

Reviewed commits `b8905018` and `876e9096` (`git show` by sha) against `docs/plans/connected-code-graph-p3-a8-diagnosis.md` "Stage 2a" and the `confirmed`/`possible` wording in `docs/requirements/connected-code-graph.md`. Files: `cpg/ccg/engine/bfs.py` (`_expand`, `_JOIN_ROWS`, `definition`, `ALGORITHM_VERSIONS`), `cpg/ccg/answer.py` (`ENGINE_REASON_CODES`), `cpg/ccg/render/common.py`, and the tests. Root `REVIEW.md` was applied; there is no `cpg/REVIEW.md`.

**Verdict: approve with suggestions.** No blocker. The rule does what the diagnosis says and does it deterministically. Algorithm 1.4 stays truthfully pinned. The new reason code passes V6 and V7 end to end. Two items could make the stage-2a result misleading: F1 (the rule's scope is unmeasured outside name-anchored questions) and F2 (a rescore silently accepts old-engine answers).

CPG: considered, not relevant — the review verifies engine rules by executing `ccg.engine.bfs` and `ccg.answer` over synthetic worlds, which a Joern graph of this repository would not answer.

Checks run:
- `cd cpg && .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_engine_data_walk.py tests/test_engine_bfs_guards.py tests/test_answer.py` gave **799 passed**, in the real tree, before any mutation.
- All mutation runs and probes used a COPY under the session scratchpad. The source tree was never touched.
- In the copy I also ran `tests/test_engine_*.py` and `tests/test_render.py`. The copy fails 12 `test_engine_*` tests with no mutation applied (missing environment pieces), so the mutation comparisons were made against that baseline. **I did not run `test_engine_answer.py`, `test_engine_answer_v18.py`, `test_engine_data_answer.py`, `test_engine_flow.py` or `test_render.py` in the real tree.** Commit `876e9096` edited four of those, so their green state is unverified here.
- I did not look at the live store, the eval home, or the three files the brief excluded. Everything in this review that rests on the diagnosis's dev-run numbers is the author's figure, not mine.

## Findings

### F1 (major) The demotion is keyed to a `READS <-` arrival only, and its evidence base is name-anchored dev data

`bfs.py` `_JOIN_ROWS = {"writes_out:CallSite": "READS"}` demotes only when the walk reached the site by `READS <-`. The diagnosis's claim, "no other shape of `confirmed` at distance 2", comes from dev items anchored on data names (`label:...`). Impact questions anchored on a symbol are the product's main use, and they were not measured.

I executed these shapes (`/tmp/claude-1000/s/545725601446/scratchpad/p/probe.py`). A reader RB of name B is listed `confirmed` at distance 2 in each:

| Shape | Chain | Result |
|---|---|---|
| Site C calls changed `F` and writes B (`flow=True` and `False`) | `CALLS <-`, `WRITES ->`, `READS <-` | RB `confirmed`, d2 |
| Consumer site reached through a `Link` also writes B | `VIA <-`, `WRITES ->`, `READS <-` | RB `confirmed`, d2 |
| Reader site, then `DATA <-` to a site K that writes B (`flow=True`) | `READS <-`, `DATA <-`, `WRITES ->`, `READS <-` | RB `confirmed`, d2 |

The `DATA` row is correct: a stored flow edge does tie the read to the write. The `CALLS` and `VIA` rows stay `confirmed` only if the changed function itself executes the write, as a pass-through query wrapper does. For any other callee, a site that calls `F` and writes B joins `F` to B only through flow, which is the same weakness A8 demotes for `READS`.

Whether to extend the rule is a decision about what `confirmed` means for a call arrival. It should be made with data, not left to the dev population. I did not run the extended rule against the suite, so I do not know which assertions it would redden.

Suggested improvement:
1. Before the held-out run, measure the symbol-anchored population: confirmed precision at distance 2 through a `CALLS <-` or `VIA <-` arrival followed by `WRITES ->`.
2. If it is noisy, widen `_JOIN_ROWS` so the rule is "any arrival except `HAS_CALL ->` and `DATA <-`". That is a new walk definition and needs 1.6.
3. If it is left confirmed, pin that outcome with a test and a one-line reason (the wrapper case), so the choice is visible.

### F2 (major) A rescore accepts a run file asked under the old engine and labels it with the new fingerprint

The scorer reads the status of each listed item from the recorded answer. Nothing in `eval/tools/data_score.py` (`_load_run`, `answer_state`) or `gate.check_stamp` looks at `recipe.algorithm.version`. `_load_run` checks the schema and the key hash. `check_stamp` checks `snapshotId` and the verdict-log fields. A grep for `algorithm` in `data_score.py` returns nothing.

Consequences for the stage-2a rescore:
- Rescoring the existing run file, whose answers were produced by 1.4, would give the old figures. The report would carry the new engine fingerprint (`fingerprint(root)` is computed from the working tree, not from the run). The demotion would appear to have no effect.
- Re-asking is required. `ask` in gate mode refuses a second ask (`first_run_marker`), so the rescore has to be a dev-mode `ask`.
- With `--gate-run`, `require_dev_result` compares the whole dev-report fingerprint (engine files, `answer.py`, `front`, `clients`, HEAD, clean tree). Any dev report made before `b8905018` therefore refuses, and a new dev report on this head is needed. This is correct behaviour, but the refusal text ("the ask path, HEAD or tree state differs") will look like a harness fault.
- `snapshotId` is not affected. `ccg/assemble/snapshot.py:27` hashes `reasons.yaml`, which was not touched, and not `ccg/engine`. No rebuild is needed.

Suggested improvement: have `answer_state` return `void` with a named reason when `answer["recipe"]["algorithm"]["version"] != bfs.algorithm_version()`. Name the mutant that turns it red: a run file whose answers say `1.4` must be refused. This belongs in the eval tools' owner's queue, not in these two commits.

### F3 (minor) `mv_own` on the demoted hop is not pinned by any test

Mutant M3 sets the demoted hop's own-possible flag to `False` (the cost tie-break after possible hops, distance and length). It survives the three target files and every `tests/test_engine_*.py` file, compared against the copy's baseline failures. The diagnosis lists "mutants killed" but not this one.

I could not build a pair of arrivals that tie on possible hops, distance and length and differ only in own-possible. It may be equivalent in practice. If so, set it to `False` or say in a comment why it must be `True`; if not, pin it.

M4 (dropping `doubt and` from the condition) also survives. It is equivalent today, because only the default table holds `writes_out:CallSite`, but a candidate table that adds data rows would pick the rule up silently. Keep the guard and note why.

### F4 (minor) The gloss text is unpinned

Removing the `flow-dependent` line from `REASON_GLOSS` (M12) passes the three target files and all of `tests/test_render.py` (166 passed). `test_render.py:447` checks only that every gloss key is a known code, not that every engine code has a gloss. A new engine code can ship unglossed.

Suggested improvement: add an assertion in `test_render.py` that every `answer.ENGINE_REASON_CODES` key is in `REASON_GLOSS`, plus one rendering of a flow-dependent item. The gloss says "one query", but a call site can read and write env vars too; "one call" is accurate.

### F5 (minor) Stale text left by the version bump

- `ccg/answer.py:280`: the `check_engine_codes_disjoint` docstring still says "no engine code is minted since P1-22 retired the one entry".
- `ccg/engine/answer_build.py:44`: the docstring says the default table "is algorithm `1.3`". It was already stale at 1.4 and is now two versions behind.
- `docs/plans/connected-code-graph-p3.md` lines 153 and 236 say "Algorithm `1.4`" and "data rows (1.4)". Owner: `architect`.
- `docs/plans/connected-code-graph-answer-spec.md` §10.3 describes the engine-code exception for `function-level-continuation` only. The live spec is owed after P2, so this is a note for that update.

### F6 (nit) The code name overlaps an older phrase

`flow-dependent` already appears in `docs/plans/connected-code-graph-answer-spec2.md` §4.1 and §5 to mean the call-continuation hops that `flow-unavailable:<lang>` labels. The new code means something different: a join through one site. The gloss disambiguates, so this is a nit.

## What was checked, and the answers to the five questions

**(1) Too narrow or too broad.** The rule is narrow in the way F1 describes. It is not broad:
- A changed function reaching what its own sites write stays `confirmed` (the anchor-`J` probe, and the test `test_a_writer_reached_without_a_read_is_still_confirmed`).
- Read-modify-write of the same name stays `confirmed` at distance 1.
- Two sites of one function do not join.
- The depends-on twin cannot arise. `depends` from a reader whose writer's site also reads another name lists the writer at distance 1 and stops; the arrival state is `end`.
- With the changed function owning both a writing site and the reader site, the `HAS_CALL ->` arrival at distance 0 dominates the `READS <-` arrival. The result stays `confirmed`, and correctly so.
- A site that is both called by the anchor and reads a name it writes goes `confirmed` through the shorter `CALLS <-` arrival when a `READS <-` arrival ties on cost. This is deterministic (`aaa` and `zzz` site ids give the same result). It is correct, because a confirmed chain exists, but the status depends on which arrival the cost order keeps.
- Two joins in a row (`W` → `J` → `K` → `RC`) give `flow-dependent` on each hop, and the item reason is the first possible hop's.
- The rule does not consult the unit's flow flag. It also fires in a flag-true unit when no `DATA` edge ties the read to the write. That is a design choice and a safe one (it only demotes).
- The demotion does not stop the walk at the possible hop (`possible` is not a stop condition). The `unexplored` and mention-bound rules are unaffected, because `flow-dependent` is not in `config.MENTION_REASONS`.

**(2) Does the demotion take effect wherever status is consumed.** Yes. I built a full answer for the join world with `answer_build.build_answer` and validated it: `answerSchemaVersion` is 1.3, the version is 1.5, the item is `possible`/`flow-dependent` at distance 2, and the `WRITES` hop is `possible`/`flow-dependent`. The checks, run by executing the code:
- V6 rejects an unknown reason (`flow-dependent2`: "neither a registry nor an engine code").
- V6 rejects `flow-dependent` on a confirmed hop ("a possible code on a confirmed hop").
- The schema's `Hop.reason` and `Item.reason` are pattern-only, so there is no enumeration to extend. The `Group.reason` enum covers group reasons, not hop reasons.
- `group.candidate_site` returns `None` for any possible hop that is not `CALLS_NAME`/`resolution-unverified`, so a flow-dependent item is never folded into a candidate group.
- `through_unresolved` keys on `chain[0]` not being the anchor, so a flow-dependent item from a normal anchor stays plain. A flow-dependent hop later on a doubt-root chain keeps that chain's `runtime-built` first-hop reason.
- `Placed.sort_key` orders by `confirmed` before `possible`.
- `render.common.reason_text` and `hop_text` pick up the gloss, and `render/__init__.py` and `front/summary.py` count by status only.
- The preview and change paths (`ccg/previews.py`, `ccg/change.py`) have no status merge. A grep for `confirmed` and `possible` finds no consumer there. The multi-anchor answer is not built in this range, so there is nothing to merge against.

**(3) Pins and version comparisons.** An unfiltered `git grep` over `cpg/`, `docs/`, `skills/` and `claude/` finds these consumers:
- `bfs.algorithm_version()` is called dynamically by `front/__init__.py` and `eval/tools/gate.py`. Both follow the bump.
- The tests were updated in `876e9096` and pass.
- Executed: `definition()` minus the `flowDependent` key fingerprints to `ac6c270c095dc745bc80c0b9c870d394`, exactly the pinned 1.4 value, and `algorithm_version()` of that record returns `1.4`. So the 1.4 pin is a truthful record, not an invented value.
- No walk can emit `1.4` any more, so the pin is documentation only. Note that `eval/preregistration.jsonl` records `1.2` and `1.3` (the P1 gate), so the P1 gate-mode `observed` check was already unequal before this change.
- Not checked: whether `cpg/eval/superset_dev.py`'s pinned engine-file hashes were already stale. The record files live under `eval/results/`, and I did not open them.

**(4) Test quality.** The target files pass (799). Mutants I ran on a copy, with the result:

| Mutant | Result |
|---|---|
| M1 rule off | killed |
| M2 reason changed to `runtime-built` | killed |
| M6 hop counted `confirmed` | killed |
| M7 any arrival | killed |
| M8 engine code status `confirmed` | killed |
| M9 `flowDependent` key dropped from the definition | killed |
| M10 1.4 pin removed | killed |
| M11 rule identifier renamed | killed |
| M14 rule keyed on `CALLS` instead of `READS` | killed |
| M3 own-possible flag `False` | survived (F3) |
| M4 `doubt and` removed | survived (F3) |
| M12 gloss removed | survived (F4) |
| M13 extra `writes_out:ConfigEntry` in the join table | survived; likely equivalent, since no `READS <-` entry arrives at a `ConfigEntry` |

The expected values in the new tests are literals, not read from the constants, and they assert the full chain edge sequence and the reason. That is good.

**(5) Rescore mismatch.** See F2. Added to the earlier points: the scorer fingerprint (`data_score.FINGERPRINT_PATHS`) includes `ccg/engine` and `ccg/answer.py`, so it changes with these commits, as intended. The chain replay in `gate.replay_chain` uses only edge type, direction and ids, so the changed hop status and reason do not disturb the hit rule.

## What's solid

- The rule is small, placed at the one point where the arrival edge and the next row are both known, and only inside the doubt (default-table) path.
- The reason code is engine-minted and checked for disjointness from the registry.
- The version bump follows the repository's own protocol: the old fingerprint stays pinned and truthful, and the new one is added.
- Tests cover the join from both anchors, the two-sites case, the generic-helper case, the unchanged `Link` case, and the first-possible-reason rule.

## Open questions

1. **Noise gate.** The diagnosis's own projection (not verified by me) puts census wrong-possible per real at 4.333 against a limit of 4 after the demotion, up from 3.294. If that holds, the stage-2a rescore passes the confirmed-precision gate and fails the noise gate. Is a second change planned, or is the noise limit being reconsidered? This is for `qa-engineer` and the stakeholder, not a code defect.
2. F1: should a call or link arrival followed by a write be demoted too? If yes, that is a 1.6 walk.
