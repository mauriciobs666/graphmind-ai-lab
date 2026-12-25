# `compare` names the right winner on error rates: implementation review

> **Status:** archived · **Owner:** `analyst` · **Tracks:** `GAL-F0023`

## Pass 1 — 2026-12-25

### Scope and verdict

**Code, tests and README: approve with suggestions.** No blocker or major, 6 minors.
**Proposed spec text (§6.1, §8.2): needs changes.** One sentence contradicts the code (S1); a corrected text is given.

Reviewed: the uncommitted `git diff f2cf04b4 -- model-bench` (`stats.py`, `report.py`, three test files, README, BACKLOG, HISTORY) and the spec text proposed in the brief. Root `REVIEW.md`, `model-bench/REVIEW.md` and `model-bench/AGENTS.md` applied. Not reviewed: the full test suite, which the coordinator runs.

CPG: considered, not relevant — no graph is loaded for `model-bench/`.

### Answers

**1. Winner and coverage: right for every shipped metric and caller.** `stats.verdict` has two callers. `compare_report` passes the polarity and prints the sentence. The `rank --reference` table does not pass it, but prints no `Verdict.text`. My own list, from the scorers and the shipped manifests:

| Lower is better | Can it reach the sentence? |
|---|---|
| `falseAdvanceRate`, `falseSuspendRate` | yes, on `guard-judge-understanding`; covered |
| the four `…ByUnderstanding` / `…ByTurns` rates | covered in code. Not reachable from the CLI today: a decision-point `compare` hands over the chat arm alone, and `rank` is refused |
| `falseAdvanceRateBoundary` | not on a shipped pack, where it is exploratory. **Not covered** if a pack declares it (m2) |
| `sideCheckFalse…` (three) | no: `validate_pack` fixes a decision-point pack's verdict metrics |
| `spurious`, `duplicateWithinTurn`, `duplicateCrossTurn`, `iterationCapHitRate` | no: they exist only as aggregates. Stored `tool-caller` items hold `cleanThroughTurnH` alone |
| latency | no: not a named metric |

The other shipped verdict metrics are higher-is-better: `groundingRate`, `layer1ExactMatchRate`, `cleanThroughTurnH`, `mrr`, `agreeWhenYes`, `agreeWhenNo`, `agree[…]`.

**2. Names, sign, interval and `b`/`c` agree.** Checked against the raw items for every sentence in the sample (question 4). "+80.0 pp" can be misread; see m1. The premise about the statistics note is half true. `small-model-benchmarking-ml.md` §3.2e does fix the shape `A is better than B on <metric>: +15.0 pp …`, and `stats.py` may follow no other source. It says nothing about a metric where lower is better. Nothing in a `compare` report says lower is better; only `side-by-side` does.

**3. The four changed tests are justified; none hides a regression.** All four use `falseAdvanceRate`, where a "correct" fixture item is an error.

- `test_two_arms_of_the_same_model…`: 40 of 40 errors against 34. The second arm is better.
- `test_an_unambiguous_comparison…`: the same counts, the same result.
- `test_the_decided_by_bullet_names_a_support_bound…`: 0 errors against 38. `cand` is better.
- `test_cli.py`: scores became error counts (20, 0 and 6). It still guards newest-run selection: a mutant that takes the oldest run turns it red.

**4. Before and after: only that sentence and its headline copy differ.** See "What I ran".

**5. The `mrr` defect is confirmed, and the winner is right there.** With the second arm ahead by 0.0625 the code prints `second is better than first on mrr: -0.062 (95% CI [+0.052, +0.073])`. On stored embedder records it appears in 12 of 24 sentence lines; the winner matched the stored means in all 24. No file in `reports/` holds such a sentence. The backlog is the right place until the owner decides, but the item is not there yet (m3).

**6.** See "Spec check".

### Findings

**m1 (minor). A reader can take "+80.0 pp" on an error rate for 80 points more errors (verified by reading the rendered report).** The new sentence is "qwen/qwen3-4b-2507 is better than qwen2.5-3b-instruct on falseSuspendRate: +80.0 pp". The winner's rate is 0.133 and the loser's 0.933. The Arms table settles it, but the report never says which direction is good. The stored report of 2026-09-13 prints the same figure with the names the other way round, so a reader comparing the two has nothing to decide by.
Suggested: print `on falseSuspendRate (lower is better): +80.0 pp` when `lower_is_better` is set. That changes the note's published string, so `data-scientist` adds the variant to §3.2e first. It also changes report text, which the owner's decision seems to allow. Not run, and not needed for this gate.

**m2 (minor, older than this change). A pack that declares `falseAdvanceRateBoundary` as a verdict metric still gets the wrong winner (verified).** `validate_pack` accepts such a pack with no problem reported. On two stored runs `compare` then named the model with 15 of 15 errors better than the one with 0 of 15. Only comments in `report.py` and `classification.py` warn of it.
Suggested: add the name to `_LOWER_IS_BETTER` now. No shipped report uses it as a verdict metric. With it added, `test_stats.py` and `test_report.py` stay green; they do not assert the new member, so extend `_ERROR_RATES` with it.

**m3 (minor). The `mrr` sign defect is recorded only in `HISTORY.md`.** History is not where open work is tracked (root `AGENTS.md`), so it will be lost.
Suggested: a `BACKLOG.md` item with its own ID, cited from the history entry. The fix is `+{abs(diff):.3f}` in place of `{diff:+.3f}` in the winner branch of `continuous_verdict`. I ran it: both directions print `+0.062`, and `test_stats.py` and `test_report.py` stay green. That also shows no test covers a continuous win by the second arm, so the fix needs one.

**m4 (minor). No test stops a higher-is-better metric from being added to `_LOWER_IS_BETTER` by mistake (verified).** Adding `cleanThroughTurnH` left the three changed test files green, as well as the other files that mention the metric. Two exceptions there were not informative: `test_hosted.py` was skipped (no gateway checkout in my copy), and one test in `test_results.py` failed because that copy had no stored records. Since this change that mistake would also reverse the winner in `compare` for the shop-assistant pack. Adding `groundingRate` or `layer1ExactMatchRate` does turn tests red.
Suggested: one test with two hand-written sets, lower and higher. It asserts that together they equal the `verdictMetrics` of all shipped packs, and that the constant matches the lower set. I ran this shape: green on the change, red on the mutant. A new pack metric then needs a stated polarity.

**m5 (minor). `lower_is_better` defaults to `False`, so a caller that forgets it gets the old defect back silently (traced).** The `rank --reference` call already omits it and builds a wrong `Verdict.text`, unused today. `DESIGN.md` §10's rule against defaults covers what shapes a decision; this shapes the published name.
Suggested: pass it in that call too, and either drop the default or say in the docstring why it is safe, as `correction_k` does.

**m6 (minor). One count in the `HISTORY.md` entry cannot be reproduced.** It says 364 `compare` reports changed over "every pair of arms in both orders". The pack has 16 newest arms (240 ordered pairs) and 19 runs (342), so 364 is more than either. I get 182 changed of 240, and 252 of 342. 364 is twice 182, so each may have been counted twice. The 127 (metric, winner, loser) triples reproduce exactly.
Suggested: write "182 of 240 ordered pairs of arms", or state what was counted.

### Spec check

Checked against the shipped diff and the surrounding code, not a plan.

| Statement | Result |
|---|---|
| §6.1: lower is better in `rank` ordering, reference-anchored verdicts and the winner `compare` names | correct. For the four per-kind rates it holds in code only (answer 1) |
| §8.2: the better arm first, by polarity | correct |
| §8.2: figure and interval are the winner's margin, positive for either polarity | correct |
| §8.2: `b` and `c` stay in arm order | correct |
| §8.2: "A sentence that names no winner prints the raw difference, first arm minus second" | **wrong, S1** |

**S1 (blocker for the spec text).** Four sentences name no winner, and only one prints the raw signed difference. I ran each:

- interval covers zero: `Observed difference -12.5 pp`, as the spec text says;
- interval excludes zero but the exact test does not: the interval only, no difference;
- not tested under Holm: neither a difference nor an interval;
- below the observable floor: the size without its sign (`the observed 30.0 pp` for a raw difference of -30.0).

**S2 (minor).** The §8.2 clause "on an undesired-event rate that is the arm with the lower rate" repeats §6.1. A fact has one home, so drop it.

**S3 (minor).** §6.1 does not say what happens to a metric outside the list, which now decides the winner (m2).

Corrected text. It adds no change history and keeps the numbering; the anchor paragraph in §8.2 exists as quoted.

> §6.1: - **Polarity.** `falseAdvanceRate`, `falseSuspendRate` and the four per-kind guard rates are undesired-event rates: lower is better in `rank` ordering, in reference-anchored verdicts and in the winner `compare` names (§8.2). Every other metric is read as higher is better, so another undesired-event rate must join this list before it becomes a verdict metric.

> §8.2: A `distinguishable` verdict's sentence names the better arm first, by the metric's polarity (§6.1). The figure and the interval beside it are the winner's margin, so the figure is positive for either polarity; `b` and `c` stay in arm order. A sentence that names no winner does not depend on polarity: a signed difference or an interval in it is first arm minus second.

If m2 is taken, §6.1 lists `falseAdvanceRateBoundary` too. The unchanged text of §6.1, §8.2, §8.4, §9.1 and §9.3 does not contradict the change. §8.2 covers the binary verdict only, so the `mrr` defect does not make it false.

### What I ran

All in a copy; nothing was run in the real tree.

- **The three changed test files:** 586 passed.
- **Before and after:** 1,884 reports from each version, over 95 stored runs of the five packs that are not decision points. That is `compare` on every ordered pair of runs, and `rank` without a reference and with each model as reference. 252 reports changed, all `compare` on `guard-judge-understanding`. In every changed line only the two names are swapped. No `rank` report changed.
- **Independent check of 956 sentence lines** (headline copies included) against the raw items: winner for all; figure, interval sign, `b` and `c` for the binary ones. No mismatch.
- **Through the CLI, both versions:** `compare` in both arm orders and `rank --reference` on the guard pack, `side-by-side` on the three decision-point packs, one decision-point `compare` and one `--negative-control`. Only the sentence differs.
- **Mutants:** 14, plus an unmutated control that passed. 13 turned red: polarity dropped, always on, limited to two names or ignored; interval, figure, `b`/`c` or the no-winner sentence flipped; the set shrunk twice and widened twice; the oldest run selected. The survivor is m4.

### What is solid

The change is small and sits where the sentence is built. `Verdict.diff` and `.ci` stay raw, which `rank --reference` relies on. The new tests write their expected values by hand, cover both directions for all six rates and check agreement with `rank`. The README change follows the owner's decision and is now true.

### When the gate is final

The gate on code, tests and README is final with this pass; m1 to m5 do not hold the commit. Before the item closes: correct S1 in the spec text, give the `mrr` defect a backlog item (m3), and correct the count (m6). If the corrected text above is used verbatim, no further pass is needed. Other wording needs a check of those two paragraphs only.

### Open question for the owner

May the sentence say "(lower is better)" on error rates (m1)? It changes local report text a little further.
