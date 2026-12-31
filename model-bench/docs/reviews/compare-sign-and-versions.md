# Review: the `mrr` margin sign and the verdict across pack versions

> **Status:** active · **Owner:** `analyst` · **Tracks:** GAL-I01-D0012, GAL-I01-D0014

## Scope and verdict

Uncommitted change under `model-bench/` against `e6fce613` (`report.py`, `stats.py`, four test
files). `DESIGN.md` is left to the feature close, as briefed.

| Item | Verdict |
|---|---|
| GAL-I01-D0012 (negative margin) | **approve** |
| GAL-I01-D0014 (no verdict across versions) | **needs changes** (one major, in `rank`) |

CPG: considered, not relevant — no `cpg_model-bench` graph is loaded; the paths were read directly.

Checks run: the full default suite on the tree, 5146 passed, 5 deselected, 2 xfailed; `ruff check .`
clean. 17 mutants on a copy, 16 killed (N-1 is the survivor). All probes and mutants ran on a
scratch copy; the tree was not changed.

`compare` is clean: with a cross-version pair `## Verdicts` returns before the paired tests, family
block, headline, exploratory list and overlap footnote (`report.py`, the `other_versions` return;
read, and the pinned-section tests pass). Decision-point reports: a real version bump changes the
content hash (`packs.content_hash` covers `pack.json`), so every bar is already "not assessable",
and the one remaining item-by-item statement, the replicate disagreement line, is now guarded.
In `rank --reference` no difference, interval, p-value or tally of a cross-version pair is printed
(binary, continuous, mixed refused). What is left in `rank` is below.

## Findings

### M-1 (major, D0014): `rank --reference` still prints the sentence the item calls wrong, above its own "No verdict"

Verified by running. `report.py:2181` calls `_rank_resolving_power_lines` over **all** ranked runs,
whatever their version. With a reference of 1.0.0 (40 items) and one candidate of 0.9.0 (80 items)
the report prints:

- "Inference is conditional on the 80 items in nlq-structured-query@1.0.0". The count is the older
  run's (`n_units = max(ns)`, `report.py:2017`) and the version is the current one. D0014's body
  names this sentence as the wrong one.
- "If this pack's optional reference-anchored family (FR-8) were run — any one of the 2 models ...
  the other 1 compared against it", directly above "**No verdict: different pack versions**".
- The table footnote (`report.py:1883`, `_DESCRIPTIVE_NOTE`): "The comparison is the paired
  difference below". No difference follows. The change fixed exactly this in `compare` with
  `_NO_COMPARISON_NOTE` but not here. (Without `--reference` the footnote was already false before
  this change.)

Suggested fix: when the ranked runs span more than one `packVersion`, skip the call at
`report.py:2181` and use `_NO_COMPARISON_NOTE` for the binary table. Tried on a copy: the three
sentences disappear and the suite passes (4966 passed, 4 skipped, those needing the sibling
checkout). No existing test would catch a wrong version of this fix, so add one that asserts the
absence of "conditional on", "were run" and "paired difference below" on a mixed-version `rank`,
and their presence on a single-version one. Dropping the power lines also when some candidates are
comparable is a choice; restricting them to the comparable runs would make their k differ from the
family's k (see Q-1).

### m-1 (minor, D0014): a run of another version can still refuse the comparable candidates' verdicts

Verified by running. `_resolve_reference_kinds(reference_run, candidates, family)`
(`report.py:2128`) reads every candidate, other versions included. Reference and candidate of 1.0.0
with `mrr` continuous, plus a 0.9.0 run whose `mrr` is binary: the whole family is refused, the
comparable candidate gets no row, and the banner calls it "a data-integrity problem". Across pack
versions a changed metric kind is legitimate. Likelihood is low (it needs a scorer change of kind).

Suggested fix: pass only the candidates of the reference's version. Tried on a copy: the comparable
candidate is verdicted again (k=2) and the suite passes. Add that fixture as the test.

### N-1 (nit): one banner string is pinned by no test

Replacing `"each run's own numbers are rendered below."` (`report.py:927`) with other text leaves
the tests green. It is reachable only with two deterministic arms of different versions. Add that
case or leave it.

## The points asked about

- **Keeping an excluded candidate in k at p = 1:** acceptable, not a defect; see Q-1. It is
  conservative (family-wise error stays controlled), it matches the no-paired-data rule, and the
  note saying so is true. It is not forced, though: exclusion is decided by the version label before
  any outcome, so shrinking k would not be choosing the family after seeing results.
- **Banner and notes:** true as written. "get none (AC-3)" is consistent with AC-3, which asks only
  for a visible flag. "the verdict below is between `a` and `b` only" holds for three or more arms
  (the verdict pair is the first two); it says "verdict" also when the family is then refused or has
  no paired data, which the section itself explains.
- **The changed existing assertion** (`test_report.py:165`): correct. The old text ("the comparison
  below is rendered anyway and is labelled unpaired") would now be false, and the replacement names
  both arms; a mutant of that branch reddens it. The `rank` parameter is unchanged.

## What is solid

- D0012: `+{abs(diff):.3f}` with the already re-oriented interval is right; the new test covers both
  winners and checks that `diff` itself stays first-minus-second. Reverting the line reddens it. The
  binary sentence already printed `abs`.
- The two runs' versions decide, not the pack's current one and not a third arm's; pinned both ways.
- Same version with another content hash keeps its paired verdict in `compare` and `rank`, as
  briefed, and a test pins it.

## Open questions for the owner

- **Q-1. Should a stale run make the others' verdicts harder?** `rank` takes the newest run per arm
  from every version, so a model last run on an old version stays in k. Verified example: reference
  40/40, candidate 34/40, alone it is "distinguishable" (threshold 0.0500); add one run of an older
  version and the same row reads "not distinguishable" (threshold 0.0250). No stored report is
  affected today: each pack's stored runs are of a single version.
- **Q-2.** The ranked table still numbers runs of different versions 1, 2 in one order, under the
  version banner. That is not a paired verdict, and the answer given does not cover it. Should it
  stay?

## Pass 2

The uncommitted change against `4ac52913` (the D0012 commit, which holds only `stats.py` and its
test, as reviewed above). **D0014: approve with suggestions.** D0012 keeps its approval.

Run on the tree: 5156 passed, 5 deselected, 2 xfailed; `ruff check .` clean. 16 mutants on a copy,
all killed, among them `one_version` forced either way or compared with the pack's version, the
kind filter removed, emptied or compared with the pack's version, and the old survivor. The tree
was not changed.

| Finding | Disposition |
|---|---|
| M-1 | Fixed. The three statements are absent on a mixed-version `rank`, with and without `--reference`, and present for one shared version, old or current (probes rerun; tests pin both sides). |
| m-1 | Fixed. Only runs of the reference's version set the family's kinds; `kinds-all` reddens 2 tests. |
| N-1 | Fixed. Replacing the banner string now reddens a test. |

**The choice to omit both power paragraphs** (my M-1 suggestion): sound as far as it goes. Both
sentences are about one item set and one family over all the ranked models, neither exists across
versions, and computing them over the comparable runs would print a k that contradicts the "(k=N)"
note. Comparable candidates keep their difference, interval, threshold and decision; what goes is
the minimum detectable difference and the observable floor. No stored report is affected today.

### m-2 (minor, D0014): the omission is silent, and it departs from a stated requirement

Verified by running. With `ref` and `same` of 1.0.0 and one stale 0.9.0 run, `same` is verdicted,
both power paragraphs are gone for the whole ranking, and no line says so. FR-7 of
`model-bench/docs/requirements/small-model-catalog-sweep.md` asks for "the pack's resolving-power
sentence recomputed for the model count actually in that report". A reader cannot tell a sentence
withheld on purpose from one the report never had. My Pass 1 suggestion did not ask for a notice.

Suggested fix: where `rank_report` skips `_rank_resolving_power_lines` for mixed versions (and
`len(runs) >= 2`), print one line: "_No resolving-power sentence: the ranked runs are of different
pack versions._". Tried on a copy: the suite passes (4976 passed, 4 skipped there). No test pins
the line yet; add its presence on a mixed ranking and its absence on a single-version one. For a
continuous metric, which never had the sentence, the line should be left out too; my trial did not
do that. The departure from FR-7 itself belongs in the live spec at feature close.

Q-1 and Q-2 stay open. Under Q-1's current rule one stale run now costs twice: the stricter
threshold and the power sentences.
