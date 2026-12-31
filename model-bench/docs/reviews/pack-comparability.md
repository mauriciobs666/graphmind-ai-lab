# Review: comparisons across pack content and versions

> **Status:** active · **Owner:** `analyst` · **Tracks:** GAL-I02-K0108, GAL-I02-K0111

## Scope and verdict

Reviewed: the uncommitted `git diff 1ec8b55b -- model-bench` (`modelbench/report.py`,
`scripts/consolidate_sweep_reports.py`, three test files), against the owner's three approved
answers in `model-bench/docs/plans/pack-comparability-coordination.md`, both `REVIEW.md` files,
`docs/plans/small-model-benchmarking-ml.md`, `model-bench/docs/plans/rank-continuous-reference-ml.md`
and FR-7/FR-8 of `model-bench/docs/requirements/small-model-catalog-sweep.md`. `DESIGN.md` and
`FORMATS.md` are out of scope (updated later).

**Verdict: needs changes.** One major: `compare` still pairs two replicates that ran on different
pack content (M-1). `compare`'s verdict section, `rank`'s reference family and its `k` behave as
approved.

CPG: considered, not relevant — one module and one script, traced by grep and reading.

Checks run:

- Full suite in `model-bench/`: 5188 passed, 5 deselected, 2 xfailed.
- 22 mutants on a copy, against the report, consolidator, hosted-report and CLI tests: 17 killed,
  5 survived (m-3, n-1).
- All 27 stored `reports/*rank*.md` (35 markers) parse to the same fields with the old and new
  consolidator; the consolidated document of the latest report of each pack is identical.
- `rank_report` over the stored runs: the latest run per model is of one content hash per pack, so
  no current pack loses a verdict or shrinks its family.

## Findings

### Major

**M-1. Replicates on different pack content are still compared item by item** (verified, run).
`modelbench/report.py`, `_render_candidate_arm`, "Across the replicates": the gate is still
`_same_pack_version(counted[0][1], other[1])`, the only paired computation not moved to
`_comparable`. With replicate 2 run on edited inputs and the same declared version, the report has
every bar `not assessable (arms ran on different pack content…)` and, below them,
`replicate 2 vs replicate 1: final answer differs on 1/201 [0.001, 0.028], decidedBy on 0/201`.
That is a paired statement, with an interval, between two runs the owner ruled not comparable ("no
verdict, to match what you chose for different versions"; two versions print `not compared`). Both
bar kinds share this loop.

Fix: gate on `_comparable`, and word the refusal by `_not_comparable_in`, naming the two content
prefixes for the content case. Changing the condition alone passes both decision-bar files (93
passed) while it would print "different pack versions (X and X)", so add a test beside
`test_replicates_of_two_pack_versions_are_not_compared_item_by_item` that edits the inputs and
asserts the whole line, with a later replicate on the first one's content still compared.

### Minor

**m-1. A table with two contents still names a top model, and the consolidator shows it without a
warning** (verified, run). Two runs of one version, `good` 30/40 and `stale` 40/40 on other
content: one table, `<!-- rank-report: … top=stale … -->`, and the consolidated index lists
`stale` as the pack's top. The consolidator reads only `PACK VERSION MISMATCH`, never
`PACK CONTENT HASH MISMATCH`. This predates the change and the owner's third answer covers versions
only, but the change now calls these runs different tests. Suggested: have the consolidator carry
the content banner into the index (a warning on the row). Splitting or unmarking the table is an
owner question (Q-1).

**m-2. One run on other content removes the whole table's resolving-power lines. This goes beyond
the approval** (verified: code and tests). `_render_rank_tables` prints
`_NO_POWER_ACROSS_CONTENTS` for a table of the current version when any run differs in content;
before, it printed the lines. None of the three answers asks for this. FR-7 requires the sentence,
recomputed for the model count in the report. The withheld lines include the pack's published
single-comparison line, which depends on no other run. Ask the owner (Q-2). One option that
follows the second answer: count the runs on the loaded pack's content, and print the published
line always.

**m-3. Four behaviours have no test that can fail** (verified, surviving mutants).

- `rank_report`: filtering the reference-kind resolution by `_same_pack_version` instead of
  comparability survives. Plant a candidate on other content whose family metric has the other
  kind; the family must not be refused.
- Consolidator: dropping `span pack versions|` from `_MISMATCH_RE` survives. This guard was lost
  when `test_a_report_that_itself_spans_versions_passes_its_warning_on` was replaced. That branch
  now serves only reports stored before this change, whose markers have no `version=`; test one
  from a literal old-format fixture, since `rank_report` no longer writes that shape.
- `_render_rank_tables`: removing the current-version-first sort survives, because every split
  fixture has the current version as the newest. Add one run of a version above the pack's.
- `parse_markers`: removing the sort by position survives. Plant a `no-top` line before a marker
  (guard-judge, first metric without a current run) and assert row order.

The other replaced tests keep their guards: the old "two content hashes keep the verdict" test is
correctly inverted, and the split-version assertions cover the old "states nothing about one item
set" ones per table. The `conftest.py` change is right: it gives deterministic and model fixtures
one content hash, as the stored embedder records have (`1fbc53f9` for both), and the
content-mismatch tests plant their own hashes.

### Nit

- **n-1.** `_content_banner` compares 8-character prefixes where the old code compared full hashes,
  and its per-version prefix for two mixed versions is untested (surviving mutant).
- **n-2.** The comment above `paired_below` says a table of comparable runs keeps `compare`'s note
  without a reference; in a split report it does not (`not split and comparable`).

## Statistics

- The family loses exactly the candidates that differ from the reference in version or content. A
  comparable candidate with no paired data still counts (tested). Nothing further shrinks `k`, and
  the note under each table states it.
- Shrinking `k` is less conservative. `rank-continuous-reference-ml.md` §3.2 and
  `small-model-benchmarking-ml.md` fix `k` before results exist, to stop an outcome-dependent
  choice. This exclusion depends on the run's fingerprint, not its scores, and FR-8 compares models
  on the pack. It is what the owner approved.
- One consequence to know: `rank` takes each model's latest run. A newer run on other content
  therefore removes that model from the family, and loosens the others, even where an older
  comparable run is stored. The selection rule predates this change.
- The design note's formula `k = len(family) * len(candidates)` now means comparable candidates.
  The close should say so in the live spec.

## What is solid

- One predicate, `_comparable`, drives `compare`'s verdicts, the family table rows, the Holm
  ladder, the continuous `k`, the kind tallies and the paired-difference note; the mutants on these
  are killed, except the one in m-3.
- Split tables: only the current version is marked, `rank-report-no-top` covers a split with no
  current run, and the hypothetical family sentence counts the current table's models.
- The new `version=` field is optional in the parser.

## Open questions

- **Q-1.** Should a table that mixes content within one version still name a top model?
- **Q-2.** With mixed content, should the resolving-power lines be withheld, or computed over the
  comparable runs (m-2)?
- **Q-3.** When every ranked run is of one older version, `rank` marks its top and prints the
  resolving-power sentence; with two older versions it reports no top. The stored
  `chat-responder-grounded-answers` runs (0.1.0, pack 0.2.0) take the first path today, and the
  consolidator shows their top with a version warning. This predates the change. Is that wanted
  beside "list older versions separately"?

No new `REVIEW.md` line is proposed: M-1 is the class that `model-bench/REVIEW.md` already covers
(guards on `runs` must reach `replicates`).

## Pass 2

**Verdict: approve with suggestions** (2026-12-31). M-1 is fixed, and no new blocker or major.

Checked by running: full suite 5193 passed, 5 deselected, 2 xfailed; 10 mutants on a copy without
`.venv`, 9 killed; a two-content probe (m-4).

| Finding | Outcome |
|---|---|
| M-1 | Fixed. `_render_candidate_arm` gates on `_comparable` and names version or content. Reverting the gate, forcing the version wording and repeating one content prefix each turn the new test red. |
| m-1, Q-1 | Not changed. Open for the owner. |
| m-2, Q-2 | Fixed by the coordinator's call, not an owner answer: a mixed-content current table keeps the pack's single-comparison line and withholds only the sentence recomputed for its model count. Dropping the line or printing the sentence turns a test red. See m-4. |
| m-3 | Fixed. All four survivors are now killed. |
| n-1 | Not changed. |
| n-2 | Fixed: the comment matches the code. |
| Q-3 | Open. |

**m-4 (minor, verified, run). The retained line can describe the other content's item count.**
`_rank_resolving_power_lines` takes `n_units = max(ns)` over every run in the table. With 40 items
on one content and 80 on another, the retained line reads `resolves differences of >=9.8 pp with
80% power at n=80 effective items`, the more favourable of the two. Pass 1 said this line "depends
on no other run"; that was wrong, it takes its item count from the runs. The case needs a content
edit that changes the item count without a version change, and the hash banner and the notice are
printed with it. Suggested: take `n_units` from the runs on the loaded pack's content
(`PackRef.contentHash`, which `rank` from the CLI leaves `None` today), or, simpler, withhold the
line when the runs' counts differ. Settle it with Q-2.

**n-3.** No test fails if an older version's table also prints the single-comparison line
(surviving mutant). Assert its absence in
`test_rank_says_why_an_older_table_of_two_runs_has_no_resolving_power_sentence`.
