# Spec check: the `mrr` margin sign and the verdict across pack versions

> **Status:** active · **Owner:** `analyst` · **Tracks:** GAL-I01-D0012, GAL-I01-D0014

## Scope and verdict

The uncommitted edits to `model-bench/docs/DESIGN.md` against the shipped code of `4ac52913`
(D0012) and `0e8d4247` (D0014), baseline `e6fce613`, unchanged lines of the touched sections
included, and the backlog edits in `model-bench/docs/BACKLOG.md`.

**Verdict: needs changes** — no blocker. One major (M-1: two new sentences are false for
decision-point packs), with a two-clause fix.

CPG: considered, not relevant — no `cpg_model-bench` graph was used; the report paths were read directly.

Checks run, on a scratch copy: `tests/test_report.py` and `tests/test_stats.py`, 539 passed; the
content, version and disagreement tests of `test_decision_bar*.py`, 11 passed. The full suite was
**not** run: the scratch volume's disk quota was exhausted (the errors of the wider runs were
`EDQUOT`). Probes: `compare_report` / `rank_report` on the test fixtures, and `compare` / `rank`
on a copy of the stored results with `--out` in the scratch folder.

## Findings

### M-1 (major): "different content hashes are verdicted alike" is false for a decision-point `compare`

Verified: code read and the content tests run. New text says, without a scope:

- §8.2: "two runs of one version with different hashes are paired and verdicted as runs with one
  hash are", in a paragraph about all of `compare`.
- §5.1: "Within one `packVersion` it is still verdicted (§8.2)".

On a decision-point pack the hash does decide: any difference among the incumbent's, every
replicate's and the loaded pack's hashes makes every bar `not assessable`, and nothing is paired
with the incumbent (`report.py`, `_pack_content_reason`, `_render_replicate`). §9.4 says so, so
the spec now contradicts itself.

Fix: add to §8.2 "A decision-point bar is the exception (§9.4)." and end the §5.1 sentence with
"…it is still verdicted (§8.2), except by a decision-point bar (§9.4)."

### m-1 (minor): §9.3 promises a row that a refused family does not print

Verified by running. A mixed family with one comparable and one 0.9.0 candidate prints no table:
only the refusal, the comparable tally and the note on the 0.9.0 run. "Every other candidate's
row reads `no verdict — different pack version`" holds only for a verdicted family.

Fix: "In a verdicted family every other candidate's row reads …; in every case a note names both
versions and, where the family was corrected, …".

### m-2 (minor): §8.4's new sentence repeats §8.2 and reads against the `rank` table

§8.2 (unchanged) already says that a sentence naming no winner gives first arm minus second. §8.4
says "otherwise the signed difference and the interval are first arm minus second", without
"sentence". The `rank --reference` continuous table prints the opposite, candidate (second arm)
minus reference: probed, reference 0.5 and candidate 0.9 print `+0.400`. §9.3 states that sign
nowhere (older omission).

Fix: in §8.4 write "a sentence that names no winner is as in §8.2"; add to §9.3 "In the family
tables a positive difference reads as the candidate better."

### m-3 (minor): the delivered items are still open in the backlog

`GAL-I01-D0012` and `GAL-I01-D0014` still stand in `BACKLOG.md` as proposed, with "Remains:"
texts that are now false (the owner decided; both shipped). Remove them when the `HISTORY.md`
entry is written.

### m-4 (minor): `GAL-I01-D0015` item 3 is half wrong

Verified by running. The shipped `embedder` pack has one continuous verdict metric, so no
resolving-power sentence is printed. A current `compare` prints "paired querys" and "of N
querys"; "effective querys" appears only in the older stored reports
`reports/embedder-graphrag-retrieval-rank-20260920-01.md` to `-05.md`. The plural code would
still print it for a binary query metric.

Fix: "print 'querys' (`paired querys`): the plural is the unit kind plus 's'."

### N-1 (nit)

- `GAL-I01-D0015` item 2 lists two places; a `compare` of one version with a mixed family also
  prints "the paired difference below" with no difference (probed; a mis-authored pack only).
- `GAL-I02-K0108` item 1 ("still get a full paired verdict") needs M-1's exception.
- `.work-items/registry.jsonl` keeps K0108's old title, not the new heading.
- §9.3 (unchanged): "The title … [is that] of `compare`"; `rank` prints `# Ranked comparison`.

## Backlog claims that hold

- K0108: both items are true of the code, apart from the exception above.
- K0111: probed, reference 40/40 and candidate 34/40 go from "distinguishable" (0.0500) to "not
  distinguishable" (0.0250) when one 0.9.0 run is added. Each pack's stored runs are of one
  version (checked over `results/runs/`).
- D0015 item 1: probed, on the fixtures and on the stored `chat-responder` runs (0.1.0, reported
  as "conditional on … @0.2.0").

## What is solid in the spec edit

Checked and matching the code: the first two non-excluded arms and the version condition (§2.3);
`rank` taking the newest run of any version (§2.4); the family's `k` and the p = 1 rank (§8.3);
the no-verdict `## Verdicts` section (§9.1); the hash banner's wording and the current-version
name in the resolving-power sentence (§9.2); the withheld resolving-power line, the kind
resolution and the all-other-versions section (§9.3); the replicate disagreement line (§9.4). The
FR-7 departure matches the requirement's text. No change history, no renumbering.

## Pass 2

The writer's fixes to `DESIGN.md` and `BACKLOG.md`, read against the same code (static re-read;
no code changed, no tests rerun).

**Verdict: approve with suggestions.**

| Finding | Disposition |
|---|---|
| M-1 | Fixed: §5.1 and §8.2 name the decision-point exception (§9.4). |
| m-1 | Fixed: §9.3 limits the row to a verdicted family and says when the note is printed. |
| m-2 | Fixed: §8.4 points to §8.2; §9.3 states the family tables' sign, which matches `_polarity_corrected`. |
| m-3 | Not fixed: `GAL-I01-D0012` and `GAL-I01-D0014` are still in `BACKLOG.md`. Remove them with the `HISTORY.md` entry. |
| m-4 | Fixed: item 3 names "querys" only. |
| N-1 | D0015 item 2, K0108 item 1 and the `rank` title fixed. K0108's registry title is unchanged (take or leave). |

### m-5 (minor, new): §9.3 says the `rank` version banner always says the ranking is rendered

Traced in `report.py`, `_version_banner`: the "rendered anyway" clause is printed only when the
runs span versions. When all runs share one older version the banner does not say it, which is
today's `chat-responder` report (stored runs 0.1.0, pack 0.2.0).

Fix: "…the version banner is that of `compare` (§9.2); when the runs span versions it says that
the ranking is rendered anyway."
