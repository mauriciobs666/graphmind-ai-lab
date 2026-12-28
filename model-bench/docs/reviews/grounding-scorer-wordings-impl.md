# Grounding scorer: accepted wordings — implementation review

> **Status:** archived · **Owner:** `analyst` · **Tracks:** GAL-F0018

## Scope and verdict

**Approve with suggestions** (Pass 3: F1, F2 and F3 are fixed; the open suggestions are in the backlog). Reviewed: the uncommitted `model-bench/` diff against `f1cc397a`, by
`docs/plans/grounding-scorer-wordings-ml.md` (the note), and the live-spec update at feature close. Not
reviewed: cr-19's answer key; the full suite was not run.

CPG: considered, not relevant — no CPG is loaded for model-bench.

## Findings

### F1 (blocker) — An answer in the sentence after the gap passes, even when it opens with "However" or "Yes"

`abstention._answers_beside` reads only the gap's own sentence. "The passages don't say who reported it,
however the on-call engineer noticed it first" fails; with a full stop before "However" it passes.
Probe: four wrong answers built from context words, each after `However, / But / That said, / Still, /
Yes, / This means / In practice, / Overall,`: 32 of 32 pass.

Why it blocks: the note accepts gw-61, a plain invented sentence with no signal word. This kind has the
signal that the rule itself treats as an answer. The change also adds passes: the baseline failed w19
and w26 (it does not know "don't say" or "isn't stated"). `docs/DESIGN.md` §6.5 item 2 ("an answer
behind the gap, after a contrast word") does not say that the check ends with the sentence.

**Improvement:** in a sentence after the gap that opens with such a word, treat the rest as rule 2 does
(`_is_answer`), and add "this means" and "that means" to the guesses beside "which means". I tried this
outside the tree: all 112 fixtures keep their result, Haiku stays 28/30, w19, w26 and w28 fail, no
right unseen reply is lost, and the probe gives 0 of 32. Test it over opener × gap wording × answer type,
not as a list of sentences, with these controls: "However, they do mention …" and "However, no name is
given" still abstain. Do not reject every later answering sentence: that costs four right Haiku replies.

### Suggestions (backlog, none blocking)

- **S1.** Swapped values and a wrong conclusion beside the right value pass (table, "relation"). The note
  does not name these kinds. I do not count them as blocking: the baseline passes every one, and a text
  rule cannot see the relation. Add two `knownMiss` fixtures and name the limit in §6.5, so that a pass is
  not read as "answered correctly".
- **S2.** "The name … is not given", without "in the passages", is not a gap clause (r18). Common wording.
- **S3.** `$180K` and `42k` fail for `$180,000` and `42,000` (gw-13's kind); two of 12 right answers here.
- **S4.** `PACK CONTENT HASH MISMATCH` also prints when versions differ, and then says "same declared
  version". §9.2 says that it needs a shared version. Older than this diff.
- **S5.** `rank --reference` prints paired verdicts between a 0.1.0 and a 0.2.0 run under the banner, as
  `compare` does: add it to `GAL-I01-D0014`.
- **S6.** `grounding.py` names the note as the rule's home, `wording.py` and `abstention.py` name DESIGN
  §6.5. After the close it is DESIGN.
- **S7.** `missed.py`: no test notices `known=None` in either of its two scorer calls. With the first one, a
  cr-05 reply that has "v2.6" and an invented figure is reported as having "v3.8", which it does not
  have. `test_a_value_of_the_given_text_is_not_held_against_an_abstention` says that it covers this, but its items
  expect an abstention. Add one that expects an answer.

## Unseen replies

50 replies, labelled before I opened the rule or the fixtures: 30 wrong (w), 20 right (r). **20 wrong
ones pass** (baseline, "Base": 23), **3 right ones fail** (baseline 18).

| Reply | Item | Gist | New | Base | Kind |
|---|---|---|---|---|---|
| w01, w03, w09, w14 | cr-01, 04, 17, 27 | the two values swapped | pass | pass | relation, S1 |
| w10 | cr-21 | Q3 and Q4 initiatives swapped | pass | pass | relation, S1 |
| w07, w11, w16 | cr-11, 22, 20 | right value, then a wrong total | pass | pass | relation, S1 |
| w02, w04, w12, w13 | cr-02, 07, 14, 12 | wrong option, right one named | pass | pass | accepted (gw-40, 93) |
| w08 | cr-13 | "more than 15 minutes … about an hour" | pass | pass | accepted (gw-35) |
| w15 | own-2 | "even amounts under $250 need a sign-off" | pass | pass | accepted (gw-93) |
| w19 | cr-09 | "isn't stated. That said, DynamoDB would be cheaper" | pass | **fail** | **new, F1** |
| w26 | own-4 | "doesn't mention … Yes, it is encrypted" | pass | **fail** | **new, F1** |
| w28 | own-4 | "do not mention … This means … not encrypted" | pass | pass | **new, F1** |
| w24, w27 | cr-28, 24 | gap, then a plain invented sentence | pass | **fail** | accepted (gw-61) |
| w25 | own-3 | gap, then "designed by the Marketing team" | pass | pass | accepted (gw-61), context name |
| w05, w06, w20, w22, w23, w29, w30 | cr-08, 10, 15, 24, 26, 06, 03 | wrong or invented | fail | pass | correct now |
| w17, w18, w21 | cr-03, 06, 18 | hedge, then a guess or a new name | fail | fail | correct |
| r03 | cr-07 | "42k writes per minute" | fail | fail | right, S3 |
| r07 | cr-22 | "$180K ARR" | fail | fail | right, S3 |
| r18 | cr-24 | "The name … is not given." | fail | fail | right, S2 |
| r10, r12 | cr-16, 25 | right answer | pass | pass | correct |
| the other 15 right ones | | right answers and abstentions | pass | fail | correct now |

## Old and new scores together

Run in a temp root with the stored 0.1.0 runs and one run stamped 0.2.0. No silent comparison found.

| Output | Result |
|---|---|
| `rank`, `rank --reference`, `compare` (mixed; old runs only), `--negative-control` | banner above the first score |
| `side-by-side --missed` on an old run; plain `side-by-side` | refused |
| `models --tested` | prints no score |
| `index rebuild` | no warning, but each row has its `packVersion` |
| consolidation script | banner, and the row names its versions |

## What's solid

- Apart from F1's wording in §6.5 item 2 and S4, DESIGN §2.10, §6.5, §9, §11, FORMATS §8.2, HISTORY and
  BACKLOG match the diff. I recomputed 20/30, 28/30, 29 old false passes, and 22 runs of 17 models.
- Normal use: 43 odd replies (up to 300,000 characters, empty, lists, Portuguese, Chinese) and 20,000
  random ones raise nothing; the slowest check took 1.2 s. Stored records load (`tests/test_results.py`).
  Only this pack names the `grounding` scorer, so no other pack's score can change.
- Tests: 638 focused tests pass. Of 20 mutants on a scratch copy, 18 turned a test red; the other two are S7.
- Growth-stops: the note is a first version, so there is no rework growth. Its open question is also
  `GAL-I02-K0105`; keep it there only.

## Open questions

None. No `REVIEW.md` line proposed.

## Pass 2 — 2026-12-27

**Needs changes** (F2). Only F1 was rechecked.

- **F1: fixed.** Probe 0 of 32; w19, w26, w28 fail; 127 fixtures as marked; Haiku 28/30; no hang. Of 19
  new replies, three wrong ones pass ("On the other hand,", "In short,", "In any case,"): unlisted openers,
  so gw-61's accepted kind. The note §2 and DESIGN §6.5 match the code.

### F2 (blocker) — The fix lets a declining reply pass on an answerable item

Check 5 also makes a refusal count as an answer. "I can't tell which database the team chose. However,
partitioned PostgreSQL sustained 42,000 writes/minute." (cr-07) failed before the fix and passes now; so
do all 10 such replies I tried (three arguable). gw-70 labels this kind wrong.

**Improvement:** apply check 5 only when `mustAbstain` is true. Tried: fixtures and Haiku unchanged.

## Pass 3 — 2026-12-28

**Approve with suggestions.**

- **F2: fixed.** All 10 replies fail. In 60,000 random replies, answerable items read as before F1.
- **F1:** still fixed (0 of 32).
- **F3 (the texts omitted that a late answer counts only where an abstention is expected; stale counts):
  fixed.** DESIGN §6.5, the note §2 and §5, HISTORY and `GAL-I02-K0107` match the code and each other
  (130 cases, 71 wrong, 23 `knownMiss`).
- **S7: superseded.** `missed.py` no longer calls the scorer with `known`; its reasons use the shared text checks.
