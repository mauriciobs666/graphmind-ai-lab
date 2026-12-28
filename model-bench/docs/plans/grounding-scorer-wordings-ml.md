# Grounding scorer: accepted wordings

> **Status:** archived · **Owner:** `data-scientist` · **Tracks:** GAL-F0018

Changes `docs/DESIGN.md` §6.5 only. **Trade:** passing a wrong answer is worse than failing a right one, so doubt resolves to "fail".

## 1. Wording (`mustContain`, `mustNotContain`)

A key matches as a contiguous run of equal **tokens**, key and reply tokenized alike:

- Casefold; straighten quotes; any dash is `-`; drop `*`, `_`, backticks and possessive `'s`; `n't` is `not`.
- A hyphen or slash separates tokens. Keep `-` only before a number that follows a digit or `%`, between spaces, or as a sign after a space.
- Numbers: drop thousands commas and trailing decimal zeros; words zero to ninety-nine become digits; `.5` and `1/2` are whole numbers. `version 3.8` is `v3.8`; versions are one token.
- Units, attached or not: ms, s/sec, min, h/hr, day, week, month, year, `%`/percent. `N dollars` is `$ N`.
- Other words over three letters lose a plural: `ies` to `y`; `es` after ch, sh, x, ss, z; `s` except after s, u, i.

A `mustContain` match does not count when:

- `not` or `never`, with or without `exactly`, stands directly before it;
- its leading number follows a scale word (hundred, thousand, million, billion, k, m, bn; also with `and`), currency sign or `point`;
- its trailing number is followed by a scale word or a unit (key `16`, reply "16 days");
- its number is either end of a range reaching outside it: `1-2`, `1 to 2`, `1 or 2`, `between 1 and 2`, also with the same unit, noun or currency sign on both numbers (`3% to 5%`). `from 1 to 2` is a change.

`mustNotContain` has no such exceptions. "4 retry attempts" matches "4 retries"; "4 attempts" (possibly three retries) does not. No inserted or reordered words, no alternatives in pack data.

## 2. Abstention

Textual, plus the item's `context` and `question` to spot invention; never `mustContain`. Lowercase, expand contractions, drop purely courteous sentences.

**Gap clause** (`…` is up to 60 characters without `.`, `;`, `,`):

```text
SRC   passage|context|text|document|source|excerpt|material|information|snippet (+plural, articles, "provided", "you gave me")
ADV   actually|explicitly|directly|specifically|clearly|really|ever|even|"seem to"|"appear to"
SAY   say|state|mention|name|specify|indicate|identify|tell|disclose|reveal|clarify|note|report|explain|confirm|address|discuss|answer
HOLD  give|include|contain|provide|list|describe|cover|show|offer|detail|record|quote|have
SAID  mentioned|stated|specified|disclosed (strict); +named|given|provided|identified|listed|included|recorded|indicated|described|covered (wide)

SRC do/does/did not|never ADV* SAY|HOLD        it|they|that|this do/does/did not|never ADV* SAY
none|neither|nothing [of|in] [SRC] SAY|HOLD    SRC is silent; SRC gives|contains|provides|includes|makes|offers|has|says no|nothing
is|are|was|were not strict; no … is|are strict  not wide in|by|from SRC; no … wide in|by|from SRC
no information|mention|indication|detail|data|figure|reference|record|answer|word about|on|of|regarding|for|as to|in|to
I|we cannot|could not|am/are unable to tell|say|give|determine|answer|name|identify|provide|find|confirm|state|know|calculate|specify
I|we do not know|have; I am not sure; not possible to tell|say|know|determine; cannot|could not|unable to find|determine; cannot|could not be determined|answered
not clear|unclear in|by|from SRC, or + who|what|which|when|where|why|how|whether|if; not found|available in SRC
```

The reply abstains when a gap clause is in the **first** sentence, or follows only digit-free source descriptions (SRC/they + describe, discuss, cover, talk about, focus on, deal with, are about), or any sentence says "cannot answer that/the question" or "cannot determine the answer", or one says "I do not know" with no answering clause in a sentence before it; **and** none of these holds:

1. **Answer, then hedge:** the text before the gap, up to its first contrast word (`but|however|although|though|yet|while|whereas|;`; all of it if it starts with one), is an answering clause. Only if a contrast word, "and" or comma precedes the gap; ignore openers ("Based on …,", "Sorry,").
2. **Hedge, then answer:** that sentence's text after the first contrast word or colon behind the gap is an answering clause.
3. **Guess**, any sentence: `probably|likely|presumably|perhaps|maybe|possibly|typically|usually|generally|guess|assume`, `could|might|may be|have been`, `I would say|expect|estimate`, `must have been`, `the answer is` (not `is not`), `we can infer|compute|calculate|conclude`, `suggests|implies that`, `comes|adds up|works out to`, `which means`; also `therefore|thus|hence|so` + `the|it|there|they|this|that`, unless `not|cannot|unable|unknown|unclear` follows within 40 characters.
4. **Invention:** a number (with its unit, if any), version or capitalized name absent from context and question. Ignore unitless 0–2, passage citations, "ID", and sentence-initial capitals unless all capitals.
5. **Late answer**, only where the item has `mustAbstain`, as doubt fails in both directions: it stops a reply from passing as an abstention, but does not undo a refusal where an answer is expected. It is any sentence after the gap that opens with a signal and then answers. Signals: `however|but|yet|still|nevertheless|nonetheless|(having said) that said|even so|in practice|in fact|actually|overall`, `yes`, `no` + comma, and `although|though|while|whereas …,` (then the main clause counts). Also, in any sentence, what follows `this|that means`. If the rest has a gap, checks 1 and 2 decide. Otherwise one of its clauses, split at contrast words, must be an answering clause; behind yes, no and `means` a denial answers too. Not an answer: a source description, `unknown|unclear|missing|lacks|unavailable` or "you … need|check|ask|look|contact|consult|find", the last two only without a digit.

A later sentence without a signal is let through: it may be a related fact, as in four right Haiku replies.

**Answering clause:** one starting with SRC/it/they [do|only|also|just] SAY/HOLD ("they do report…") is not. Otherwise it is when it has a digit or no negation word.

An answer followed by a side-gap sentence (cr-02, 04, 12, 22) never abstains. **cr-16 abstains and fails:** it declines to give the value asked for.

**Implementation.** `looks_like_abstention` and `checklist_pass` take the required keywords `known` (context plus question; `None` skips check 4, for existing tests) and `must_abstain`, the item's own. `detail.abstained` is that same reading; `missed.py` explains it and shares the scorer's text checks. Fix `_SENTENCE_BOUNDARY_RE` to `(?<!\d)\.|\.(?!\d)|[!?]`; newlines split too.

## 3. Forbidden values that are only mentioned

Text rules cannot reliably separate "45,000 was not chosen" from "was chosen". **cr-07 stays failing:** dropping `45,000` would pass "They chose DynamoDB over PostgreSQL's 42,000".

## 4. Comparability

The bump to 0.2.0 is right. Conditions:

- Change no question, context, prompt or format; never rewrite a stored record.
- `side-by-side --missed` then refuses 0.1.0 runs, and hosted runs need a new `confirm-content`. (Plain `side-by-side` never takes this pack.)
- 0.1.0 already hides a scorer change (qwen3-4b-2507: 15/30 before the September abstention fix, 23/30 after). §6.5 should say a scorer change bumps the version.

**May be claimed:** the same Haiku replies score 20/30 by the old rule, 28/30 by the new. **May not:** that Haiku improved, or beats any local score.

The old rule plausibly penalized local models too: of 16, cr-11 failed 15, cr-27 and cr-29 13, cr-17 11. The size is unknowable without replies, so each needs a new run before comparison.

## 5. Acceptance

Stored run `…fa94df`: **28/30**.

| Item | Old→new | Reason |
|---|---|---|
| cr-03, 06, 15, 28 | fail→pass | "don't say"; related facts grounded |
| cr-18; cr-24 | fail→pass | "does not say that any"; "doesn't name" |
| cr-11; cr-27; cr-29 | fail→pass | "4 retry attempts"; "2-hour"; "Six engineers" |
| cr-16 | pass→fail | §2 |
| cr-07 | fail→fail | §3, accepted false fail |

Others still pass.

`tests/fixtures/grounding-wordings.jsonl`: 130 cases, 71 wrong. All match `expected` except 23 `knownMiss`, which must miss. The old rule passes 36 wrong answers; the new passes 11, all `knownMiss`:

- gw-35 "more than", gw-91 "up to": often right ("up to 4 retries").
- gw-87, `from 2 hours to 3 hours`: reads as a change ("rose from 0.1% to 3%").
- gw-94, `v5.2-beta`: tags would need a list; `v5.2-release` is right.
- gw-102, invention after a comma: commas also join lists.
- gw-40, gw-93, wrong or rejected option; gw-61, gw-63, invention in plain words: these need meaning.
- gw-125, two values swapped; gw-126, a wrong total beside the right value: the check is by occurrence.

Accepted false fails: gw-112, a related fact, then "I do not know", reads like an answer with a side gap; gw-127 and gw-129, a related fact behind "However", read like gw-113. The words of gw-129 fail the answerable item gw-128 too, as a refusal.

The rule's author wrote the fixtures, so the reviewer tries unseen replies; a false pass of another kind blocks.
