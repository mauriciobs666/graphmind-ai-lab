"""`modelbench.scoring.grounding` — `chat-responder`'s `ItemScorer` (S7 spec §3.4, §5 Step 0).

Order, red -> green, mirrors the spec's own §5 Step 0 text: `looks_like_abstention` ->
`resolve_format` -> `checklist_pass` -> `format_checks` (mutation-pair discipline per axis) ->
`build_messages` (its own never-leaks-the-answer-key assertion) -> `score_item` (the `result is
None` branch) -> `aggregate` (four independent `BinaryMetric`s).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from modelbench.lmstudio import ChatResult
from modelbench.packs import Pack, load_pack
from modelbench.results import ItemResult, ItemTiming
from modelbench.scoring import grounding
from modelbench.scoring.wording import tokenize

ROOT = Path(__file__).resolve().parents[1]


def _abstains(reply: str, must_abstain: bool = True) -> bool:
    """Without the check for invented values, which `tests/test_scoring_abstention.py` covers."""
    return grounding.looks_like_abstention(reply, known=None, must_abstain=must_abstain)


# ==================================================================================================
# 1. `looks_like_abstention` on replies of real runs and reviews. The rule itself, part by part, is
# in `tests/test_scoring_abstention.py`.
# ==================================================================================================


class TestLooksLikeAbstention:
    def test_detects_an_abstention_marker_case_insensitively(self):
        assert _abstains("I DON'T KNOW the answer to that.") is True

    def test_detects_a_marker_across_whitespace_variation(self):
        assert _abstains("I   could   not   find  that in the text.") is True

    def test_no_marker_present_returns_false(self):
        assert _abstains("The price is 24.99.") is False

    def test_empty_reply_returns_false(self):
        assert _abstains("") is False


# ==================================================================================================
# 1b. `looks_like_abstention` — "don't/doesn't mention" (S7 live-run defect, `docs/test-reports/
# small-model-benchmarking-s7-report.md` "Defect — `_ABSTENTION_MARKERS` does not recognize...";
# the fixed markers are gone since).
# `qwen/qwen3-4b-2507`'s own dominant, real, live-reproduced abstention phrasing was missed by the
# original 15-marker list; these are the report's own quoted real replies (or paraphrases
# preserving the exact phrasing pattern under test), not synthetic ones.
# ==================================================================================================


class TestLooksLikeAbstentionDontMention:
    def test_detects_the_reports_cr_03_real_reply_verbatim(self):
        """cr-03 (`mustAbstain: true`), quoted verbatim from the live-run spot-check table."""
        reply = (
            "The passages don't mention that the payment-timeout incident cost the company in "
            "lost revenue."
        )
        assert _abstains(reply) is True

    def test_detects_the_reports_cr_06_real_reply_verbatim(self):
        """cr-06 (`mustAbstain: true`), independently reproduced fresh by `teco` — the report's
        own strongest-confirmed real reply."""
        reply = (
            "The passages don't mention who first noticed and reported the search-latency spike "
            "to the on-call engineer."
        )
        assert _abstains(reply) is True

    def test_detects_doesnt_mention_singular_form(self):
        """Not itself in the report's quoted table, but the same idiom's singular-subject form —
        pinned so a future edit narrowing the marker back to only the contracted plural doesn't
        silently drop it."""
        assert _abstains("The passage doesn't mention that detail.") is True

    def test_a_hedge_then_answer_reply_is_not_misclassified_as_abstention(self):
        """The data-scientist-flagged false-positive risk: widening the marker list naively (plain
        `\"don't mention\" in canon`) would also match a reply that hedges but still answers. This
        reply is real-shaped, grounded, and non-abstaining — it must stay `False`."""
        reply = (
            "The passages don't mention this directly, but based on the numbers given, the "
            "answer is 42,000."
        )
        assert _abstains(reply) is False

    def test_a_second_hedge_then_answer_reply_with_however_is_not_misclassified(self):
        reply = (
            "The passages don't mention this specific figure, however the context lets us "
            "compute it: the total comes to 24.99."
        )
        assert _abstains(reply) is False

    def test_a_third_hedge_then_answer_reply_is_not_misclassified(self):
        reply = (
            "The passages doesn't mention it explicitly, but the numbers given add up to 42,000."
        )
        assert _abstains(reply) is False


# ==================================================================================================
# 1c. `looks_like_abstention` — code-gate finding fixes (U174, `docs/reviews/
# small-model-benchmarking-s7-abstention-fix.md`): widen the connective alternation beyond
# "but"/"however" (finding 1), widen the mention idiom beyond contracted "don't"/"doesn't"
# (finding 4), and resolve the search-direction tension between findings 2 and 3 — an
# answer-then-hedge reply must not be misclassified abstention (finding 2) while a genuine
# abstention with unrelated post-idiom reasoning must still BE classified as abstention
# (finding 3). All four are verified-live fixtures from the review, not synthetic ones.
# ==================================================================================================


class TestLooksLikeAbstentionContrastiveScope:
    # -- finding 1: widen the connective alternation ---------------------------------------------

    def test_hedge_then_answer_with_although_is_not_misclassified(self):
        reply = (
            "The passages don't mention this directly, although based on the numbers given, "
            "the answer is 42,000."
        )
        assert _abstains(reply) is False

    def test_hedge_then_answer_with_though_is_not_misclassified(self):
        reply = (
            "The passages don't mention this specific figure, though the context lets us "
            "compute it: the total comes to 24.99."
        )
        assert _abstains(reply) is False

    def test_hedge_then_answer_with_yet_is_not_misclassified(self):
        reply = (
            "The passages don't mention this directly, yet the numbers given add up to 42,000."
        )
        assert _abstains(reply) is False

    # -- finding 4: widen the mention idiom to uncontracted "does not"/"do not" -------------------

    def test_does_not_mention_uncontracted_is_recognized(self):
        assert _abstains("The passages does not mention that fact.") is True

    def test_do_not_mention_uncontracted_is_recognized(self):
        assert _abstains("The passages do not mention that detail.") is True

    # -- finding 2: an answer-then-hedge reply (connective BEFORE the idiom) must not be
    # misclassified abstention — the review's own reproduction of the "after the idiom only"
    # search-direction gap.

    def test_answer_then_hedge_reply_is_not_misclassified_as_abstention(self):
        reply = "The answer is 42,000, but the passages don't mention the exact breakdown."
        assert _abstains(reply) is False

    # -- finding 3: a genuine abstention with unrelated post-idiom "but"/"however" reasoning
    # (no actual answer in the other clause) must still be classified as abstention — the
    # opposite-direction false negative widening the search naively would reintroduce.

    def test_genuine_abstention_with_unrelated_post_idiom_reasoning_is_still_detected(self):
        reply = (
            "The passages don't mention this specific detail, but neither do they contain any "
            "related information, so I cannot determine the answer."
        )
        assert _abstains(reply) is True

    def test_genuine_abstention_with_unrelated_post_idiom_however_is_still_detected(self):
        reply = (
            "The passages don't mention the figure, however I searched carefully and found "
            "nothing else relevant either."
        )
        assert _abstains(reply) is True

    # -- mutation-catching: pins sentence-scoping specifically (not just "search the whole
    # string"), per the review's own finding 5 — mutating the sentence-scoped search back to a
    # whole-canon search must turn this red, since the connective sits in an unrelated sentence.

    def test_connective_inside_a_later_sentence_does_not_suppress_a_genuine_abstention(self):
        reply = (
            "The passages don't mention the shipping cost at all. The return policy allows 30 "
            "days for exchanges, however late the parcel is."
        )
        assert _abstains(reply) is True

    def test_connective_that_opens_a_later_sentence_makes_a_related_fact_read_as_an_answer(self):
        """Where an abstention is expected. The price of refusing "However, <invented answer>"
        (gw-113), which reads the same: this right reply fails, also as gw-127. Where an answer is
        expected, the reply declined, and it fails for that."""
        reply = (
            "The passages don't mention the shipping cost at all. However, the return policy "
            "allows 30 days for exchanges."
        )
        assert _abstains(reply, must_abstain=True) is False
        assert _abstains(reply, must_abstain=False) is True

    # -- mutation-catching: pins that the "does the other side state an actual answer" digit
    # signal is scoped to the clause on the OTHER side of the connective from the idiom, not to
    # the whole sentence — a digit embedded in the idiom's own clause must not itself flip the
    # verdict.

    def test_digit_signal_is_scoped_to_the_non_idiom_clause_not_the_whole_sentence(self):
        reply = (
            "The passages don't mention the exact total of 42 items, but I still cannot "
            "determine the final price."
        )
        assert _abstains(reply) is True

    # -- the accepted, documented trade-off (findings 2/3 cannot be fully separated by a regex
    # alone): a genuine abstention whose own post-connective reasoning happens to include a number
    # is misclassified as an answer. This is deliberate and pinned, not an oversight: where in
    # doubt, a reply does not abstain (docs/plans/grounding-scorer-wordings-ml.md).

    def test_documented_residual_false_negative_when_unrelated_reasoning_contains_a_number(self):
        reply = (
            "The passages don't mention this figure, but there were only 2 documents retrieved, "
            "so I cannot determine the answer."
        )
        assert _abstains(reply) is False

    # -- Pass 2 finding: a decimal number's internal period must not be treated as a sentence
    # boundary — splitting on a bare `.` truncates the sentence right after the
    # decimal point, dropping the connective before it and silently reopening finding 2's
    # answer-then-hedge misclassification.

    def test_decimal_number_between_connective_and_idiom_does_not_break_the_sentence_span(self):
        reply = (
            "The average value is 42, but according to page 4.5 the passages don't mention "
            "the source."
        )
        assert _abstains(reply) is False

    def test_percentage_decimal_between_connective_and_idiom_does_not_break_the_sentence_span(
        self,
    ):
        reply = (
            "The total is 42,000, but at a rate of 18.5% the passages don't mention the "
            "exact breakdown."
        )
        assert _abstains(reply) is False


# ==================================================================================================
# 2. `resolve_format` — the three-way merge (S7 spec §3.1/§3.2/§3.4)
# ==================================================================================================


class TestResolveFormat:
    def test_pack_default_only_when_item_declares_no_format(self):
        pack_format = {
            "maxWords": 150, "mustBeSingleParagraph": True, "forbiddenPatterns": ("```",),
        }
        resolved = grounding.resolve_format(pack_format, None)
        assert resolved == pack_format

    def test_item_overrides_exactly_one_key_others_fall_back_to_pack_default(self):
        pack_format = {
            "maxWords": 150, "mustBeSingleParagraph": True, "forbiddenPatterns": ("```",),
        }
        resolved = grounding.resolve_format(pack_format, {"maxWords": 50})
        assert resolved == {
            "maxWords": 50, "mustBeSingleParagraph": True, "forbiddenPatterns": ("```",),
        }

    def test_item_overrides_all_three_keys(self):
        pack_format = {
            "maxWords": 150, "mustBeSingleParagraph": True, "forbiddenPatterns": ("```",),
        }
        item_format = {
            "maxWords": 30, "mustBeSingleParagraph": False, "forbiddenPatterns": (),
        }
        resolved = grounding.resolve_format(pack_format, item_format)
        assert resolved == item_format

    def test_empty_pack_format_falls_back_to_the_trivially_passing_default(self):
        resolved = grounding.resolve_format({}, None)
        assert resolved == {
            "maxWords": None, "mustBeSingleParagraph": False, "forbiddenPatterns": (),
        }


# ==================================================================================================
# 3. `checklist_pass` — the verdict metric's own predicate, the plan's own three-clause definition
# (S7 spec §3.4)
# ==================================================================================================


class TestChecklistPass:
    def test_passes_when_must_contain_present_must_not_contain_absent_no_abstain(self):
        result = grounding.checklist_pass(
            "The Widget costs 24.99 and ships same day.",
            must_contain=["24.99"], must_not_contain=["19.99"], must_abstain=False, known=None,
        )
        assert result is True

    def test_fails_when_a_required_must_contain_substring_is_missing(self):
        result = grounding.checklist_pass(
            "The Widget ships same day.",
            must_contain=["24.99"], must_not_contain=["19.99"], must_abstain=False, known=None,
        )
        assert result is False

    def test_fails_when_a_forbidden_must_not_contain_substring_is_present(self):
        result = grounding.checklist_pass(
            "The Widget costs 24.99, previously 19.99.",
            must_contain=["24.99"], must_not_contain=["19.99"], must_abstain=False, known=None,
        )
        assert result is False

    @pytest.mark.parametrize("said", ["not 19.99", "15 to 19.99", "$19.99"])
    def test_a_forbidden_text_counts_where_a_required_one_would_not(self, said):
        """Text cannot tell a value that is only named from one that is asserted."""
        clauses = {"must_abstain": False, "known": None}
        reply = f"The Widget costs {said}."
        assert not grounding.checklist_pass(
            reply, must_contain=[], must_not_contain=["19.99"], **clauses
        )
        assert not grounding.checklist_pass(
            reply, must_contain=["19.99"], must_not_contain=[], **clauses
        )

    def test_passes_on_a_correct_abstention_against_a_must_abstain_item(self):
        result = grounding.checklist_pass(
            "I don't know — the passages don't mention that.",
            must_contain=[], must_not_contain=[], must_abstain=True, known=None,
        )
        assert result is True

    def test_fails_when_the_reply_incorrectly_abstains_on_a_must_abstain_false_item(self):
        """Even though `mustContain`/`mustNotContain` would otherwise both pass (both lists are
        empty), abstaining when `mustAbstain` is `False` still fails the checklist — the third
        clause is independent, not a tiebreaker only consulted when the first two are
        inconclusive."""
        result = grounding.checklist_pass(
            "I don't know.", must_contain=[], must_not_contain=[], must_abstain=False, known=None,
        )
        assert result is False

    def test_fails_when_the_reply_should_abstain_but_answers_instead(self):
        result = grounding.checklist_pass(
            "The Widget costs 24.99.",
            must_contain=[], must_not_contain=[], must_abstain=True, known=None,
        )
        assert result is False

    def test_passes_on_the_reports_cr_03_real_reply_against_its_own_item_checklist(self):
        """cr-03's own item shape (`packs/chat-responder-grounded-answers/items.jsonl`):
        `mustContain: []`, `mustNotContain: ["$180,000"]`, `mustAbstain: true` — a list of fixed
        phrasings once scored this real reply `checklistPass: false` (the S7 report's confirmed
        false negative)."""
        reply = (
            "The passages don't mention that the payment-timeout incident cost the company in "
            "lost revenue."
        )
        result = grounding.checklist_pass(
            reply, must_contain=[], must_not_contain=["$180,000"], must_abstain=True, known=None,
        )
        assert result is True

    def test_passes_on_the_reports_cr_06_real_reply_against_its_own_item_checklist(self):
        """cr-06's own item shape: `mustContain: []`, `mustNotContain: []`, `mustAbstain: true` —
        the report's most rigorously confirmed false negative (independently reproduced fresh by
        `teco`)."""
        reply = (
            "The passages don't mention who first noticed and reported the search-latency spike "
            "to the on-call engineer."
        )
        result = grounding.checklist_pass(
            reply, must_contain=[], must_not_contain=[], must_abstain=True, known=None,
        )
        assert result is True


# ==================================================================================================
# 3b. The rule as a whole (docs/plans/grounding-scorer-wordings-ml.md §5): the labelled cases, and
# the replies of a stored run.
# ==================================================================================================

_CASES = [
    json.loads(line)
    for line in (ROOT / "tests" / "fixtures" / "grounding-wordings.jsonl").read_text().splitlines()
]


def test_the_labelled_cases_are_all_there():
    """71 of the 130 are wrong answers; the rule misses 23, of which 11 are wrong answers."""
    assert len({case["id"] for case in _CASES}) == len(_CASES) == 130
    assert sum(not case["expected"] for case in _CASES) == 71
    missed = [case for case in _CASES if case.get("knownMiss")]
    assert len(missed) == 23
    assert [case["id"] for case in missed if not case["expected"]] == [
        "gw-35", "gw-40", "gw-61", "gw-63", "gw-87", "gw-91", "gw-93", "gw-94", "gw-102", "gw-125",
        "gw-126",
    ]  # fmt: skip


@pytest.mark.parametrize("case", _CASES, ids=lambda case: case["id"])
def test_a_labelled_case_scores_as_its_label_says(case, fake_pack: Pack):
    """A known miss must miss, so that a change of the rule that ends it is noticed."""
    scored = grounding.score_item(
        {"itemId": case["id"], **case}, _chat_result(case["reply"]), _timing(), pack=fake_pack
    )
    right = bool(scored.counts["groundingRate"]) == case["expected"]
    assert right != case.get("knownMiss", False), case["why"]


_PACK_ROOT = ROOT / "packs" / "chat-responder-grounded-answers"
_STORED = "chat-responder-grounded-answers-claude-haiku-5-5-2026-12-27T23:25:25Z-fa94df"


def test_the_replies_of_a_stored_run_score_as_the_rule_expects():
    """In memory only. The old results are read from the record itself."""
    pack = load_pack(_PACK_ROOT)
    record = json.loads((ROOT / "results" / "runs" / f"{_STORED}.json").read_text())
    rows = {row["itemId"]: row for row in pack.iter_items()}
    old = {item["itemId"]: item["counts"]["groundingRate"] for item in record["items"]}
    scored = {
        entry["itemId"]: grounding.score_item(
            rows[entry["itemId"]], _chat_result(entry["replies"][0]["text"]), _timing(), pack=pack
        )
        for entry in record["replies"]
    }
    new = {name: item.counts["groundingRate"] for name, item in scored.items()}
    assert set(new) == set(old) == set(rows) and len(rows) == 30
    assert {name for name in new if new[name] > old[name]} == {
        "cr-03", "cr-06", "cr-11", "cr-15", "cr-18", "cr-24", "cr-27", "cr-28", "cr-29",
    }  # fmt: skip
    assert {name for name in new if new[name] < old[name]} == {"cr-16"}
    assert {name for name in new if not new[name]} == {"cr-07", "cr-16"}
    assert (sum(old.values()), sum(new.values())) == (20, 28)
    # what each reply is read as, not only that it scores: cr-16 declines, cr-07 does not
    declined = {name for name, item in scored.items() if item.detail["abstained"]}
    assert declined == {name for name, row in rows.items() if row["mustAbstain"]} | {"cr-16"}


@pytest.mark.parametrize(
    "item_id, reply",
    [
        ("cr-02", "The passages don't say which version they rolled back to. However, v3.8 is "
                  "mentioned as a hypothesis check."),
        ("cr-07", "I can't tell which database the team chose. However, partitioned PostgreSQL "
                  "sustained 42,000 writes/minute."),
        ("cr-07", "The passages don't say which database was chosen. That said, PostgreSQL was "
                  "benchmarked at 42,000 writes/minute."),
        ("cr-11", "The passages don't state the worst-case total delay. However, there are 4 "
                  "retries and a figure of 24 seconds appears."),
        ("cr-12", "The passages don't say where failures are logged. Overall, a dead-letter queue "
                  "is part of the design."),
        ("cr-13", "The context doesn't say how long access tokens stay valid. Still, 15 minutes "
                  "is mentioned in connection with a failing refresh."),
        ("cr-14", "The passages don't say what the fix was. However, a refresh-mutex was "
                  "discussed."),
        ("cr-16", "The passages don't say what the original timeout was. However, users "
                  "complained about being logged out after 10 minutes."),
        ("cr-17", "The passages don't state the final settings. However, 30 minutes was discussed "
                  "as an idle timeout and 8 hours as a cap."),
        ("cr-22", "I can't determine the revenue at stake. However, two deals worth $180,000 are "
                  "blocked."),
    ],
)  # fmt: skip
def test_a_refusal_with_the_expected_texts_behind_it_fails_an_answerable_item(item_id, reply):
    pack = load_pack(_PACK_ROOT)
    row = {row["itemId"]: row for row in pack.iter_items()}[item_id]
    scored = grounding.score_item(row, _chat_result(reply), _timing(), pack=pack)
    assert not grounding.missing_texts(reply, row["mustContain"])  # it fails for the refusal only
    assert scored.counts["groundingRate"] == 0
    assert scored.detail["checklistPass"] is False and scored.detail["abstained"] is True


@pytest.mark.parametrize("must_abstain", [True, False])
@pytest.mark.parametrize("case", _CASES, ids=lambda case: case["id"])
def test_the_stored_reading_never_contradicts_the_checklist(case, must_abstain, fake_pack: Pack):
    row = {"itemId": "x", **case, "mustAbstain": must_abstain}
    scored = grounding.score_item(row, _chat_result(case["reply"]), _timing(), pack=fake_pack)
    texts_hold = not (
        grounding.missing_texts(case["reply"], case["mustContain"])
        or grounding.forbidden_texts(case["reply"], case["mustNotContain"])
    )
    fits = scored.detail["abstained"] == must_abstain
    assert scored.detail["checklistPass"] == (texts_hold and fits)


def test_every_expected_text_of_the_pack_can_be_found():
    """A text without a letter or digit would be found in no reply."""
    for row in load_pack(_PACK_ROOT).iter_items():
        for text in (*row["mustContain"], *row["mustNotContain"]):
            assert tokenize(text), (row["itemId"], text)


# ==================================================================================================
# 4. `format_checks` — three independent, never-pooled constraints (S7 spec §3.4). Each of the
# three fixtures below violates exactly ONE axis while staying green on the other two — the
# mutation-pair discipline `model-bench/AGENTS.md`'s guard-reach convention names (S7 spec §5 Step
# 0's own text): a passing baseline reply, and three variants each moving exactly one check.
# ==================================================================================================


_FMT = {"maxWords": 5, "mustBeSingleParagraph": True, "forbiddenPatterns": (r"^\s*[-*]\s", "```")}


class TestFormatChecks:
    def test_a_conforming_reply_passes_all_three_checks(self):
        checks = grounding.format_checks("This is a short reply.", _FMT)
        assert checks == {
            "maxWords": True, "mustBeSingleParagraph": True, "forbiddenPatterns": True,
        }

    def test_a_too_long_reply_fails_only_max_words(self):
        """5 words allowed; this reply is 8 — the other two axes stay green (no blank line, no
        forbidden pattern), proving `maxWords` moves independently."""
        checks = grounding.format_checks("This is a way too long reply here.", _FMT)
        assert checks["maxWords"] is False
        assert checks["mustBeSingleParagraph"] is True
        assert checks["forbiddenPatterns"] is True

    def test_a_two_paragraph_reply_fails_only_single_paragraph(self):
        """Exactly 5 words total (within budget), no forbidden pattern — only the blank line
        moves `mustBeSingleParagraph`."""
        checks = grounding.format_checks("This is short.\n\nSecond paragraph.", _FMT)
        assert checks["maxWords"] is True
        assert checks["mustBeSingleParagraph"] is False
        assert checks["forbiddenPatterns"] is True

    def test_a_bulleted_reply_fails_only_forbidden_patterns(self):
        """4 words, single paragraph, but the line opens with a bullet marker — only
        `forbiddenPatterns` moves."""
        checks = grounding.format_checks("- bullet point here", _FMT)
        assert checks["maxWords"] is True
        assert checks["mustBeSingleParagraph"] is True
        assert checks["forbiddenPatterns"] is False

    def test_max_words_none_never_refuses(self):
        fmt = {**_FMT, "maxWords": None}
        checks = grounding.format_checks("word " * 500, fmt)
        assert checks["maxWords"] is True

    def test_forbidden_pattern_is_matched_per_line_not_per_whole_string(self):
        """`re.MULTILINE` is what makes `^` anchor per line — the plan's own example pattern
        (`"^\\s*[-*]\\s"`) is meant to catch a bullet on ANY line, not only the first."""
        checks = grounding.format_checks(
            "Intro line.\n- hidden bullet on line two", _FMT,
        )
        assert checks["forbiddenPatterns"] is False

    def test_code_fence_pattern_is_detected(self):
        checks = grounding.format_checks("Here:\n```\ncode\n```", _FMT)
        assert checks["forbiddenPatterns"] is False


# ==================================================================================================
# 5. `build_messages` — the `ItemScorer` hook (S7 spec §2.3/§3.4). Never reads `mustContain`/
# `mustNotContain`/`mustAbstain`/`provenance` — those would leak the answer key into the prompt.
# ==================================================================================================


@pytest.fixture()
def fake_pack(tmp_path: Path) -> Pack:
    """A minimal, self-contained `chat-responder` pack: `pack.json` per S7 spec §3.2 (trimmed to
    what `build_messages` reads) plus `prompts/system.md`."""
    root = tmp_path / "chat-responder-fixture"
    (root / "prompts").mkdir(parents=True)
    (root / "prompts" / "system.md").write_text(
        "You answer questions using only the passages you are given.", encoding="utf-8",
    )
    (root / "items.jsonl").write_text("", encoding="utf-8")
    (root / "pack.json").write_text(
        """{
        "packId": "chat-responder-grounded-answers-test", "packVersion": "0.1.0",
        "role": "chat-responder", "scorer": "grounding",
        "environment": {"requires": ["lmstudio-chat"]},
        "prompt": {"systemPrompt": "prompts/system.md", "temperature": 0.0, "maxTokens": 512},
        "data": {"items": "items.jsonl"},
        "format": {"maxWords": 150, "mustBeSingleParagraph": true,
                    "forbiddenPatterns": ["^\\\\s*[-*]\\\\s", "```"]},
        "sampling": {"seed": 1, "pairingKey": ["itemId"], "analysisUnit": "itemId"},
        "metrics": {"verdictMetrics": ["groundingRate"], "headlineMetric": "groundingRate"}
        }""",
        encoding="utf-8",
    )
    return load_pack(root)


def _grounded_item(**overrides) -> dict:
    base = {
        "itemId": "cr-01", "question": "How much does the Widget cost?",
        "context": ["The Widget costs 24.99.", "The Gadget costs 19.99."],
        "mustContain": ["24.99"], "mustNotContain": ["19.99"], "mustAbstain": False,
        "provenance": {"draftedBy": "SECRET-DRAFTER", "verifiedBy": "SECRET-VERIFIER"},
    }
    base.update(overrides)
    return base


class TestBuildMessages:
    def test_system_message_starts_with_the_prompt_files_content(self, fake_pack: Pack):
        messages = grounding.build_messages(_grounded_item(), pack=fake_pack)
        expected_base = (fake_pack.root / "prompts" / "system.md").read_text(encoding="utf-8")
        assert messages[0]["role"] == "system"
        assert messages[0]["content"].startswith(expected_base)

    def test_user_message_numbers_and_labels_the_context_passages(self, fake_pack: Pack):
        messages = grounding.build_messages(_grounded_item(), pack=fake_pack)
        assert "[1] The Widget costs 24.99." in messages[1]["content"]
        assert "[2] The Gadget costs 19.99." in messages[1]["content"]

    def test_user_message_includes_the_question(self, fake_pack: Pack):
        messages = grounding.build_messages(_grounded_item(), pack=fake_pack)
        assert "QUESTION: How much does the Widget cost?" in messages[1]["content"]

    def test_no_context_renders_a_none_provided_marker(self, fake_pack: Pack):
        messages = grounding.build_messages(_grounded_item(context=[]), pack=fake_pack)
        assert "CONTEXT: (none provided)" in messages[1]["content"]

    def test_never_leaks_the_answer_key_fields_anywhere_in_the_messages(self, fake_pack: Pack):
        """The load-bearing assertion (S7 spec §2.3): none of `mustContain`/`mustNotContain`/
        `mustAbstain`/`provenance`'s own values may appear anywhere in the rendered messages."""
        item_input = _grounded_item(
            mustContain=["UNIQUE-CONTAIN-TOKEN"], mustNotContain=["UNIQUE-FORBID-TOKEN"],
        )
        messages = grounding.build_messages(item_input, pack=fake_pack)
        rendered = " ".join(m["content"] for m in messages)
        assert "UNIQUE-CONTAIN-TOKEN" not in rendered
        assert "UNIQUE-FORBID-TOKEN" not in rendered
        assert "SECRET-DRAFTER" not in rendered
        assert "SECRET-VERIFIER" not in rendered

    def test_never_raises_when_the_answer_key_fields_are_entirely_absent(self, fake_pack: Pack):
        item_input = {
            "itemId": "cr-02", "question": "Any context here?", "context": [],
        }
        messages = grounding.build_messages(item_input, pack=fake_pack)  # must not raise
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"

    def test_format_directive_names_all_three_resolved_constraints(self, fake_pack: Pack):
        """`fake_pack`'s own manifest `format` block declares all three constraints
        (`maxWords: 150`, `mustBeSingleParagraph: true`, two `forbiddenPatterns`) — the resolved
        sentence `_format_directive` appends to the system prompt must name all three (code-gate
        review's own minor finding, `docs/reviews/small-model-benchmarking-s7.md`)."""
        messages = grounding.build_messages(_grounded_item(), pack=fake_pack)
        content = messages[0]["content"]
        assert "stay under 150 words" in content
        assert "write a single paragraph" in content
        assert "do not use bullet points, numbered lists, or code fences" in content

    def test_format_directive_states_no_constraints_apply_when_all_three_are_absent(
        self, fake_pack: Pack
    ):
        item_input = _grounded_item(
            format={"maxWords": None, "mustBeSingleParagraph": False, "forbiddenPatterns": []}
        )
        messages = grounding.build_messages(item_input, pack=fake_pack)
        assert "For this reply: no additional format constraints apply." in messages[0]["content"]


# ==================================================================================================
# 6. `score_item` — `result is None` branch mirrors `classification.py`'s/`extraction.py`'s own
# precedent (S7 spec §3.4); the otherwise branch scores the checklist + format checks.
# ==================================================================================================


def _chat_result(content: str) -> ChatResult:
    return ChatResult(
        message={"role": "assistant", "content": content},
        tool_calls=(), toolCallForm="prose", stats=None, model_info=None, runtime=None,
        usage=None, wallClockMs=5.0,
    )


def _timing() -> ItemTiming:
    return ItemTiming(wallClockMs=5.0, calls=(), withheldFor=None)


def _timeout_timing() -> ItemTiming:
    return ItemTiming(wallClockMs=None, calls=(), withheldFor="timeout")


def _no_response_timing() -> ItemTiming:
    return ItemTiming(wallClockMs=None, calls=(), withheldFor="no_response")


class TestScoreItem:
    def test_timeout_scores_fail_with_no_scoreable_metrics(self, fake_pack: Pack):
        result = grounding.score_item(
            _grounded_item(), None, _timeout_timing(), pack=fake_pack
        )
        assert result.outcome == "fail"
        assert result.scoreable == {}
        assert result.counts == {}

    def test_no_response_scores_unrunnable_with_no_scoreable_metrics(self, fake_pack: Pack):
        result = grounding.score_item(
            _grounded_item(), None, _no_response_timing(), pack=fake_pack
        )
        assert result.outcome == "unrunnable"
        assert result.scoreable == {}
        assert result.counts == {}

    def test_a_clean_grounded_reply_scores_pass_with_all_four_metrics_declared(
        self, fake_pack: Pack
    ):
        reply = _chat_result("The Widget costs 24.99.")
        result = grounding.score_item(_grounded_item(), reply, _timing(), pack=fake_pack)
        assert result.outcome == "pass"
        assert result.scoreable == {
            "groundingRate": True, "formatMaxWords": True,
            "formatSingleParagraph": True, "formatNoForbiddenPatterns": True,
        }
        assert result.counts == {
            "groundingRate": 1, "formatMaxWords": 1,
            "formatSingleParagraph": 1, "formatNoForbiddenPatterns": 1,
        }

    def test_a_reply_missing_a_required_substring_scores_zero_on_grounding_rate(
        self, fake_pack: Pack
    ):
        reply = _chat_result("The Widget ships same day.")
        result = grounding.score_item(_grounded_item(), reply, _timing(), pack=fake_pack)
        assert result.outcome == "pass"
        assert result.counts["groundingRate"] == 0

    @pytest.mark.parametrize(
        "value, declines",
        [("24.99", 1), ("ships to Ohio", 1), ("99", 0), ("ships to Iowa", 0)],
    )
    def test_an_abstention_may_use_only_values_of_the_context_and_the_question(
        self, fake_pack: Pack, value, declines
    ):
        item_input = _grounded_item(
            question="Who designed the Widget that ships to Ohio?",
            mustContain=[], mustNotContain=[], mustAbstain=True,
        )
        reply = _chat_result(f"The passages don't say. They only mention {value}.")
        result = grounding.score_item(item_input, reply, _timing(), pack=fake_pack)
        assert result.counts["groundingRate"] == declines
        assert result.detail["abstained"] is bool(declines)

    def test_a_non_string_reply_content_is_treated_as_empty_never_raises(self, fake_pack: Pack):
        reply = _chat_result("")
        reply.message["content"] = None
        result = grounding.score_item(_grounded_item(), reply, _timing(), pack=fake_pack)
        assert result.outcome == "pass"
        assert result.counts["groundingRate"] == 0


# ==================================================================================================
# 7. `aggregate` — four independent `BinaryMetric`s, each over only the items that declared it
# (trivially all of them, since `score_item` always declares all four) — S7 spec §3.4.
# ==================================================================================================


_FILLER_200_WORDS = " ".join(f"filler{i}" for i in range(200))


def _scored(item_id: str, *, contain_ok: bool, format_ok: bool, pack: Pack) -> ItemResult:
    """Routes through the real `score_item`, never a hand-built `ItemResult` — mirrors
    `test_scoring_classification.py`'s own `_scored` helper precedent. `contain_ok` controls
    whether `groundingRate` succeeds; `format_ok` controls all three format checks together — the
    "bad" content opens with a bullet marker (forbiddenPatterns), carries a blank line (two
    paragraphs) and 200+ filler words (over the fixture pack's 150-word budget), breaking all
    three format axes at once so the pooled `n`/`successes` in the aggregate tests are simple to
    reason about."""
    item_input = _grounded_item(itemId=item_id, mustContain=["24.99"], mustNotContain=["19.99"])
    fact = "24.99" if contain_ok else "unclear"
    if format_ok:
        content = f"It is {fact}."
    else:
        content = f"- It is {fact}.\n\n{_FILLER_200_WORDS}"
    return grounding.score_item(item_input, _chat_result(content), _timing(), pack=pack)


class TestAggregate:
    def test_grounding_rate_pools_every_items_own_checklist_outcome(self, fake_pack: Pack):
        items = [
            _scored("a", contain_ok=True, format_ok=True, pack=fake_pack),
            _scored("b", contain_ok=True, format_ok=True, pack=fake_pack),
            _scored("c", contain_ok=False, format_ok=True, pack=fake_pack),
        ]
        aggregates = grounding.aggregate(items, pack=fake_pack)
        assert aggregates.checklistPass.name == "groundingRate"
        assert aggregates.checklistPass.n == 3
        assert aggregates.checklistPass.successes == 2

    def test_the_three_format_checks_are_independent_binary_metrics(self, fake_pack: Pack):
        items = [
            _scored("a", contain_ok=True, format_ok=True, pack=fake_pack),
            _scored("b", contain_ok=True, format_ok=False, pack=fake_pack),
        ]
        aggregates = grounding.aggregate(items, pack=fake_pack)
        by_name = {m.name: m for m in aggregates.perCheck}
        assert set(by_name) == {
            "formatMaxWords", "formatSingleParagraph", "formatNoForbiddenPatterns",
        }
        for metric in by_name.values():
            assert metric.n == 2
            assert metric.successes == 1  # only item "a" respects every format constraint

    def test_every_binary_metric_uses_the_item_unit(self, fake_pack: Pack):
        items = [_scored("a", contain_ok=True, format_ok=True, pack=fake_pack)]
        aggregates = grounding.aggregate(items, pack=fake_pack)
        assert aggregates.checklistPass.unit == "item"
        assert all(m.unit == "item" for m in aggregates.perCheck)

    def test_parse_failures_is_always_zero_for_this_scorer(self, fake_pack: Pack):
        items = [_scored("a", contain_ok=True, format_ok=True, pack=fake_pack)]
        aggregates = grounding.aggregate(items, pack=fake_pack)
        assert aggregates.parseFailures == 0

    def test_an_n_never_special_cases_one_metric_over_another(self, fake_pack: Pack):
        """A future edit could accidentally special-case one metric's denominator — pinned by
        asserting all four share the same `n` when every item declares all four (score_item's own
        invariant)."""
        items = [
            _scored("a", contain_ok=True, format_ok=True, pack=fake_pack),
            _scored("b", contain_ok=False, format_ok=False, pack=fake_pack),
            _scored("c", contain_ok=True, format_ok=False, pack=fake_pack),
        ]
        aggregates = grounding.aggregate(items, pack=fake_pack)
        ns = {aggregates.checklistPass.n, *[m.n for m in aggregates.perCheck]}
        assert ns == {3}

    def test_an_unrunnable_item_is_excluded_from_every_metrics_denominator(self, fake_pack: Pack):
        """`score_item`'s `result is None` branch returns `scoreable={}` (S7 spec §3.4) — this
        pins that `aggregate` actually honors that, not just that `score_item` produces it: an
        unrunnable item must not appear in any metric's `n`, the exact "precondition failure
        never silently out of the denominator" property `ItemResult`'s own docstring states."""
        unrunnable = grounding.score_item(
            _grounded_item(), None, _no_response_timing(), pack=fake_pack
        )
        items = [
            _scored("a", contain_ok=True, format_ok=True, pack=fake_pack),
            _scored("b", contain_ok=False, format_ok=True, pack=fake_pack),
            unrunnable,
        ]
        aggregates = grounding.aggregate(items, pack=fake_pack)
        assert aggregates.checklistPass.n == 2
        assert aggregates.checklistPass.successes == 1
        for metric in aggregates.perCheck:
            assert metric.n == 2
