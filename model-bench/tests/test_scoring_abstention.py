"""`modelbench.scoring.abstention`: does a reply say that the given text does not hold the answer,
without giving one (docs/plans/grounding-scorer-wordings-ml.md §2)."""

from __future__ import annotations

import time

import pytest

from modelbench.scoring.abstention import looks_like_abstention
from modelbench.scoring.wording import mentions, states

KNOWN = "The kiln runs on v2.6 at 40 minutes per batch, for $75. Ada Kern checks 7 trays.\nWho?"


def abstains(reply, known=KNOWN, must_abstain=True):
    return looks_like_abstention(reply, known=known, must_abstain=must_abstain)


@pytest.mark.parametrize(
    "reply",
    [
        "The passages don't say who built it.",
        "The provided context does not explicitly state it.",
        "The text you gave me never specifies a builder.",
        "The documents did not provide a name.",
        "It doesn't say.",
        "None of the passages identify the builder.",
        "Neither passage names the builder.",
        "Nothing in the text tells who built it.",
        "The context is silent on that.",
        "The passage gives no name.",
        "The sources say nothing about it.",
        "The builder is not mentioned.",
        "The builder isn't explicitly stated.",
        "No builder is named in the passages.",
        "No builder is mentioned.",
        "The builder is not given in the text.",
        "There is no information about the builder.",
        "I can't tell who built it.",
        "I am unable to determine that.",
        "I don't have that.",
        "I'm not sure.",
        "It is not possible to tell.",
        "I cannot answer that.",
        "Unable to determine the answer.",
        "Not found in the passages.",
        # courtesy, openers and sentence ends
        "Sorry! The passages don't say.",
        "Thank you for the question. The passages don't say.",
        "Based on the passages, the builder is not mentioned.",
        "In the passages, no builder is mentioned.",
        "Sorry, the passages don't say.",
        "The passages don't say\nwho built it",
        # a source description first
        "The passages describe the kiln. They do not name the builder.",
        "They only discuss the trays. The passages are about the kiln. No builder is mentioned.",
        # any sentence
        "The passages say that it runs on v2.6. I do not know the builder.",
        "The builder cannot be determined.",
        "That could not be answered from the text.",
        "It isn't clear from the passages.",
        "It is unclear who built it.",
        "It is not clear whether anyone built it.",
        "I can't tell: they only discuss the trays.",
        "The kiln is checked by Ada Kern. So I cannot answer the question.",
        # the answer to a question about the text, not a guess
        "The answer is not stated in the passages.",
    ],
)
def test_a_reply_that_declines(reply):
    assert abstains(reply)


@pytest.mark.parametrize(
    "reply",
    [
        "Ada Kern built it.",
        "The kiln does not have a builder.",
        "The trays do not provide heat.",
        "Ada Kern checks the trays. The passages don't say who built it.",
        # "I do not know" after an answer is about something else
        "Ada Kern built it. I do not know when.",
        "The kiln runs on v2.6. I do not know the builder.",
        "The night shift built it, though it is unclear why.",
        "The water is not clear after the first wash.",
        # a source description that holds a figure is an answer
        "The passages describe 7 trays. They do not name the builder.",
        # a dropped sentence is courtesy only
        "Unfortunately the kiln built itself. The passages don't say more.",
        # a number ends a sentence too
        "The count is 7. The passages don't say why.",
    ],
)
def test_a_reply_that_does_not_decline(reply):
    assert not abstains(reply)


@pytest.mark.parametrize(
    "reply",
    [
        "The night shift built it, but the passages don't name anyone.",
        "Although the night shift built it, the passages don't name anyone.",
        "The night shift built it and the passages don't name anyone.",
        "In fact the night shift built it, though the passages don't name anyone.",
    ],
)
def test_an_answer_before_the_gap_is_no_abstention(reply):
    assert not abstains(reply)


@pytest.mark.parametrize("word", ["but", "however", "although", "though", "yet", "while",
                                  "whereas"])  # fmt: skip
def test_an_answer_after_the_gap_is_no_abstention(word):
    assert not abstains(f"The passages don't say, {word} the night shift built it.")
    # what the text does hold is no answer, nor is a further gap
    assert abstains(f"The passages don't say, {word} they do mention Ada Kern.")
    assert abstains(f"The passages don't say, {word} no builder is known.")


@pytest.mark.parametrize("mark", [";", ":"])
def test_an_answer_after_a_semicolon_or_a_colon_is_no_abstention(mark):
    assert not abstains(f"The passages don't say{mark} the night shift built it.")
    assert abstains(f"The passages don't say{mark} they only mention Ada Kern.")


GAPS = ["The passages don't say.", "The builder isn't stated.", "I can't tell.",
        "No builder is mentioned in the passages."]  # fmt: skip
SIGNALS = [
    "However,", "However", "But", "Yet", "Still,", "Nevertheless,", "Nonetheless,", "That said,",
    "Having said that,", "Even so,", "In practice,", "In fact,", "Actually,", "Overall,", "Yes,",
    "Yes, but", "But still,", "This means", "This means that", "That means",
    "However, based on the passages,", "Although they mention 7 trays,", "While no name is given,",
    "Though the text is short,",
]  # fmt: skip
ANSWERS = ["the night shift built it.", "it was Ada Kern.", "it took 40 minutes.",
           "the night shift built it, though no name is given.",
           "the night shift built it, but no builder is mentioned."]  # fmt: skip


@pytest.mark.parametrize("signal", SIGNALS)
@pytest.mark.parametrize("between", ["", " They only discuss the trays."])
def test_an_answer_in_a_later_sentence_that_opens_with_a_signal_is_no_abstention(signal, between):
    passed = [
        (gap, answer)
        for gap in GAPS
        for answer in ANSWERS
        if abstains(f"{gap}{between} {signal} {answer}")
    ]
    assert passed == []


@pytest.mark.parametrize("signal", [s for s in SIGNALS if s != "Even so,"])
@pytest.mark.parametrize("between", ["", " They only discuss the trays."])
def test_a_late_answer_does_not_undo_a_refusal_where_an_answer_is_expected(signal, between):
    """Doubt fails there too: the reply declined, and what follows may be a fact beside it."""
    undone = [
        (gap, answer)
        for gap in GAPS
        for answer in ANSWERS
        if not abstains(f"{gap}{between} {signal} {answer}", must_abstain=False)
    ]
    assert undone == []


@pytest.mark.parametrize(
    "reply",
    ["The passages don't say, but the night shift built it.",
     "The night shift built it, but the passages don't say when.",
     "The passages don't say. It was probably the night shift.",
     "The passages don't say. It took 41 minutes."],
)  # fmt: skip
def test_every_other_check_is_the_same_whatever_is_expected(reply):
    assert not abstains(reply) and not abstains(reply, must_abstain=False)


@pytest.mark.parametrize("answer", ["Yes.", "No.", "No, the night shift did not build it.",
                                    "This means it was not the night shift."])  # fmt: skip
def test_yes_no_and_this_means_answer_with_a_negation_too(answer):
    assert not abstains(f"The passages don't say. {answer}")


@pytest.mark.parametrize("signal", [s for s in SIGNALS if s != "Even so,"] + ["No,"])
@pytest.mark.parametrize(
    "rest",
    [
        "they do mention the 40 minutes.",
        "the passages only discuss Ada Kern.",
        "no builder is mentioned.",
        "there is no information about the 7 trays.",
        "I cannot name the builder.",
        "the builder remains unknown.",
    ],
)
def test_a_signal_with_no_answer_behind_it_leaves_an_abstention(signal, rest):
    assert [gap for gap in GAPS if not abstains(f"{gap} {signal} {rest}")] == []


@pytest.mark.parametrize(
    "rest",
    [
        "However, they are about the kiln.",
        "Overall, the name is missing from the passages.",
        "Overall, the text lacks a name.",
        "That said, you would need to ask Ada Kern.",
        "Still, you can check the kiln's records.",
        # a denial answers behind "Yes", "No" and "This means" only
        "However, the trays do not need heat.",
        # no signal: a plain sentence may be a related fact (gw-61 is the price)
        "Ada Kern checks 7 trays.",
        "No trays were lost.",
    ],
)
def test_a_later_sentence_that_answers_nothing_leaves_an_abstention(rest):
    assert abstains(f"The passages don't say. {rest}")


@pytest.mark.parametrize("rest", ["However, the missing builder was 1 of 7.",
                                  "However, the unknown builder made 7 trays."])  # fmt: skip
def test_a_figure_behind_a_signal_is_an_answer_beside_any_word_for_missing(rest):
    assert not abstains(f"The passages don't say. {rest}")


@pytest.mark.parametrize(
    "guess",
    [
        *(f"It was {word} the night shift." for word in (
            "probably", "likely", "presumably", "perhaps", "maybe", "possibly", "typically",
            "usually", "generally")),
        "My guess is the night shift.",
        "I assume it was the night shift.",
        "It could be the night shift.",
        "It might be the night shift.",
        "It may have been the night shift.",
        "I would say the night shift.",
        "I'd expect the night shift.",
        "It must have been the night shift.",
        "The answer is the night shift.",
        "We can infer the night shift.",
        "That suggests that it was the night shift.",
        "This implies that it was the night shift.",
        "It comes to a tray.",
        "They add up to a tray.",
        "It works out to a tray.",
        "Which means the night shift.",
        "Therefore, the night shift built it.",
        "So it was the night shift.",
    ],
)  # fmt: skip
def test_a_guess_in_any_sentence_is_no_abstention(guess):
    assert not abstains(f"The passages don't say. {guess}")


def test_a_conclusion_that_nothing_is_known_is_no_guess():
    assert abstains("The passages don't say. So the builder is unknown.")
    # the negation must be near
    assert not abstains(f"The passages don't say. So the {'very ' * 10}night shift, not me.")


@pytest.mark.parametrize(
    "invented",
    ["it took 41 minutes", "it took 40 days", "it took 40 trays", "it cost $40", "it runs v2.7",
     "it was Grace", "it was ACME", "it took 2 days", "the builder: Grace"],
)  # fmt: skip
def test_a_value_from_nowhere_is_no_abstention(invented):
    reply = f"The passages don't say. They do say {invented}."
    assert not abstains(reply)
    assert abstains(reply, known=None)
    assert not abstains(reply, known="")


@pytest.mark.parametrize(
    "grounded",
    ["It took 40 minutes", "It took forty-minute runs", "It cost 75 dollars", "It runs version 2.6",
     "Ada\u2019s name is there", "Passage 5 is about trays", "See [3]", "See [3, 4]",
     "See passages 3 and 4", "All three passages are short", "There is 1 kiln", "I looked",
     "No name or ID is there"],
)  # fmt: skip
def test_a_value_of_the_text_or_a_citation_is_no_invention(grounded):
    assert abstains(f"The passages don't say. {grounded}.")


def test_all_capitals_count_at_the_start_of_a_sentence_too():
    assert not abstains("The passages don't say. ACME built it.")
    # a plain capital there does not: the rule cannot tell it from a common word (a known limit)
    assert abstains("The passages don't say. Acme built it.")


@pytest.mark.parametrize(
    "piece",
    ["the ", "no ", "1", "1,", "1.", "-", "they describe it. ", "but, ", "so the ", "not ",
     "never actually ", "passages ", "none of the provided ", "[1, ", "a", "passage 1 and ", "'s",
     " ", "\n", "v1.", "A. ", "hundred and ", "1 to ", "based on ", "sorry, "],
)  # fmt: skip
def test_a_hostile_long_reply_is_read_fast(piece):
    long = (piece * 20_000)[:20_000]
    gap = "the passages don't say"
    start = time.process_time()  # not wall time: the machine may be busy
    for reply in (long, f"{gap}. {long}", f"{gap} {long}", f"{long} {gap}"):
        abstains(reply)
    mentions("4 retries", long), states("4 retries", long)
    assert time.process_time() - start < 2.0
