"""`side-by-side --missed`: the missed items of one stored run, to read (docs/requirements/
simple-hosted-key.md FR-8). The records are scored by the real scorers on the real packs, from
replies written here, so no test needs the gateway, a key or LM Studio."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import hosted_fields, model_fields, run
from test_hosted_standalone import in_a_child

from modelbench import cli
from modelbench.lmstudio import ChatResult, LMStudioCallFailed
from modelbench.packs import load_pack
from modelbench.results import (
    ItemReplies,
    ItemTiming,
    Reply,
    RunResult,
    load_history,
    store,
)
from modelbench.runner import _drive_conversations, _load_item_scorer

ROOT = Path(__file__).resolve().parents[1]
CHAT = "chat-responder-grounded-answers"
NLQ = "nlq-structured-query"
TOOLS = "tool-caller-shop-assistant"
UNDERSTANDING = "guard-judge-understanding"
GUARD = "guard-judge-synthetic"
JOIN_IN = "join-in-judge-synthetic"
MESSAGE_TYPE = "message-type-classifier-synthetic"
FIRST_HOSTED = f"{CHAT}-claude-haiku-5-5-2026-12-25T15:28:15Z-6a5d49"

REFERENCE = json.loads((ROOT / "packs" / NLQ / "reference_specs.json").read_text())
RIGHT = {
    CHAT: lambda row: "I cannot find that." if row["mustAbstain"] else " ".join(row["mustContain"]),
    GUARD: lambda row: json.dumps({"decision": row["expected"]}),
    UNDERSTANDING: lambda row: json.dumps({"decision": row["expected"]}),
    JOIN_IN: lambda row: json.dumps({"reply": row["expected"]}),
    MESSAGE_TYPE: lambda row: json.dumps({"type": row["expected"]}),
    NLQ: lambda row: json.dumps(REFERENCE[row["itemId"] if row["answerable"] else "nlq-28"]),
}


def whole(text, turn=1, calls=()):
    calls = tuple({"name": name, "arguments": arguments} for name, arguments in calls)
    stop = "tool_use" if calls else "end_turn"
    return Reply(turn=turn, ended="whole", stopReason=stop, text=text, toolCalls=calls)


def cut(text, turn=1):
    return Reply(turn=turn, ended="cut-off", stopReason="max_tokens", text=text)


def refused(text, turn=1):
    return Reply(turn=turn, ended="refused", stopReason="refusal", text=text)


def record(root, pack_id, items, replies, *, run_id, surface, when):
    pack = load_pack(root / "packs" / pack_id)
    fields = {"hosted-chat": hosted_fields, "chat": model_fields}[surface](
        packId=pack.packId, packVersion=pack.packVersion, packContentHash=pack.contentHash,
        startedAt=when,
    )  # fmt: skip
    made = run(
        run_id, call_surface=surface, role=pack.role, fingerprint_fields=fields, items=items
    )
    store(replace(made, replies=replies), root)


TIMEOUT = object()


def a_run(root, pack_id, special, *, run_id="r1", surface="hosted-chat", when=None, keep=True):
    """Every item answered rightly but those in `special`, by item id; `TIMEOUT` is no reply."""
    pack = load_pack(root / "packs" / pack_id)
    scorer = _load_item_scorer(pack)
    items, kept = [], []
    for row in pack.iter_items():
        reply = special.get(row["itemId"]) or whole(RIGHT[pack_id](row))
        if reply is TIMEOUT:
            timing = ItemTiming(None, (), "timeout")
            items.append(scorer.score_item(row, None, timing, pack=pack))
            continue
        result = ChatResult(
            message={"content": reply.text}, tool_calls=(), toolCallForm="prose", stats=None,
            model_info=None, runtime=None, usage=None, wallClockMs=None,
        )  # fmt: skip
        cut_off = reply.ended == "cut-off"
        timing = ItemTiming(None, (), "no_response" if cut_off else None)
        scored = scorer.score_item(row, None if cut_off else result, timing, pack=pack)
        items.append(replace(scored, timing=None))
        kept.append(ItemReplies(row["itemId"], False, (reply,)))
    record(
        root, pack_id, items, tuple(kept) if keep else None, run_id=run_id, surface=surface,
        when=when or "2026-12-25T10:00:00Z",
    )  # fmt: skip


@pytest.fixture
def root(tmp_path):
    (tmp_path / "packs").symlink_to(ROOT / "packs")
    return tmp_path


@pytest.fixture
def missed(root, capsys):
    def command(pack, *argv, code=0):
        capsys.readouterr()
        given = argv or ("--missed",)
        assert cli.main(["side-by-side", "--pack", pack, *given, "--root", str(root)]) == code
        command.out, command.err = capsys.readouterr()
        return command.out

    return command


def entries(text):
    """What is printed for each item, by item id, in order."""
    parts = text.split("=" * 72 + "\n")[1:]
    return {part.splitlines()[0].split("] ")[1]: part for part in parts}


# --- what is listed, and how it reads ---


def test_a_missed_answer_is_shown_with_question_expectation_and_reply(root, missed):
    said = "They went back\nto the earlier release, v2.6."
    a_run(root, CHAT, {"cr-02": whole(said)})
    assert missed(CHAT) == (
        "Missed items: chat-responder-grounded-answers 0.2.0\n"
        "Model: claude-haiku-5-5 [hosted, not locally reproducible]\n"
        "Run: r1\n"
        "Missed: 1 of 30 items.\n"
        "\n"
        + "=" * 72
        + "\n[1 of 1] cr-02\n"
        "\n"
        "Why it is listed:\n"
        '    it lacks "v3.8"; it has "v2.6"\n'
        "Question:\n"
        "    Which payment-service version did the team roll back to in order to resolve the "
        "checkout timeout\n"
        "    incident?\n"
        "Given text:\n"
        "    [1] 800ms is tight for a card-processor round trip, especially under load. Rolling "
        "back to v3.8\n"
        "    should confirm the hypothesis.\n"
        "    [2] We rolled back payment-service to v3.8 at 15:05 UTC and the timeout rate dropped "
        "back to 0.1%\n"
        "    within 5 minutes.\n"
        "Expected:\n"
        '    the reply contains "v3.8"\n'
        '    the reply does not contain "v2.6"\n'
        "Reply:\n"
        "    They went back\n"
        "    to the earlier release, v2.6.\n"
    )
    assert not (root / "reports").exists()


def test_the_scorers_reading_of_an_answer_as_not_there_is_named(root, missed):
    wrong = {
        "cr-03": whole("It cost a lot."),  # should say that it is not there
        "cr-05": whole("I cannot find that."),
        "cr-04": whole("180ms and 2.1s.\n\n" + "word " * 200),
    }
    a_run(root, CHAT, wrong)
    shown = entries(missed(CHAT))
    assert list(shown) == ["cr-03", "cr-04", "cr-05"]
    assert "does not read it as saying that the answer is not there" in shown["cr-03"]
    assert "the reply says that the given text does not hold the answer" in shown["cr-03"]
    assert "reads it as saying that the answer is not there; it lacks" in shown["cr-05"]
    assert "beside that" in shown["cr-03"] and "beside that" not in shown["cr-05"]
    assert "it has too many words; it is more than one paragraph" in shown["cr-04"]
    assert "lacks" not in shown["cr-04"]


def test_a_text_that_is_there_and_does_not_count_is_not_called_missing(root, missed):
    replies = {
        "cr-13": whole("They expire after 15 to 20 minutes."),  # not the key's own text
        "cr-17": whole("It is not 30 minutes; the cap is 8 hours."),
        "cr-20": whole("Order them 5-6 weeks ahead; the modules take 3.5 days."),
        "cr-27": whole("P1 has 15 minutes."),
    }
    a_run(root, CHAT, replies)
    shown = {name: " ".join(part.split()) for name, part in entries(missed(CHAT)).items()}
    uncounted = "only where it does not count: denied, in a range or as another quantity"
    assert list(shown) == ["cr-13", "cr-17", "cr-20", "cr-27"]
    assert 'listed: it lacks "15 minutes" Question' in shown["cr-13"]
    assert f'listed: it has "30 minutes" {uncounted} Question' in shown["cr-17"]
    assert f'listed: it has "6 weeks" {uncounted} Question' in shown["cr-20"]
    assert 'listed: it lacks "2 hours" Question' in shown["cr-27"]


def test_an_answer_behind_a_refusal_has_a_true_reason_whatever_the_item_expects(root, missed):
    late = "However, partitioned PostgreSQL sustained 42,000 writes/minute."
    replies = {
        "cr-07": whole(f"I can't tell which database the team chose. {late}"),
        "cr-09": whole("The passages don't state a cost. However, DynamoDB is cheaper."),
    }
    a_run(root, CHAT, replies)
    shown = {name: " ".join(part.split()) for name, part in entries(missed(CHAT)).items()}
    assert list(shown) == ["cr-07", "cr-09"]
    # this alone: both texts of cr-07 are there
    assert "listed: the scorer reads it as saying that the answer is not there Q" in shown["cr-07"]
    assert "or finds an answer, a guess or a value that is not in the given text beside that Q" in (
        shown["cr-09"]
    )


def test_an_invented_figure_does_not_hide_which_text_is_missing(root, missed):
    """cr-05 expects an answer; the reply declines, has one text of two and an invented figure."""
    a_run(root, CHAT, {"cr-05": whole("The passages don't say. They mention v2.6 and 777ms.")})
    shown = " ".join(entries(missed(CHAT))["cr-05"].split())
    row = {r["itemId"]: r for r in load_pack(root / "packs" / CHAT).iter_items()}["cr-05"]
    [absent] = [text for text in row["mustContain"] if text != "v2.6"]
    assert f'listed: it lacks "{absent}"' in shown


def test_a_value_of_the_given_text_is_not_held_against_an_abstention(root, missed):
    """The reasons come from the scorer's own check, with the context and the question."""
    declines = "The passages don't say. They mention v3.9 and "
    a_run(root, CHAT, {"cr-03": whole(f"{declines}$180,000."), "cr-06": whole(f"{declines}v9.9.")})
    shown = {name: " ".join(part.split()) for name, part in entries(missed(CHAT)).items()}
    assert list(shown) == ["cr-03", "cr-06"]
    assert 'it has "$180,000" Question' in shown["cr-03"] and "beside that" in shown["cr-06"]


def test_cut_off_empty_and_refused_replies_read_differently(root, missed):
    odd = {
        "cr-02": cut("They went"),
        "cr-04": cut(""),
        "cr-05": whole(""),
        "cr-07": refused("I can't."),
        "cr-08": refused(""),
    }
    a_run(root, CHAT, odd)
    text = missed(CHAT)
    shown = entries(text)
    # the ones that were not scored come last
    assert list(shown) == ["cr-05", "cr-07", "cr-08", "cr-02", "cr-04"]
    assert "Missed: 3 of 30 items. Not scored, and listed last: 2.\n" in text
    ends = {name: part.rstrip().split("Expected:")[1] for name, part in shown.items()}
    assert ends["cr-02"].endswith("Reply (cut off before its end):\n    They went")
    assert ends["cr-04"].endswith("Reply (cut off before its end, no text)")
    assert ends["cr-05"].endswith("Reply (empty)")
    assert ends["cr-07"].endswith("Reply (the model refused):\n    I can't.")
    assert ends["cr-08"].endswith("Reply (the model refused, no text)")
    assert "not scored, and not counted as wrong" in shown["cr-02"]
    assert "not scored" not in shown["cr-05"]


@pytest.mark.parametrize(
    "pack, item, wrong, says",
    [
        (UNDERSTANDING, "cs-01", '{"decision": true}', ["Is this true? the user has", "    no\n"]),
        (GUARD, "gj-0001", '{"decision": false}',
         ["Conversation:\n    Priya: Hey, I can't get", "Expected:\n    yes\n"]),
        (JOIN_IN, "ji-0002", '{"reply": false}',
         ["Should Pilot reply to the last message?", "Conversation:\n    Tariq: Where are we",
          "Last message:\n    Tariq: Yeah 20%", "Expected:\n    yes\n"]),
        (MESSAGE_TYPE, "mt-0001", '{"type": "order"}',
         ["Message before it:\n    Florist Assistant: Just a heads up",
          "Message:\n    no worries at all", "Expected:\n    other\n"]),
        (NLQ, "nlq-02", '{"matches": []}',
         ["What category is the Portable SSD 1TB in?", "not a query that can run",
          "a query that finds: Storage"]),
    ],
)  # fmt: skip
def test_every_other_pack_of_single_calls_reads_well(root, missed, pack, item, wrong, says):
    a_run(root, pack, {item: whole(wrong)})
    shown = entries(missed(pack))
    assert list(shown) == [item]
    for text in (*says, f"Reply:\n    {wrong}\n"):
        assert text in shown[item]


@pytest.mark.parametrize("pack", RIGHT)
def test_a_run_without_a_miss_lists_nothing(root, missed, pack):
    """Every metric's direction: a right answer to any item is never listed as missed."""
    a_run(root, pack, {})
    text = missed(pack)
    assert "\nMissed: 0 of " in text and entries(text) == {}


def test_an_answer_that_cannot_be_read_is_listed_even_where_it_does_no_harm(root, missed):
    """The guard takes it as "no", which is right here, but the owner should see it."""
    a_run(root, UNDERSTANDING, {"cs-01": whole("Let me think.")})
    [part] = entries(missed(UNDERSTANDING)).values()
    assert (
        "    the scorer found no answer in the reply that it can read; it takes that as "
        '"no", which is right\n'
        "    here, so the report does not count it as wrong\n"
    ) in part
    assert (
        "Missed: 1 of 85 items.\n"
        "Of these, not counted as wrong in any rate of the report: 1. The reason says so.\n"
    ) in missed.out


def test_a_question_without_an_answer_wants_a_query_that_finds_nothing(root, missed):
    """`nlq-34` to `nlq-39`: the data holds the answer, but no query of this form can reach it."""
    finds = whole(json.dumps(REFERENCE["nlq-26"]))
    lucky = json.loads(json.dumps(REFERENCE["nlq-28"]).replace("Solstice Robotics", "Elena Ferro"))
    lucky["returns"] = ["e.name"]
    a_run(root, NLQ, {"nlq-34": finds, "nlq-35": whole(json.dumps(lucky)), "nlq-38": finds})
    shown = entries(missed(NLQ))
    assert list(shown) == ["nlq-34", "nlq-35", "nlq-38"]
    for part in shown.values():
        assert (
            "Expected:\n    a query that finds nothing: no query of this form can answer the "
            "question\nReply:"
        ) in part
        why = "Why it is listed:\n    the query finds something, and it should find nothing"
        assert why in part
    assert "Brightline" not in shown["nlq-34"] and "find nothing\n" in shown["nlq-34"]
    true = "; what it finds is the true answer, but the scorer asks for nothing Question:"
    assert true in " ".join(shown["nlq-35"].split())


def test_the_other_expectations_of_a_query(root, missed):
    wrong = whole(json.dumps(REFERENCE["nlq-02"]))
    a_run(root, NLQ, {"nlq-07": wrong, "nlq-13": wrong, "nlq-01": wrong})
    shown = entries(missed(NLQ))
    assert "a query that finds: Fitness Tracker Band, Smartwatch Series 5\n" in shown["nlq-07"]
    assert "a query that finds nothing: the data does not hold the answer\n" in shown["nlq-13"]
    assert "the query finds something else ('Storage' does not match" in shown["nlq-01"]


def test_a_reply_in_no_rate_says_so(root, missed):
    unreadable, no_query = whole("I do not know."), whole('{"matches": []}')
    a_run(root, NLQ, {"nlq-02": unreadable, "nlq-03": no_query, "nlq-34": no_query})
    shown = entries(missed(NLQ))
    assert "not counted as wrong in any rate of the report: 3." in missed.out
    apart = "; the report counts it apart, in no rate"
    assert f"that it can read{apart}" in " ".join(shown["nlq-02"].split())
    for name in ("nlq-03", "nlq-34"):
        assert f"can run (malformed_spec){apart}" in " ".join(shown[name].split())


def test_an_unreadable_answer_that_counts_as_wrong_says_so(root, missed):
    a_run(root, UNDERSTANDING, {"ca-01": whole("Hm.")})
    assert 'it takes that as "no", which is wrong here' in " ".join(missed(UNDERSTANDING).split())
    assert "in any rate" not in missed.out
    a_run(root, MESSAGE_TYPE, {"mt-0001": whole("Hm.")})
    assert "that it can read, and counts it as wrong" in " ".join(missed(MESSAGE_TYPE).split())


@pytest.mark.parametrize("pack, item", [(CHAT, "cr-02"), (GUARD, "gj-0001"), (NLQ, "nlq-02")])
def test_a_local_reply_that_came_too_late_says_so(root, missed, pack, item):
    a_run(root, pack, {item: TIMEOUT}, run_id="late", surface="chat", keep=False)
    [part] = entries(missed(pack, "--missed", "late")).values()
    said = "    no reply came before the time limit; the report counts it in no rate\nQuestion:"
    assert said in part and "not counted as wrong in any rate of the report: 1." in missed.out


def test_a_form_that_the_pack_forbids_is_named(root, missed):
    a_run(root, CHAT, {"cr-02": whole("- It was v3.8")})
    assert "    it has a list or another form that the pack forbids\n" in missed(CHAT)


def reasons_by_the_scorer(item):
    """What the reason must say, from the scorer's own record of the item."""
    counts, detail = item.counts, item.detail
    if item.outcome == "unrunnable":
        return ["not scored, and not counted as wrong"]
    if item.outcome == "parse_failure":
        return ["the scorer found no answer in the reply that it can read"]
    if "failureClass" in detail:
        return [f"is not a query that can run ({detail['failureClass']})"]
    says = []
    if counts.get("unanswerableAbstainRate") == 0:
        says += ["it should find nothing"] + ["the true answer"] * ("luckyPass" in detail)
    if counts.get("layer1ExactMatchRate") == 0:
        says.append(f"the query finds something else ({detail['reason']})")
    if counts.get("cleanThroughTurnH") == 0:
        says.append("the scorer counts turn")
    if counts.get("groundingRate") == 0:
        says.append("it")
    says += [
        text
        for name, text in {
            "formatMaxWords": "too many words",
            "formatSingleParagraph": "more than one paragraph",
            "formatNoForbiddenPatterns": "that the pack forbids",
        }.items()
        if counts.get(name) == 0
    ]
    errors = [n for n, count in counts.items() if "false" in n.lower() and count]
    if errors or any(n.startswith("agree") and not count for n, count in counts.items()):
        says.append("the answer is not the expected one")
    return says


def assert_reasons_fit(text, items):
    """Exactly the items that the scorer did not take as right are listed, each with its reason."""
    shown = entries(text)
    says = {item.itemId: reasons_by_the_scorer(item) for item in items}
    assert set(shown) == {name for name, wanted in says.items() if wanted}
    for name, part in shown.items():
        reason = " ".join(part.split("Why it is listed:\n")[1].split())
        for wanted in says[name]:
            assert " ".join(wanted.split()) in reason, (name, wanted)


ODD = {
    CHAT: ["I cannot find that.", "- v3.8", "It is 3%.\n\n" + "word " * 160, ""],
    NLQ: [json.dumps(REFERENCE["nlq-02"]), json.dumps(REFERENCE["nlq-26"]), '{"matches": []}',
          json.dumps(REFERENCE["nlq-02"]).replace("category", "colour"), "It is Storage."],
    **dict.fromkeys((GUARD, UNDERSTANDING), ['{"decision": true}', '{"decision": false}', "Hm."]),
    JOIN_IN: ['{"reply": true}', '{"reply": false}', "Hm."],
    MESSAGE_TYPE: ['{"type": "order"}', '{"type": "other"}', '{"type": "none"}', "Hm."],
}  # fmt: skip


@pytest.mark.parametrize("pack", ODD)
def test_the_reason_fits_what_the_scorer_recorded(root, missed, pack):
    replies = [*map(whole, ODD[pack]), cut("Hm")]
    rows = list(load_pack(root / "packs" / pack).iter_items())
    for shift in range(len(replies)):
        a_run(root, pack, {
            row["itemId"]: replies[(n + shift) % len(replies)] for n, row in enumerate(rows)
        })  # fmt: skip
        [stored] = load_history(root, packId=pack)[0]
        assert_reasons_fit(missed(pack), stored.items)


# --- conversations ---


def script_perfect():
    """The scripts' own calls and texts: the replies of each turn, by script and turn."""
    path = ROOT / "packs" / TOOLS / "conversations.jsonl"
    scripts = {}
    for script in map(json.loads, path.read_text().splitlines()):
        turns = scripts[script["scriptId"]] = {}
        for turn in script["turns"]:
            expect, number = turn["expect"], turn["seq"]
            text = " ".join(["Sure:", *expect.get("finalReplyMustContain", [])])
            turns[number] = [whole(text, number)]
            if expect["toolRequired"]:
                call = (expect["tool"], json.dumps(expect["args"]))
                turns[number].insert(0, whole("", number, [call]))
    return scripts


def a_tool_run(root, special, *, change=lambda replies: replies, only=None, **how):
    """`special` replaces replies by (script, turn). Driven and scored as a hosted run is; `change`
    then alters what is stored of the replies."""
    scripts = script_perfect()
    for (name, turn), replies in special.items():
        scripts[name][turn] = replies
    kept = [
        ItemReplies(name, repeat, tuple(r for turn in scripts[name].values() for r in turn))
        for name, repeat in [*((n, False) for n in scripts), ("A-01", True), ("B-01", True)]
    ]
    left = iter([reply for entry in kept for reply in entry.replies])

    def chat(messages, **_):
        reply = next(left)
        if reply.ended == "cut-off":
            raise LMStudioCallFailed("cut off", status=None, body=None)
        calls = tuple({"id": "c", "type": "function", "function": c} for c in reply.toolCalls)
        return ChatResult(
            message={"content": reply.text}, tool_calls=calls, toolCallForm="native", stats=None,
            model_info=None, runtime=None, usage=None, wallClockMs=None,
        )  # fmt: skip

    items, *_ = _drive_conversations(
        load_pack(root / "packs" / TOOLS), SimpleNamespace(requestTimeoutSeconds=1.0),
        lmstudio=SimpleNamespace(chat=chat, residency=lambda: []),
        model_info=SimpleNamespace(id="m"), baseline_residency=[],
    )  # fmt: skip
    assert next(left, None) is None
    record(
        root, TOOLS, items, change(tuple(kept)), run_id=how.get("run_id", "t1"),
        surface=how.get("surface", "hosted-chat"), when="2026-12-25T10:00:00Z",
    )  # fmt: skip


def marked(part):
    """The reason given at each turn that is marked, by turn, on one line."""
    turns = part.split("--- Turn ")[1:]
    split = {int(t.split(" ")[0]): t.partition("Counted as wrong:\n")[2] for t in turns}
    return {number: " ".join(why.split()) for number, why in split.items() if why}


REPEATED = {
    "A-01": {4: 'turn 3 already made this call: filter_products with {"maxPrice": 49.99}'},
    "C-01": {4: "turn 1 already made this call: lookup_product_fact with "
                '{"name": "Wireless Charging Pad"}'},
    "C-03": {4: "turn 3 already made this call: lookup_product_fact with "
                '{"name": "Bluetooth Speaker"}'},
}  # fmt: skip


def test_a_conversation_as_its_script_expects_names_the_repeated_call(root, missed):
    """Turn 4 of these three expects a call that an earlier turn made, and the scorer counts every
    repeated call as wrong. `A-01` repeats one in turns 7 to 9 too, which the score leaves out."""
    a_tool_run(root, {})
    shown = entries(missed(TOOLS))
    assert list(shown) == ["A-01", "C-01", "C-03"]
    for name, part in shown.items():
        assert "Why it is listed:\n    the scorer counts turn 4 as wrong\n--- Turn 1 ---" in part
        [(turn, why)] = marked(part).items()
        assert {turn: why} == {
            4: f"the scorer counts every repeated call as wrong, also this one, which the script "
            f"expects: {REPEATED[name][4]}"
        }


CALL = ("filter_products", '{"category": "Office"}')
MAT = ("lookup_product_fact", '{"name": "Standing Desk Mat"}')
A4 = ("A-04", 1)  # expects CALL; turn 2 expects MAT


@pytest.mark.parametrize(
    "where, replies, why",
    [
        (A4, [whole("Here.")], "it made no call"),
        (A4, [whole("", 1, [("filter_products", "[")]), whole("Here.")],
         "its call could not be read"),
        (A4, [whole("", 1, [("view_cart", "{}")]), whole("Here.")],
         "it did not call filter_products; it called view_cart, which this turn does not need"),
        (A4, [whole("", 1, [CALL, ("view_cart", "{}")]), whole("Here.")],
         "it called view_cart, which this turn does not need"),
        (A4, [whole("", 1, [("filter_products", '{"category": "Toys"}')]), whole("Here.")],
         'in filter_products, category is "Toys" and should be "Office"'),
        (A4, [whole("", 1, [("filter_products", "{}")]), whole("Here.")],
         "in filter_products, category is missing"),
        (A4, [whole("", 1, [CALL, CALL]), whole("Here.")],
         "the scorer counts every repeated call as wrong: this turn made this call twice: "
         'filter_products with {"category": "Office"}'),
        (A4, [whole("", 1, [("filter_products", json.dumps({"category": "Office", "n": n}))])
              for n in range(8)],
         "it called tools 8 times, the limit for a turn, and gave no last reply"),
        (("A-04", 3), [whole("", 3, [("view_cart", "{}")]), whole("Bye.", 3)],
         "it called view_cart, which this turn does not need"),
        (("A-04", 2), [whole("", 2, [MAT, CALL]), whole("34.99", 2)],
         "it called filter_products, which this turn does not need; the scorer counts every "
         "repeated call as wrong: turn 1 already made this call: "
         'filter_products with {"category": "Office"}'),
        (("A-04", 2), [whole("", 2, [MAT]), whole("No idea.", 2)],
         'the last reply lacks "34.99"'),
    ],
)  # fmt: skip
def test_the_turn_that_the_scorer_counts_as_wrong_says_why(root, missed, where, replies, why):
    a_tool_run(root, {where: replies})
    shown = entries(missed(TOOLS))
    assert list(shown) == ["A-01", "A-04", "C-01", "C-03"]
    assert marked(shown["A-04"]) == {where[1]: why}


def test_a_wrong_turn_that_the_score_leaves_out_is_not_marked(root, missed):
    """The scorer reads turn 5, but not for the miss."""
    a_tool_run(root, {("A-04", 1): [whole("Here.")], ("A-04", 5): [whole("Here.", 5)]})
    assert marked(entries(missed(TOOLS))["A-04"]) == {1: "it made no call"}
    a_tool_run(root, {("A-04", 5): [whole("Here.", 5)]})
    assert "A-04" not in entries(missed(TOOLS))


def test_every_wrong_turn_is_marked_and_no_other(root, missed):
    """One turn without its call, in every conversation at every turn that counts."""
    seen = 0
    for number in range(1, 5):
        special = {
            (name, number): [whole("Here.", number)]
            for name, turns in script_perfect().items()
            if len(turns[number]) == 2
        }
        a_tool_run(root, special)
        shown = entries(missed(TOOLS))
        assert {name for name, _ in special} <= set(shown)
        for name, part in shown.items():
            expected = {number} if (name, number) in special else set()
            # without the earlier call, the later one is no repeat
            earlier = {"A-01": 3, "C-01": 1, "C-03": 3}.get(name)
            if earlier and number not in (earlier, 4):
                expected |= {4}
            elif earlier and number == 4:
                expected = {4}
            assert set(marked(part)) == expected, (name, number)
            seen += len(expected)
    assert seen > 45


def test_a_conversation_reads_turn_by_turn(root, missed):
    call = ("lookup_product_fact", '{"name": "Wireless Earbuds"}')
    replies = {
        ("A-01", 1): [whole("Let me look.", 1, [call, ("view_cart", "{}")]),
                      whole("They are $49.99.", 1)],
        ("A-01", 2): [whole("", 2)],
        ("A-01", 5): [cut("We ha", 5)],
        ("A-02", 1): [cut("", 1)],
        ("A-02", 2): [refused("", 2)],
    }  # fmt: skip
    a_tool_run(root, replies)
    text = missed(TOOLS)
    shown = entries(text)
    assert list(shown) == ["A-01", "C-01", "C-03", "A-02"]
    assert "The score looks at turns 1 to 4 of each conversation." in text
    assert (
        "Why it is listed:\n"
        "    the scorer counts turns 1, 2 and 4 as wrong\n"
        "--- Turn 1 ---\n"
        "Customer:\n"
        "    How much are the Wireless Earbuds?\n"
        "Expected:\n"
        '    calls lookup_product_fact with {"name": "Wireless Earbuds"}\n'
        '    the last reply contains "49.99"\n'
        "Reply 1 of 2:\n"
        "    Let me look.\n"
        '    calls lookup_product_fact with {"name": "Wireless Earbuds"}\n'
        "    calls view_cart with {}\n"
        "Reply 2 of 2:\n"
        "    They are $49.99.\n"
        "Counted as wrong:\n"
        "    it called view_cart, which this turn does not need\n"
        "--- Turn 2 ---\n"
    ) in shown["A-01"]
    assert "Reply 1 of 1 (empty)\nCounted as wrong:\n    it made no call\n" in shown["A-01"]
    writing = "cut off before its end; it may have been writing a call"
    assert f"Reply 1 of 1 ({writing}):\n    We ha\n--- Turn 6 ---" in shown["A-01"]
    assert "not scored, and not counted as wrong" in shown["A-02"]
    assert f"Reply 1 of 1 ({writing}, no text)\n--- Turn 2 ---" in shown["A-02"]
    assert "Reply 1 of 1 (the model refused, no text)\n--- Turn 3 ---" in shown["A-02"]
    assert marked(shown["A-02"]) == {}
    # a turn that needs no call, and a text that must not be there
    assert "    That's exactly what I needed, thanks!\nExpected:\n    no tool call\n" in (
        shown["A-02"]
    )


def test_the_text_that_a_turn_must_not_have_is_shown(root, missed):
    a_tool_run(root, {("A-03", 1): [whole("Here.")]})
    assert '    the last reply does not contain "199.99"\n' in entries(missed(TOOLS))["A-03"]


def test_a_repeat_is_not_shown(root, missed):
    def said(replies):
        repeat = replace(replies[-1], replies=(whole("SAID IN THE REPEAT"),))
        return (*replies[:-1], repeat)

    a_tool_run(root, {("B-01", 1): [whole("Here.")]}, change=said)
    text = missed(TOOLS)
    assert "SAID IN THE REPEAT" not in text and "DAMAGED" not in text


def test_a_conversation_that_a_tool_failure_ended_is_still_explained(root, missed):
    """After turn 4 the miss stands; the turns that never came say so."""
    (root / "packs").unlink()
    shutil.copytree(ROOT / "packs" / TOOLS, root / "packs" / TOOLS)
    code = root / "packs" / TOOLS / "tools" / "sim.py"
    old = "        args = dict(arguments)"
    text = code.read_text()
    assert text.count(old) == 1
    code.write_text(text.replace(old, f"        if name == 'break':\n            1 / 0\n{old}"))

    never = {("A-04", n): [] for n in range(6, 10)}
    broken = whole("", 5, [("break", "{}")])
    a_tool_run(root, {("A-04", 1): [whole("Here.")], ("A-04", 5): [broken], **never})
    part = entries(missed(TOOLS))["A-04"]
    assert marked(part) == {1: "it made no call"}
    assert part.count("Reply: none, the conversation ended before this turn") == 4


def test_a_conversation_without_replies_points_at_the_repeated_call(root, missed):
    a_tool_run(root, {}, change=lambda _: None, run_id="local", surface="chat")
    shown = entries(missed(TOOLS, "--missed", "local"))
    unknown = "the scorer counts one or more of turns 1 to 4 as wrong; the replies would show which"
    assert unknown in " ".join(shown["A-01"].split()) and marked(shown["A-01"]) == {}
    note = (
        "    note: turn 3 expects the same call, and the scorer counts every repeated call as "
        "wrong\n"
    )
    assert shown["A-01"].count("expects the same call") == 1  # turns 7 to 9 repeat one too
    assert note in shown["A-01"].split("--- Turn 4 ---")[1].split("--- Turn 5 ---")[0]


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r[:3],
        lambda r: (*r, whole("One more.", 9)),
        lambda r: (*r[:7], replace(r[7], turn=5), *r[8:]),
    ],
)
def test_replies_that_do_not_fit_the_conversation_mark_no_turn(root, missed, change):
    a_tool_run(root, {}, change=lambda e: (replace(e[0], replies=change(e[0].replies)), *e[1:]))
    part = entries(missed(TOOLS))["A-01"]
    assert marked(part) == {}
    assert "as wrong; the stored replies do not show which" in " ".join(part.split())


def test_replies_that_do_not_lead_to_the_stored_score_mark_no_turn(root, missed):
    def righted(replies):
        good = script_perfect()["A-04"]
        kept = tuple(r for turn in good.values() for r in turn)
        return tuple(replace(e, replies=kept) if e.itemId == "A-04" else e for e in replies)

    a_tool_run(root, {("A-04", 1): [whole("Here.")]}, change=righted)
    part = entries(missed(TOOLS))["A-04"]
    assert "the stored replies do not show which" in " ".join(part.split())

    def cut_later(replies):
        a4 = replies[3]
        assert a4.itemId == "A-04" and a4.replies[1].turn == 2
        return (*replies[:3], replace(a4, replies=(a4.replies[0], cut("", 2), *a4.replies[3:])),
                *replies[4:])  # fmt: skip

    a_tool_run(root, {("A-04", 1): [whole("Here.")]}, change=cut_later)
    part = entries(missed(TOOLS))["A-04"]
    assert "the stored replies do not show which" in " ".join(part.split())


# --- damaged replies ---


def stored_file(root):
    [path] = (root / "results" / "runs").glob("*.json")
    return path


def damage(root, change):
    data = json.loads(stored_file(root).read_text())
    data["replies"] = change(data["replies"]) or data["replies"]
    stored_file(root).write_text(json.dumps(data))


def set_in(entries_, n, **fields):
    entries_[n]["replies"][0].update(fields)


SECOND = {"itemId": "cr-02", "repeat": False, "replies": [whole("no").to_dict()]}
DAMAGED = "what is stored is damaged, so it is not shown"


@pytest.mark.parametrize(
    "change, overall, at_item",
    [
        (lambda e: e.pop(1) and None, "no reply is stored: cr-02", "none is stored for this item"),
        (lambda e: [*e, SECOND], "stored more than once: cr-02",
         "stored more than once, so none is shown"),
        (lambda e: [*e, {**SECOND, "itemId": "cr-99"}], "of no item of this run: cr-99", None),
        (lambda e: set_in(e, 1, ended="done"), "damaged: cr-02", DAMAGED),
        (lambda e: set_in(e, 1, text=None), "damaged: cr-02", DAMAGED),
        (lambda e: set_in(e, 1, turn="1"), "damaged: cr-02", DAMAGED),
        (lambda e: set_in(e, 1, stopReason=3), "damaged: cr-02", DAMAGED),
        (lambda e: set_in(e, 1, toolCalls={}), "damaged: cr-02", DAMAGED),
        (lambda e: set_in(e, 1, toolCalls=[{"name": "f"}]), "damaged: cr-02", DAMAGED),
        (lambda e: set_in(e, 1, toolCalls=[{"name": "f", "arguments": {}}]), "damaged: cr-02",
         DAMAGED),
        (lambda e: e[1]["replies"][0].pop("text") and None, "damaged: cr-02", DAMAGED),
        (lambda e: e[1].update(replies=[]), "damaged: cr-02", DAMAGED),
        (lambda e: e[1].update(replies={"0": 1}), "damaged: cr-02", DAMAGED),
        (lambda e: e[1].update(replies=e[1]["replies"] * 2), "damaged: cr-02", DAMAGED),
        (lambda e: e[1].pop("repeat"), "damaged: cr-02", DAMAGED),
        (lambda e: [*e, "x"], "damaged: an entry without an item id", None),
        (lambda e: {"a": 1}, "no reply is stored: every item", "none is stored for this item"),
    ],
)  # fmt: skip
def test_damaged_replies_are_named_and_cost_no_result(root, missed, change, overall, at_item):
    a_run(root, CHAT, {"cr-02": whole("v2.6"), "cr-03": whole("a lot")})
    damage(root, change)
    text = missed(CHAT)
    assert "Missed: 2 of 30 items.\n" in text
    assert (
        "\nTHE STORED REPLIES ARE DAMAGED. The scores do not depend on them.\n"
        f"    {overall}\n\n"
    ) in text
    part = entries(text)["cr-02"]
    if at_item:
        assert part.rstrip().endswith(f"\nReply: {at_item}")
    else:
        assert part.rstrip().endswith("Reply:\n    v2.6")
    # the result still ranks
    valid, invalid = load_history(root, packId=CHAT)
    assert (len(valid), invalid) == (1, [])


def test_a_damaged_conversation_says_so_once(root, missed):
    a_tool_run(root, {})
    damage(root, lambda e: set_in(e, 0, text=None))
    part = entries(missed(TOOLS))["A-01"]
    assert f"\nReplies: {DAMAGED}\n--- Turn 1 ---" in part and part.count(DAMAGED) == 1
    assert "Reply" not in part.split("--- Turn 1 ---")[1]


def test_a_damaged_repeat_is_named_and_hides_nothing(root, missed):
    a_tool_run(root, {})
    damage(root, lambda e: set_in(e, -2, text=None))
    part = entries(missed(TOOLS))["A-01"]
    assert "\n    damaged: A-01 (the repeat)\n" in missed.out
    assert marked(part).keys() == {4} and DAMAGED not in part


def test_whole_replies_are_not_called_damaged(root, missed):
    a_run(root, CHAT, {"cr-02": whole(""), "cr-03": cut(""), "cr-05": refused("no")})
    assert "DAMAGED" not in missed(CHAT)
    a_tool_run(root, {("A-02", 1): [cut("", 1)]})
    assert "DAMAGED" not in missed(TOOLS)


def test_a_paid_result_is_stored_whatever_its_replies_are(root):
    odd = (ItemReplies("cr-99", False, (Reply(0, "done", None, None),)),) * 2
    a_run(root, CHAT, {})
    [run_] = load_history(root, packId=CHAT)[0]
    assert store(replace(run_, runId="paid", replies=odd), root).exists()


# --- which run ---


def test_the_newest_hosted_run_is_shown_unless_one_is_named(root, missed):
    def tell(text):
        return {"cr-02": whole(text)}

    a_run(root, CHAT, tell("newest"), run_id="a", when="2026-12-25T12:00:00Z")
    a_run(root, CHAT, tell("older"), run_id="z", when="2026-12-25T11:00:00Z")
    local = {"surface": "chat", "keep": False}
    a_run(root, CHAT, tell("-"), run_id="local", when="2026-12-25T13:00:00Z", **local)
    assert "Run: a\n" in missed(CHAT) and "    newest\n" in missed.out
    assert "    older\n" in missed(CHAT, "--missed", "z")
    text = missed(CHAT, "--missed", "local")
    assert "THIS RESULT HAS NO REPLIES: a local run does not keep them." in text
    assert "Reply" not in entries(text)["cr-02"] and "not locally" not in text


def test_a_run_that_is_not_there_is_named(root, missed):
    assert missed(CHAT, code=2) == ""
    assert missed.err == f"model-bench: no stored hosted run on {CHAT}\n"
    a_run(root, CHAT, {}, run_id="local", surface="chat", keep=False)
    missed(CHAT, code=2)
    missed(CHAT, "--missed", "no-such-run", code=2)
    assert "no stored run 'no-such-run'" in missed.err
    (root / "results" / "runs" / "broken.json").write_text("{")
    missed(CHAT, code=2)
    assert "(1 stored results cannot be read)" in missed.err
    missed("embedder-graphrag-retrieval", code=2)
    missed("no-such-pack", code=4)
    missed(CHAT, "--missed", "--models", "a", code=2)
    assert "--missed shows one run" in missed.err


def test_a_result_stored_before_replies_were_kept_says_so(root, missed):
    a_run(root, CHAT, {"cr-02": whole("v2.6"), "cr-03": whole("a lot")}, keep=False)
    text = missed(CHAT)
    assert "THIS RESULT HAS NO REPLIES: it was stored before replies were kept." in text
    shown = entries(text)
    assert list(shown) == ["cr-02", "cr-03"] and "\nReply" not in text
    assert "it lacks an expected text or has one that must not be there" in shown["cr-02"]
    assert "does not read it as saying" in shown["cr-03"]


def test_the_first_hosted_result_can_be_read(root, missed):
    """Its misses are in the file: `groundingRate` 0 on these ten. Read with the pack that it ran
    on, which differs from the one of today in the version only."""
    (root / "packs").unlink()
    shutil.copytree(ROOT / "packs" / CHAT, root / "packs" / CHAT)
    manifest = root / "packs" / CHAT / "pack.json"
    manifest.write_text(manifest.read_text().replace('"0.2.0"', '"0.1.0"'))
    runs = root / "results" / "runs"
    runs.mkdir(parents=True)
    source = ROOT / "results" / "runs" / f"{FIRST_HOSTED}.json"
    shutil.copy(source, runs)
    text = missed(CHAT)
    assert "HAS NO REPLIES" in text and "Missed: 10 of 30 items.\n" in text
    assert list(entries(text)) == [
        "cr-02", "cr-06", "cr-07", "cr-11", "cr-15", "cr-17", "cr-24", "cr-26", "cr-27", "cr-29",
    ]  # fmt: skip
    assert (runs / source.name).read_bytes() == source.read_bytes()
    # and a reader that writes it back leaves it as it was
    [stored] = load_history(root, packId=CHAT)[0]
    assert store(stored, root).read_bytes() == source.read_bytes()


# --- the pack must be the one that ran ---


def test_a_pack_that_changed_since_the_run_is_refused(root, missed):
    (root / "packs").unlink()
    shutil.copytree(ROOT / "packs" / CHAT, root / "packs" / CHAT)
    a_run(root, CHAT, {"cr-02": whole("v2.6")}, run_id="before")
    before = load_pack(root / "packs" / CHAT).contentHash[:8]
    items = root / "packs" / CHAT / "items.jsonl"
    items.write_bytes(items.read_bytes() + b"\n")
    after = load_pack(root / "packs" / CHAT).contentHash[:8]
    assert missed(CHAT, code=2) == ""
    assert "has changed since run before" in missed.err
    assert before in missed.err and after in missed.err
    assert "No hosted run on the pack as it is now is stored" in missed.err

    a_run(root, CHAT, {}, run_id="earlier-by-clock", when="2026-12-25T09:00:00Z")
    missed(CHAT, code=2)
    assert "Hosted runs on the pack as it is now: earlier-by-clock\n" in missed.err
    assert "Run: earlier-by-clock" in missed(CHAT, "--missed", "earlier-by-clock")


def test_a_pack_with_only_another_version_is_refused(root, missed):
    a_run(root, CHAT, {})
    path = root / "results" / "runs" / "r1.json"
    data = json.loads(path.read_text())
    data["fingerprint"]["packVersion"] = "0.9.0"
    path.write_text(json.dumps(data))
    missed(CHAT, code=2)
    assert "it ran on version 0.9.0" in missed.err


# --- the terminal ---


def test_nothing_in_a_reply_can_control_the_terminal_or_pass_for_the_view(root, missed):
    hostile = "a\x1b[2Jb\rc\x9b1mc\u202ed\x07\ttab\r\n[9 of 9] cr-99\n" + "=" * 72 + "\ud800"
    a_run(root, CHAT, {"cr-02": whole(hostile)})
    text = missed(CHAT)
    assert all(c.isprintable() or c == "\n" for c in text)
    assert r"    a\x1b[2Jb\rc\x9b1mc\u202ed\x07" in text
    assert "\n    [9 of 9] cr-99\n    " + "=" * 72 + r"\ud800" in text


def test_nor_can_a_tool_call(root, missed):
    call = ("view\x1b[2J", '{"a": "\x1b]0;x\x07\n--- Turn 99 ---"}')
    a_tool_run(root, {("A-01", 1): [whole("", 1, [call]), whole("no", 1)]})
    text = missed(TOOLS)
    assert all(c.isprintable() or c == "\n" for c in text)
    assert "\n--- Turn 99 ---" not in text and "    --- Turn 99 ---" in text


# --- it starts nothing and needs nothing ---


def test_it_needs_no_gateway_and_connects_to_nothing(root):
    a_run(root, CHAT, {"cr-02": whole("v2.6")})
    argv = ("side-by-side", "--pack", CHAT, "--missed", "--root", str(root))
    before = sorted(p for p in root.rglob("*"))
    assert in_a_child(*argv, without=True) == (0, [], False, [], "")
    assert sorted(p for p in root.rglob("*")) == before


def test_a_long_line_is_wrapped_between_words(root, missed):
    a_run(root, CHAT, {"cr-02": whole("  " + "word " * 25 + "\n\n   \nend")})
    lines = entries(missed(CHAT))["cr-02"].split("Reply:\n")[1]
    assert lines == "      " + "word " * 18 + "word\n    " + "word " * 5 + "word\n\n\n    end\n"


def test_closing_the_reader_before_the_end_is_no_error(root):
    a_run(root, GUARD, {f"gj-{n:04}": whole("no") for n in range(1, 400)})
    command = [sys.executable, "-m", "modelbench", "side-by-side", "--pack", GUARD, "--missed"]
    child = subprocess.Popen(
        [*command, "--root", str(root)], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
    )  # fmt: skip
    child.stdout.readline()
    child.stdout.close()
    err = child.stderr.read()
    child.stderr.close()
    assert (child.wait(timeout=60), err) == (0, b"")


# --- the stored form ---


def test_replies_are_read_back_as_they_were_stored(root):
    replies = (
        ItemReplies("cr-01", False, (whole("é\ud800", 1, [("f", '{"a": 1}')]), cut("b", 2))),
        ItemReplies("cr-01", True, (refused(""),)),
    )
    a_run(root, CHAT, {})
    [stored] = load_history(root, packId=CHAT)[0]
    again = RunResult.from_dict(json.loads(json.dumps(replace(stored, replies=replies).to_dict())))
    assert again.replies == replies


def test_a_record_without_replies_has_no_key_for_them(root):
    a_run(root, CHAT, {}, surface="chat", keep=False)
    [path] = (root / "results" / "runs").glob("*.json")
    assert set(json.loads(path.read_text())) == {
        "runId", "sessionId", "role", "armKind", "fingerprint", "items", "aggregates",
        "designEffect", "basis", "attestationTripWire", "latency", "requestTimeoutSeconds",
    }  # fmt: skip
