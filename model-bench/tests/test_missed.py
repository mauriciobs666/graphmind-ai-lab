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

import pytest
from conftest import hosted_fields, model_fields, run
from test_hosted_standalone import in_a_child

from modelbench import cli
from modelbench.lmstudio import ChatResult
from modelbench.packs import load_pack
from modelbench.results import (
    ItemReplies,
    ItemResult,
    ItemTiming,
    Reply,
    RunResult,
    load_history,
    store,
)
from modelbench.runner import _load_item_scorer

ROOT = Path(__file__).resolve().parents[1]
CHAT = "chat-responder-grounded-answers"
NLQ = "nlq-structured-query"
TOOLS = "tool-caller-shop-assistant"
UNDERSTANDING = "guard-judge-understanding"
GUARD = "guard-judge-synthetic"
JOIN_IN = "join-in-judge-synthetic"
MESSAGE_TYPE = "message-type-classifier-synthetic"
FIRST_HOSTED = f"{CHAT}-claude-haiku-5-5-2026-12-25T15:28:15Z-6a5d49"

RIGHT = {
    CHAT: lambda row: "I cannot find that." if row["mustAbstain"] else " ".join(row["mustContain"]),
    GUARD: lambda row: json.dumps({"decision": row["expected"]}),
    UNDERSTANDING: lambda row: json.dumps({"decision": row["expected"]}),
    JOIN_IN: lambda row: json.dumps({"reply": row["expected"]}),
    MESSAGE_TYPE: lambda row: json.dumps({"type": row["expected"]}),
    NLQ: lambda row: json.dumps(
        json.loads((ROOT / "packs" / NLQ / "reference_specs.json").read_text())[
            row["itemId"] if row["answerable"] else "nlq-28"
        ]
    ),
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


def a_run(root, pack_id, special, *, run_id="r1", surface="hosted-chat", when=None, keep=True):
    """Every item answered rightly but those in `special`, by item id."""
    pack = load_pack(root / "packs" / pack_id)
    scorer = _load_item_scorer(pack)
    items, kept = [], []
    for row in pack.iter_items():
        reply = special.get(row["itemId"]) or whole(RIGHT[pack_id](row))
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
        "Missed items: chat-responder-grounded-answers 0.1.0\n"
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
    assert "it has too many words; it is more than one paragraph" in shown["cr-04"]
    assert "lacks" not in shown["cr-04"]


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
    assert ends["cr-04"].endswith("Reply (cut off before its end, empty)")
    assert ends["cr-05"].endswith("Reply (empty)")
    assert ends["cr-07"].endswith("Reply (the model refused):\n    I can't.")
    assert ends["cr-08"].endswith("Reply (the model refused, empty)")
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
    assert "the scorer found no answer in the reply that it can read" in part


def a_tool_run(root, replies, outcomes):
    """Only the named conversations; `cleanThroughTurnH` decides."""
    items = [
        ItemResult(
            itemId=name, pairingKey=(name, "1", "3"), outcome=outcome,
            scoreable={"cleanThroughTurnH": outcome != "unrunnable"},
            counts={} if outcome == "unrunnable" else {"cleanThroughTurnH": int(outcome == "pass")},
            timing=None,
        )
        for name, outcome in outcomes.items()
    ]  # fmt: skip
    record(root, TOOLS, items, replies, run_id="t1", surface="hosted-chat",
           when="2026-12-25T10:00:00Z")  # fmt: skip


def test_a_conversation_reads_turn_by_turn(root, missed):
    asks = ("lookup_product_fact", '{"name": "Wireless Earbuds"}')
    replies = (
        ItemReplies("A-01", False, (
            whole("Let me look.", 1, [asks, ("view_cart", "{}")]), whole("They are $49.99.", 1),
            whole("", 2), cut("We ha", 3),
        )),
        ItemReplies("A-02", False, (cut("x", 1),)),
        ItemReplies("B-01", False, (whole("right"),)),
        ItemReplies("A-01", True, (whole("SAID IN THE REPEAT"),)),
    )  # fmt: skip
    a_tool_run(root, replies, {"A-02": "unrunnable", "B-01": "pass", "A-01": "fail"})
    text = missed(TOOLS)
    shown = entries(text)
    assert list(shown) == ["A-01", "A-02"]
    assert "The score looks at turns 1 to 4 of each conversation." in text
    assert "SAID IN THE REPEAT" not in text
    assert (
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
        "--- Turn 2 ---\n"
    ) in shown["A-01"]
    assert "Reply 1 of 1 (empty)\n--- Turn 3 ---\n" in shown["A-01"]
    assert "Reply 1 of 1 (cut off before its end):\n    We ha\n--- Turn 4 ---" in shown["A-01"]
    assert "Reply: none, the conversation ended before this turn" in shown["A-01"]
    assert "not scored, and not counted as wrong" in shown["A-02"]
    # a turn that needs no call
    assert "    That's exactly what I needed, thanks!\nExpected:\n    no tool call\n" in (
        shown["A-02"]
    )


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
    """Its misses are in the file: `groundingRate` 0 on these ten."""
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
    a_tool_run(root, (ItemReplies("A-01", False, (whole("", 1, [call]),)),), {"A-01": "fail"})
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
