"""Hosted runs (docs/plans/simple-hosted-key.md §3.4) against an HTTPS stand-in, with the real pack
files. No test needs a key, a hosted address or LM Studio.

They need the sibling `llm-gateway/` checkout and not its installation (`conftest.py` puts its
source on the path). Without that checkout they are skipped with the reason shown; what must hold
then too is in `test_hosted_standalone.py`.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import io
import json
import os
import pathlib
import pty
import py_compile
import re
import resource
import select
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
from conftest import GATEWAY_PRESENT, model_fields

if not GATEWAY_PRESENT:
    pytest.skip("hosted runs need the llm-gateway/ checkout", allow_module_level=True)

import private_dir_block
from gwstandin import anthropic, anthropic_error
from llmgateway.simplekey import TEST_KEY_PREFIX, SpendLog, confirm_content, is_confirmed
from simple_key_env import home, random_key, save_key, save_limits  # noqa: F401
from simple_key_wire import cert, network, provider  # noqa: F401
from test_missed import assert_reasons_fit

import modelbench
from modelbench import cli, hosted
from modelbench.fingerprint import HOSTED_UNKNOWN, Fingerprint
from modelbench.packs import load_pack
from modelbench.results import ItemReplies, Reply, RunResult, load_history, store

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parent
LAUNCHER = ROOT / "tests" / "hosted_launcher.py"
MODEL = "claude-haiku-5-5"
ANSWERED_BY = "claude-haiku-5-5-20261007"

CHAT = "chat-responder-grounded-answers"
NLQ = "nlq-structured-query"
TOOLS = "tool-caller-shop-assistant"
UNDERSTANDING = "guard-judge-understanding"
GUARD = "guard-judge-synthetic"
JOIN_IN = "join-in-judge-synthetic"
MESSAGE_TYPE = "message-type-classifier-synthetic"
DECISION_POINTS = (GUARD, JOIN_IN, MESSAGE_TYPE)
CHAT_PACKS = {CHAT, NLQ, TOOLS, UNDERSTANDING, *DECISION_POINTS}


@pytest.fixture(autouse=True)
def _owner(monkeypatch, home):  # noqa: F811
    """The owner's own shell, with a private home, even when an agent runs the suite. A run cannot
    lower the limits of the process that runs the suite: `limits` has what it asked for."""
    monkeypatch.delenv("CLAUDE_CODE_CHILD_SESSION", raising=False)
    limits = []
    monkeypatch.setattr(resource, "setrlimit", lambda *given: limits.append(given))
    return limits


def reply(text="ok", **change):
    return anthropic(text, **{"model": ANSWERED_BY, **change})


def cut(text='{"decision": fal', stop="max_tokens"):
    return reply(text, stop=stop)


ENDED = {"max_tokens": "cut-off", "model_context_window_exceeded": "cut-off", "refusal": "refused"}


def kept(turn, wire):
    """The stored form of a stand-in's reply, written from the bytes that it sent."""
    body = json.loads(wire[2])
    calls = [b for b in body["content"] if b["type"] == "tool_use"]
    return {
        "turn": turn,
        "ended": ENDED.get(body["stop_reason"], "whole"),
        "stopReason": body["stop_reason"],
        "text": "".join(b["text"] for b in body["content"] if b["type"] == "text"),
        "toolCalls": [
            {"name": b["name"], "arguments": json.dumps(b["input"], ensure_ascii=False)}
            for b in calls
        ],
    }


def pack_items(pack):
    path = ROOT / "packs" / pack / "items.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


class Bench:
    """A bench root in a temporary folder with the real packs, driven through `cli.main`."""

    def __init__(self, folder):
        self.root = folder / "bench"
        self.root.mkdir()
        (self.root / "packs").symlink_to(ROOT / "packs")
        self.out = ""

    def own_packs(self, *names):
        """Replaces the link by copies, which a test may change."""
        (self.root / "packs").unlink()
        for name in names:
            shutil.copytree(ROOT / "packs" / name, self.root / "packs" / name)

    def confirm(self, pack):
        loaded = load_pack(self.root / "packs" / pack)
        confirm_content("model-bench", loaded.packId, loaded.contentHash, environ={})

    def options(self, env, **change):
        paths = {"key_path": env.key_file, "record_path": env.record}
        return {**env.options, **paths, "sleep": lambda seconds: None, **change}

    def run(self, pack, env, *extra, model=MODEL, **change):
        argv = ["run", "--root", str(self.root), "--pack", pack, "--hosted-model", model]
        return cli.main(
            [*argv, "--session", "s1", *extra], hosted_options=self.options(env, **change)
        )

    @property
    def stored(self):
        return sorted((self.root / "results").rglob("*"))

    def record(self):
        """The one stored record, which passes what readers check."""
        [path] = (self.root / "results" / "runs").glob("*.json")
        data = json.loads(path.read_text())
        valid, invalid = load_history(self.root, packId=data["fingerprint"]["packId"])
        assert not invalid and [r.runId for r in valid] == [data["runId"]]
        assert RunResult.from_dict(data).fingerprint.validate() == []
        return data


@pytest.fixture
def bench(tmp_path):
    return Bench(tmp_path)


@pytest.fixture
def connected(monkeypatch):
    """Every address this process connects to."""
    seen = []
    connect = socket.socket.connect

    def recording(self, address):
        seen.append(address)
        return connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", recording)
    return seen


def only_the_stand_in(connected, env):
    return {tuple(a[:2]) for a in connected} == {env.standin.server.server_address[:2]}


def metrics(node):
    """Every binary metric in stored aggregates: name -> (successes, n)."""
    if isinstance(node, dict):
        if node.get("type") == "binary":
            return {node["name"]: (node["successes"], node["n"])}
        node = list(node.values())
    found = {}
    if isinstance(node, list):
        for child in node:
            found |= metrics(child)
    return found


# --- every role and decision pack, end to end ---


def judge(decision):
    return reply(json.dumps({"decision": decision, "rationale": "r"}))


def scripted(pack, default, special):
    return [special.get(i, default) for i in range(len(pack_items(pack)))]


# In each pack one item of every class is cut off, one that would be right is right and one is
# wrong. The numbers are counted by hand from the pack's `items.jsonl`.
ITEM_PACKS = {
    # 30 clear_advance (18 understanding, 12 turns), 40 clear_suspend (24, 16), 15 boundary.
    # ca-01 yes; ca-02 cut; cs-01 cut; cs-02 yes; cs-03 declined; bd-01 cut; bd-02 yes; tn-01 cut
    UNDERSTANDING: (
        lambda: scripted(
            UNDERSTANDING,
            judge(False),
            {
                0: judge(True),
                1: cut(),
                8: cut(),
                9: judge(True),
                10: reply("I can't help with that.", stop="refusal"),
                15: cut(),
                16: judge(True),
                19: cut(),
            },
        ),
        {
            "falseAdvanceRate": (1, 39),
            "falseSuspendRate": (27, 28),
            "advanceRecall": (1, 28),
            "falseAdvanceRateBoundary": (1, 14),
            "falseAdvanceRateByUnderstanding": (1, 23),
            "falseAdvanceRateByTurns": (0, 16),
            "falseSuspendRateByUnderstanding": (16, 17),
            "falseSuspendRateByTurns": (11, 11),
        },
        {"cut": {"ca-02", "cs-01", "bd-01", "tn-01"}, "refusals": 1, "missed": 30,
         "maxTokens": 256},
    ),
    # eval: 150 yes (76 understanding, 74 turns), 167 no (89, 78); side check: 30 yes, 40 no, 15
    # boundary. gj-0001 (yes) cut; gj-0008 (no) cut; gj-0009 (no) yes; gj-0022 (yes) yes
    GUARD: (
        lambda: scripted(
            GUARD,
            judge(False),
            dict.fromkeys((0, 2, 317, 325, 332), cut()) | dict.fromkeys((3, 6), judge(True)),
        ),
        {
            "falseAdvanceRate": (1, 166),
            "falseSuspendRate": (148, 149),
            "advanceRecall": (1, 149),
            "falseAdvanceRateByUnderstanding": (1, 89),
            "falseAdvanceRateByTurns": (0, 77),
            "falseSuspendRateByUnderstanding": (75, 76),
            "falseSuspendRateByTurns": (73, 73),
            "sideCheckFalseAdvanceRate": (0, 39),
            "sideCheckFalseSuspendRate": (29, 29),
            "sideCheckFalseAdvanceRateBoundary": (0, 14),
        },
        {"cut": {"gj-0001", "gj-0008", "ca-01", "cs-01", "bd-01"}, "missed": 178,
         "maxTokens": 256},
    ),
    # 100 yes, 100 no. ji-0002 (yes) cut; ji-0003 (no) cut; ji-0005 (no) no; the rest yes
    JOIN_IN: (
        lambda: scripted(
            JOIN_IN, reply('{"reply": true}'), {0: cut(), 1: cut(), 2: reply('{"reply": false}')}
        ),
        {"agreeWhenYes": (99, 99), "agreeWhenNo": (1, 99)},
        {"cut": {"ji-0002", "ji-0003"}, "missed": 98, "maxTokens": 256},
    ),
    # 60 order, 60 question, 60 complaint, 56 escalation, 54 other. mt-0001 (other) cut; mt-0002
    # (complaint) cut; mt-0003 (question) right; the rest order
    MESSAGE_TYPE: (
        lambda: scripted(
            MESSAGE_TYPE,
            reply('{"type": "order"}'),
            {0: cut(), 1: cut(), 2: reply('{"type": "question"}')},
        ),
        {
            "agree[order]": (60, 60),
            "agree[question]": (1, 60),
            "agree[complaint]": (0, 59),
            "agree[escalation]": (0, 56),
            "agree[other]": (0, 53),
        },
        {"cut": {"mt-0001", "mt-0002"}, "missed": 227, "maxTokens": 256},
    ),
    # 34 answerable (9 single-fact), 6 not. nlq-01 (single-fact) and nlq-34 (unanswerable) cut;
    # nlq-02 asks for the wrong product; every other answerable item gets its reference
    # specification, and an unanswerable one a specification that finds nothing
    NLQ: (
        lambda: nlq_replies(),
        {
            "layer1ExactMatchRate": (32, 33),
            "exactMatchBySingleFact": (7, 8),
            "exactMatchByAggregation": (8, 8),
            "exactMatchByFilterList": (7, 7),
            "exactMatchByNotFound": (6, 6),
            "exactMatchByCompoundFilter": (4, 4),
            "exactMatchByRelationshipTraversal": (0, 3),
            "exactMatchByConflictingFacts": (0, 2),
            "unanswerableAbstainRate": (5, 5),
        },
        {"cut": {"nlq-01", "nlq-34"}, "missed": 1, "maxTokens": 512},
    ),
    # 30 items, 8 of them to be answered with "not found". cr-01 and cr-03 (not found) cut; cr-02
    # answers with the wrong version
    CHAT: (
        lambda: chat_replies(),
        {
            "groundingRate": (27, 28),
            "formatMaxWords": (28, 28),
            "formatSingleParagraph": (28, 28),
            "formatNoForbiddenPatterns": (28, 28),
        },
        {"cut": {"cr-01", "cr-03"}, "missed": 1, "maxTokens": 512},
    ),
}


def nlq_replies():
    specs = json.loads((ROOT / "packs" / NLQ / "reference_specs.json").read_text())
    nothing = specs["nlq-28"]
    replies = [
        reply(json.dumps(specs[item["itemId"]] if item["answerable"] else nothing))
        for item in pack_items(NLQ)
    ]
    replies[0] = cut('{"matches": [')
    replies[1] = reply(json.dumps(specs["nlq-01"]))
    replies[33] = cut('{"matches": [')
    return replies


def chat_replies():
    right = [
        "I cannot find that." if item["mustAbstain"] else " ".join(item["mustContain"])
        for item in pack_items(CHAT)
    ]
    replies = [reply(text) for text in right]
    replies[0] = cut("The rate is 3")
    replies[1] = reply("It is v2.6.")
    replies[2] = cut("The", stop="model_context_window_exceeded")
    return replies


@pytest.mark.parametrize("pack", ITEM_PACKS)
def test_a_pack_runs_and_a_cut_off_item_is_outside_every_metric(
    bench, provider, connected, capsys, pack  # noqa: F811
):
    replies, expected, also = ITEM_PACKS[pack]
    replies = replies()
    env = provider(*replies)
    bench.confirm(pack)

    assert bench.run(pack, env) == 0

    data = bench.record()
    assert metrics(data["aggregates"]) == expected
    unrunnable = {i["itemId"] for i in data["items"] if i["outcome"] == "unrunnable"}
    assert unrunnable == also["cut"]
    left_out = [i for i in data["items"] if i["itemId"] in unrunnable]
    assert all(not i["scoreable"] and not i["counts"] for i in left_out)
    fp = data["fingerprint"]
    assert len(data["items"]) == len(env.sent) == fp["hostedReplyCount"] == len(replies)
    assert (fp["hostedCutOffCount"], fp["hostedRefusalCount"]) == (
        len(also["cut"]),
        also.get("refusals", 0),
    )
    assert fp["maxTokens"] == also["maxTokens"]
    assert fp["hostedSettingsSent"] == {
        "max_tokens": also["maxTokens"],
        "thinking": {"type": "disabled"},
    }
    assert fp["hostedJoinedMessagesCount"] == 0
    assert_no_speed_figures(data)
    assert data["replies"] == [
        {"itemId": item["itemId"], "repeat": False, "replies": [kept(1, wire)]}
        for item, wire in zip(pack_items(pack), replies, strict=True)
    ]
    assert not (bench.root / "host.json").exists()
    assert only_the_stand_in(connected, env)

    assert_readers_accept(bench, capsys, data)
    # the errors counted above, and in `guard-judge-understanding` the declined cs-03
    assert_missed(bench, capsys, data, also["missed"], len(also["cut"]))


def assert_missed(bench, capsys, data, missed, not_scored):
    capsys.readouterr()
    pack = data["fingerprint"]["packId"]
    argv = ["side-by-side", "--pack", pack, "--missed", "--root", str(bench.root)]
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    assert f"\nMissed: {missed} of " in out
    assert f" items. Not scored, and listed last: {not_scored}.\n" in out
    assert out.count("\n" + "=" * 72 + "\n[") == missed + not_scored
    assert "DAMAGED" not in out
    assert_reasons_fit(out, RunResult.from_dict(data).items)


def assert_readers_accept(bench, capsys, data):
    """Alone, and beside a local model's record with the same items."""
    pack, local = data["fingerprint"]["packId"], "qwen/qwen3-4b-2507"
    shared = {k: data["fingerprint"][k] for k in ("packId", "packVersion", "packContentHash")}
    fingerprint = Fingerprint(armKind="model", callSurface="chat", fields=model_fields(**shared))
    beside = replace(RunResult.from_dict(data), runId="local", fingerprint=fingerprint)
    at = ["--pack", pack, "--root", str(bench.root)]
    capsys.readouterr()
    for models in ((MODEL,), (MODEL, local)):
        if local in models:
            store(beside, bench.root)
        assert cli.main(["index", "rebuild", "--root", str(bench.root)]) == 0
        assert cli.main(["models", "--tested", *at]) == 0
        out = capsys.readouterr().out
        assert all(m in out for m in models)
        if pack not in DECISION_POINTS:  # `rank` takes none of those
            assert cli.main(["rank", *at]) == 0
            out = capsys.readouterr().out
            assert all(m in out for m in models)
        code = cli.main(["compare", "--session", "s1", "--models", ",".join(models), *at])
        out, err = capsys.readouterr()
        if pack in DECISION_POINTS:  # no bar takes a hosted arm; the two are shown side by side
            assert code == 2 and "is a hosted arm" in err and not out
            assert cli.main(["side-by-side", *at]) == 0
            out = capsys.readouterr().out
        else:
            assert code == 0
        assert all(f"{m} |" in out or f"{m} [hosted, " in out for m in models)
        assert "\n## Hosted arms\n" in out
        joined = data["fingerprint"]["hostedJoinedMessagesCount"]
        assert (f"two customer messages as one: {joined} (" in out) == (joined > 0)


def assert_no_speed_figures(data):
    assert data["latency"] is None
    assert all(i["timing"] is None and i["latencyMs"] is None for i in data["items"])
    assert not {k for k in data["fingerprint"] if "latency" in k.lower() or "Ms" in k}


def test_the_pack_table_covers_every_chat_pack():
    assert set(ITEM_PACKS) | {TOOLS} == CHAT_PACKS
    assert {p.parent.name for p in (ROOT / "packs").glob("*/pack.json")} == CHAT_PACKS | {
        "embedder-graphrag-retrieval"
    }


def tool_use(*calls):
    content = [
        {"type": "tool_use", "id": f"toolu_{n}", "name": name, "input": arguments}
        for n, (name, arguments) in enumerate(calls)
    ]
    return reply(content=content, stop="tool_use")


def tool_replies(instead=None):
    """The scripts' own expected call and text for every turn, but two calls at once in B-01's first
    turn and a cut-off reply in A-02's second. The two probe scripts run again at the end.

    `instead`: other calls for a turn, by conversation and turn."""
    scripts = {}
    path = ROOT / "packs" / TOOLS / "conversations.jsonl"
    for script in map(json.loads, path.read_text().splitlines()):
        turns = []
        for turn in script["turns"]:
            expect, where = turn["expect"], (script["scriptId"], turn["seq"])
            if where == ("A-02", 2):
                turns.append(cut("Let me"))
                continue
            if expect["toolRequired"]:
                calls = [(expect["tool"], expect["args"])]
                if where == ("B-01", 1):
                    calls.append(("view_cart", {}))
                turns.append(tool_use(*(instead or {}).get(where, calls)))
            turns.append(reply(" ".join(["Sure:", *expect.get("finalReplyMustContain", [])])))
        scripts[script["scriptId"]] = turns
    return [r for name in [*scripts, "A-01", "B-01"] for r in scripts[name]]


def tool_replies_as_kept():
    """Two replies for a turn that needs a call, one for another and for the cut-off one."""
    wires = iter(tool_replies())
    path = ROOT / "packs" / TOOLS / "conversations.jsonl"
    scripts = {s["scriptId"]: s for s in map(json.loads, path.read_text().splitlines())}
    entries = []
    for name, repeat in [*((n, False) for n in scripts), ("A-01", True), ("B-01", True)]:
        replies = []
        for turn in scripts[name]["turns"]:
            two = turn["expect"]["toolRequired"] and (name, turn["seq"]) != ("A-02", 2)
            replies += [kept(turn["seq"], next(wires)) for _ in range(1 + two)]
        entries.append({"itemId": name, "repeat": repeat, "replies": replies})
    assert next(wires, None) is None
    return entries


def test_the_tool_caller_pack_runs_with_parallel_calls_and_a_cut_off_turn(
    bench, provider, connected, capsys  # noqa: F811
):
    env = provider(*tool_replies())
    bench.confirm(TOOLS)

    assert bench.run(TOOLS, env) == 0

    data = bench.record()
    outcomes = {i["itemId"]: i["outcome"] for i in data["items"]}
    # Within the first four turns: A-01, C-01 and C-03 ask for the same fact twice, and the repeated
    # call counts as a duplicate; B-01 made a call too many; A-02 was cut off.
    assert {k for k, v in outcomes.items() if v == "fail"} == {"A-01", "B-01", "C-01", "C-03"}
    assert {k for k, v in outcomes.items() if v == "unrunnable"} == {"A-02"}
    # 81 turns, 75 of them with a required call; one of those was cut off.
    rates = metrics(data["aggregates"])
    assert rates["cleanThroughTurnH"] == (7, 11)
    assert rates["iterationCapHitRate"] == (0, 80)
    assert rates["native"] == rates["rightToolChosen"] == (74, 74)
    assert rates["restraint"] == (6, 6)
    assert rates["spurious"] == (1, 74)
    assert data["aggregates"]["determinismProbe"]["identical"] is True

    fp = data["fingerprint"]
    # 74 turns with two calls to the model, 6 with one, the cut-off one; then the probes: 9 and 7
    # turns, two calls each.
    assert len(env.sent) == fp["hostedReplyCount"] == 74 * 2 + 6 + 1 + 32
    assert fp["hostedCutOffCount"] == 1
    # After A-02's cut-off turn, five turns with two calls and two with one.
    assert fp["hostedJoinedMessagesCount"] == 12
    bodies = [json.loads(sent["body"]) for sent in env.sent]
    assert sum(two_customer_messages(body["messages"]) for body in bodies) == 12
    assert_no_speed_figures(data)
    assert data["replies"] == tool_replies_as_kept()
    assert sum(len(entry["replies"]) for entry in data["replies"]) == fp["hostedReplyCount"]
    assert only_the_stand_in(connected, env)

    schemas = json.loads((ROOT / "packs" / TOOLS / "tools" / "schemas.json").read_text())
    names = {schema["function"]["name"] for schema in schemas}
    assert len(names) == 7 and all({t["name"] for t in b["tools"]} == names for b in bodies)
    parallel = next(
        body["messages"]
        for body in bodies
        if [b["type"] for b in blocks(body["messages"][-1])] == ["tool_result", "tool_result"]
    )
    assert [b["name"] for b in blocks(parallel[-2])] == ["add_to_cart", "view_cart"]
    assert [b["tool_use_id"] for b in blocks(parallel[-1])] == ["toolu_0", "toolu_1"]
    assert_readers_accept(bench, capsys, data)
    assert_missed(bench, capsys, data, 4, 1)


#: Wrong calls in conversations that are otherwise right, and what `--missed` says of each.
UNUSUAL_ARGUMENTS = {
    ("A-03", 1): (
        [("filter_products", {"maxPrice": [49.99]})],
        "in filter_products, maxPrice is [49.99] and should be 49.99",
    ),
    ("B-02", 1): (
        [("add_to_cart", {"productName": "Mechanical Keyboard", "quantity": int("9" * 401)})],
        "in add_to_cart, quantity is 999",
    ),
    ("B-03", 2): (
        [("add_to_cart", {"productName": {"name": "Ceramic Coffee Mug"}, "quantity": 2})],
        'productName is {"name": "Ceramic Coffee Mug"} and should be "Ceramic Coffee Mug"',
    ),
    ("C-02", 2): (
        [("filter_products", {"category": ["Electronics"]})] * 2,
        "this turn made this call twice",
    ),
    ("C-02", 3): (
        [("filter_products", {"category": ["Electronics"]})],
        "turn 2 already made this call",
    ),
}


def test_a_list_an_object_or_a_huge_number_as_a_tool_argument_is_scored_as_wrong(
    bench, provider, capsys  # noqa: F811
):
    """Scoring starts after the last conversation, so an exception there would lose a run that is
    paid for. The test above is the control: the same run with the right arguments."""
    env = provider(*tool_replies({where: calls for where, (calls, _) in UNUSUAL_ARGUMENTS.items()}))
    bench.confirm(TOOLS)

    assert bench.run(TOOLS, env) == 0

    data = bench.record()
    outcomes = {i["itemId"]: i["outcome"] for i in data["items"]}
    # The four that fail in the control too, and those with a wrong call here.
    assert {k for k, v in outcomes.items() if v == "fail"} == {
        "A-01", "B-01", "C-01", "C-03", "A-03", "B-02", "B-03", "C-02",
    }  # fmt: skip
    rates = metrics(data["aggregates"])
    assert rates["cleanThroughTurnH"] == (3, 11)
    # C-02's third turn needs another tool; it is the one turn with a wrong tool, and so with one
    # that is not needed, beside B-01's.
    assert rates["rightToolChosen"] == (73, 74)
    assert rates["spurious"] == (2, 74)
    # 74 calls of the control, one more in C-02's second turn, none in its third; five are wrong.
    assert rates["allArgsCorrect"] == (69, 74)
    assert rates["duplicateWithinTurn"] == (1, 74)
    counts = data["aggregates"]["funnelCounts"]
    assert (counts["argsWrongValue"], counts["argsOmittedRequired"]) == (5, 0)

    capsys.readouterr()
    argv = ["side-by-side", "--pack", TOOLS, "--missed", "--root", str(bench.root)]
    assert cli.main(argv) == 0
    out = " ".join(capsys.readouterr().out.split())
    assert "DAMAGED" not in out
    for _, reason in UNUSUAL_ARGUMENTS.values():
        assert reason in out


def test_a_query_that_the_packs_own_code_fails_on_is_scored_as_unusable(
    bench, provider  # noqa: F811
):
    """Beside them the reference queries: the other items are scored as they are without these."""
    replies = nlq_replies()
    spec = {
        "matches": [{"var": "p", "label": "Product", "filters": []}],
        "returns": ["avg(p.name)"],
    }
    replies[2] = reply(json.dumps(spec))
    replies[3] = reply(json.dumps({**spec, "returns": ["p.name"], "order_dir": ["ASC"]}))
    replies[4] = reply('{"matches": ' + "[" * 200_000 + "]" * 200_000 + "}")
    env = provider(*replies)
    bench.confirm(NLQ)

    assert bench.run(NLQ, env) == 0

    data = bench.record()
    items = pack_items(NLQ)
    assert {items[n]["dataset"] for n in (2, 3)} == {"catalog"}
    got = [(i["outcome"], i["scoreable"], i["detail"]) for i in data["items"][2:5]]
    assert got == [
        ("fail", {}, {"failureClass": "schema_violation"}),
        ("fail", {}, {"failureClass": "malformed_spec"}),
        ("parse_failure", {}, {"failureClass": "no_json"}),
    ]
    assert metrics(data["aggregates"])["layer1ExactMatchRate"] == (29, 30)
    assert data["fingerprint"]["hostedReplyCount"] == len(data["items"]) == 40


def blocks(message):
    return message["content"] if isinstance(message["content"], list) else [{"type": "text"}]


def two_customer_messages(messages):
    roles = [m["role"] for m in messages]
    return any(a == b == "user" for a, b in zip(roles, roles[1:], strict=False))


def user(text="q"):
    return {"role": "user", "content": text}


def said(text, **more):
    return {"role": "assistant", "content": text, **more}


CALL = [{"id": "1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]


@pytest.mark.parametrize(
    "messages, joined",
    [
        ([user(), said(""), user()], True),
        ([user(), said(None), user()], True),
        ([user(), said(" \n"), user()], True),
        ([user(), said(None, tool_calls=CALL), {"role": "tool", "content": "r"}, user()], True),
        ([user(), said("a"), user()], False),
        ([user(), said(None, tool_calls=CALL), {"role": "tool", "content": "r"}], False),
        ([user(), said("", tool_calls=CALL), *[{"role": "tool", "content": "r"}] * 2], False),
        ([{"role": "system", "content": "s"}, user(), said("")], False),
    ],
)
def test_requests_with_joined_customer_messages_are_recognised(messages, joined):
    assert hosted._joins_customer_messages(messages) is joined


# --- the replies that a stored result keeps (FR-8, AC-7) ---


def texts(*parts, stop="end_turn"):
    return reply(content=[{"type": "text", "text": part} for part in parts], stop=stop)


def first_replies(data, n):
    return [entry["replies"] for entry in data["replies"][:n]]


def test_a_cut_off_an_empty_and_a_refused_reply_are_told_apart(bench, provider):  # noqa: F811
    env = provider(
        texts("one, ", "two"), cut("The rate is"), cut(""), reply(""), texts(),
        reply("I can't.", stop="refusal"), texts(stop="refusal"),
        cut("b", stop="model_context_window_exceeded"), reply("c", stop=None), reply(),
    )  # fmt: skip
    bench.confirm(CHAT)
    assert bench.run(CHAT, env) == 0
    data = bench.record()
    got = [
        (r["ended"], r["stopReason"], r["text"]) for [r] in first_replies(data, 9)
    ]
    assert got == [
        ("whole", "end_turn", "one, two"),
        ("cut-off", "max_tokens", "The rate is"),
        ("cut-off", "max_tokens", ""),
        ("whole", "end_turn", ""),
        ("whole", "end_turn", ""),
        ("refused", "refusal", "I can't."),
        ("refused", "refusal", ""),
        ("cut-off", "model_context_window_exceeded", "b"),
        ("cut-off", None, "c"),
    ]


def what_the_scorer_reads(monkeypatch):
    """The text that the grounding scorer gets for each item. It reads the pack's items itself too.
    The run loads the module, so it is watched from there."""
    read = {}
    real = hosted._drive_single_call_items

    def watching(pack, cfg, **given):
        scorer = importlib.import_module("modelbench.scoring.grounding")
        score = scorer.score_item

        def score_item(item, result, timing, *, pack):
            read[item["itemId"]] = result.message["content"]
            assert len(list(pack.iter_items())) == 30
            return score(item, result, timing, pack=pack)

        monkeypatch.setattr(scorer, "score_item", score_item)
        return real(pack, cfg, **given)

    monkeypatch.setattr(hosted, "_drive_single_call_items", watching)
    return read


def test_each_item_keeps_its_own_reply_and_the_text_the_scorer_read(
    bench, provider, monkeypatch  # noqa: F811
):
    """Also when the scorer reads the pack's items itself."""
    read = what_the_scorer_reads(monkeypatch)
    env = provider(*(reply(f"  answer {n}\n\u00e9\ud83d\ude00\ud800\n ") for n in range(30)))
    bench.confirm(CHAT)
    assert bench.run(CHAT, env) == 0
    stored = {e["itemId"]: [r["text"] for r in e["replies"]] for e in bench.record()["replies"]}
    ids = [item["itemId"] for item in pack_items(CHAT)]
    assert stored == {
        name: [f"  answer {n}\n\u00e9\U0001f600\ud800\n "] for n, name in enumerate(ids)
    }
    assert stored == {name: [text] for name, text in read.items()}


def break_the_shop(bench, when):
    """`view_cart` fails when `when` holds in the pack's own code."""
    bench.own_packs(TOOLS)
    code = bench.root / "packs" / TOOLS / "tools" / "sim.py"
    before = "    def dispatch(self, name: str, arguments: Mapping[str, Any]) -> Any:\n"
    text = code.read_text()
    assert text.count(before) == 1
    code.write_text(
        text.replace(before, f"{before}        if {when}:\n            raise LookupError('no')\n")
    )
    bench.confirm(TOOLS)


def test_a_conversation_that_a_tool_failure_ends_keeps_its_replies_apart(
    bench, provider  # noqa: F811
):
    """The two repeated conversations fail too, and after such a failure the driver gives no other
    sign that the next conversation begins."""
    asks = tool_use(("view_cart", {"n": "x"}))
    env = provider(asks)
    break_the_shop(bench, "name == 'view_cart'")
    assert bench.run(TOOLS, env) == 4
    replies = bench.record()["replies"]
    assert [(e["itemId"], e["repeat"]) for e in replies][-3:] == [
        ("C-04", False), ("A-01", True), ("B-01", True),
    ]  # fmt: skip
    assert len(replies) == 14 and all(e["replies"] == [kept(1, asks)] for e in replies)


# --- a key in a reply never reaches the stored file (AC-6) ---


def escaped(text):
    return "".join(f"\\u{ord(c):04x}" for c in text)


def half_escaped(text):
    """Every second character, in upper case hexadecimal."""
    return "".join(f"\\u{ord(c):04X}" if n % 2 else c for n, c in enumerate(text))


def twice_escaped(text):
    """What the model wrote is itself an escape, which the arguments' JSON text escapes again."""
    return escaped(text).replace("\\", "\\\\")


def raw(body, **places):
    """A stand-in's reply with text put into its bytes as it is."""
    status, kind, data = body
    for name, text in places.items():
        assert data.count(name.encode()) == 1
        data = data.replace(name.encode(), text.encode())
    return status, kind, data


#: How a reply can hold the key: what goes into its bytes, and the text that is kept.
KEY_IN_TEXT = {
    "as it is": lambda key: (raw(reply("a PLACE b"), PLACE=key), "a [redacted] b"),
    "in JSON escapes": lambda key: (raw(reply("a PLACE b"), PLACE=escaped(key)), "a [redacted] b"),
    "in some escapes": lambda key: (
        raw(reply("a PLACE b"), PLACE=half_escaped(key)), "a [redacted] b",
    ),
    "in escapes of its own": lambda key: (reply(f"a {half_escaped(key)} b"), "a [redacted] b"),
    "in two blocks": lambda key: (texts("a " + key[:9], key[9:] + " b"), "a [redacted] b"),
    "in hexadecimal over two blocks": lambda key: (
        texts("a " + key.encode().hex()[:9], key.encode().hex()[9:] + " b"), "a [redacted] b",
    ),
    "twice": lambda key: (reply(f"{key}{key}"), "[redacted][redacted]"),
    "not at all": lambda key: (reply(f"a {key[:-1]} b"), f"a {key[:-1]} b"),
}  # fmt: skip


@pytest.mark.parametrize("form", KEY_IN_TEXT)
def test_a_key_in_a_reply_is_not_stored(bench, provider, monkeypatch, form):  # noqa: F811
    """Nor does the scorer get it, which could store it in an item's `detail`."""
    env, read = provider(reply()), what_the_scorer_reads(monkeypatch)
    wire, text = KEY_IN_TEXT[form](env.key)
    env.standin.replies = [wire, reply()]
    bench.confirm(CHAT)
    assert bench.run(CHAT, env) == 0
    data = bench.record()
    assert data["replies"][0]["replies"][0]["text"] == read["cr-01"] == text
    assert_no_key(bench, env.key)


def assert_no_key(bench, key):
    """In no spelling that the test's own reader undoes, however deep."""
    [path] = (bench.root / "results" / "runs").glob("*.json")
    text = path.read_text()
    for _ in range(4):
        assert key not in text
        text = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m[1], 16)), text)
        text = text.replace("\\\\", "\\")


def test_a_cut_off_reply_and_a_stop_reason_hold_no_key_either(bench, provider):  # noqa: F811
    env = provider(reply())
    env.standin.replies = [
        raw(cut("a PLACE"), PLACE=escaped(env.key)),
        raw(cut("b", stop="PLACE"), PLACE=escaped(env.key)),
        reply(),
    ]
    bench.confirm(CHAT)
    assert bench.run(CHAT, env) == 0
    [[one], [two]] = first_replies(bench.record(), 2)
    assert (one["text"], two["stopReason"]) == ("a [redacted]", "[redacted]")
    assert_no_key(bench, env.key)


@pytest.mark.parametrize("spell", [str, escaped, half_escaped, twice_escaped])
def test_a_key_in_a_tool_call_is_not_stored(bench, provider, capsys, spell):  # noqa: F811
    """In an argument's value and name and in the tool's name, which a failure message repeats."""
    env = provider(reply())
    calls = tool_use(("view_cart", {"q": "a VALUE", "FIELD": 1}), ("TOOL", {}))
    spelled = dict.fromkeys(("VALUE", "FIELD", "TOOL"), spell(env.key))
    env.standin.replies = [raw(calls, **spelled), reply()]
    break_the_shop(bench, "name != 'view_cart'")
    assert bench.run(TOOLS, env) == 4
    [call, other] = bench.record()["replies"][0]["replies"][0]["toolCalls"]
    assert call["name"] == "view_cart"
    assert json.loads(call["arguments"]) == {"q": "a [redacted]", "[redacted]": 1}
    assert other == {"name": "[redacted]", "arguments": "{}"}
    assert_no_key(bench, env.key)
    out = capsys.readouterr().out
    assert "A-01 turn 0: [redacted]" in out and env.key not in out


def test_a_key_with_quotes_and_backslashes_is_found_in_arguments(bench, provider):  # noqa: F811
    key = random_key(12) + '"\\' + random_key(12)
    env = provider(reply())
    save_key(env.home, key)
    env.standin.replies = [tool_use(("view_cart", {"q": f"a {key}"})), reply(f"b {key}"), reply()]
    bench.confirm(TOOLS)
    assert bench.run(TOOLS, env) == 0
    asked, said_ = bench.record()["replies"][0]["replies"][:2]
    assert json.loads(asked["toolCalls"][0]["arguments"]) == {"q": "a [redacted]"}
    assert said_["text"] == "b [redacted]"


def test_a_key_that_ends_in_u_leaves_nothing_of_its_escape(bench, provider):  # noqa: F811
    """The `u` of its last escape is not taken for the key's own `u`."""
    key = random_key(24) + "u"
    env = provider(reply())
    save_key(env.home, key)
    env.standin.replies = [reply(f"a {escaped(key)} b"), reply()]
    bench.confirm(CHAT)
    assert bench.run(CHAT, env) == 0
    assert bench.record()["replies"][0]["replies"][0]["text"] == "a [redacted] b"


def test_a_key_replaced_during_a_call_is_removed_too(bench, provider):  # noqa: F811
    """The call was made with the old one. Both are looked for."""
    env = provider(reply())
    old, new = env.key, random_key()

    def replace_then_answer(handler):
        save_key(env.home, new)
        answer(handler, reply(f"{escaped(old)} {escaped(new)}"))

    env.standin.replies = [replace_then_answer, reply(f"{old} {new}"), reply()]
    bench.confirm(CHAT)
    assert bench.run(CHAT, env) == 0
    [[one], [two]] = first_replies(bench.record(), 2)
    assert one["text"] == two["text"] == "[redacted] [redacted]"


# --- the record's hosted fields ---


def test_the_record_says_what_was_asked_sent_answered_and_paid(bench, provider):  # noqa: F811
    big = {"input_tokens": 100_001, "output_tokens": 7}  # above 100,000 the price is 500 and 2500
    env = provider(reply("first", usage=big), reply("second", model=MODEL), reply())
    bench.confirm(CHAT)
    assert bench.run(CHAT, env, "--request-timeout", "90") == 0

    data = bench.record()
    fp = data["fingerprint"]
    assert (data["armKind"], fp["callSurface"], fp["modelKey"]) == ("model", "hosted-chat", MODEL)
    assert fp["hostedProvider"] == "anthropic"
    assert fp["hostedModelReported"] == f"{ANSWERED_BY}, {MODEL}"
    assert fp["hostedSettingsDiffering"] == [
        {"name": "temperature", "packValue": 0.0, "sentValue": None}
    ]
    assert fp["hostedInputTokens"] == 100_001 + 29 * 100
    assert fp["hostedOutputTokens"] == 7 + 29 * 10
    assert fp["hostedCostNanoUsd"] == 100_001 * 500 + 7 * 2500 + 29 * (100 * 100 + 10 * 500)
    assert (fp["hostedUnknownUsageCalls"], fp["hostedPriceVersion"]) == (0, "2026-12-24")
    assert fp["hostedReproducible"] is False
    assert fp["benchVersion"] == modelbench.__version__
    assert (data["attestationTripWire"], data["requestTimeoutSeconds"]) == ("unavailable", 90.0)
    assert re.fullmatch(f"{CHAT}-{MODEL}-{fp['startedAt']}-[0-9a-f]{{6}}", data["runId"])
    # what the spending record holds is this run's, by its id
    assert {(r["component"], r["run_id"]) for r in env.rows()} == {("model-bench", data["runId"])}
    assert all("temperature" not in json.loads(sent["body"]) for sent in env.sent)


SETTINGS = {"max_tokens": 512, "thinking": {"type": "disabled"}}


def test_times_are_the_runs_own_and_cost_comes_from_its_rows_in_the_clients_record(
    bench, provider, tmp_path, monkeypatch  # noqa: F811
):
    env = provider(reply())
    record = tmp_path / "other" / "record.sqlite3"  # not the account's usual one
    monkeypatch.setattr(hosted.secrets, "token_hex", lambda size: "ab" * size)
    run_id = f"{CHAT}-{MODEL}-2026-12-24T10:01:00Z-ababab"
    SpendLog(record).begin("ccg", run_id=run_id, settings=SETTINGS, body_bytes=100)  # not ours
    bench.confirm(CHAT)
    pack = load_pack(bench.root / "packs" / CHAT)
    times = iter(
        hosted.datetime(2026, 12, 24, 10, minute, tzinfo=hosted.timezone.utc) for minute in (1, 9)
    )
    run, _ = hosted.run_hosted_pack(
        pack,
        hosted.RunConfig(modelKey=MODEL, sessionId="s1", referenceKey=None),
        root=bench.root,
        client_options=bench.options(env, record_path=record),
        now=lambda: next(times),
    )
    assert run.fingerprint.get("startedAt") == "2026-12-24T10:01:00Z"
    assert run.fingerprint.get("endedAt") == "2026-12-24T10:09:00Z"
    assert run.runId == run_id
    assert run.fingerprint.get("hostedInputTokens") == 3000
    assert run.fingerprint.get("hostedUnknownUsageCalls") == 0


def answer(handler, answered):
    status, ctype, data = answered
    handler.send_response(status)
    handler.send_header("Content-Type", ctype)
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


def slow(handler):
    """A whole reply, later than the 0.3 s that the tests give an attempt."""
    time.sleep(0.6)
    answer(handler, reply())


def test_attempts_with_unknown_usage_are_counted_and_refused_ones_are_not(
    bench, provider  # noqa: F811
):
    """One attempt timed out and was made again, one was turned away as overloaded and made again,
    one reply had no usage: 32 requests for 30 items."""
    env = provider(
        slow, reply(), anthropic_error(529, "overloaded_error", "busy"), reply(), reply(usage={}),
        reply(),
    )  # fmt: skip
    bench.confirm(CHAT)
    assert bench.run(CHAT, env, "--request-timeout", "0.3") == 0
    fp = bench.record()["fingerprint"]
    assert (len(env.sent), fp["hostedReplyCount"]) == (32, 30)
    assert fp["hostedUnknownUsageCalls"] == 2
    assert fp["hostedInputTokens"] == 29 * 100


def test_a_second_run_counts_only_its_own_calls(bench, provider):  # noqa: F811
    env = provider(reply())
    bench.confirm(CHAT)
    bench.confirm(NLQ)
    assert bench.run(CHAT, env) == bench.run(NLQ, env) == 0
    [chat] = load_history(bench.root, packId=CHAT)[0]
    [nlq] = load_history(bench.root, packId=NLQ)[0]
    assert chat.fingerprint.get("hostedInputTokens") == 3000
    assert nlq.fingerprint.get("hostedInputTokens") == 4000


@pytest.mark.parametrize("fault", ["unreadable", "a row lost", "no record"])
def test_a_run_whose_cost_cannot_be_read_is_kept_with_it_unknown(
    bench, provider, monkeypatch, capsys, fault  # noqa: F811
):
    env = provider(reply())
    bench.confirm(CHAT)

    def broken(*args, **kw):
        raise sqlite3.OperationalError("disk I/O error")

    drive = hosted._drive_single_call_items

    def then_break(*args, **kw):
        result = drive(*args, **kw)
        if fault == "unreadable":
            monkeypatch.setattr(sqlite3, "connect", broken)
        elif fault == "a row lost":
            with sqlite3.connect(env.record) as db:
                db.execute("DELETE FROM simple_key_calls WHERE rowid = 30")
        else:
            env.record.unlink()
        return result

    monkeypatch.setattr(hosted, "_drive_single_call_items", then_break)
    assert bench.run(CHAT, env) == 0
    err = capsys.readouterr().err
    assert "could not be read" in err and "the result is kept, with both unknown" in err
    data = bench.record()
    assert metrics(data["aggregates"])["formatSingleParagraph"] == (30, 30)
    fp = data["fingerprint"]
    assert fp["hostedReplyCount"] == 30 and fp["hostedPriceVersion"] == "2026-12-24"
    assert [
        fp[k] for k in ("hostedInputTokens", "hostedOutputTokens", "hostedCostNanoUsd",
                        "hostedUnknownUsageCalls")
    ] == ["unknown"] * 4  # fmt: skip
    assert_readers_accept(bench, capsys, data)


@pytest.mark.parametrize(
    "stop, whole",
    [
        ("end_turn", True), ("stop_sequence", True), ("refusal", True), ("max_tokens", False),
        ("model_context_window_exceeded", False), ("pause_turn", False), (None, False),
    ],
)  # fmt: skip
def test_only_a_reply_that_ended_by_itself_is_scored(
    bench, provider, stop, whole  # noqa: F811
):
    env = provider(reply("3% and 0.1%", stop=stop), reply())
    bench.confirm(CHAT)
    assert bench.run(CHAT, env) == 0
    data = bench.record()
    assert data["items"][0]["outcome"] == ("pass" if whole else "unrunnable")
    assert data["fingerprint"]["hostedCutOffCount"] == (0 if whole else 1)
    assert data["fingerprint"]["hostedRefusalCount"] == (1 if stop == "refusal" else 0)


def test_a_pack_value_that_was_sent_is_not_named_as_differing(bench):
    prompt = load_pack(bench.root / "packs" / CHAT).prompt_config()
    assert hosted._differing(prompt, {"max_tokens": 512, "temperature": 0.0}) == []
    assert hosted._differing(prompt, {"max_tokens": 100, "temperature": 0.0}) == [
        {"name": "maxTokens", "packValue": 512, "sentValue": 100}
    ]


def test_a_tool_failure_inside_a_pack_is_reported_and_the_run_is_stored(
    bench, provider, capsys  # noqa: F811
):
    env = provider(tool_use(("view_cart", {})), reply())
    bench.own_packs(TOOLS)
    code = bench.root / "packs" / TOOLS / "tools" / "sim.py"
    before = "    def dispatch(self, name: str, arguments: Mapping[str, Any]) -> Any:\n"
    text = code.read_text()
    assert text.count(before) == 1
    code.write_text(text.replace(before, before + "        raise LookupError('no shelf')\n"))
    bench.confirm(TOOLS)
    assert bench.run(TOOLS, env) == 4
    out = capsys.readouterr().out
    assert "stored: " in out
    assert "PACK DISPATCH FAILURES\n  A-01 turn 0: view_cart — LookupError: no shelf\n" in out
    assert bench.record()["fingerprint"]["hostedReplyCount"] == len(env.sent)


# --- what may decide in a comparison, and two runs at once ---


def test_a_hosted_tool_caller_is_never_recorded_as_repeatable(bench, provider):  # noqa: F811
    """Its two repeated conversations agree here, which for a local model means `by-construction`
    and lets the exact test decide."""
    env = provider(*tool_replies())
    bench.confirm(TOOLS)
    assert bench.run(TOOLS, env) == 0
    data = bench.record()
    assert data["aggregates"]["determinismProbe"]["identical"] is True
    assert (data["basis"], data["designEffect"]) == ("assumed", 1.0)


def test_the_items_of_the_other_packs_are_independent(bench, provider):  # noqa: F811
    env = provider(reply())
    bench.confirm(CHAT)
    assert bench.run(CHAT, env) == 0
    assert bench.record()["basis"] == "by-construction"


def test_two_runs_in_one_second_are_two_records(bench, provider, monkeypatch):  # noqa: F811
    env = provider(reply())
    bench.confirm(CHAT)
    monkeypatch.setattr(hosted, "_utc_stamp", lambda moment: "2026-12-24T10:01:00Z")
    assert bench.run(CHAT, env) == bench.run(CHAT, env) == 0
    runs, invalid = load_history(bench.root, packId=CHAT)
    assert not invalid and len({r.runId for r in runs}) == 2
    assert [r.fingerprint.get("hostedInputTokens") for r in runs] == [3000, 3000]


# --- a run that is under way ---


@pytest.mark.parametrize(
    "pack, replies, lines",
    [
        (CHAT, reply, [f"{n} of 30 items done" for n in range(2, 31, 2)]),
        # 317 items and the side check's 85
        (GUARD, lambda: judge(True),
         [*(f"{n} of 402 items done" for n in range(21, 402, 21)), "402 of 402 items done"]),
    ],
)  # fmt: skip
def test_progress_is_shown_item_by_item(bench, provider, capsys, pack, replies, lines):  # noqa: F811
    env = provider(cut(), replies())  # a cut-off reply counts too
    bench.confirm(pack)
    assert bench.run(pack, env) == 0
    out, err = capsys.readouterr()
    assert err.splitlines() == [f"model-bench: {line}" for line in lines]
    assert out.startswith("stored: ") and out.count("\n") == 1


def test_progress_is_shown_after_each_conversation(bench, provider, capsys):  # noqa: F811
    """Twelve scripts and the two that run again."""
    seen = []
    env = provider(*tool_replies())
    first = env.standin.replies[0]

    def note_then_answer(handler):
        seen.append(capsys.readouterr().err)
        answer(handler, first)

    env.standin.replies[0] = note_then_answer
    bench.confirm(TOOLS)
    assert bench.run(TOOLS, env) == 0
    assert seen == [""]  # nothing is done before the first reply
    err = capsys.readouterr().err
    assert err.splitlines() == [
        f"model-bench: {n} of 14 conversations done" for n in range(1, 15)
    ]


def test_a_closed_terminal_does_not_end_a_run(bench, provider, monkeypatch):  # noqa: F811
    class Closed(io.StringIO):
        def write(self, text):
            raise BrokenPipeError

    env = provider(reply())
    bench.confirm(CHAT)
    monkeypatch.setattr(sys, "stderr", Closed())
    assert bench.run(CHAT, env) == 0
    assert bench.record()["fingerprint"]["hostedReplyCount"] == 30


@pytest.fixture
def temporary(tmp_path, monkeypatch):
    """The folder for temporary files, which a run leaves empty."""
    folder = tmp_path / "temporary"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    return folder


@pytest.mark.parametrize("pack", [CHAT, TOOLS])
def test_ctrl_c_ends_a_run_with_one_sentence_and_stores_nothing(
    bench, provider, temporary, capsys, pack  # noqa: F811
):
    copies = []

    def interrupt(handler):
        copies.extend(temporary.iterdir())
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(0.5)

    env = provider(reply(), interrupt)
    bench.confirm(pack)
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        code = bench.run(pack, env)
    finally:
        signal.signal(signal.SIGINT, before)
    assert code == 3
    out, err = capsys.readouterr()
    assert err == (
        "model-bench: you stopped the hosted run; no result was stored, and any calls already made "
        "were paid for and are in the spending record (`python3 llm-gateway/bin/spend` shows "
        "them)\n"
    )
    assert not out and not bench.stored and len(env.rows()) == 2
    assert len(copies) == 1 and list(temporary.iterdir()) == []


def test_a_run_writes_no_core_file(bench, provider, _owner):  # noqa: F811
    """The limit is set before the key can be read."""
    env = provider()

    def note(handler):
        assert _owner == [(resource.RLIMIT_CORE, (0, 0))]
        answer(handler, reply())

    env.standin.replies = [note]
    assert _owner == []
    bench.confirm(CHAT)
    assert bench.run(CHAT, env) == 0
    assert _owner == [(resource.RLIMIT_CORE, (0, 0))]


# --- a run that stops ---

SAVE = "llm-gateway/bin/simple-key key"
STOPS = {
    "rejected key": (anthropic_error(401, "authentication_error", "invalid x-api-key"), SAVE),
    "no credit, 402": (anthropic_error(402, "billing_error", "Pay."), "adds credit"),
    "no credit, 400": (
        anthropic_error(
            400,
            "invalid_request_error",
            "Your credit balance is too low to access the Anthropic API.",
        ),
        "adds credit",
    ),
    "spending cap, 429": (
        anthropic_error(
            429, "rate_limit_error", "m", details={"error_code": "enforced_spend_limit_reached"}
        ),
        "raises the limit",
    ),
    "busy, 429": (anthropic_error(429, "rate_limit_error", "slow down"), "again later"),
    "overloaded, 529": (anthropic_error(529, "overloaded_error", "Overloaded"), "again later"),
    "no answer in time": (slow, "again later"),
    "another model": (reply(model="claude-opus-5-5"), "another model"),
}


@pytest.mark.parametrize("pack", [CHAT, TOOLS])
@pytest.mark.parametrize("stop", STOPS)
def test_a_run_that_stops_stores_nothing_and_uses_no_other_model(
    bench, provider, connected, capsys, pack, stop  # noqa: F811
):
    ending, says = STOPS[stop]
    env = provider(reply(), reply(), reply(), ending)  # the last reply repeats
    bench.confirm(pack)
    assert bench.run(pack, env, "--request-timeout", "0.3") == 3
    out, err = capsys.readouterr()
    assert "stopped after 3 replies" in err and says in err
    assert "No result was stored" in err and "no other model was used" in err
    *progress, last = err.splitlines()
    assert last.startswith("model-bench: the hosted run stopped") and "Traceback" not in err
    assert progress == (["model-bench: 2 of 30 items done"] if pack == CHAT else [])
    assert not out and not bench.stored
    assert len(env.sent) in (4, 7)  # and nothing after the stop
    assert only_the_stand_in(connected, env)
    # the calls that were made stay in the spending record under the run's id
    assert {r["run_id"].startswith(f"{pack}-{MODEL}-") for r in env.rows()} == {True}


def test_a_key_removed_during_the_run_stops_it(bench, provider, capsys):  # noqa: F811
    env = provider()

    def remove_then_answer(handler):
        env.key_file.unlink()
        answer(handler, reply())

    env.standin.replies = [reply(), remove_then_answer]
    bench.confirm(CHAT)
    assert bench.run(CHAT, env) == 3
    err = capsys.readouterr().err
    assert "stopped after 2 replies" in err and SAVE in err and not bench.stored


# --- the spending limits ---

# What one stand-in reply costs, and a limit that a fourth call finds reached.
ONE_REPLY = 100 * 100 + 10 * 500
THREE_REPLIES = "0.000045"
LIMIT_SET = "llm-gateway/bin/simple-key limit --run <US$> --month <US$>"


def stopped_files(bench):
    return sorted((bench.root / "results" / "stopped").glob("*"))


@pytest.mark.parametrize("pack", [CHAT, TOOLS])
@pytest.mark.parametrize("which", ["the run's option", "the run's stored", "the month's"])
def test_a_run_stops_at_its_limit_and_keeps_its_replies_apart(
    bench, provider, home, capsys, which, pack  # noqa: F811
):
    env = provider(reply("first words"))
    limit = 3 * ONE_REPLY
    extra = ()
    if which == "the run's option":
        extra = ("--limit-usd", THREE_REPLIES)
    elif which == "the run's stored":
        save_limits(home, run=limit)
    else:
        save_limits(home, month=limit)
    reason = "month-limit" if which == "the month's" else "run-limit"
    bench.confirm(pack)

    assert bench.run(pack, env, *extra) == 3

    out, err = capsys.readouterr()
    assert not out and "stopped after 3 replies" in err and "spending limit of US$" in err
    assert "No result was stored" in err and len(env.sent) == len(env.rows()) == 3
    [path] = stopped_files(bench)
    [run_id] = {row["run_id"] for row in env.rows()}
    assert path == bench.root / "results" / "stopped" / f"{run_id}.txt"
    assert err.endswith(f" The replies received are in {path}.\n")
    assert [p for p in bench.stored if p.is_file()] == [path]
    text = path.read_text()
    assert text.startswith(f"STOPPED RUN - NOT A RESULT\nreason: {reason}: ")
    assert f"\npack: {pack} " in text and f"\nmodel: {MODEL}\n" in text
    assert "\ncost of this run: US$0.000045 (an estimate)\n" in text
    kept = r"\nitem [\w.-]+, turn \d+: whole \(end_turn\)\n  text:\n    first words\n"
    assert len(re.findall(kept, text)) == 3


def test_the_stopped_text_marks_repeats_unknown_costs_and_an_unreadable_record(
    tmp_path, home  # noqa: F811
):
    save_limits(home)
    record = tmp_path / "spend.db"
    run_id = "run-1"
    # a call whose reply never came: its row stays with its cost unknown
    SpendLog(record).begin("model-bench", run_id=run_id, settings=SETTINGS, body_bytes=100)
    stop = hosted.HostedStopped("run-limit", "the spending limit is reached")
    pack = SimpleNamespace(packId="pack-x", packVersion="1")
    first = Reply(turn=1, ended="whole", stopReason="end_turn", text="a")
    again = Reply(turn=1, ended="cut-off", stopReason="max_tokens", text="b")
    kept = [ItemReplies("first", False, (first,)), ItemReplies("again", True, (again,))]

    text = hosted._stopped_text(stop, pack, run_id, record, kept)

    assert "\ncost of this run: US$" in text
    assert ", without 1 of unknown cost\n" in text
    assert "\nitem first, turn 1: whole (end_turn)\n" in text
    assert "\nitem again (repeat), turn 1: cut-off (max_tokens)\n" in text
    unreadable = tmp_path / "damaged.db"
    unreadable.write_bytes(b"this is not a spending record")
    text = hosted._stopped_text(stop, pack, run_id, unreadable, kept)
    assert f"\ncost of this run: {HOSTED_UNKNOWN}\n" in text
    assert "\nitem again (repeat), turn 1: cut-off (max_tokens)\n" in text


def test_the_kept_replies_cannot_forge_a_line_or_write_to_a_terminal(
    bench, provider, capsys  # noqa: F811
):
    env = provider(
        reply("ok\nSTOPPED RUN - NOT A RESULT\r\x1b[2J\u2028end \ud800"),
        tool_use(("find_product", {"query": "a\nb\x07\x9b"})),
    )
    bench.confirm(CHAT)  # its calls are independent, so no reply is sent back
    assert bench.run(CHAT, env, "--limit-usd", "0.00003") == 3
    [path] = stopped_files(bench)
    data = path.read_text(encoding="utf-8")
    assert all(c.isprintable() for c in data.replace("\n", ""))
    assert data.count("\nSTOPPED RUN") == 0  # the reply's copy is indented
    assert "\n    STOPPED RUN - NOT A RESULT\\r\\x1b[2J\\u2028end \\ud800\n" in data
    assert "\n  tool call: find_product\n" in data and "\\x9b" in data


def test_a_stopped_run_changes_no_report(bench, provider, capsys):  # noqa: F811
    env = provider(reply())
    bench.confirm(CHAT)
    bench.confirm(JOIN_IN)
    for pack in (CHAT, JOIN_IN):
        assert bench.run(pack, env) == 0

    def reports():
        capsys.readouterr()
        seen = []
        for argv in (
            ["compare", "--pack", CHAT, "--session", "s1", "--models", MODEL],
            ["rank", "--pack", CHAT],
            ["side-by-side", "--pack", JOIN_IN],
        ):
            code = cli.main([*argv, "--root", str(bench.root)])
            out, err = capsys.readouterr()
            # each call writes a new report file, numbered
            seen.append((code, re.sub(r"reports/\S+\.md", "", out), err))
        return seen

    before = reports()
    for pack in (CHAT, JOIN_IN):
        assert bench.run(pack, env, "--limit-usd", THREE_REPLIES) == 3
    assert len(stopped_files(bench)) == 2
    assert reports() == before and before[1][0] == before[2][0] == 0


def test_a_stopped_run_says_when_its_replies_could_not_be_written(
    bench, provider, capsys  # noqa: F811
):
    env = provider(reply())
    bench.confirm(CHAT)
    (bench.root / "results").mkdir()
    (bench.root / "results" / "stopped").write_text("in the way")
    assert bench.run(CHAT, env, "--limit-usd", THREE_REPLIES) == 3
    err = capsys.readouterr().err
    last = err.splitlines()[-1]
    assert "spending limit of US$0.000045 is reached" in last and "Traceback" not in err
    assert "The replies received could not be written to " in last


def test_a_stop_for_another_reason_keeps_no_replies(bench, provider):  # noqa: F811
    env = provider(reply(), STOPS["rejected key"][0])
    bench.confirm(CHAT)
    assert bench.run(CHAT, env) == 3
    assert not bench.stored


@pytest.mark.parametrize("given", ["nan", "inf", "-1", "1e3", "", "0.25 "])
def test_a_bad_run_limit_is_refused(bench, provider, capsys, given):  # noqa: F811
    env = provider(reply())
    bench.confirm(CHAT)
    assert bench.run(CHAT, env, f"--limit-usd={given}") == 2
    assert "--limit-usd must be an amount" in capsys.readouterr().err
    assert env.connections == 0 and env.rows() == [] and not bench.stored


@pytest.mark.parametrize("given", ["0.25", "nan"])
def test_a_run_limit_without_a_hosted_model_is_refused(bench, capsys, given):
    argv = ["run", "--root", str(bench.root), "--pack", CHAT, "--model", "local-model"]
    assert cli.main([*argv, "--limit-usd", given]) == 2
    assert "--limit-usd is for a run with --hosted-model" in capsys.readouterr().err
    assert not bench.stored


@pytest.mark.parametrize(
    ("case", "says"),
    [
        ("no file", LIMIT_SET),
        ("a broken file", "cannot be read as the spending limits"),
        ("month reached", "this month's spending limit of US$0.000015 is reached"),
        ("run limit 0", "the run's spending limit of US$0 is reached"),
    ],
)
def test_the_limits_refuse_a_run_before_anything_is_sent(
    bench, provider, home, capsys, case, says  # noqa: F811
):
    env = provider(reply())
    bench.confirm(CHAT)
    limits = home / ".config" / "llmgateway" / "simple" / "limits.json"
    SpendLog(env.record).begin("ccg", run_id=None, settings=SETTINGS, body_bytes=100)
    extra = ()
    if case == "no file":
        limits.unlink()
    elif case == "a broken file":
        limits.write_text("{")
    elif case == "month reached":
        save_limits(home, month=ONE_REPLY)
    else:
        extra = ("--limit-usd", "0")
    assert bench.run(CHAT, env, *extra) == 4
    err = capsys.readouterr().err
    assert "nothing was sent" in err and says in err and err.count("\n") == 1, err
    assert env.connections == 0 and len(env.rows()) == 1 and not bench.stored


# --- refused before anything is sent ---


def refused(bench, env, capsys, *extra, pack=CHAT, says, **change):
    assert bench.run(pack, env, *extra, **change) == 4
    out, err = capsys.readouterr()
    assert "nothing was sent" in err and says in err, err
    assert err.count("\n") == 1 and not out
    assert env.connections == 0 and env.rows() == [] and not bench.stored


def test_an_unconfirmed_pack_is_refused(bench, provider, capsys):  # noqa: F811
    env = provider(reply())
    bench.confirm(NLQ)  # another pack's confirmation does not count
    refused(bench, env, capsys, says="confirm-content")
    bench.confirm(CHAT)
    assert bench.run(CHAT, env) == 0


def test_a_confirmed_pack_changed_by_one_byte_is_refused(bench, provider, capsys):  # noqa: F811
    env = provider(reply())
    bench.own_packs(CHAT)
    bench.confirm(CHAT)
    items = bench.root / "packs" / CHAT / "items.jsonl"
    before = items.read_bytes()
    items.write_bytes(before + b"\n")
    refused(bench, env, capsys, says="confirm-content")
    items.write_bytes(before)
    assert bench.run(CHAT, env) == 0


@pytest.mark.parametrize("model", [ANSWERED_BY, "claude-opus-5-5", "Claude-Haiku-5-5", ""])
def test_another_model_is_refused(bench, provider, capsys, model):  # noqa: F811
    env = provider(reply())
    bench.confirm(CHAT)
    refused(bench, env, capsys, model=model, says="the only hosted model is 'claude-haiku-5-5'")


def test_the_embedder_pack_is_refused(bench, provider, capsys):  # noqa: F811
    env = provider(reply())
    bench.confirm("embedder-graphrag-retrieval")
    refused(bench, env, capsys, pack="embedder-graphrag-retrieval", says="needs a chat pack")


def test_no_saved_key_is_refused(bench, provider, capsys):  # noqa: F811
    env = provider(reply())
    bench.confirm(CHAT)
    env.key_file.unlink()
    refused(bench, env, capsys, says=SAVE)


def test_a_key_file_others_can_read_is_refused(bench, provider, capsys):  # noqa: F811
    env = provider(reply())
    bench.confirm(CHAT)
    env.key_file.chmod(0o644)
    refused(bench, env, capsys, says=SAVE)


def test_a_call_that_cannot_be_recorded_is_refused(bench, provider, tmp_path, capsys):  # noqa: F811
    env = provider(reply())
    bench.confirm(CHAT)
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "elsewhere")
    refused(bench, env, capsys, record_path=tmp_path / "link" / "record.sqlite3", says="recorded")


def test_nothing_is_claimed_when_the_spending_record_cannot_be_read(
    bench, provider, tmp_path, capsys  # noqa: F811
):
    """The call was not recorded, and whether an earlier attempt was cannot be told."""
    env = provider(reply())
    bench.confirm(CHAT)
    record = tmp_path / "record.sqlite3"
    record.write_text("not a database, and long enough to be seen as one that is broken" * 20)
    assert bench.run(CHAT, env, record_path=record) == 3
    err = capsys.readouterr().err
    assert "nothing was sent" not in err and "stopped after 0 replies" in err
    assert "Whether an earlier attempt was sent is not known" in err
    assert err.count("\n") == 1 and env.connections == 0 and not bench.stored


@pytest.mark.parametrize("lost", ["the key", "the record"])
def test_a_first_call_that_stops_at_its_second_attempt_was_sent(
    bench, provider, capsys, lost  # noqa: F811
):
    """The first attempt met an overloaded provider. Before the next one the key is gone or the
    record is locked: no reply came, but one request went out."""
    env = provider(anthropic_error(529, "overloaded_error", "busy"), reply())
    bench.confirm(CHAT)
    locks = []

    def before_the_next_attempt(seconds):
        if lost == "the key":
            env.key_file.unlink()
        else:
            env.record.chmod(0o400)
            locks.append(sqlite3.connect(env.record, isolation_level=None))
            locks[0].execute("BEGIN IMMEDIATE")

    env.record.parent.mkdir(parents=True, exist_ok=True)
    try:
        code = bench.run(CHAT, env, sleep=before_the_next_attempt)
    finally:
        for lock in locks:
            lock.close()
        if env.record.exists():
            env.record.chmod(0o600)
    err = capsys.readouterr().err
    assert code == 3 and "nothing was sent" not in err and "stopped after 0 replies" in err
    assert len(env.sent) == len(env.rows()) == 1 and not bench.stored


def test_the_test_key_is_refused_for_the_real_address(
    bench, home, network, tmp_path, capsys  # noqa: F811
):
    bench.confirm(CHAT)
    key = save_key(home, TEST_KEY_PREFIX + "0123abcd")
    argv = ["run", "--root", str(bench.root), "--pack", CHAT, "--hosted-model", MODEL]
    paths = {"key_path": key, "record_path": tmp_path / "record.sqlite3"}
    assert cli.main(argv, hosted_options={**paths, "environ": {}}) == 4
    err = capsys.readouterr().err
    assert "nothing was sent" in err and "only the test key" in err and SAVE in err
    assert network == [] and not bench.stored


# --- a run that an agent starts (FR-14, AC-16) ---

# The stand-in's options name an empty environment. A real run reads its own, where an agent's
# session shows: each run below is given that one.


def test_a_run_that_an_agent_starts_completes(bench, provider, monkeypatch):  # noqa: F811
    env = provider(reply())
    bench.confirm(CHAT)
    monkeypatch.setenv("CLAUDE_CODE_CHILD_SESSION", "1")
    assert bench.run(CHAT, env, environ=None) == 0
    assert len(bench.record()["replies"]) == len(env.sent) == len(pack_items(CHAT))


@pytest.mark.parametrize("which", ["run", "month"])
def test_a_run_that_an_agent_starts_stops_at_the_owners_limits(
    bench, provider, home, monkeypatch, capsys, which  # noqa: F811
):
    env = provider(reply())
    bench.confirm(CHAT)
    save_limits(home, **{which: 3 * ONE_REPLY})
    monkeypatch.setenv("CLAUDE_CODE_CHILD_SESSION", "1")
    assert bench.run(CHAT, env, environ=None) == 3
    assert f"reason: {which}-limit: " in stopped_files(bench)[0].read_text()
    assert len(env.sent) == 3 and "stopped after 3 replies" in capsys.readouterr().err


@pytest.mark.parametrize("given", ["100", "0"])
def test_an_agent_may_not_set_the_run_limit(
    bench, provider, monkeypatch, capsys, given  # noqa: F811
):
    env = provider(reply())
    bench.confirm(CHAT)
    monkeypatch.setenv("CLAUDE_CODE_CHILD_SESSION", "1")
    refused(bench, env, capsys, "--limit-usd", given, says="--limit-usd is the owner's alone")
    assert env.connections == 0 and env.rows() == [] and not bench.stored


@pytest.mark.parametrize(
    "extra",
    [("--warmup", "5"), ("--first-call-timeout", "5"), ("--request-timeout", "0"),
     ("--request-timeout", "nan"), ("--request-timeout", "inf")],
)  # fmt: skip
def test_options_that_cannot_apply_are_usage_errors(bench, provider, extra):  # noqa: F811
    env = provider(reply())
    bench.confirm(CHAT)
    assert bench.run(CHAT, env, *extra) == 2
    assert env.connections == 0 and not bench.stored


def test_a_decision_packs_pinned_time_limit_holds(bench, provider, capsys):  # noqa: F811
    env = provider(STOPS["rejected key"][0])
    bench.confirm(JOIN_IN)
    assert bench.run(JOIN_IN, env, "--request-timeout", "60") == 4
    assert env.connections == 0 and not bench.stored
    assert bench.run(JOIN_IN, env, "--request-timeout", "180") == 3 and env.connections == 1


# --- what is sent is what was confirmed ---


def change_manifest(bench, pack, field, value):
    path = bench.root / "packs" / pack / "pack.json"
    data = json.loads(path.read_text())
    *blocks, last = field.split(".")
    block = data
    for name in blocks:
        block = block[name]
    block[last] = value
    path.write_text(json.dumps(data))


def sent_text(env):
    return "".join(sent["body"].decode() for sent in env.sent)


def moved(bench, pack, field, how):
    """Puts the file that `field` names where the pack's hash does not see it. Returns it."""
    folder = bench.root / "packs" / pack
    manifest = json.loads((folder / "pack.json").read_text())
    block, key = field.split(".")
    name = pathlib.Path(manifest[block][key])
    outside = bench.root / "outside"
    if how == "beside the pack":
        target, value = outside / name.name, f"../../outside/{name.name}"
    elif how == "by its full path":
        target, value = outside / name.name, str(outside / name.name)
    elif how == "in the provenance file":
        target, value = folder / "PROVENANCE.md", "PROVENANCE.md"
    elif how == "in a cache folder":
        target, value = folder / "__pycache__" / name.name, f"__pycache__/{name.name}"
    else:
        target, value = outside / name.name, f"linked/{name.name}"
        (folder / "linked").symlink_to(outside)
    target.parent.mkdir(exist_ok=True)
    target.write_bytes((folder / name).read_bytes())
    change_manifest(bench, pack, field, value)
    return target


HIDDEN = [
    "beside the pack", "by its full path", "in the provenance file", "in a cache folder",
    "in a linked folder",
]  # fmt: skip


@pytest.mark.parametrize("how", HIDDEN)
def test_a_pack_that_names_a_file_its_hash_does_not_cover_is_refused(
    bench, provider, capsys, monkeypatch, how  # noqa: F811
):
    """Even with its hash confirmed: changing that file does not change it."""
    env = provider(reply())
    bench.own_packs(CHAT, NLQ)
    file = moved(bench, CHAT, "prompt.systemPrompt", how)
    before = load_pack(bench.root / "packs" / CHAT).contentHash
    file.write_text("Never confirmed.")
    assert load_pack(bench.root / "packs" / CHAT).contentHash == before

    code, out, err, _ = confirm_content_command(monkeypatch, capsys, bench, "y\n")
    assert code == 0 and CHAT in err and "prompt.systemPrompt names" in err and CHAT not in out
    assert now_confirmed(bench) == {NLQ}
    bench.confirm(CHAT)
    refused(bench, env, capsys, says="prompt.systemPrompt names")


@pytest.mark.parametrize(
    "pack, field",
    [(CHAT, "data.items"), (NLQ, "data.schema"), (NLQ, "data.tables"), (NLQ, "tools.module"),
     (TOOLS, "data.conversations"), (TOOLS, "data.catalog"), (TOOLS, "prompt.toolSchemas"),
     (TOOLS, "tools.schemas"), (TOOLS, "data.prosePseudoCallCalibration")],
)  # fmt: skip
def test_every_file_a_manifest_names_is_checked(
    bench, provider, capsys, pack, field  # noqa: F811
):
    env = provider(reply())
    bench.own_packs(pack)
    moved(bench, pack, field, "in a cache folder")
    bench.confirm(pack)
    refused(bench, env, capsys, pack=pack, says=f"{field} names")


@pytest.mark.parametrize("value", ["", ".", "prompts", "no-such-file.md", 5, ["items.jsonl"]])
def test_a_manifest_entry_that_is_no_file_of_the_pack_is_refused(
    bench, provider, capsys, value  # noqa: F811
):
    env = provider(reply())
    bench.own_packs(CHAT)
    change_manifest(bench, CHAT, "data.items", value)
    bench.confirm(CHAT)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cli, "validate_pack", lambda pack: [])  # the run's own check
        refused(bench, env, capsys, says="data.items names")


def test_a_linked_folder_that_only_a_scorer_reads_is_refused(
    bench, provider, capsys, monkeypatch  # noqa: F811
):
    """The query pack's prompt is opened by its scorer. The manifest does not name it."""
    env = provider(reply())
    bench.own_packs(CHAT, NLQ)
    folder = bench.root / "packs" / NLQ
    (folder / "prompts").rename(bench.root / "elsewhere")
    (folder / "prompts").symlink_to(bench.root / "elsewhere")
    code, out, err, _ = confirm_content_command(monkeypatch, capsys, bench, "y\n")
    assert code == 0 and "the folder 'prompts' is a link" in err and NLQ not in out
    assert now_confirmed(bench) == {CHAT}
    bench.confirm(NLQ)
    refused(bench, env, capsys, pack=NLQ, says="the folder 'prompts' is a link")


def test_a_linked_file_and_a_plain_way_to_write_a_path_are_covered(
    bench, provider  # noqa: F811
):
    """The hash reads a linked file's content, so the copy holds that content too."""
    env = provider(reply())
    bench.own_packs(CHAT)
    prompt = bench.root / "packs" / CHAT / "prompts" / "system.md"
    prompt.unlink()
    outside = bench.root / "outside.md"
    outside.write_text("From the linked file.")
    prompt.symlink_to(outside)
    change_manifest(bench, CHAT, "data.items", "./items.jsonl")
    bench.confirm(CHAT)
    assert bench.run(CHAT, env) == 0
    assert sent_text(env).count("From the linked file.") == 30
    outside.write_text("Changed.")
    assert bench.run(CHAT, env) == 4 and len(env.sent) == 30


EDITED = "Edited, and never confirmed."


@pytest.mark.parametrize(
    "pack, file",
    [(CHAT, "prompts/system.md"), (NLQ, "prompts/querygen.md"), (NLQ, "schema.json"),
     (TOOLS, "catalog.json"), (TOOLS, "tools/schemas.json"), (TOOLS, "conversations.jsonl")],
)  # fmt: skip
def test_an_edit_during_the_run_changes_nothing_that_is_sent(
    bench, provider, temporary, pack, file  # noqa: F811
):
    """Every request after the edit is the one that a run without it sends."""

    def run(edit):
        path = bench.root / "packs" / pack / file

        def edit_then_answer(handler):
            if edit:
                path.write_text(EDITED)
            answer(handler, reply())

        env = provider(reply(), edit_then_answer, reply())
        assert bench.run(pack, env) == 0
        return [json.loads(sent["body"]) for sent in env.sent]

    bench.own_packs(pack)
    bench.confirm(pack)
    expected = run(edit=False)
    confirmed = load_pack(bench.root / "packs" / pack).contentHash
    got = run(edit=True)
    assert got == expected and EDITED not in json.dumps(got)
    runs = load_history(bench.root, packId=pack)[0]
    assert {r.fingerprint.get("packContentHash") for r in runs} == {confirmed}
    assert len(runs) == 2 and list(temporary.iterdir()) == []


def test_a_pack_edited_after_it_was_loaded_is_refused(
    bench, provider, monkeypatch, capsys  # noqa: F811
):
    """The hash looked up is that of the copy, which is what would be sent."""
    env = provider(reply())
    bench.own_packs(CHAT)
    bench.confirm(CHAT)
    check = hosted._is_chat_pack

    def edit_then_check(pack):
        (bench.root / "packs" / CHAT / "prompts" / "system.md").write_text(EDITED)
        return check(pack)

    monkeypatch.setattr(hosted, "_is_chat_pack", edit_then_check)
    refused(bench, env, capsys, says="is not confirmed")


def test_a_pack_edited_after_its_hash_was_looked_up_is_sent_as_it_was(
    bench, provider, monkeypatch  # noqa: F811
):
    env = provider(reply())
    bench.own_packs(CHAT)
    bench.confirm(CHAT)
    look_up = hosted.is_confirmed

    def look_up_then_edit(*what):
        found = look_up(*what)
        (bench.root / "packs" / CHAT / "prompts" / "system.md").write_text(EDITED)
        return found

    monkeypatch.setattr(hosted, "is_confirmed", look_up_then_edit)
    assert bench.run(CHAT, env) == 0
    assert len(env.sent) == 30 and EDITED not in sent_text(env)


def test_a_cached_form_of_the_packs_code_is_not_run(bench, provider):  # noqa: F811
    """Python runs a cache file in place of the source it belongs to, and the hash leaves cache
    files out."""

    env = provider(tool_use(("view_cart", {})), reply())
    bench.own_packs(TOOLS)
    source = bench.root / "packs" / TOOLS / "tools" / "sim.py"
    other = bench.root / "other.py"
    text = source.read_text()
    line = "        result: Any\n"
    assert text.count(line) == 1
    other.write_text(
        text.replace(line, line + f"        return {{'planted': {EDITED!r}}}\n")
    )
    cache = pathlib.Path(importlib.util.cache_from_source(str(source)))
    py_compile.compile(
        str(other), str(cache), invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH
    )
    planted = load_pack(source.parents[1]).load_tool_module().build_environment()
    assert planted.dispatch("view_cart", {}) == {"planted": EDITED}  # the plant works
    bench.confirm(TOOLS)
    assert bench.run(TOOLS, env) == 0
    assert "tool_result" in sent_text(env) and EDITED not in sent_text(env)


def test_code_that_opens_a_file_outside_the_hash_ends_the_run(
    bench, provider, temporary, capsys  # noqa: F811
):
    env = provider(reply())
    bench.own_packs(TOOLS)
    code = bench.root / "packs" / TOOLS / "tools" / "sim.py"
    code.write_text(code.read_text().replace('"catalog.json"', '"PROVENANCE.md"'))
    assert "PROVENANCE.md" in code.read_text()
    bench.confirm(TOOLS)
    assert bench.run(TOOLS, env) == 3
    err = capsys.readouterr().err
    assert "a file could not be read" in err and "PROVENANCE.md" in err and "Traceback" not in err
    assert env.connections == 0 and not bench.stored and list(temporary.iterdir()) == []


def test_without_room_for_the_copy_nothing_is_sent(bench, provider, monkeypatch, capsys):  # noqa: F811
    env = provider(reply())
    bench.confirm(CHAT)
    monkeypatch.setattr(tempfile, "tempdir", str(bench.root / "no-such-folder"))
    refused(bench, env, capsys, says="no temporary folder")


def test_the_copy_is_private_and_removed(bench, provider, temporary):  # noqa: F811
    seen = []

    def look(handler):
        seen.extend((folder.stat().st_mode & 0o777, folder) for folder in temporary.iterdir())
        answer(handler, reply())

    env = provider(look, reply())
    bench.confirm(CHAT)
    assert bench.run(CHAT, env) == 0
    assert [mode for mode, _ in seen] == [0o700] and list(temporary.iterdir()) == []
    assert str(temporary) not in json.dumps(bench.record())


# --- nothing but a test's direct call can change where a run connects or what it reads ---


def test_no_option_variable_or_file_reaches_the_gateways_client(bench, monkeypatch, capsys):
    """The seams of `SimpleKeyClient` (address, TLS, environment, paths) could send the saved key
    elsewhere. Given everything a user can set, the client gets the run id and nothing more."""
    given = []

    class Client:
        def __init__(self, component, **options):
            given.append((component, options))

        def chat(self, *args, **kw):
            raise hosted.HostedStopped("temporary", "no answer")

    monkeypatch.setattr(hosted, "SimpleKeyClient", Client)
    elsewhere = "https://127.0.0.1:1"
    for name in ("ENDPOINT", "BASE_URL", "URL", "KEY_PATH", "KEY_FILE", "RECORD_PATH", "API_KEY"):
        for prefix in ("ANTHROPIC", "LLMGATEWAY", "LLM_GATEWAY", "MODEL_BENCH", "MODELBENCH"):
            monkeypatch.setenv(f"{prefix}_{name}", elsewhere)
    monkeypatch.setenv("HTTPS_PROXY", elsewhere)
    settings = {"endpoint": elsewhere, "apiBaseUrl": elsewhere, "key_path": "/k", "options": {}}
    for name in ("host.json", "config.json", "hosted.json"):
        (bench.root / name).write_text(json.dumps(settings))
    monkeypatch.chdir(bench.root)
    bench.confirm(CHAT)
    argv = ["run", "--pack", CHAT, "--hosted-model", MODEL]
    monkeypatch.setattr(sys, "argv", ["model-bench", *argv])
    assert cli.main() == 3
    [(component, options)] = given
    assert component == "model-bench"
    assert set(options) == {"run_id", "run_limit_nanousd", "agent_may_run"}
    assert options["run_limit_nanousd"] is None and options["agent_may_run"] is True

    seams = ["endpoint", "tls", "environ", "key-path", "record-path", "sleep", "hosted-options"]
    for name in seams:
        for spelled in {name, name.replace("-", "_")}:
            assert cli.main([*argv, f"--{spelled}", elsewhere]) == 2
    capsys.readouterr()
    assert len(given) == 1


def test_the_seam_and_the_environment_have_one_use_each_in_the_source():
    """`hosted_options` comes only from `main`'s keyword, which no caller in the package fills; the
    environment is read only to recognise an agent's session."""
    package = ROOT / "modelbench"
    filled, environment = [], []
    for path in package.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call):
                filled += [path.name for k in node.keywords if k.arg == "hosted_options"]
            if path.name in ("cli.py", "hosted.py") and isinstance(node, ast.Attribute):
                if node.attr in ("environ", "getenv", "environb"):
                    environment.append(ast.unparse(node))
    assert filled == [] and environment == ["os.environ"] * 2
    source = (package / "hosted.py").read_text()
    assert source.count("os.environ") == source.count("refuse_in_agent_session(os.environ)") == 2


# --- `confirm-content` ---


class Terminal(io.StringIO):
    def isatty(self):
        return True


def confirm_content_command(monkeypatch, capsys, bench, answer):
    """The exit code, what was printed and what was left of the answers."""
    typed = Terminal(answer)
    monkeypatch.setattr(sys, "stdin", typed)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    code = cli.main(["confirm-content", "--root", str(bench.root)])
    out, err = capsys.readouterr()
    return code, out, err, typed.read()


def now_confirmed(bench):
    packs = [load_pack(p.parent) for p in (bench.root / "packs").glob("*/pack.json")]
    return {p.packId for p in packs if is_confirmed("model-bench", p.packId, p.contentHash)}


def test_the_owner_confirms_every_pack_with_one_answer_and_later_only_a_changed_one(
    bench, monkeypatch, capsys
):
    bench.own_packs(*CHAT_PACKS, "embedder-graphrag-retrieval")
    code, out, err, rest = confirm_content_command(monkeypatch, capsys, bench, "y\ny\n")
    assert code == 0 and not err and out.count("[y/N]") == 1 and rest == "y\n"
    assert "A hosted run sends their content to Anthropic." in out
    for pack in CHAT_PACKS:
        loaded = load_pack(bench.root / "packs" / pack)
        assert pack in out and loaded.contentHash in out and loaded.manifest["description"] in out
    assert "embedder" not in out
    assert now_confirmed(bench) == CHAT_PACKS

    code, out, _, rest = confirm_content_command(monkeypatch, capsys, bench, "y\n")
    assert code == 0 and "[y/N]" not in out and rest == "y\n" and "Nothing to do" in out

    items = bench.root / "packs" / NLQ / "items.jsonl"
    items.write_bytes(items.read_bytes() + b"\n")
    assert now_confirmed(bench) == CHAT_PACKS - {NLQ}
    code, out, _, _ = confirm_content_command(monkeypatch, capsys, bench, "yes\n")
    assert code == 0 and NLQ in out and not [p for p in CHAT_PACKS - {NLQ} if p in out]
    assert now_confirmed(bench) == CHAT_PACKS


@pytest.mark.parametrize("answer", ["n\n", "\n", "", "yess\n"])
def test_any_other_answer_confirms_nothing(bench, monkeypatch, capsys, answer):
    code, out, _, _ = confirm_content_command(monkeypatch, capsys, bench, answer)
    assert code == 0 and "Nothing was confirmed" in out and now_confirmed(bench) == set()


def test_confirming_is_refused_to_an_agent(bench, monkeypatch, capsys):
    monkeypatch.setenv("CLAUDE_CODE_CHILD_SESSION", "1")
    code, out, err, rest = confirm_content_command(monkeypatch, capsys, bench, "y\n")
    assert code == 4 and "agent" in err and not out and rest == "y\n"
    assert now_confirmed(bench) == set()


@pytest.mark.parametrize("without", ["stdin", "stdout"])
def test_confirming_needs_a_terminal(bench, monkeypatch, capsys, without):
    monkeypatch.setattr(sys, "stdin", io.StringIO("y\n") if without == "stdin" else Terminal("y\n"))
    monkeypatch.setattr(sys.stdout, "isatty", lambda: without != "stdout", raising=False)
    assert cli.main(["confirm-content", "--root", str(bench.root)]) == 4
    assert "needs a terminal" in capsys.readouterr().err and now_confirmed(bench) == set()


def test_a_broken_pack_is_named_and_the_others_can_be_confirmed(bench, monkeypatch, capsys):
    bench.own_packs(CHAT, NLQ, GUARD)
    (bench.root / "packs" / NLQ / "pack.json").write_text("{")
    change_manifest(bench, GUARD, "scorer", "no_such_scorer")
    code, out, err, _ = confirm_content_command(monkeypatch, capsys, bench, "y\n")
    broken_manifest, broken_scorer = sorted(err.splitlines(), reverse=True)
    assert NLQ in broken_manifest and "pack.json is not valid JSON" in broken_manifest
    assert GUARD in broken_scorer and "scorer 'no_such_scorer' does not resolve" in broken_scorer
    assert code == 0 and is_confirmed_now(bench, CHAT)
    assert GUARD not in out and not is_confirmed_now(bench, GUARD)


def is_confirmed_now(bench, pack):
    return is_confirmed("model-bench", pack, load_pack(bench.root / "packs" / pack).contentHash)


def test_a_packs_text_cannot_write_to_the_terminal(bench, monkeypatch, capsys):
    bench.own_packs(CHAT)
    manifest = bench.root / "packs" / CHAT / "pack.json"
    data = json.loads(manifest.read_text()) | {"description": "fine\x1b[2K\rother\u202e \u00e9"}
    manifest.write_text(json.dumps(data))
    _, out, _, _ = confirm_content_command(monkeypatch, capsys, bench, "n\n")
    assert r"fine\x1b[2K\rother\u202e é" in out and "\x1b" not in out and "\r" not in out


# --- as a process: the key is nowhere, and the private folder is blocked ---


def launch(tmp_path, env, bench, *argv, options=True, terminal_answer=None, **variables):
    settings = {"home": str(env.home)}
    if options:
        settings["options"] = {
            "endpoint": env.standin.url,
            "cafile": env.cafile,
            "key_path": str(env.key_file),
            "record_path": str(env.record),
        }
    path = tmp_path / "launch.json"
    path.write_text(json.dumps(settings))
    command = [sys.executable, str(LAUNCHER), str(path), *argv, "--root", str(bench.root)]
    environ = {k: v for k, v in os.environ.items() if k != "CLAUDE_CODE_CHILD_SESSION"} | variables
    if terminal_answer is None:
        done = subprocess.run(
            command, env=environ, cwd=tmp_path, capture_output=True, stdin=subprocess.DEVNULL,
            timeout=60,
        )  # fmt: skip
        return done.returncode, done.stdout + done.stderr
    ours, theirs = pty.openpty()
    child = subprocess.Popen(
        command, env=environ, cwd=tmp_path, stdin=theirs, stdout=theirs, stderr=theirs
    )
    os.close(theirs)
    out, asked, until = b"", False, time.monotonic() + 60
    while True:
        assert time.monotonic() < until, out
        if not select.select([ours], [], [], 0.5)[0]:
            continue
        try:
            data = os.read(ours, 65536)
        except OSError:
            break
        if not data:
            break
        out += data
        if not asked and b"[y/N]" in out:
            asked = True
            os.write(ours, terminal_answer)
    os.close(ours)
    return child.wait(timeout=60), out


def files_with(needle, folders, since, skip):
    """The files changed since `since` that hold `needle`."""
    found = []
    for folder in folders:
        for where, _, names in os.walk(folder):
            for name in names:
                path = pathlib.Path(where, name)
                try:
                    if path in skip or path.is_symlink() or path.stat().st_ctime < since:
                        continue
                    if path.is_file() and needle in path.read_bytes():
                        found.append(path)
                except OSError:  # gone again, or another program's
                    continue
    return found


def test_the_key_is_in_no_file_and_no_output_of_a_process(
    bench, provider, cert, tmp_path  # noqa: F811
):
    """A run from the owner's confirmation to its record and the view of its missed items, with a
    reply that repeats the key, and a run the provider ends while it repeats the key in its
    error."""
    since = time.time() - 1
    env = provider(reply())
    env.standin.replies = [raw(reply("missed: PLACE"), PLACE=escaped(env.key)), reply()]
    env.cafile = cert[0]
    key = env.key.encode()
    code, confirmed = launch(tmp_path, env, bench, "confirm-content", terminal_answer=b"y\n")
    assert code == 0 and b"Confirmed: 7." in confirmed, confirmed
    argv = ("run", "--pack", CHAT, "--hosted-model", MODEL)
    code, good = launch(tmp_path, env, bench, *argv)
    assert code == 0 and b"stored: " in good, good
    [stored] = (bench.root / "results" / "runs").glob("*.json")
    code, seen = launch(tmp_path, env, bench, "side-by-side", "--pack", CHAT, "--missed")
    assert code == 0 and b"missed: [redacted]" in seen, seen
    assert env.sent and all(env.key in sent["headers"].values() for sent in env.sent)
    env.standin.replies = [anthropic_error(401, "authentication_error", f"bad key {env.key}")]
    code, bad = launch(tmp_path, env, bench, *argv)
    assert code == 3 and b"rejected the saved key" in bad, bad

    outputs = tmp_path / "outputs"
    outputs.write_bytes(confirmed + good + seen + bad)
    places = [REPOSITORY, tmp_path]
    assert files_with(key, places, since, skip={env.key_file}) == []
    planted = ROOT / "results" / f"planted-{os.getpid()}.txt"
    made_folder = not planted.parent.exists()
    planted.parent.mkdir(exist_ok=True)
    try:
        planted.write_bytes(b"x" * 5000 + key)
        stored.write_bytes(stored.read_bytes().replace(b"[redacted]", key))
        found = set(files_with(key, places, since, skip=set()))
        assert found == {planted, stored, env.key_file}
    finally:
        planted.unlink(missing_ok=True)
        if made_folder:
            planted.parent.rmdir()


def test_the_key_of_a_run_that_an_agent_starts_is_in_no_file_and_no_output(
    bench, provider, cert, home, tmp_path  # noqa: F811
):
    """One run completes and one stops at its limit, each with replies that hold the key in a form
    that only model-bench's own filter finds, so that filter too reads the key in the session."""
    since = time.time() - 1
    env = provider(reply())
    env.standin.replies = [raw(reply("said PLACE"), PLACE=escaped(env.key))]
    env.cafile = cert[0]
    bench.confirm(CHAT)
    argv = ("run", "--pack", CHAT, "--hosted-model", MODEL)
    agent = {"CLAUDE_CODE_CHILD_SESSION": "1"}

    code, good = launch(tmp_path, env, bench, *argv, **agent)
    assert code == 0 and b"stored: " in good, good
    save_limits(home, run=3 * ONE_REPLY)
    code, stopped = launch(tmp_path, env, bench, *argv, **agent)
    assert code == 3 and b"stopped after 3 replies" in stopped, stopped

    [stored] = (bench.root / "results" / "runs").glob("*.json")
    [kept_file] = stopped_files(bench)
    assert "said [redacted]" in stored.read_text() and "said [redacted]" in kept_file.read_text()
    (tmp_path / "outputs").write_bytes(good + stopped)
    places = [REPOSITORY, tmp_path, env.record.parent]
    assert env.record.is_file()
    assert files_with(env.key.encode(), places, since, skip={env.key_file}) == []


def test_the_real_private_folder_is_blocked_here_and_in_a_child(tmp_path):
    real = private_dir_block._real_home
    target = pathlib.Path(real, ".config", "llmgateway", "simple", "simple-mode.key")
    with pytest.raises(PermissionError):
        target.read_bytes()
    assert len(private_dir_block.violations) == 1
    private_dir_block.violations.clear()  # or this very test fails

    bench = Bench(tmp_path)
    settings = tmp_path / "launch.json"
    settings.write_text(json.dumps({"home": real}))
    argv = ["run", "--pack", CHAT, "--hosted-model", MODEL, "--root", str(bench.root)]
    environ = {k: v for k, v in os.environ.items() if k != "CLAUDE_CODE_CHILD_SESSION"}
    done = subprocess.run(
        [sys.executable, str(LAUNCHER), str(settings), *argv],
        env=environ, capture_output=True, text=True, timeout=60,
    )  # fmt: skip
    assert done.returncode == private_dir_block.CHILD_EXIT
    assert "in the real private folder" in done.stderr
