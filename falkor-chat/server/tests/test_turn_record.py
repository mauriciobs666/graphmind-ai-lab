"""The record of measured runs (`turn_record.py`; cyber-storefront plan §3.10, note §7.3).

The lines are read back from the real file. Model calls go through the real `ModelGateway` and
transport to a server on 127.0.0.1 (`test_spend_wiring.FakeProvider`).
"""

from __future__ import annotations

import json
import logging
import os
import socket
import stat
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from test_query_graph_data_routing import (
    CATALOG_FILTER_REPLY,
    CTX,
    NO_OVERRIDES,
    ROWS,
    RUN,
    STEP,
    StubQueryServices,
)
from test_spend_wiring import MESSAGES, PRICE, REF, FakeProvider, _answer

from falkorchat import turn_record
from falkorchat.executor import WorkflowExecutor
from falkorchat.modelconfig import ModelGateway, Overlay, ProviderCatalog
from falkorchat.spend import PaidCallBlockedError, SpendCounter, SpendRecord
from falkorchat.tools import QueryGraphDataTool, ToolRegistry
from falkorchat.transport import ProviderCallError
from falkorchat.turn_record import TurnRecorder, record

IDS = {"turn_id": "T1", "thread_id": "thread-1", "message_id": "message-1"}


@pytest.fixture()
def path(tmp_path) -> Path:
    return tmp_path / "run" / "turns.jsonl"


@pytest.fixture()
def recorder(path) -> TurnRecorder:
    return TurnRecorder(path)


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]


def _errors(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]


# ── one line ─────────────────────────────────────────────────────────────────


def test_a_line_of_a_turn_has_its_kind_time_and_ids(recorder, path):
    before = time.time_ns() // 1_000_000
    with recorder.turn(**IDS):
        recorder.write("tool", name="view_cart", arguments={}, result="[]")
    [line] = _lines(path)
    assert before <= line.pop("time") <= time.time_ns() // 1_000_000
    assert line == {
        "event": "tool", "turnId": "T1", "threadId": "thread-1", "messageId": "message-1",
        "name": "view_cart", "arguments": {}, "result": "[]",
    }


def test_a_line_outside_a_turn_has_no_ids(recorder, path):
    recorder.write("server", processId=7)
    [line] = _lines(path)
    assert set(line) == {"event", "time", "processId"}


def test_a_line_is_in_the_file_as_soon_as_it_is_written(recorder, path):
    with pytest.raises(RuntimeError), recorder.turn(**IDS):
        recorder.write("turn_start", visitorMessage="hi")
        assert [x["event"] for x in _lines(path)] == ["turn_start"]
        recorder.write("request", messagesSent=1)
        raise RuntimeError("the model failed")
    assert [x["event"] for x in _lines(path)] == ["turn_start", "request"]


def test_nothing_is_cut(recorder, path):
    text = "Olá \u2028 \x00 “ção” \ud800 " + "x" * 300_000 + "end"
    recorder.write("tool", result=text, arguments={"deep": [{"text": text}]})
    [line] = _lines(path)
    assert line["result"] == text and line["arguments"]["deep"][0]["text"] == text


def test_the_recorders_own_keys_cannot_be_replaced(recorder, path):
    with recorder.turn(**IDS):
        recorder.write("tool", event="other", turnId="other", time=0)
    [line] = _lines(path)
    assert (line["event"], line["turnId"]) == ("tool", "T1") and line["time"] > 0


def test_lines_of_many_threads_stay_whole_and_with_their_own_turn(recorder, path):
    def turn(number: int) -> None:
        with recorder.turn(turn_id=f"T{number}", thread_id="t", message_id=f"m{number}"):
            for step in range(20):
                record("tool", number=number, step=step, result="y" * 5000)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(turn, range(40)))
    lines = _lines(path)
    assert len(lines) == 800
    assert all((x["turnId"], x["messageId"]) == (f"T{x['number']}", f"m{x['number']}")
               for x in lines)


# ── the current turn ─────────────────────────────────────────────────────────


def test_record_writes_to_the_recorder_of_the_current_turn_only(recorder, path):
    record("tool", name="before")
    with recorder.turn(**IDS):
        record("tool", name="during")
    record("tool", name="after")
    assert [x["name"] for x in _lines(path)] == ["during"]


@pytest.mark.parametrize("fails", [False, True])
def test_a_reused_thread_does_not_keep_the_turn(recorder, path, fails):
    def turn() -> None:
        with recorder.turn(**IDS):
            if fails:
                raise RuntimeError

    with ThreadPoolExecutor(1) as pool:
        assert (pool.submit(turn).exception() is not None) is fails
        pool.submit(recorder.write, "answer", model="m").result()
    [line] = _lines(path)
    assert "turnId" not in line


def test_a_turn_inside_a_turn_gives_the_outer_one_back(recorder, path):
    with recorder.turn(**IDS):
        with recorder.turn(turn_id="T2", thread_id="t2", message_id="m2"):
            record("tool")
        record("tool")
    assert [x["turnId"] for x in _lines(path)] == ["T2", "T1"]


# ── failures ─────────────────────────────────────────────────────────────────


def test_a_failing_file_is_logged_and_never_raised(tmp_path, caplog):
    (tmp_path / "file").write_text("")
    recorder = TurnRecorder(tmp_path / "file" / "turns.jsonl")
    with recorder.turn(**IDS):
        recorder.write("reply", ownWords="a private sentence")
        record("reply", ownWords="a private sentence")
    [first, second] = _errors(caplog)
    assert "reply" in first and "turns.jsonl" in first and first == second
    assert "private" not in caplog.text


def test_a_value_that_cannot_be_written_is_logged_and_the_next_line_works(
    recorder, path, caplog
):
    recorder.write("tool", result=object())
    recorder.write("tool", result=1)
    assert len(_errors(caplog)) == 1
    assert [x["result"] for x in _lines(path)] == [1]


def test_writing_works_again_once_the_fault_is_gone(tmp_path):
    folder = tmp_path / "run"
    folder.write_text("")
    recorder = TurnRecorder(folder / "turns.jsonl")
    recorder.write("server", n=1)
    folder.unlink()
    recorder.write("server", n=2)
    assert [x["n"] for x in _lines(folder / "turns.jsonl")] == [2]


def test_a_line_cut_off_by_a_killed_server_does_not_swallow_the_next_one(recorder, path):
    """The new server's `server` line would otherwise be glued to it, and lost."""
    recorder.write("server", n=1)
    with path.open("ab") as file:
        file.write(b'{"event": "tool", "resu')
    TurnRecorder(path).write("server", n=2)
    first, cut, last = path.read_text().strip().split("\n")
    assert json.loads(first)["n"] == 1 and json.loads(last)["n"] == 2
    assert cut == '{"event": "tool", "resu'


# ── the file ─────────────────────────────────────────────────────────────────


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_the_file_and_its_folder_are_the_owners_only(recorder, path):
    old = os.umask(0)
    try:
        recorder.write("server")
    finally:
        os.umask(old)
    assert (_mode(path), _mode(path.parent)) == (0o600, 0o700)


def test_an_existing_file_that_others_can_read_is_closed_to_them_first(recorder, path):
    path.parent.mkdir()
    path.write_text("")
    path.chmod(0o644)
    recorder.write("server")
    assert _mode(path) == 0o600


def test_something_that_is_no_file_is_not_written_to(tmp_path, caplog):
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo, 0o600)
    TurnRecorder(fifo).write("server")          # a plain open would wait for a reader for ever
    assert len(_errors(caplog)) == 1


@pytest.mark.parametrize("bad", ["", "turns.jsonl", "./turns.jsonl", "~/turns.jsonl"])
def test_a_relative_path_is_refused(bad):
    with pytest.raises(ValueError, match="FALKORCHAT_TURN_RECORD.*absolute"):
        TurnRecorder(bad)


def test_a_path_inside_the_repository_is_refused_also_through_a_link(tmp_path):
    root = Path(turn_record.__file__).resolve().parents[3]
    (tmp_path / "link").symlink_to(root)
    for inside in (root / "x.jsonl", root / "docs" / "x.jsonl", tmp_path / "link" / "x.jsonl"):
        with pytest.raises(ValueError, match="outside the repository"):
            TurnRecorder(inside)
        assert not inside.exists()


@pytest.mark.parametrize("kind", ["the same", "a link", "a hard link", "before either exists"])
def test_the_spending_record_is_refused_as_the_turn_record(tmp_path, kind):
    """The two would overwrite each other's lines and pages."""
    record, path = tmp_path / "spend.sqlite3", tmp_path / "turns.jsonl"
    if kind == "a hard link":
        record.write_text("")
        path.hardlink_to(record)
    elif kind == "the same":
        path = tmp_path / "x" / ".." / "spend.sqlite3"
    else:
        path.symlink_to(record)
        if kind == "a link":
            record.write_text("")
    with pytest.raises(ValueError, match="FALKORCHAT_TURN_RECORD.*spending record"):
        TurnRecorder(path, spending_record=record)
    TurnRecorder(tmp_path / "other.jsonl", spending_record=record)


# ── the `answer` line of each model call ─────────────────────────────────────


@pytest.fixture()
def provider():
    server = FakeProvider()
    yield server
    server.close()


def _gateway(provider, recorder=None, *, url=None, roles=None, spend=None, default=REF):
    options = {
        "baseURL": url or f"http://127.0.0.1:{provider.port}/v1", "apiKey": "k-secret",
        "headers": {"X-Team": "h-secret"},
    }
    return ModelGateway(
        ProviderCatalog({"hosted": {"options": options}}, path="opencode.json"),
        Overlay({
            "defaults": {k: default for k in ("agent", "step", "guard", "extraction", "embedding")},
            "models": {REF: {"price": PRICE}, "hosted/model-y": {"timeout": 1}},
            "roles": roles or {},
        }, path="models.json"),
        spend=spend, turn_record=recorder,
    )


def _answers(path: Path) -> list[dict]:
    lines = [x for x in _lines(path) if x["event"] == "answer"]
    for line in lines:
        assert line.pop("time") > 0
        del line["event"]
    return lines


T1 = {"turnId": "T1", "threadId": "thread-1", "messageId": "message-1"}
# 1,000 tokens at US$2 and 100 at US$8 per million
ANSWERED = {"model": REF, "reportedModel": None, "inputTokens": 1000, "outputTokens": 100,
            "cost": 0.0028, "status": "known", "failure": None}


def test_an_answer_has_the_model_its_tokens_and_its_cost(provider, recorder, path):
    provider.replies = [_answer()]
    with recorder.turn(**IDS):
        _gateway(provider).llm("step").complete(MESSAGES)   # needs no parameter in a turn
    assert _answers(path) == [{**T1, **ANSWERED}]


def test_the_name_the_provider_gives_is_kept_beside_ours(provider, recorder, path):
    status, body = _answer()
    provider.replies = [
        (status, json.dumps({**json.loads(body), "model": "model-x-20261001"}).encode())
    ]
    _gateway(provider, recorder).llm("step").complete(MESSAGES)
    [line] = _answers(path)
    assert (line["model"], line["reportedModel"]) == (REF, "model-x-20261001")


@pytest.mark.parametrize("reply, status, cost, failure", [
    ((400, b"{}"), "free", 0, "http 400"),
    ((429, b"{}"), "free", 0, "http 429"),
    ((500, b'{"error": "k-secret"}'), "unknown", None, "http 500"),
    ("reset", "unknown", None, "network"),
    ("cut", "unknown", None, "read"),
    ((200, b"<html>"), "unknown", None, "invalid_json"),
    ((200, b'{"error": {"message": "private words"}}'), "unknown", None, "body_error"),
])
def test_a_failed_call_is_recorded_without_a_model_and_with_what_it_can_have_cost(
    provider, recorder, path, reply, status, cost, failure
):
    provider.replies = [reply]
    with recorder.turn(**IDS), pytest.raises(ProviderCallError):
        _gateway(provider, recorder).llm("step").complete(MESSAGES)
    assert _answers(path) == [{
        **T1, "model": None, "reportedModel": None, "inputTokens": None, "outputTokens": None,
        "cost": cost, "status": status, "failure": failure,
    }]


def test_a_model_without_a_price_keeps_its_tokens(provider, recorder, path):
    provider.replies = [_answer()]
    _gateway(provider, recorder, default="hosted/model-y").llm("step").complete(MESSAGES)
    assert _answers(path) == [
        {**ANSWERED, "model": "hosted/model-y", "cost": None, "status": "unknown"}
    ]


def test_a_call_outside_a_turn_is_recorded_without_a_turn_also_after_one(
    provider, recorder, path
):
    provider.replies = [_answer(), _answer()]
    llm = _gateway(provider, recorder).llm("step")

    def turn() -> None:
        with recorder.turn(**IDS):
            llm.complete(MESSAGES)

    with ThreadPoolExecutor(1) as pool:
        pool.submit(turn).result()
        pool.submit(llm.complete, MESSAGES).result()
    assert _answers(path) == [{**T1, **ANSWERED}, ANSWERED]


def test_without_a_recorder_nothing_is_written(provider, tmp_path):
    provider.replies = [_answer()]
    _gateway(provider).llm("step").complete(MESSAGES)
    assert list(tmp_path.iterdir()) == []


def test_the_agent_and_the_query_generator_are_both_recorded(provider, recorder, path):
    provider.replies = [
        _answer(None, tool_calls=[{"id": "c1", "type": "function", "function": {
            "name": "query_graph_data",
            "arguments": json.dumps({"question": "What is under $50?", "dataset": "catalog"}),
        }}]),
        _answer(CATALOG_FILTER_REPLY, usage=(500, 50)),
        _answer("We have the Bluetooth Speaker."),
    ]
    gateway = _gateway(provider, recorder)
    tool = QueryGraphDataTool(StubQueryServices(ROWS), models=gateway)
    executor = WorkflowExecutor(
        None, None, models=gateway, tool_registry=ToolRegistry([tool]), guard_judge=None
    )
    with recorder.turn(**IDS):
        executor._run_agent_node(
            CTX, {**RUN, "modelOverrides": NO_OVERRIDES}, STEP,
            {"systemPrompt": "Sell.", "tools": ["query_graph_data"]}, {"threadId": "t1"},
        )
    assert [(x["turnId"], x["inputTokens"]) for x in _answers(path)] == [
        ("T1", 1000), ("T1", 500), ("T1", 1000)
    ]


def test_each_model_of_a_fallback_chain_is_recorded(provider, recorder, path):
    provider.replies = [(500, b"{}"), _answer()]
    roles = {"shop": {"models": ["hosted/model-y", REF]}}
    _gateway(provider, recorder, roles=roles).llm("step", requested="shop").complete(MESSAGES)
    assert [(x["model"], x["failure"]) for x in _answers(path)] == [
        (None, "http 500"), (REF, None)
    ]


def test_a_refused_paid_call_is_recorded_as_refused(provider, recorder, path, tmp_path,
                                                    monkeypatch):
    real = socket.getaddrinfo
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, *a, **k: real(
        "93.184.216.34" if host == "paid.example.com" else host, *a, **k))
    counter = SpendCounter(SpendRecord(tmp_path / "x.test.sqlite3"))
    gateway = _gateway(provider, recorder, url="http://paid.example.com/v1", spend=counter)
    with pytest.raises(PaidCallBlockedError):
        gateway.llm("step").complete(MESSAGES)
    [line] = _answers(path)
    assert (line["model"], line["cost"], line["status"], line["failure"]) == (
        None, 0, "refused", "PaidCallBlockedError"
    )


def test_the_recorded_costs_add_up_to_the_spending_record(provider, recorder, path, tmp_path):
    counter = SpendCounter(SpendRecord(tmp_path / "x.test.sqlite3"))
    provider.replies = [_answer(usage=(n * 7, n)) for n in range(1, 21)]
    llm = _gateway(provider, recorder, spend=counter).llm("step")
    for _ in range(20):
        llm.complete(MESSAGES)
    recorded = sum(x["cost"] for x in _answers(path))
    assert round(recorded * 1_000_000_000) == counter.record.read().total > 0


@pytest.mark.parametrize("counted", [False, True])
def test_a_record_that_cannot_be_written_changes_neither_the_call_nor_its_count(
    provider, tmp_path, counted
):
    (tmp_path / "file").write_text("")
    counter = SpendCounter(SpendRecord(tmp_path / "x.test.sqlite3")) if counted else None
    provider.replies = [_answer("still here")]
    broken = TurnRecorder(tmp_path / "file" / "turns.jsonl")
    gateway = _gateway(provider, broken, spend=counter)
    assert gateway.llm("step").complete(MESSAGES) == "still here"
    if counted:
        assert (counter.record.read().calls, counter.counting) == (1, True)


def test_no_key_header_or_address_is_in_the_file(provider, recorder, path, caplog):
    provider.replies = [_answer(), (500, b'{"error": "k-secret h-secret"}'), "reset"]
    llm = _gateway(provider, recorder).llm("step")
    with recorder.turn(**IDS):
        llm.complete(MESSAGES)
        for _ in range(2):
            with pytest.raises(ProviderCallError):
                llm.complete(MESSAGES)
    assert b"k-secret" in provider.requests[0] and b"h-secret" in provider.requests[0]
    raw = path.read_text()
    assert raw.count("\n") == 3
    for private in ("k-secret", "h-secret", "Bearer", "127.0.0.1", str(provider.port), "http:"):
        assert private not in raw


def test_an_embedding_is_no_answer(provider, recorder, path):
    provider.replies = [(200, b'{"data": [{"embedding": [0.5]}]}')]
    _gateway(provider, recorder).embedder("embedding").embed("text")
    assert not path.exists()


def test_the_turn_is_read_on_the_thread_that_makes_the_call(provider, recorder, path):
    """Two visitors at once, one gateway."""
    provider.replies = [_answer(), _answer()]
    llm = _gateway(provider, recorder).llm("step")
    both = threading.Barrier(2)

    def turn(name: str) -> None:
        with recorder.turn(turn_id=name, thread_id="t", message_id=name):
            both.wait(10)
            llm.complete(MESSAGES)
            both.wait(10)

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(turn, ["A", "B"]))
    assert sorted(x["turnId"] for x in _answers(path)) == ["A", "B"]
