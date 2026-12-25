"""The spending record behind the real model path (cyber-storefront plan §3.9).

`ModelGateway` builds real clients over the real `transport.py`, and they call a real HTTP
server in this process that plays the hosted provider. The provider's name leads to a public
address when `spend.is_local_address` asks and to 127.0.0.1 when the client connects, so its
calls are counted although nothing leaves this machine.
"""

from __future__ import annotations

import contextlib
import json
import logging
import socket
import sqlite3
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient
from test_query_graph_data_routing import (
    CATALOG_FILTER_REPLY,
    CTX,
    NO_OVERRIDES,
    ROWS,
    RUN,
    STEP,
    StubQueryServices,
)

from falkorchat import app as app_mod
from falkorchat import config, spend, storefront_api
from falkorchat.app import create_app
from falkorchat.executor import WorkflowExecutor
from falkorchat.modelconfig import ModelGateway, Overlay, ProviderCatalog
from falkorchat.retry import RetryPolicy, call_with_retry
from falkorchat.spend import Outcome, SpendCounter, SpendRecord
from falkorchat.tools import QueryGraphDataTool, ToolRegistry
from falkorchat.transport import ProviderCallError

HOSTED = "paid.example.test"
REF = "hosted/model-x"
# US$2 per million input tokens, US$8 per million output tokens
PRICE = {"input": 2, "output": 8}
MESSAGES = [{"role": "user", "content": "hi"}]


def _answer(content="ok", *, usage=(1000, 100), tool_calls=None) -> tuple[int, bytes]:
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    body = {"choices": [{"message": message}]}
    if usage is not None:
        body["usage"] = {
            "prompt_tokens": usage[0], "completion_tokens": usage[1],
            "total_tokens": sum(usage),
        }
    return 200, json.dumps(body).encode()


# One answer of 1,000 + 100 tokens at PRICE: US$0.002 + US$0.0008 = 2,800,000 billionths
ONE_ANSWER = 2_800_000


class FakeProvider:
    """Answers from `replies` in order; `"hang"` never answers, `"reset"` drops the connection
    after reading the request, `"cut"` ends the body early."""

    def __init__(self) -> None:
        self.replies: list = []
        self.requests: list[bytes] = []
        self.during: list = []
        self.release = threading.Event()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                body = self.rfile.read(int(self.headers["Content-Length"]))
                fake.requests.append(self.raw_requestline + bytes(self.headers) + body)
                for look in fake.during:
                    look()
                reply = fake.replies.pop(0)
                if reply == "hang":
                    fake.release.wait(30)
                    return
                if reply == "reset":
                    self.connection.setsockopt(
                        socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
                    )
                    self.connection.close()
                    return
                status, data = reply if reply != "cut" else _answer()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data if reply != "cut" else data[:10])

            def log_message(self, *_args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.handle_error = lambda *_: None
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.release.set()
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture()
def provider(monkeypatch):
    real = socket.getaddrinfo

    def fake(host, port, *args, **kwargs):
        if host == HOSTED:
            address = "93.184.216.34" if port is None else "127.0.0.1"
            return real(address, port, *args, **kwargs)
        if host == "gone.example.test":
            raise socket.gaierror(-2, "Name or service not known")
        return real(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", fake)
    server = FakeProvider()
    yield server
    server.close()


@pytest.fixture()
def counter(tmp_path) -> SpendCounter:
    return SpendCounter(SpendRecord(tmp_path / "spend.sqlite3"))


def _gateway(base_url, counter, *, models=None, roles=None, default=REF) -> ModelGateway:
    catalog = ProviderCatalog(
        {"hosted": {"options": {"baseURL": base_url, "apiKey": "k-secret"}}}, path="opencode.json"
    )
    overlay = Overlay({
        "defaults": {k: default for k in ("agent", "step", "guard", "extraction", "embedding")},
        "models": {REF: {"price": PRICE}} if models is None else models,
        "roles": roles or {},
    }, path="models.json")
    return ModelGateway(catalog, overlay, spend=counter)


def _hosted(provider) -> str:
    return f"http://{HOSTED}:{provider.port}/v1"


def _statuses(counter) -> list[tuple]:
    conn = sqlite3.connect(counter.record.path)
    try:
        return conn.execute(
            "SELECT status, cost, model FROM calls ORDER BY started_at, rowid"
        ).fetchall()
    finally:
        conn.close()


# ── one test per outcome of the plan's table, over a real connection ─────────


@pytest.mark.parametrize(
    "reply, status, cost",
    [
        (_answer(), "known", ONE_ANSWER),
        ((400, b"{}"), "free", None),
        ((401, b"{}"), "free", None),
        ((429, b"{}"), "free", None),
        ((408, b"{}"), "unknown", None),
        ((500, b"{}"), "unknown", None),
        ((529, b"{}"), "unknown", None),
        ("hang", "unknown", None),
        ("reset", "unknown", None),
        ("cut", "unknown", None),
        ((200, b"<html>"), "unknown", None),
        ((200, b'{"error": {"message": "overloaded"}}'), "unknown", None),
        ((200, b"[]"), "unknown", None),
        (_answer(usage=None), "unknown", None),
    ],
    ids=["answer", "400", "401", "429", "408", "500", "529", "timeout", "lost", "cut-body",
         "unreadable", "error-in-200", "not-an-object", "no-counts"],
)
def test_each_outcome_over_a_real_connection(provider, counter, reply, status, cost):
    provider.replies = [reply]
    models = {REF: {"price": PRICE, "timeout": 0.5 if reply == "hang" else 30}}
    llm = _gateway(_hosted(provider), counter, models=models).llm("step")
    with contextlib.suppress(ProviderCallError):
        llm.chat(MESSAGES, [])
    assert len(provider.requests) == 1
    assert _statuses(counter) == [(status, cost, REF)]


def test_a_call_that_never_reaches_the_provider_costs_nothing(provider, counter):
    with socket.socket() as closed:              # bound and not listening: refused
        closed.bind(("127.0.0.1", 0))
        refused = f"http://{HOSTED}:{closed.getsockname()[1]}/v1"
        for url in (refused, "http://gone.example.test/v1"):
            with pytest.raises(ProviderCallError):
                _gateway(url, counter).llm("step").chat(MESSAGES, [])
    assert [row[0] for row in _statuses(counter)] == ["free", "free"]


def test_a_model_without_a_price_is_unknown_and_its_answer_still_arrives(provider, counter):
    provider.replies = [_answer("hello")]
    assert _gateway(_hosted(provider), counter, models={}).llm("step").complete(
        MESSAGES
    ) == "hello"
    assert _statuses(counter) == [("unknown", None, REF)]


def test_the_row_is_open_while_the_provider_works(provider, counter):
    seen: list = []
    provider.during.append(lambda: seen.extend(_statuses(counter)))
    provider.replies = [_answer()]
    _gateway(_hosted(provider), counter).llm("step").complete(MESSAGES)
    assert seen == [("open", None, REF)]


def test_the_price_never_reaches_the_provider(provider, counter):
    """The bytes on the wire are the same with and without it."""
    provider.replies = [_answer(), _answer(), _answer()]
    for settings in ({"temperature": 0}, {"temperature": 0, "price": PRICE},
                     {"temperature": 0, "price": "broken"}):
        _gateway(_hosted(provider), counter, models={REF: settings}).llm("step").complete(MESSAGES)
    plain, priced, broken = provider.requests
    assert b"temperature" in plain
    assert plain == priced == broken
    assert b"price" not in priced


def test_a_provider_on_this_machine_is_not_counted(provider, counter):
    provider.replies = [_answer()]
    _gateway(f"http://127.0.0.1:{provider.port}/v1", counter).llm("step").complete(MESSAGES)
    assert len(provider.requests) == 1
    assert counter.start("probe") and _statuses(counter) == [("open", None, "probe")]


def test_a_record_that_cannot_be_written_does_not_stop_the_call(provider, tmp_path):
    (tmp_path / "file").write_text("")
    counter = SpendCounter(SpendRecord(tmp_path / "file" / "s.sqlite3"))
    provider.replies = [_answer("still here")]
    assert _gateway(_hosted(provider), counter).llm("step").complete(MESSAGES) == "still here"
    assert (counter.counting, counter.waiting) == (False, 1)


# ── every call path is counted ───────────────────────────────────────────────


def test_the_agent_and_the_query_generator_are_both_counted(provider, counter):
    """One turn through a real executor and a real `query_graph_data`: two agent calls and
    the generator's one between them."""
    provider.replies = [
        _answer(None, tool_calls=[{"id": "c1", "type": "function", "function": {
            "name": "query_graph_data",
            "arguments": json.dumps({"question": "What is under $50?", "dataset": "catalog"}),
        }}]),
        _answer(CATALOG_FILTER_REPLY),
        _answer("We have the Bluetooth Speaker."),
    ]
    gateway = _gateway(_hosted(provider), counter)
    tool = QueryGraphDataTool(StubQueryServices(ROWS), models=gateway)
    executor = WorkflowExecutor(
        None, None, models=gateway, tool_registry=ToolRegistry([tool]), guard_judge=None
    )
    executor._run_agent_node(
        CTX, {**RUN, "modelOverrides": NO_OVERRIDES}, STEP,
        {"systemPrompt": "Sell.", "tools": ["query_graph_data"]}, {"threadId": "t1"},
    )
    assert len(provider.requests) == 3
    assert _statuses(counter) == [("known", ONE_ANSWER, REF)] * 3
    assert counter.record.read().total == 3 * ONE_ANSWER


def test_each_retry_is_a_call_of_its_own(provider, counter):
    provider.replies = [(500, b"{}"), (429, b"{}"), _answer()]
    llm = _gateway(_hosted(provider), counter).llm("step")
    policy = RetryPolicy(max_attempts=3, delays_s=(0, 0))
    assert call_with_retry(
        lambda: llm.complete(MESSAGES), policy=policy, sleep=lambda _s: None
    ) == "ok"
    assert [row[0] for row in _statuses(counter)] == ["unknown", "free", "known"]


def test_each_model_of_a_fallback_chain_is_counted(provider, counter):
    other = "hosted/model-y"
    provider.replies = [(500, b"{}"), _answer()]
    gateway = _gateway(
        _hosted(provider), counter, models={REF: {"price": PRICE}, other: {"price": PRICE}},
        roles={"shop": {"models": [REF, other]}},
    )
    gateway.llm("step", requested="shop").complete(MESSAGES)
    assert _statuses(counter) == [("unknown", None, REF), ("known", ONE_ANSWER, other)]


@pytest.mark.parametrize("kind", ["agent", "step", "guard", "extraction"])
def test_every_kind_of_chat_model_is_counted(provider, counter, kind):
    provider.replies = [_answer()]
    _gateway(_hosted(provider), counter).llm(kind).complete(MESSAGES)
    assert _statuses(counter) == [("known", ONE_ANSWER, REF)]


def test_a_hosted_embedder_is_counted_too(provider, counter):
    provider.replies = [(200, b'{"data": [{"embedding": [0.5]}], "usage": {"prompt_tokens": 9}}')]
    _gateway(_hosted(provider), counter).embedder("embedding").embed("text")
    assert _statuses(counter) == [("unknown", None, REF)]


# ── the default app ──────────────────────────────────────────────────────────


@pytest.fixture()
def built(monkeypatch, tmp_path, provider):
    """`_build_default_app()` as `start_demo.sh` configures it, over real config files, with
    `create_app` replaced so that only the wiring is looked at."""
    opencode = tmp_path / "opencode.json"
    opencode.write_text(json.dumps(
        {"provider": {"hosted": {"options": {"baseURL": _hosted(provider)}}}}
    ))
    overlay = tmp_path / "models.json"
    overlay.write_text(json.dumps({
        "defaults": {k: REF for k in ("agent", "step", "guard", "extraction", "embedding")},
        "models": {REF: {"price": PRICE}},
    }))
    monkeypatch.setattr(config, "OPENCODE_CONFIG_PATH", str(opencode))
    monkeypatch.setattr(config, "MODEL_CONFIG_PATH", str(overlay))
    monkeypatch.setattr(config, "ENABLE_AGENT", True)
    monkeypatch.setattr(config, "WORKFLOW_ENABLED", True)
    captured: dict = {}

    def fake_create_app(services=None, **kwargs):
        captured.update(kwargs, services=services)

    monkeypatch.setattr(app_mod, "create_app", fake_create_app)

    def build(storefront: bool) -> dict:
        captured.clear()
        monkeypatch.setattr(config, "STOREFRONT_ENABLED", storefront)
        app_mod._build_default_app()
        return captured

    return build


def test_the_storefront_app_counts_through_the_counter_its_pages_read(built, provider):
    wired = built(True)
    counter = wired["spend"]
    assert counter.record.path == config.SPEND_DB
    executor = wired["services"]._executor
    provider.replies = [_answer(), _answer()]
    executor._models.llm("step", overrides=NO_OVERRIDES).complete(MESSAGES)
    generator = executor._tools._tools["query_graph_data"]
    generator._models.llm("step", overrides=NO_OVERRIDES).complete(MESSAGES)
    assert counter.record.read().total == 2 * ONE_ANSWER


def test_the_pages_counter_knows_the_calls_the_gateway_could_not_write(
    built, provider, monkeypatch
):
    """They wait in memory, so one counter must serve both; two on one file would hide them."""
    wired = built(True)
    monkeypatch.setattr(
        SpendRecord, "write", lambda *_, **__: (_ for _ in ()).throw(spend.SpendRecordError("full"))
    )
    provider.replies = [_answer()]
    wired["services"]._executor._models.llm("step", overrides=NO_OVERRIDES).complete(MESSAGES)
    assert (wired["spend"].counting, wired["spend"].waiting) == (False, 1)


def test_the_configured_step_reaches_the_record(built, monkeypatch):
    monkeypatch.setattr(config, "SPEND_WARN_STEP", 1_000_000_000)
    counter = built(True)["spend"]
    counter.finish(counter.start("m"), Outcome("known", 1_500_000_000, 1, 1))
    assert [n.id for n in counter.record.read().notices] == ["1"]


def test_without_the_storefront_nothing_is_counted(built, provider):
    wired = built(False)
    assert wired.get("spend") is None
    provider.replies = [_answer()]
    wired["services"]._executor._models.llm("step", overrides=NO_OVERRIDES).complete(MESSAGES)
    with pytest.raises(spend.SpendRecordMissingError):
        SpendRecord(config.SPEND_DB).read()


# ── the check in the running server ──────────────────────────────────────────


class _NoGraphServices:
    """What the lifespan of a storefront app touches once the preflight is replaced."""

    _repo = None

    def ensure_actor(self, ctx) -> None:
        pass


@pytest.fixture()
def shop_app(monkeypatch):
    monkeypatch.setattr(storefront_api, "storefront_preflight", lambda shop: {})

    def build(counter, **kwargs):
        return create_app(
            _NoGraphServices(), mount_mcp=False, dev_surface=False, storefront=True,
            spend=counter, **kwargs,
        )

    return build


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records
            if r.name == "falkorchat.spend" and r.levelno >= logging.WARNING]


def _wait_for(condition, seconds=20) -> None:
    deadline = time.monotonic() + seconds
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert condition()


def test_the_check_runs_every_minute_by_default():
    assert app_mod.SPEND_CHECK_INTERVAL_S == 60


def test_the_server_reports_at_start_and_then_what_is_new(shop_app, counter, caplog):
    counter.finish(counter.start("m"), Outcome("known", 6_000_000_000, 1, 1))
    with TestClient(shop_app(counter, spend_check_interval_s=0.05)):
        assert _warnings(caplog) == [
            "The shop's paid calls. Total so far: US$6.00. Still open notices: US$5."
        ]
        counter.finish(counter.start("m"), Outcome("known", 5_000_000_000, 1, 1))
        _wait_for(lambda: len(_warnings(caplog)) > 1)
        time.sleep(0.3)
    assert _warnings(caplog)[1:] == [
        "The shop's paid calls have passed US$10. Total so far: US$11.00."
    ]


def test_a_call_left_open_by_a_killed_server_is_announced_by_the_loop(shop_app, tmp_path, caplog):
    path = tmp_path / "spend.sqlite3"
    app = shop_app(SpendCounter(SpendRecord(path)), spend_check_interval_s=0.1)
    old = lambda: spend.now_ms() - 600_000 + 6000  # noqa: E731 - overdue in 6 seconds
    SpendCounter(SpendRecord(path, clock=old), clock=old).start("m")
    with TestClient(app):
        assert _warnings(caplog) == []
        _wait_for(lambda: _warnings(caplog), 60)
    assert _warnings(caplog) == [
        "1 of the shop's paid calls has an unknown cost. Known total so far: US$0.00."
    ]


def test_the_last_check_comes_after_the_last_turn(shop_app, counter, caplog, monkeypatch):
    from falkorchat.storefront import Storefront

    real = Storefront.shutdown_turns

    def last_turn_costs_money(self):
        real(self)
        counter.finish(counter.start("m"), Outcome("known", 5_000_000_000, 1, 1))

    monkeypatch.setattr(Storefront, "shutdown_turns", last_turn_costs_money)
    with TestClient(shop_app(counter, spend_check_interval_s=3600)):
        assert _warnings(caplog) == []
    assert _warnings(caplog) == [
        "The shop's paid calls have passed US$5. Total so far: US$5.00."
    ]


def test_a_record_that_cannot_be_used_does_not_keep_the_shop_from_starting(
    shop_app, tmp_path, caplog
):
    (tmp_path / "file").write_text("")
    counter = SpendCounter(SpendRecord(tmp_path / "file" / "s.sqlite3"))
    with TestClient(shop_app(counter, spend_check_interval_s=0.05)) as client:
        assert client.get("/shop/api/health").status_code == 200
        time.sleep(0.3)
    assert len([w for w in _warnings(caplog) if "not being counted" in w]) == 1


def test_the_loop_survives_a_failing_check(shop_app, counter, monkeypatch):
    calls: list = []

    def boom(self, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("boom")

    monkeypatch.setattr(SpendCounter, "check", boom)
    with TestClient(shop_app(counter, spend_check_interval_s=0.02)):
        _wait_for(lambda: len(calls) > 3)
    assert calls[0] == {"start": True} and calls[-1] == {"final": True}


def test_the_dev_app_makes_no_record():
    app = create_app(_NoGraphServices(), mount_mcp=False, dev_surface=False)
    with TestClient(app):
        pass
    with pytest.raises(spend.SpendRecordMissingError):
        SpendRecord(config.SPEND_DB).read()
