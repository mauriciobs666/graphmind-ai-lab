"""The shop's model calls in the server (cyber-storefront plan §3.8, §3.10): retries, the turn
record's `server` line, and what the server says at start about the shop's model.

Model calls go to a server on 127.0.0.1 (`test_spend_wiring.FakeProvider`); no database.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_query_graph_data_routing import NO_OVERRIDES
from test_spend_wiring import MESSAGES, ONE_ANSWER, PRICE, REF, FakeProvider, _answer, _statuses

from falkorchat import app as app_mod
from falkorchat import config, storefront_api
from falkorchat.app import create_app
from falkorchat.config import CallContext
from falkorchat.modelconfig import ModelGateway, Overlay, ProviderCatalog
from falkorchat.retry import SHOP_TURN_RETRY, RetryingClient, RetryPolicy
from falkorchat.spend import SpendCounter, SpendRecord
from falkorchat.tools import QueryGraphDataTool
from falkorchat.transport import ProviderCallError
from falkorchat.turn_record import TurnRecorder

AT_ONCE = RetryPolicy(max_attempts=3, delays_s=(0, 0))
OTHER = "hosted/model-y"


@pytest.fixture()
def provider():
    server = FakeProvider()
    yield server
    server.close()


@pytest.fixture()
def counter(tmp_path) -> SpendCounter:
    return SpendCounter(SpendRecord(tmp_path / "x.test.sqlite3"))


@pytest.fixture()
def recorder(tmp_path) -> TurnRecorder:
    return TurnRecorder(tmp_path / "turns.jsonl")


def _lines(recorder) -> list[dict]:
    path = Path(recorder.path)
    return [json.loads(x) for x in path.read_text().split("\n") if x] if path.exists() else []


def _gateway(provider, *, turn_retry=AT_ONCE, roles=None, **kwargs) -> ModelGateway:
    return ModelGateway(
        ProviderCatalog({"hosted": {"options": {
            "baseURL": f"http://127.0.0.1:{provider.port}/v1"}}}, path="opencode.json"),
        Overlay({
            "defaults": {k: REF for k in ("agent", "step", "guard", "extraction", "embedding")},
            "models": {REF: {"price": PRICE}, OTHER: {"price": PRICE}}, "roles": roles or {},
        }, path="models.json"),
        turn_retry=turn_retry, **kwargs,
    )


# ── retries ──────────────────────────────────────────────────────────────────


def test_the_shops_policy_is_two_retries_after_about_2_and_8_seconds():
    waits: list[float] = []

    class Down:
        def complete(self, messages):
            raise ProviderCallError("x", kind="http", status=529)

    with pytest.raises(ProviderCallError):
        RetryingClient(Down(), SHOP_TURN_RETRY, label="m", sleep=waits.append).complete([])
    assert len(waits) == 2
    assert 2 <= waits[0] <= 3 and 8 <= waits[1] <= 12


@pytest.mark.parametrize("seconds, attempts", [(0, 3), (25, 2), (29, 1), (179, 1)])
def test_no_attempt_starts_once_the_visitor_has_waited_30_seconds(caplog, seconds, attempts):
    """A `504` can come just before the call's own limit of 180 s; three would be 9 minutes."""
    now, starts = [100.0], []

    class Slow:
        def chat(self, messages, tools):
            starts.append(now[0])
            now[0] += seconds if len(starts) == 1 else 0
            raise ProviderCallError("x", kind="http", status=504)

    def sleep(delay):
        now[0] += delay

    client = RetryingClient(Slow(), SHOP_TURN_RETRY, label="m", sleep=sleep, clock=lambda: now[0])
    with pytest.raises(ProviderCallError):
        client.chat([], [])
    assert len(starts) == attempts
    assert starts[-1] - starts[0] <= 30
    assert "document" not in caplog.text
    assert f"giving up after {attempts} attempt" in caplog.text


def test_the_log_of_a_retry_has_neither_the_address_nor_the_providers_text(provider, caplog):
    provider.replies = [(500, b'{"error": "you said: my address is Elm Street 5"}')] * 3
    with pytest.raises(ProviderCallError):
        _gateway(provider).llm("step").complete(MESSAGES)
    lines = [r.getMessage() for r in caplog.records if r.name == "falkorchat.retry"]
    assert len(lines) == 3
    for line in lines:
        assert REF in line and "status=500" in line
        assert "127.0.0.1" not in line and "Elm Street" not in line


@pytest.mark.parametrize("kind", ["step", "guard"])
def test_two_429s_then_an_answer_each_attempt_counted_and_recorded(
    provider, counter, recorder, kind
):
    provider.replies = [(429, b"{}"), (500, b"{}"), _answer("hello")]
    llm = _gateway(provider, spend=counter, turn_record=recorder).llm(kind)
    with recorder.turn(turn_id="T", thread_id="t", message_id="m"):
        assert llm.chat(MESSAGES, []).text == "hello"
    assert _statuses(counter) == [
        ("free", None, REF), ("unknown", None, REF), ("known", ONE_ANSWER, REF)
    ]
    assert [(x["turnId"], x["failure"], x["model"]) for x in _lines(recorder)] == [
        ("T", "http 429", None), ("T", "http 500", None), ("T", None, REF)
    ]


def test_after_the_third_failure_the_error_is_the_providers_own(provider, counter):
    provider.replies = [(429, b"{}"), (429, b"{}"), (503, b"{}")]
    with pytest.raises(ProviderCallError) as caught:
        _gateway(provider, spend=counter).llm("step").complete(MESSAGES)
    assert caught.value.status == 503
    assert len(provider.requests) == 3


@pytest.mark.parametrize("reply", [
    (400, b"{}"), (401, b"{}"), (200, b"<html>"), (200, b'{"error": "bad request"}'),
    (200, b"{}"),
])
def test_a_failure_that_would_repeat_is_not_retried(provider, reply):
    provider.replies = [reply, _answer()]
    with pytest.raises(ProviderCallError):
        _gateway(provider).llm("step").complete(MESSAGES)
    assert len(provider.requests) == 1


@pytest.mark.parametrize("kind", ["agent", "extraction"])
def test_other_kinds_of_calls_keep_their_own_rules(provider, kind):
    """The extraction pipeline retries by itself: three times three would be nine calls."""
    provider.replies = [(500, b"{}"), _answer()]
    with pytest.raises(ProviderCallError):
        _gateway(provider).llm(kind).complete(MESSAGES)
    assert len(provider.requests) == 1


def test_without_a_policy_nothing_is_retried(provider):
    provider.replies = [(500, b"{}"), _answer()]
    with pytest.raises(ProviderCallError):
        _gateway(provider, turn_retry=None).llm("step").complete(MESSAGES)
    assert len(provider.requests) == 1


HAIKU = "anthropic/claude-haiku-5-5"
SHIPPED_OVERLAY = Path(__file__).resolve().parents[2] / "config" / "models.json"


@pytest.mark.parametrize("ref, limits", [
    (HAIKU, {"step": 45, "guard": 45}),
    # A local model may need minutes to load.
    ("lmstudio/qwen/qwen3-4b-2507", {"step": 180, "guard": 180}),
    ("lmstudio/any-other", {"step": 180, "guard": 180})])
def test_the_shipped_settings_give_the_hosted_model_up_after_45_seconds(ref, limits):
    """However it is chosen: for the workspace, or by the step itself."""
    providers = {name: {"options": {"baseURL": "http://127.0.0.1:1/v1"}}
                 for name in ("anthropic", "lmstudio")}
    gateway = ModelGateway(ProviderCatalog(providers, path="opencode.json"),
                           Overlay(json.loads(SHIPPED_OVERLAY.read_text()), path="models.json"))
    chosen = {"agentModel": ref, "guardModel": ref}
    for kind, seconds in limits.items():
        for choice in ({"overrides": chosen}, {"requested": ref}):
            [model] = gateway.resolve(kind, **choice).chain
            assert (model.ref, model.timeout) == (ref, seconds)
            assert "timeout" not in model.params        # ours, not the provider's


class _NoCatalogue:
    def catalog_categories(self, _ctx):
        return []


@pytest.mark.parametrize("call", ["the agent's", "the one inside query_graph_data"])
def test_silence_ends_after_the_limit_of_the_chosen_model_and_is_not_repeated(provider, call):
    """The chosen model has its own limit; the one for all others is a minute."""
    provider.replies = ["hang"] * 3
    gateway = ModelGateway(
        ProviderCatalog({"hosted": {"options": {
            "baseURL": f"http://127.0.0.1:{provider.port}/v1"}}}, path="opencode.json"),
        Overlay({"defaults": {"step": OTHER}, "timeouts": {"step": 60},
                 "models": {REF: {"timeout": 0.5, "price": PRICE}}}, path="models.json"),
        turn_retry=SHOP_TURN_RETRY)
    overrides = {**NO_OVERRIDES, "agentModel": REF}
    started = time.monotonic()
    with pytest.raises(ProviderCallError) as caught:
        if call == "the agent's":
            gateway.llm("step", overrides=overrides).chat(MESSAGES, [])
        else:
            QueryGraphDataTool(_NoCatalogue(), models=gateway).run(
                {"question": "q", "dataset": "catalog"}, ctx=CallContext(ws="w", actor="a"),
                run={"modelOverrides": overrides})
    assert caught.value.kind == "timeout"
    assert 0.5 <= time.monotonic() - started < 10
    assert len(provider.requests) == 1


def test_a_chain_tries_its_next_model_before_it_waits(provider, counter):
    provider.replies = [(500, b"{}"), (500, b"{}"), (500, b"{}"), _answer()]
    gateway = _gateway(provider, spend=counter, roles={"shop": {"models": [REF, OTHER]}})
    llm, resolution = gateway.resolve_llm("step", requested="shop")
    result = llm.chat(MESSAGES, [])
    assert [row[2] for row in _statuses(counter)] == [REF, OTHER, REF, OTHER]
    assert (result.model, result.fallback) == (OTHER, True)
    assert [r.ref for r in resolution.chain] == [REF, OTHER]


# ── the settings ─────────────────────────────────────────────────────────────


def _config(expression: str, **env: str) -> subprocess.CompletedProcess:
    base = {k: v for k, v in os.environ.items() if not k.startswith("FALKORCHAT_")}
    return subprocess.run(
        [sys.executable, "-c", f"from falkorchat import config; print(repr({expression}))"],
        env={**base, **env}, capture_output=True, text=True, timeout=60,
    )


def test_the_settings_and_their_defaults():
    both = "(config.TURN_RECORD, config.STOREFRONT_THREAD_WINDOW)"
    assert _config(both).stdout == "(None, 12)\n"
    assert _config(both, FALKORCHAT_TURN_RECORD="").stdout == "(None, 12)\n"
    assert _config(
        both, FALKORCHAT_TURN_RECORD="/x/y.jsonl", FALKORCHAT_STOREFRONT_THREAD_WINDOW="20"
    ).stdout == "('/x/y.jsonl', 20)\n"


@pytest.mark.parametrize("bad", ["0", "-1", "x"])
def test_an_unusable_thread_window_is_refused_by_name(bad):
    done = _config("1", FALKORCHAT_STOREFRONT_THREAD_WINDOW=bad)
    assert done.returncode != 0
    assert "FALKORCHAT_STOREFRONT_THREAD_WINDOW" in done.stderr.strip().splitlines()[-1]


# ── the default app ──────────────────────────────────────────────────────────


@pytest.fixture()
def built(monkeypatch, tmp_path, provider):
    """What `_build_default_app()` hands to `create_app`, over real config files."""
    opencode, overlay = tmp_path / "opencode.json", tmp_path / "models.json"
    opencode.write_text(json.dumps({"provider": {"hosted": {"options": {
        "baseURL": f"http://127.0.0.1:{provider.port}/v1"}}}}))
    overlay.write_text(json.dumps({
        "defaults": {k: REF for k in ("agent", "step", "guard", "extraction", "embedding")},
        "models": {REF: {"price": PRICE}},
    }))
    monkeypatch.setattr(config, "OPENCODE_CONFIG_PATH", str(opencode))
    monkeypatch.setattr(config, "MODEL_CONFIG_PATH", str(overlay))
    monkeypatch.setattr(config, "ENABLE_AGENT", True)
    monkeypatch.setattr(config, "WORKFLOW_ENABLED", True)
    monkeypatch.setattr(app_mod, "SHOP_TURN_RETRY", AT_ONCE)
    captured: dict = {}
    monkeypatch.setattr(
        app_mod, "create_app",
        lambda services=None, **kw: captured.update(kw, services=services),
    )

    def build(storefront: bool, **settings) -> dict:
        captured.clear()
        monkeypatch.setattr(config, "STOREFRONT_ENABLED", storefront)
        for name, value in settings.items():
            monkeypatch.setattr(config, name, value)
        app_mod._build_default_app()
        return captured

    return build


def _agents_llm(wired):
    return wired["services"]._executor._models.llm("step", overrides=NO_OVERRIDES)


def test_only_the_storefront_retries(built, provider):
    provider.replies = [(500, b"{}"), _answer()]
    assert _agents_llm(built(True)).complete(MESSAGES) == "ok"
    provider.replies = [(500, b"{}"), _answer()]
    with pytest.raises(ProviderCallError):
        _agents_llm(built(False)).complete(MESSAGES)


def test_one_recorder_serves_the_gateway_and_the_server_line(built, provider, tmp_path):
    path = tmp_path / "turns.jsonl"
    wired = built(True, TURN_RECORD=str(path))
    recorder = wired["turn_record"]
    provider.replies = [_answer()]
    _agents_llm(wired).complete(MESSAGES)
    [line] = _lines(recorder)
    assert line["event"] == "answer" and recorder.path == str(path)


def test_recording_is_off_by_default(built, provider, tmp_path):
    wired = built(True)
    assert wired.get("turn_record") is None
    provider.replies = [_answer()]
    _agents_llm(wired).complete(MESSAGES)
    assert not list(tmp_path.glob("*.jsonl"))


def test_a_turn_record_in_the_spending_record_stops_the_server(built, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "SPEND_DB", str(tmp_path / "x.test.sqlite3"))
    with pytest.raises(ValueError, match="spending record"):
        built(True, TURN_RECORD=config.SPEND_DB)


def test_a_record_path_that_cannot_be_right_stops_the_server(built):
    with pytest.raises(ValueError, match="FALKORCHAT_TURN_RECORD"):
        built(True, TURN_RECORD="turns.jsonl")


# ── at start ─────────────────────────────────────────────────────────────────


class ShopServices:
    """What the lifespan touches: the actor, the def's steps, the gateway."""

    _repo = None

    def __init__(self, models=None, *, step_model=None, broken=False) -> None:
        self._models = models
        self._step_model = step_model
        self._broken = broken

    def ensure_actor(self, ctx) -> None:
        pass

    def get_snapshot(self, ctx, *, key, version):
        if self._broken:
            raise RuntimeError("no graph")
        assert (key, version) == (config.TRIGGER_DEF_KEY, config.TRIGGER_DEF_VERSION)
        return {"steps": [
            {"key": "done", "type": "end", "config": None},
            {"key": "assistant", "type": "agent",
             "config": json.dumps({"model": self._step_model} if self._step_model else {})},
        ]}


class Overrides:
    def __init__(self, ref=None) -> None:
        self.ref = ref

    def get(self, ws, kind):
        assert ws == config.WS_ID
        return self.ref if kind == "step" else "hosted/not-the-agents"


@pytest.fixture()
def start(monkeypatch, caplog):
    monkeypatch.setattr(storefront_api, "storefront_preflight", lambda shop: {})
    caplog.set_level(logging.INFO)

    def run(services, **kwargs) -> None:
        app = create_app(services, mount_mcp=False, dev_surface=False, storefront=True, **kwargs)
        with TestClient(app):
            pass

    return run


def _said(caplog, level) -> list[str]:
    return [r.getMessage() for r in caplog.records
            if r.name == "falkorchat.app" and r.levelno == level]


def test_the_server_line_says_which_server_writes_the_record(start, recorder, counter):
    start(ShopServices(), spend=counter, turn_record=recorder)
    [line] = _lines(recorder)
    head = subprocess.run(
        ["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"],
        capture_output=True, text=True,
    ).stdout.strip()
    assert line.pop("time") > 0
    assert line == {
        "event": "server", "processId": os.getpid(), "commit": head,
        "spendingRecord": counter.record.path, "testRecord": True,
    }
    assert len(head) == 40


def test_the_server_line_names_an_ordinary_record_as_one(start, recorder, tmp_path):
    ordinary = SpendCounter(SpendRecord(tmp_path / "spend.sqlite3"))
    start(ShopServices(), spend=ordinary, turn_record=recorder)
    assert _lines(recorder)[0]["testRecord"] is False


def test_a_server_that_refuses_to_start_writes_no_server_line(start, recorder, monkeypatch):
    def refuse(shop):
        raise RuntimeError("mis-seeded")

    monkeypatch.setattr(storefront_api, "storefront_preflight", refuse)
    with pytest.raises(RuntimeError):
        start(ShopServices(), turn_record=recorder)
    assert _lines(recorder) == []


def test_without_git_the_commit_is_null(start, recorder, monkeypatch):
    monkeypatch.setenv("PATH", "/nonexistent")
    start(ShopServices(), turn_record=recorder)
    assert _lines(recorder)[0]["commit"] is None


def test_the_server_says_that_it_records(start, recorder, caplog):
    start(ShopServices(), turn_record=recorder)
    [line] = [m for m in _said(caplog, logging.WARNING) if "record" in m]
    assert recorder.path in line and "chat texts" in line


def test_a_shop_without_a_chosen_model_is_warned_about_by_name(start, provider, caplog):
    gateway = _gateway(provider, workspace_overrides=Overrides())
    start(ShopServices(gateway))
    start(ShopServices(gateway, step_model=OTHER))
    default, named = [m for m in _said(caplog, logging.WARNING) if "No model" in m]
    assert REF in default and "set_shop_model.sh" in default and f"ws:{config.WS_ID}" in default
    assert OTHER in named and REF not in named


def test_a_chosen_model_is_named_without_a_warning(start, provider, caplog):
    start(ShopServices(_gateway(provider, workspace_overrides=Overrides(OTHER))))
    assert _said(caplog, logging.WARNING) == []
    assert [m for m in _said(caplog, logging.INFO) if OTHER in m]


@pytest.mark.parametrize("services", [
    lambda gateway: ShopServices(gateway, broken=True), lambda gateway: ShopServices(None),
])
def test_a_model_that_cannot_be_looked_up_does_not_stop_the_server(start, provider, services):
    start(services(_gateway(provider, workspace_overrides=Overrides("nowhere/x"))))


def test_an_unusable_choice_is_said_at_start(start, provider, caplog):
    start(ShopServices(_gateway(provider, workspace_overrides=Overrides("nowhere/x"))))
    [line] = _said(caplog, logging.WARNING)
    assert "nowhere" in line


def test_the_dev_server_says_nothing_about_the_shops_model(provider, caplog):
    caplog.set_level(logging.INFO)
    app = create_app(ShopServices(_gateway(provider)), mount_mcp=False, dev_surface=False)
    with TestClient(app):
        pass
    assert _said(caplog, logging.WARNING) == []
