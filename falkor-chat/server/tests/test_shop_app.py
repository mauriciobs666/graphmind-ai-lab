"""The whole shop as the server builds it (cyber-storefront U5b): `_build_default_app()`, its
HTTP routes, the published `salesperson` def and the graph, with a model that plays a script
over HTTP on 127.0.0.1. The rules themselves are tested in `test_shop_turn.py`; here it is
that the server uses them, for the shop and for nothing else."""

from __future__ import annotations

import json
import time
from collections import deque
from itertools import count

import pytest
import shop_graph_helpers as graph
import test_shop_turn as shop_turn_tests
from conftest import TEST_EMBEDDING_DIM
from fastapi.testclient import TestClient
from test_shop_turn import ADDRESS, ASK_ORDER, CART_MOUSE, MOUSE, ORDER, THANKS, add
from test_spend_wiring import PRICE, REF, FakeProvider, _answer

from falkorchat import app as app_mod
from falkorchat import config, mcp
from falkorchat.config import CallContext
from falkorchat.proof_defs import SALESPERSON_DEF
from falkorchat.repository import Repository
from falkorchat.services import Services
from falkorchat.shop_replies import checkout_reply
from falkorchat.storefront_api import API_PREFIX

catalogue = shop_turn_tests.catalogue


class ScriptedModel:
    """What `FakeProvider` takes its replies from. A step is text (a call of `post_message`)
    or a list of tool calls; with no step left the model says nothing, which ends the turn."""

    def __init__(self):
        self.provider = FakeProvider()
        self.provider.replies = self
        self.steps, self.requests, self._ids = deque(), [], count(1)
        self.refusal = None     # (status, body) for every call

    def pop(self, _index):
        if self.refusal:
            return self.refusal
        raw = self.provider.requests[-1]
        if b"/embeddings" in raw.split(b"\r\n", 1)[0]:
            return 200, json.dumps({"data": [{"embedding": [0.5] * TEST_EMBEDDING_DIM}]}).encode()
        self.requests.append(json.loads(raw[raw.index(b'{"'):])["messages"])
        step = self.steps.popleft() if self.steps else []
        calls = [("post_message", {"text": step})] if isinstance(step, str) else step
        return _answer("", tool_calls=[
            {"id": f"c{next(self._ids)}", "type": "function",
             "function": {"name": name, "arguments": json.dumps(arguments)}}
            for name, arguments in calls])


@pytest.fixture()
def model():
    scripted = ScriptedModel()
    yield scripted
    scripted.provider.close()


@pytest.fixture()
def server(catalogue, model, monkeypatch, tmp_path):
    """Builds and starts the default app, configured as `start_demo.sh` does it."""
    ctx = CallContext(ws=graph.WS, actor=graph.AGENT)
    repo = Repository(catalogue)
    repo.ensure_agent(graph.WS, agent_id=graph.AGENT, name="Demo agent", created_at=90)
    services = Services(repo)
    services.publish_workflow_def(ctx, **SALESPERSON_DEF)
    services.materialize_def(ctx, key=SALESPERSON_DEF["key"], version=SALESPERSON_DEF["version"])

    opencode, overlay = tmp_path / "opencode.json", tmp_path / "models.json"
    opencode.write_text(json.dumps({"provider": {"hosted": {"options": {
        "baseURL": f"http://127.0.0.1:{model.provider.port}/v1"}}}}))
    overlay.write_text(json.dumps({
        "defaults": {k: REF for k in ("agent", "step", "guard", "extraction", "embedding")},
        "models": {REF: {"price": PRICE, "dim": TEST_EMBEDDING_DIM}},
    }))
    for name, value in {
        "OPENCODE_CONFIG_PATH": str(opencode), "MODEL_CONFIG_PATH": str(overlay),
        "WS_ID": graph.WS, "AGENT_ID": graph.AGENT, "ENABLE_AGENT": True,
        "WORKFLOW_ENABLED": True, "TRIGGER_RESPONDER_FALLTHROUGH": False,
        "TRIGGER_DEF_KEY": SALESPERSON_DEF["key"],
        "TRIGGER_DEF_VERSION": SALESPERSON_DEF["version"], "STOREFRONT_DIR": None,
    }.items():
        monkeypatch.setattr(config, name, value)

    def start(*, storefront: bool, record: str | None = None) -> TestClient:
        monkeypatch.setattr(config, "STOREFRONT_ENABLED", storefront)
        monkeypatch.setattr(config, "TURN_RECORD", record)
        # one per process, and it starts once: an earlier test may have used it
        monkeypatch.setattr(mcp.mcp, "_session_manager", None)
        return TestClient(app_mod._build_default_app())

    return start


class Visitor:
    def __init__(self, client, model):
        self.client, self.model = client, model
        joined = client.post(f"{API_PREFIX}/session",
                             json={"displayName": "Ada", "language": "en"}).json()
        client.headers["Authorization"] = f"Bearer {joined['participantId']}.{joined['token']}"

    def state(self):
        return self.client.get(f"{API_PREFIX}/state").json()

    def texts(self):
        return [m["text"] for m in self.client.get(f"{API_PREFIX}/messages").json()]

    def say(self, text, *steps):
        """Send `text`, let the model play `steps`; returns the shop's answer."""
        self.model.steps.extend(steps)
        before = len(self.texts())
        sent = self.client.post(f"{API_PREFIX}/messages", json={"text": text})
        assert sent.status_code == 200, sent.text
        until = time.monotonic() + 60
        while (turn := self.state()["turn"])["state"] != "idle":
            assert time.monotonic() < until, "the turn did not end"
            time.sleep(0.02)
        assert turn["lastTurn"] is None and not self.model.steps
        question, answer = self.texts()[before:]
        assert question == text
        return answer


def _context(request):
    return json.loads(request[-1]["content"].split("CONTEXT:\n")[1])


@pytest.mark.parametrize("recorded", [False, True])
def test_a_visitor_orders_by_chat_and_checkout(server, model, tmp_path, recorded):
    record = tmp_path / "turns.jsonl"
    with server(storefront=True, record=str(record) if recorded else None) as client:
        ada = Visitor(client, model)
        ada.say(f"I live at {ADDRESS}",
                [("save_profile", {"deliveryAddress": ADDRESS})], "Thank you.")
        for number in range(1, 7):
            assert ada.say(f"question {number}", f"answer {number}") == f"answer {number}"

        # the policy: of a change the shop alone writes
        del model.requests[:]
        assert ada.say("Add the wireless mouse", *([call] for call in add(MOUSE)), "Sure.") == (
            f"Added 1 × Wireless Mouse Pro\n\n{CART_MOUSE}")

        # the window: of 15 messages the agent is sent the latest 12, and the one that the
        # first of them answers; it is told that there are more
        first = model.requests[0]
        sent = [m["content"].splitlines()[0] for m in first if m["role"] == "user"]
        assert sent == [*(f"Customer: question {n}" for n in range(1, 7)),
                        "Customer: Add the wireless mouse"]
        assert _context(first)["earlierMessagesNotShown"] is True

        # checkout, then a yes: exactly what was shown is ordered
        assert client.post(f"{API_PREFIX}/checkout").status_code == 200
        shown = checkout_reply(ada.state()["cart"], ADDRESS, "en")
        assert ada.texts()[-1] == shown.text and shown.text.endswith(ASK_ORDER)
        assert ada.state()["order"] is None
        del model.requests[:]
        text = ada.say("yes", ORDER, "Thanks!")
        assert _context(model.requests[0])["pendingQuestion"] == shown.agent_text
        assert text.startswith("Order placed:\n- 1 × Wireless Mouse Pro: $29.99\n")
        assert text.endswith(f"\nDelivery address: {ADDRESS}\n{THANKS}")
        state = ada.state()
        assert state["order"]["total"] == 44.99 and state["cart"]["items"] == []

    assert record.exists() == recorded
    if recorded:
        _is_the_record_of_the_run(record)


def _is_the_record_of_the_run(path):
    """Every part writes into the one file: the server, the executor, the model gateway and
    the shop's rules; and the lines of a turn have its id."""
    server_line, *lines = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    assert server_line["event"] == "server"
    turns = {}
    for line in lines:
        turns.setdefault(line["turnId"], []).append(line)
    assert len(turns) == 9 and all(len({x["messageId"] for x in t}) == 1
                                       for t in turns.values())
    last = list(turns.values())[-1]
    assert [line["event"] for line in last] == [
        "turn_start", "request", "answer", "tool", "request", "answer", "check",
        "request", "answer", "reply", "turn_end"]
    assert last[0]["visitorMessage"] == "yes" and last[0]["orders"] == []
    assert (last[3]["name"], last[3]["status"]) == ("place_order", "done")
    assert (last[6]["original"], last[6]["leftOut"]) == ("Thanks!", "Thanks!")
    assert (last[9]["ownWords"], last[9]["alone"]) == ("", "acted")
    assert last[9]["facts"][0].startswith("Order placed:")
    assert last[-1]["failure"] is None and last[-1]["orders"][0]["total"] == 44.99


@pytest.mark.parametrize("claim", ["Sure.", "Your order has been placed!"])
def test_a_first_request_to_order_places_nothing(server, model, claim):
    """Whatever the agent says about it."""
    with server(storefront=True) as client:
        ada = Visitor(client, model)
        ada.say(f"I live at {ADDRESS}",
                [("save_profile", {"deliveryAddress": ADDRESS})], "Thank you.")
        ada.say("Add the wireless mouse", *([call] for call in add(MOUSE)), "Sure.")
        text = ada.say("I want to order", ORDER, claim)
        state = ada.state()
    assert text.endswith(ASK_ORDER) and "Order placed" not in text
    assert state["order"] is None
    assert [line["productId"] for line in state["cart"]["items"]] == [MOUSE]


def test_what_a_provider_says_when_it_refuses_is_kept_nowhere(
    server, model, catalogue, tmp_path, caplog,
):
    """Not in the record, the log, or the graph; the visitor is told that it failed (W-1)."""
    model.refusal = 401, json.dumps({"error": {"message": "MARKER for sk-invented"}}).encode()
    record = tmp_path / "turns.jsonl"
    with server(storefront=True, record=str(record)) as client:
        ada = Visitor(client, model)
        assert client.post(f"{API_PREFIX}/messages", json={"text": "hello"}).status_code == 200
        until = time.monotonic() + 60
        while (turn := ada.state()["turn"])["state"] != "idle":
            assert time.monotonic() < until, "the turn did not end"
            time.sleep(0.02)
        assert turn["lastTurn"] is not None
    lines = [json.loads(line) for line in record.read_text("utf-8").splitlines()]
    assert [x["failure"] for x in lines if x["event"] == "turn_end"] == ["http 401"]
    [[note]] = catalogue.select_graph(f"ws:{graph.WS}").query(
        "MATCH (r:WorkflowRun {status: 'failed'}) RETURN r.ctx").result_set
    assert "http 401" in note and "http 401" in caplog.text
    kept = record.read_text("utf-8") + caplog.text + note
    assert "MARKER" not in kept and f":{model.provider.port}" not in kept


def test_without_the_storefront_a_workflow_runs_as_before(server, model):
    """The same def in the chat server: the order is placed at once, only the agent's words
    are posted, and it is sent more than 12 messages."""
    with server(storefront=False) as client:
        channel = client.post("/channels", json={"name": "general"}).json()["channelId"]
        thread = client.post(f"/channels/{channel}/threads",
                             json={"title": "t"}).json()["threadId"]
        url = f"/threads/{thread}/messages"
        for number in range(1, 15):
            assert client.post(url, json={"text": f"note {number}"}).status_code == 201
        model.steps.extend([*([call] for call in add(MOUSE)), ORDER, "Bought."])
        client.post(url, json={"text": "Buy the mouse", "mentions": [graph.AGENT]})
        rows = client.get(url).json()
    assert not model.steps
    assert [m["text"] for m in rows if m["role"] == "assistant"] == ["Bought."]
    sent = [line.rsplit(": ", 1)[-1] for m in model.requests[0]
            for line in m["content"].splitlines()]
    assert "note 1" in sent and "note 14" in sent
    assert set(_context(model.requests[0])) == {"threadId"}
    placed = json.loads(model.requests[-1][-3]["content"])
    assert placed["total"] == 44.99
