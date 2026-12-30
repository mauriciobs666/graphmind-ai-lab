"""ccg's front and the broker agree on the two hosted requests (docs/plans/simple-hosted-key.md §3.5). The front builds both through its gateway and
the broker's own parsing, over a configuration whose provider has ``wire_profile = "haiku-5-5"``; the exchanger's constants must accept exactly
those. A changed prompt or reply format fails here first."""
from __future__ import annotations

import copy
import functools
import json
import ssl

import pytest
from front_model_helpers import draft_reply, gateway_wiring
from test_front_gateway_hosted import HOSTED_TOML
from test_render import b_notice

from broker_helpers import Harness, Resolver, fake_iface, hosted_egress, http_reply, load_system
from ccg.broker import framing, simplekey, structured
from ccg.broker.client import BrokerClient
from ccg.front import ModelError
from ccg.front import interpret as I
from ccg.front.summary import digest, summarize
from simple_key_helpers import (  # noqa: F401
    CASES, CPG, HOST, OWNER, PUBLIC, StandIn, cert, home, messages_reply, question_body, random_key, real_private_folder_untouched, rows, save_key, save_limits,
    summary_body)

# pytest's fixtures are used by their argument names
# ruff: noqa: F811
SIMPLE_TOML = HOSTED_TOML.replace("claude-x", "claude-haiku-5-5").replace('kind = "anthropic"\n', 'kind = "anthropic"\nwire_profile = "haiku-5-5"\n')
QUESTION = "What calls the tent service?"


class World:
    """The front over the real broker core, its message framing included, the real exchanger and the stand-in."""

    def __init__(self, tmp_path, home, cert, reply=None, toml=SIMPLE_TOML):
        self.key_file = save_key(home, random_key())
        save_limits(home)
        self.standin = StandIn(cert, reply)
        self.record = home / CASES["paths"]["record"]
        exchanger = simplekey.SimpleKeyExchanger(
            key_path=self.key_file, environ=OWNER, resolver=Resolver({f"{HOST}.": [PUBLIC]}), iface=fake_iface(),
            tls_factory=lambda: ssl.create_default_context(cafile=cert[0]), exchanger=functools.partial(structured.exchange, connect=self.standin.dial))
        eg = hosted_egress("https://api.anthropic.com:443", paths=["/v1/messages"])
        folder = tmp_path / "broker"
        folder.mkdir()
        self.hh = Harness(folder, systems={"shop": load_system(folder, repos=(("shop", "hosted"),), eg=eg)}, hosted_exchanger=exchanger)
        self.run = I.ModelRun(InProcess(self.hh.broker), "shop", ("shop",), gateway_wiring(tmp_path, toml=toml))

    def ask(self, question=QUESTION):
        return I.Interpreter().interpret(question, "snap1", self.run)


class InProcess(BrokerClient):
    """The client with both messages framed and parsed as on the socket."""

    def __init__(self, broker):
        super().__init__("/unused")
        self.broker = broker

    def _call(self, msg):
        return framing.parse_strict(framing.encode(self.broker.handle(framing.parse_strict(framing.encode(msg)[4:])))[4:])


@pytest.fixture
def world(tmp_path, home, cert):
    made = []

    def make(*args, **kw):
        made.append(World(tmp_path, home, cert, *args, **kw))
        return made[-1]

    yield make
    for w in made:
        w.standin.close()


def test_the_fronts_question_is_the_one_the_broker_sends(world):
    w = world(http_reply(200, messages_reply(json.dumps(draft_reply()))))
    assert w.ask().draft is not None
    assert w.standin.bodies() == [question_body(QUESTION)]  # §3.5's request, written out by hand
    assert [(r["component"], r["http_status"], r["cost_nanousd"]) for r in rows(w.record)] == [("ccg", 200, 15000)]


@pytest.mark.parametrize("question", ["a", "é" * 1000])
def test_the_limit_of_the_question_is_the_same_on_both_sides(world, question):
    w = world(http_reply(200, messages_reply(json.dumps(draft_reply()))))
    w.ask(question)
    assert [b["messages"][0]["content"] for b in w.standin.bodies()] == [question]
    with pytest.raises(ModelError, match="1000"):
        w.ask("é" * 1001)
    assert I.HOSTED_QUESTION_LIMIT == simplekey.QUESTION_MAX_CHARS == 1000


def test_the_fronts_summary_is_the_one_the_broker_sends(world):
    doc = b_notice()
    w = world(http_reply(200, messages_reply(f"It lists {digest(doc)['items']} items.")))
    assert summarize(doc, w.run).text
    assert w.standin.bodies() == [summary_body(digest(doc))]
    assert set(digest(doc)) == {"status", "direction", "items", "confirmed", "possible", "groups", "groupedMembers"}


def test_every_digest_the_front_can_write_is_accepted():
    schema = json.loads((CPG / "ccg" / "schemas" / "answer-v1.schema.json").read_text("utf-8"))
    statuses = schema["properties"]["interpretation"]["properties"]["status"]["enum"]
    directions = schema["$defs"]["Request"]["properties"]["direction"]["enum"]
    accepted = 0
    for status in statuses:
        for direction in directions:
            doc = copy.deepcopy(b_notice())
            doc["interpretation"] |= {"status": status, "options": [1, 2], "request": {"direction": direction}}
            assert simplekey.is_ccg_request(summary_body(digest(doc))), digest(doc)
            accepted += 1
    assert accepted == 6


def test_the_request_of_todays_key_holder_configuration_is_refused(world):
    """Without the profile the front sends a temperature and no `thinking`: that is not one of the two."""
    w = world(toml=SIMPLE_TOML.replace('wire_profile = "haiku-5-5"\n', ""))
    with pytest.raises(ModelError, match="body_invalid"):
        w.ask()
    assert w.standin.connections == 0 and not w.record.exists()


# ------------------------------------------------------------------ what the gateway asks again


def test_a_refusal_is_final_and_is_not_asked_again(world):
    w = world()
    w.key_file.unlink()
    with pytest.raises(ModelError, match="key_missing"):
        w.ask()
    assert len(w.hh.records("decision")) == 1 and w.standin.connections == 0


@pytest.mark.parametrize("reply", [b"not json", messages_reply("x" * 100_000)], ids=["unreadable", "too large"])
def test_a_reply_that_arrived_is_never_asked_for_again(world, monkeypatch, reply):
    monkeypatch.setattr(framing, "MAX_RESPONSE_BYTES", 70_000)
    w = world(http_reply(200, reply))
    with pytest.raises(ModelError):
        w.ask()
    assert w.standin.connections == 1 and [r["http_status"] for r in rows(w.record)] == [200]


def test_an_attempt_that_got_no_reply_is_asked_again_with_a_row_of_its_own(world):
    w = world(lambda conn: conn.close() if len(w.standin.requests) == 1 else http_reply(200, messages_reply(json.dumps(draft_reply())))(conn))
    assert w.ask().draft is not None
    assert w.standin.connections == 2 and [r["http_status"] for r in rows(w.record)] == [None, 200]
