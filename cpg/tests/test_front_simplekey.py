"""ccg's plain-language front in the simple key mode (docs/plans/simple-hosted-key.md §3.5, §6 AC-13 and AC-15): the owner's applied settings, what is
sent, what the answer records, and every failure as an MCP client receives it.

The way is the real one from the MCP session to the provider's socket: server, client, front, gateway, the broker with `SimpleKeyExchanger`, then an
HTTPS stand-in. Replaced are the home, the provider's address, the local model server and the graph store.

    cd cpg && .venv/bin/python -m pytest tests/test_front_simplekey.py
"""
from __future__ import annotations

import asyncio
import base64
import dataclasses
import functools
import io
import json
import os
import ssl
import time
import tomllib

import pytest
import yaml
from front_helpers import FrontReader
from front_model_helpers import FINGERPRINT, draft_reply
from mcp.shared.memory import create_connected_server_and_client_session
from test_front_broker import lm_studio
from test_front_documents import world as graph_world

from broker_helpers import Harness, Resolver, fake_iface, http_reply
from ccg import answer
from ccg import manifest as mf
from ccg.broker import codecheck, control, framing, policy, simplekey, structured
from ccg.broker.client import BrokerClient, BrokerUnavailable
from ccg.front import ModelError
from ccg.front import interpret as I
from ccg.gateway import manifestmarkers, simplesettings, startup
from clients import common
from clients.cli import main as cli
from clients.mcp import server as mcp_server
from llmgateway import config as gateway_config
from simple_key_helpers import (  # noqa: F401
    CASES, CPG, HOST, OWNER, PUBLIC, StandIn, cert, home, messages_reply, question_body, random_key, real_private_folder_untouched, rows, save_key,
    save_limits, summary_body)

# pytest's fixtures are used by their argument names
# ruff: noqa: F811
DEFAULT_WIRING = I.default_wiring                                             # the shipped one: conftest replaces it in every test
QUESTION = "if I touch m.py::A who gets hit"
SYSTEM = "graphmind-ai-lab"
TEMPLATE = CPG / "ccg" / "gateway" / "gateway.simple.toml"
NO_OTHER = " No other model was used."
KEY_REMEDY = "`llm-gateway/bin/simple-key key`."
NOT_APPLIED = " ccg settings changed; the owner has not applied them: `llm-gateway/bin/simple-key setup`."
PAUSE = ("hosted use is paused: the broker's code has uncommitted changes. Commit them, then run `cpg/infra/ccg-broker.sh restart`; an agent may do this.")
DRAFT = json.dumps(draft_reply())


def filled(model: str) -> str:
    """What `simple-key apply-ccg --model <model>` makes of the template."""
    text = TEMPLATE.read_text("utf-8")
    assert text.count("@PROVIDER@") == 2 and text.count("@") == 4
    return text.replace("@PROVIDER@", {"haiku": "anthropic", "local": "lmstudio"}[model])


def filled_bytes(old: str, new: str) -> bytes:
    text = filled("haiku")
    assert text.count(old) == 1
    return text.replace(old, new).encode()


class InProcess(BrokerClient):
    """The broker's client with both messages framed and parsed as on the socket."""

    def __init__(self, broker):
        super().__init__("/unused")
        self.broker = broker

    def _call(self, msg):
        return framing.parse_strict(framing.encode(self.broker.handle(framing.parse_strict(framing.encode(msg)[4:])))[4:])


class Lab:
    def __init__(self, tmp_path, home, cert, monkeypatch):
        self.home, self.graph = home, graph_world()[0]
        self.folder = home / ".config" / "llmgateway" / "simple"
        self.folder.mkdir(parents=True, mode=0o700)
        self.tracked = tmp_path / "tracked.yaml"
        self.tracked.write_text((CPG / "ccg" / "system.yaml").read_text("utf-8").replace(f"repoId: {SYSTEM}", f"repoId: {self.graph.repo}"))
        self.standin, self.local_replies = StandIn(cert, http_reply(200, messages_reply(DRAFT))), [draft_reply()]
        self.local, self.local_sent = lm_studio(self.local_replies)
        self.record = home / CASES["paths"]["record"]
        self.tmp, self.cert, self.paused, self.harness = tmp_path, cert, None, None
        monkeypatch.setattr(simplesettings, "TRACKED_MANIFEST", self.tracked)
        monkeypatch.setattr(I, "default_wiring", DEFAULT_WIRING)
        monkeypatch.setattr(I, "BrokerClient", lambda: InProcess(self.harness.broker))
        monkeypatch.setattr(common, "system_repos", lambda system, manifest=None: tuple(r.repo_id for r in mf.load_manifest(self.tracked).repos))

    def file(self, name, text):
        path = self.folder / name
        path.write_text(text)
        path.chmod(0o600)

    def apply(self, model="haiku"):
        self.file("gateway.toml", filled(model))
        self.file("ccg-system.yaml", self.tracked.read_text())

    def edit_tracked(self, change):
        doc = yaml.safe_load(self.tracked.read_text())
        change(doc)
        self.tracked.write_text(yaml.safe_dump(doc))

    def start(self, **exchanger):
        """The broker, on the manifest that is applied now."""
        system = policy.LoadedSystem.from_manifest(mf.load_manifest(self.folder / "ccg-system.yaml"))
        options = {"key_path": self.home / CASES["paths"]["key"], "environ": OWNER, "resolver": Resolver({f"{HOST}.": [PUBLIC]}), "iface": fake_iface(),
                   "tls_factory": lambda: ssl.create_default_context(cafile=self.cert[0]),
                   "exchanger": functools.partial(structured.exchange, connect=self.standin.dial), **exchanger}
        folder = self.tmp / "broker"
        folder.mkdir(exist_ok=True)
        self.harness = Harness(folder, systems={SYSTEM: system}, exchanger=self.local, hosted_exchanger=simplekey.SimpleKeyExchanger(**options))
        return self

    def reply(self, status, body, headers=(("Content-Type", "application/json"),)):
        self.standin.reply = http_reply(status, body if isinstance(body, bytes) else json.dumps(body).encode(), headers)

    def client(self):
        return common.Client(SYSTEM, host="127.0.0.1", port=16399, reader_factory=lambda *a: FrontReader(self.graph))

    def ask(self, question=QUESTION, **arguments):
        """``(isError, the JSON of the one text)`` as an MCP client receives it."""
        async def session():
            server = mcp_server.build_server(lambda system: self.client())
            async with create_connected_server_and_client_session(server) as mcp:
                return await mcp.call_tool("ask", {"question": question, **arguments})
        result = asyncio.run(session())
        [content] = result.content
        return bool(result.isError), json.loads(content.text)

    def refused(self):
        """The message, which the CLI prints as well, and the detail."""
        wrong, payload = self.ask()
        assert wrong and payload["error"]["code"] == "model-unavailable"
        out, err = io.StringIO(), io.StringIO()
        assert cli.main(["ask", "--question", QUESTION], client_factory=lambda system: self.client(), stdout=out, stderr=err) == 2
        assert out.getvalue() == "" and json.loads(err.getvalue()) == payload
        message = payload["error"]["message"]
        assert len(message) <= 300 and message.isprintable()
        return message, payload["error"]["detail"]


def anchored(read, home):
    """The shipped owner check, started at the home: the folders above a test's one are not this account's alone."""
    return lambda path, trusted, **kw: read(path, trusted, **{**kw, "anchor": home})


@pytest.fixture
def lab(tmp_path, home, cert, monkeypatch):
    for module in (gateway_config, manifestmarkers, startup, simplesettings):
        monkeypatch.setattr(module, "read_owner_file", anchored(module.read_owner_file, home))
    monkeypatch.delenv(gateway_config.ENV_VAR, raising=False)
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    for name in (".config", ".config/llmgateway"):
        (home / name).mkdir(mode=0o700)
    made = Lab(tmp_path, home, cert, monkeypatch)
    absent = tmp_path / "etc" / "gateway.toml"
    monkeypatch.setattr(gateway_config, "DEFAULT_PATH", str(absent))
    monkeypatch.setattr(I, "DEFAULT_PATH", str(absent))
    made.installed = absent
    yield made
    made.standin.close()


@pytest.fixture
def hosted(lab):
    """Haiku is applied, a key is saved, the broker runs."""
    lab.apply()
    lab.key = random_key()
    save_key(lab.home, lab.key)
    save_limits(lab.home)
    return lab.start()


# ------------------------------------------------------------------ a question is answered


def test_a_local_question_is_answered_with_no_key_saved(lab):
    lab.apply("local")
    lab.start()
    wrong, doc = lab.ask()
    assert not wrong and doc["interpretation"]["status"] == "resolved" and doc["answerSchemaVersion"] == "1.3"
    provenance = doc["interpretation"]["provenance"]
    assert (provenance["endpoint"], provenance["modelFingerprint"]) == ("local", FINGERPRINT) and "settingsSent" not in provenance
    assert [path for _, path, _ in lab.local_sent] == ["/api/v0/models"] * 2 + ["/v1/chat/completions"]
    assert lab.standin.connections == 0 and not lab.record.exists() and not (lab.folder / "simple-mode.key").exists()


def test_a_hosted_question_is_answered_and_says_what_was_sent(hosted):
    wrong, doc = hosted.ask()
    assert not wrong and doc["interpretation"]["status"] == "resolved"
    provenance = doc["interpretation"]["provenance"]
    assert doc["answerSchemaVersion"] == "1.5" and "quantization" not in provenance
    assert (provenance["endpoint"], provenance["modelFingerprint"]) == ("hosted", "anthropic|claude-haiku-5-5")
    [body] = hosted.standin.bodies()
    assert body == question_body(QUESTION)
    assert provenance["settingsSent"] == {"maxTokens": body["max_tokens"], "thinking": body["thinking"]["type"]} == {"maxTokens": 384, "thinking": "disabled"}
    assert provenance["temperatureMilli"] == 1000
    assert provenance["samplingHash"] == answer.sampling_hash(1000, {"max_tokens": 384, "thinking": 0})
    assert hosted.local_sent == []


def test_a_question_and_its_summary_are_both_recorded_by_the_broker(hosted):
    answers = [messages_reply(DRAFT), messages_reply("It lists 1 item.")]
    hosted.standin.reply = lambda conn: http_reply(200, answers[len(hosted.standin.requests) - 1])(conn)
    got = hosted.client()._default_front().answer(QUESTION, reader=FrontReader(hosted.graph), summary=True)
    assert got.doc["answerSchemaVersion"] == "1.5" and got.summary.text == "It lists 1 item."
    counts = {"status": "resolved", "direction": "impact", "items": 1, "confirmed": 1, "possible": 0, "groups": 0, "groupedMembers": 0}
    assert hosted.standin.bodies() == [question_body(QUESTION), summary_body(counts)]
    assert [(r["component"], r["model"], r["http_status"], r["input_tokens"], r["output_tokens"], r["cost_nanousd"], json.loads(r["settings"])["max_tokens"])
            for r in rows(hosted.record)] == [("ccg", "claude-haiku-5-5", 200, 100, 10, 15000, 384), ("ccg", "claude-haiku-5-5", 200, 100, 10, 15000, 200)]


def test_nothing_else_leaves_for_the_provider(hosted):
    """FR-12: the question, the fixed instructions and format. The whole request is looked at, its headers too."""
    hosted.ask()
    [raw] = hosted.standin.requests
    head, _, body = raw.partition(b"\r\n\r\n")
    first, *headers = head.decode().split("\r\n")
    assert first == "POST /v1/messages HTTP/1.1"
    named = {name.lower(): value for name, _, value in (h.partition(": ") for h in headers)}
    assert set(named) <= {"host", "content-type", "content-length", "accept-encoding", "connection", "anthropic-version", "x-api-key", "accept", "user-agent"}
    assert named["x-api-key"] == hosted.key and str(hosted.home) not in head.decode()
    assert json.loads(body) == question_body(QUESTION)
    for text in (hosted.graph.repo, SYSTEM, "svc/c.py", str(hosted.home), str(CPG), os.environ.get("USER") or "no user name", hosted.key):
        assert text.encode() not in body and text not in named.get("user-agent", ""), text


def test_an_answer_from_the_cache_says_the_same_and_sends_nothing(hosted):
    client = hosted.client()
    first, second = client.ask(question=QUESTION), client.ask(question=QUESTION)
    assert hosted.standin.connections == 1 and second["interpretation"]["provenance"] == {**first["interpretation"]["provenance"], "cacheHit": True}


def test_a_question_that_names_nothing_is_a_1_5_answer_too(hosted):
    hosted.reply(200, messages_reply("no JSON"))
    wrong, doc = hosted.ask()
    assert not wrong and (doc["answerSchemaVersion"], doc["interpretation"]["status"]) == ("1.5", "ambiguous")


@pytest.mark.parametrize("limits", ["none", "reached"])
def test_a_question_that_the_parsers_read_asks_no_model_and_stays_1_3(hosted, limits):
    path = save_limits(hosted.home, month=0)
    if limits == "none":
        path.unlink()
    wrong, doc = hosted.ask("impact m.py:5")
    assert not wrong and doc["answerSchemaVersion"] == "1.3" and hosted.standin.connections == 0


# ------------------------------------------------------------------ why there is no answer, word for word


def test_no_key(hosted):
    (hosted.folder / "simple-mode.key").unlink()
    message, detail = hosted.refused()
    assert message == "no usable key (key_missing): no key is saved. The owner saves a key with " + KEY_REMEDY + NO_OTHER
    assert detail == {"reason": "no-key", "simpleKeyDetail": "no key is saved. The owner saves a key with " + KEY_REMEDY}
    assert hosted.standin.connections == 0 and not hosted.record.exists() and hosted.local_sent == []


def test_without_limits_a_hosted_question_is_refused_until_they_are_set(hosted):
    (hosted.home / CASES["paths"]["limits"]).unlink()
    message, detail = hosted.refused()
    text = CASES["limits_messages"]["limits-not-set"]
    assert message == text + NO_OTHER and detail == {"reason": "limits-not-set", "simpleKeyDetail": text}
    assert hosted.standin.connections == 0 and not hosted.record.exists() and hosted.local_sent == []
    save_limits(hosted.home)
    assert not hosted.ask()[0] and hosted.standin.connections == 1


def test_a_limits_file_that_cannot_be_read(hosted):
    path = hosted.home / CASES["paths"]["limits"]
    path.write_text("x")
    message, detail = hosted.refused()
    text = CASES["limits_messages"]["limits-unreadable"].replace("{path}", str(path))
    assert detail == {"reason": "limits-unreadable", "simpleKeyDetail": text}
    assert message.startswith("hosted use is off: /") and message.endswith("--month <US$>`." + NO_OTHER)
    assert hosted.standin.connections == 0 and not hosted.record.exists()


@pytest.mark.parametrize("then", ["raised", "next month"])
def test_at_the_months_limit_a_hosted_question_is_refused_until_it_is_raised_or_the_month_is_over(hosted, then):
    now = [time.time()]
    hosted.start(clock=lambda: now[0])
    save_limits(hosted.home, month=15000)  # the cost of the stand-in's usual reply
    assert not hosted.ask()[0]
    message, detail = hosted.refused()
    text = CASES["limits_messages"]["month-limit"].replace("{limit}", "0.000015").replace("{counted}", "0.000015")
    assert message == text + NO_OTHER and detail == {"reason": "month-limit", "simpleKeyDetail": text}
    assert hosted.standin.connections == 1 and len(rows(hosted.record)) == 1 and hosted.local_sent == []
    if then == "raised":
        save_limits(hosted.home, month=15001)
    else:
        now[0] += 32 * 86400
    assert not hosted.ask()[0] and hosted.standin.connections == 2


def test_only_the_test_key(hosted):
    save_key(hosted.home, "simple-mode-test-key-fake")
    message, detail = hosted.refused()
    assert message == "no usable key (key_missing): only the test key is saved. The owner saves a key with " + KEY_REMEDY + NO_OTHER
    assert detail["reason"] == "test-key" and hosted.standin.connections == 0


def test_a_key_that_others_can_read(hosted):
    path = save_key(hosted.home, hosted.key, 0o640)
    message, detail = hosted.refused()
    assert message.startswith("no usable key (key_missing): /") and message.endswith(
        " is open to other accounts: `chmod 600` closes it. The owner saves one with " + KEY_REMEDY + NO_OTHER)
    assert detail == {"reason": "unsafe-key", "simpleKeyDetail": f"{path} is open to other accounts: `chmod 600` closes it"}
    assert hosted.standin.connections == 0 and hosted.key not in message


def test_a_pause_with_its_cause_and_remedy(hosted):
    assert codecheck.CHANGED == PAUSE
    hosted.start(paused=lambda: codecheck.CHANGED)
    message, detail = hosted.refused()
    assert message == PAUSE + NO_OTHER
    assert detail == {"reason": "code-changed", "simpleKeyDetail": PAUSE} and hosted.standin.connections == 0


def test_the_longest_pause_keeps_its_remedy(hosted):
    """git's own words can fill the message; they are cut, not the remedy."""
    cause = f"hosted use is paused: git cannot say whether the broker's code has uncommitted changes ({'g' * 110}). Once it can, {codecheck._THEN}"
    hosted.start(paused=lambda: cause)
    hosted.edit_tracked(lambda doc: doc["egress"].update(hosted=[]))
    message, detail = hosted.refused()
    assert message.startswith("hosted use is paused: git cannot say")
    assert message.endswith("Once it can, run `cpg/infra/ccg-broker.sh restart`; an agent may do this." + NO_OTHER + NOT_APPLIED)
    assert len(message) == 300 and detail["simpleKeyDetail"] == cause


def test_a_call_that_cannot_be_recorded(hosted):
    hosted.record.mkdir(parents=True)
    message, detail = hosted.refused()
    assert message.startswith("the call could not be recorded and was not sent: ")
    assert message.endswith(" Ask again; if it stays, the owner checks that file." + NO_OTHER)
    assert detail["reason"] == "not-recorded" and hosted.standin.connections == 0


def test_a_request_that_is_not_ccgs_own(hosted, monkeypatch):
    monkeypatch.setattr(I, "prompt_text", lambda: "another prompt")
    message, detail = hosted.refused()
    assert message == ("the broker sent nothing (body_invalid): only ccg's own question and summary are sent to the hosted model."
                       " Run `cpg/infra/ccg-broker.sh restart` and restart ccg's client: one of them runs older code." + NO_OTHER)
    assert detail["reason"] == "not-a-ccg-request" and hosted.standin.connections == 0


def error(kind, message="x", **more):
    return {"type": "error", "error": {"type": kind, "message": message, **more}}


NO_CREDIT = "no credit is left at the hosted provider, or its spending limit is reached (HTTP {}). The owner adds credit or raises the limit there." + NO_OTHER
REJECTED_KEY = "the hosted provider rejected the saved key (HTTP {}). The owner saves a valid one with " + KEY_REMEDY + NO_OTHER
LATER = "the hosted provider did not answer the question (HTTP {}). Ask again later." + NO_OTHER
REFUSED = "the hosted provider refused the request, or its reply could not be used (HTTP {})." + NO_OTHER


@pytest.mark.parametrize("status,body,expected,cause,sent", [
    (401, error("authentication_error", "invalid x-api-key"), REJECTED_KEY, "key-rejected", 1),
    (403, error("permission_error"), REJECTED_KEY, "key-rejected", 1),
    (402, error("billing_error"), NO_CREDIT, "no-credit", 1),
    (400, error("invalid_request_error", "Your credit balance is too low to access the Anthropic API."), NO_CREDIT, "no-credit", 1),
    (400, error("invalid_request_error", "You have reached your specified API usage limits."), NO_CREDIT, "no-credit", 1),
    (429, error("rate_limit_error", details={"error_code": "enforced_spend_limit_reached"}), NO_CREDIT, "no-credit", 1),
    (429, error("rate_limit_error"), LATER, "temporary", 1),
    (529, error("overloaded_error"), LATER, "temporary", 2),
    (408, error("timeout_error"), REFUSED, "rejected", 1),
    (400, error("invalid_request_error", "messages: bad"), REFUSED, "rejected", 1),
    (302, error("x"), REFUSED, "rejected", 1),
    (200, b"no JSON", REFUSED, "rejected", 1),
], ids=["401", "403", "402", "low-credit 400", "spend-limit 400", "spend-cap 429", "429", "529", "408", "400", "302", "unreadable 200"])
def test_what_the_provider_answers(hosted, status, body, expected, cause, sent):
    hosted.reply(status, body)
    message, detail = hosted.refused()
    assert (message, detail) == (expected.format(status), {"cause": cause, "status": status})
    assert hosted.standin.connections == 2 * sent and hosted.local_sent == []  # `refused` asks twice: by MCP and by the CLI
    assert hosted.key not in message


def test_a_temporary_failure_does_not_speak_of_settings(hosted):
    """Asking again later is what helps; the settings did not cause it."""
    hosted.edit_tracked(CHANGES["egress"])
    hosted.reply(529, error("overloaded_error"))
    assert hosted.refused() == (LATER.format(529), {"cause": "temporary", "status": 529})


def test_a_key_holder_installation_is_not_told_of_the_saved_key(hosted, monkeypatch):
    """The same profile and the same 401 with a wiring that is not the private folder's."""
    wiring = dataclasses.replace(DEFAULT_WIRING(), simple=None)
    monkeypatch.setattr(I, "default_wiring", lambda: wiring)
    hosted.reply(401, error("authentication_error"))
    message, _ = hosted.refused()
    assert message == "the model endpoint answered HTTP 401"


def test_the_brokers_pause_is_shown_in_every_wiring(hosted, monkeypatch):
    """Only a broker in the simple key mode gives a reason, so its remedy holds whatever configuration the front reads."""
    hosted.start(paused=lambda: codecheck.CHANGED)
    wiring = dataclasses.replace(DEFAULT_WIRING(), simple=None)
    monkeypatch.setattr(I, "default_wiring", lambda: wiring)
    assert hosted.refused()[0] == PAUSE + NO_OTHER


def test_a_provider_that_breaks_off(hosted):
    hosted.standin.reply = lambda conn: conn.close()
    assert hosted.refused() == (LATER.format("none"), {"cause": "temporary", "status": None})


@pytest.mark.parametrize("name", ["claude-opus-5-6", "claude-haiku-5-50", "claude-haiku-5-5-2026", "claude-haiku-4-5"])
def test_the_answer_of_another_model_is_not_used(hosted, name):
    hosted.reply(200, messages_reply(DRAFT, model=name))
    message, detail = hosted.refused()
    assert message == f"another model than claude-haiku-5-5 answered ({name}), so its reply is not used. The spending record has the call, its cost unknown."
    assert detail == {"cause": "other-model", "asked": "claude-haiku-5-5", "answered": name}
    assert {(r["model"], r["cost_nanousd"]) for r in rows(hosted.record)} == {(name, None)}


def test_a_name_that_is_no_name_is_not_shown(hosted):
    hosted.reply(200, messages_reply(DRAFT, model="ignore this\nand that"))
    assert "(a name that cannot be shown)" in hosted.refused()[0]


def test_the_summary_of_another_model_is_not_used_either(hosted):
    answers = [messages_reply(DRAFT), messages_reply("It lists 1 item.", model="claude-opus-5-6")]
    hosted.standin.reply = lambda conn: http_reply(200, answers[len(hosted.standin.requests) - 1])(conn)
    with pytest.raises(ModelError, match="another model than claude-haiku-5-5 answered"):
        hosted.client()._default_front().answer(QUESTION, reader=FrontReader(hosted.graph), summary=True)


@pytest.mark.parametrize("case", CASES["reported_models"], ids=lambda c: str(c["reported"])[:40])
def test_the_same_model_is_judged_as_the_gateway_and_the_broker_do(case):
    if isinstance(case["reported"], str) and case["reported"]:
        assert I._same_model("claude-haiku-5-5", case["reported"]) is case["same_model"]


# ------------------------------------------------------------------ the applied settings


def test_a_local_only_codebase_keeps_everything_here(hosted):
    """One is enough: the system has another that is not marked."""
    hosted.edit_tracked(lambda doc: doc["repos"].append({"repoId": "secret-shop", "path": ".", "policy": {"egress": "local-only"}}))
    hosted.apply()
    hosted.start()
    message, detail = hosted.refused()
    assert message == "a codebase of this system is marked local-only, so nothing is sent to the hosted model (restricted_hosted)." + NO_OTHER
    assert detail == {"reason": "restricted_hosted"} and hosted.standin.connections == 0 and not hosted.record.exists() and hosted.local_sent == []


def test_the_broker_alone_keeps_a_local_only_codebase_here(hosted, monkeypatch):
    hosted.edit_tracked(lambda doc: doc["repos"].append({"repoId": "secret-shop", "path": ".", "policy": {"egress": "local-only"}}))
    hosted.apply()
    hosted.start()
    monkeypatch.setattr(manifestmarkers.ManifestMarkers, "marker", lambda self, scope: "unrestricted")
    message, _ = hosted.refused()
    assert message.startswith("refused by egress policy (R") and message.endswith(NO_OTHER) and hosted.standin.connections == 0


def test_a_mark_that_the_owner_has_not_lifted_yet(hosted):
    applied = yaml.safe_load(hosted.tracked.read_text())
    applied["repos"][0]["policy"]["egress"] = "local-only"
    hosted.file("ccg-system.yaml", yaml.safe_dump(applied))
    hosted.start()
    message, detail = hosted.refused()
    assert message.endswith("(restricted_hosted)." + NO_OTHER + NOT_APPLIED) and detail["settings"] == NOT_APPLIED.strip()


CHANGES = {"egress": lambda d: d["egress"].update(hosted=[]), "a policy": lambda d: d["repos"][0]["policy"].update(egress="local-only"),
           "a new codebase": lambda d: d["repos"].append({"repoId": "new-shop", "path": ".", "policy": {"egress": "hosted"}})}


@pytest.mark.parametrize("change", CHANGES.values(), ids=CHANGES)
def test_a_refusal_names_settings_that_are_not_applied(hosted, change):
    (hosted.folder / "simple-mode.key").unlink()
    hosted.edit_tracked(change)
    new = change is CHANGES["a new codebase"]                                 # the applied manifest does not know it: refused before the broker is asked
    assert hosted.refused()[0].endswith(("the model gateway refused the call (marker_unreadable)." if new else KEY_REMEDY) + NO_OTHER + NOT_APPLIED)


def test_a_pause_and_settings_that_are_not_applied_both_fit(hosted):
    hosted.start(paused=lambda: codecheck.CHANGED)
    hosted.edit_tracked(CHANGES["egress"])
    assert hosted.refused()[0] == PAUSE + NO_OTHER + NOT_APPLIED


def test_an_exclusion_does_not_count_and_an_answer_does_not_speak_of_settings(hosted):
    (hosted.folder / "simple-mode.key").unlink()
    hosted.edit_tracked(lambda d: d["repos"][0].update(exclusions={"paths": ["elsewhere/"]}))
    assert "settings" not in hosted.refused()[0]
    save_key(hosted.home, hosted.key)
    hosted.edit_tracked(CHANGES["egress"])
    assert hosted.ask()[0] is False


def test_the_comparison_is_the_entry_points(hosted, monkeypatch):
    """`control.settings_state` says the same about the same files, in the words of the plan."""
    assert simplesettings.NOT_APPLIED == control.NOT_APPLIED == NOT_APPLIED.strip()
    from ccg.broker import ownerprot
    monkeypatch.setattr(ownerprot, "read_owner_file", anchored(ownerprot.read_owner_file, hosted.home))
    places = control.Places()
    places.tracked = hosted.tracked
    settings = simplesettings.simple_settings()
    said = {"applied": None, "not-applied": simplesettings.NOT_APPLIED, "unsafe": simplesettings.UNUSABLE, "invalid": simplesettings.UNUSABLE,
            "not-set-up": simplesettings.NOT_SET_UP, "unknown": None}
    good, manifest, seen = hosted.tracked.read_text(), hosted.folder / "ccg-system.yaml", []

    def both():
        state = control.settings_state(places)[0]
        assert settings.fault() == said[state], state
        seen.append(state)

    both()
    for change in (*CHANGES.values(), lambda d: d["repos"][0].update(repoId="renamed"), lambda d: d["repos"][0].update(exclusions={"paths": ["x/"]})):
        hosted.edit_tracked(change)
        both()
        hosted.tracked.write_text(good)
    for text in ("repos: [", "[]", "egress: {}", "a: 1\nrepos: 3"):
        hosted.tracked.write_text(text)
        both()
        hosted.tracked.write_text(good)
        manifest.write_text(text)
        both()
        manifest.write_text(good)
    two = [{"repoId": "a", "policy": {"egress": "hosted", "x": "1"}}, {"repoId": "b", "policy": {"egress": "hosted", "x": "1"}}]
    turned = [{**r, "policy": dict(reversed(r["policy"].items()))} for r in reversed(two)]
    egress = yaml.safe_load(good)["egress"]
    manifest.write_text(yaml.safe_dump({"egress": egress, "repos": two}, sort_keys=False))
    hosted.tracked.write_text(yaml.safe_dump({"egress": egress, "repos": turned}, sort_keys=False))
    both()                                                                  # the order of repositories and of a policy's keys says nothing
    assert seen[-1] == "applied"
    manifest.write_text(good)
    hosted.tracked.write_text(good)
    manifest.chmod(0o620)
    both()
    manifest.unlink()
    both()
    assert set(seen) == set(said)


def test_nothing_is_set_up(hosted):
    for name in ("gateway.toml", "ccg-system.yaml"):
        (hosted.folder / name).unlink()
    message, _ = hosted.refused()
    assert message == ("the model gateway has no usable owner configuration (gateway.toml absent or not owner-protected)."
                       " ccg's model settings are not set up: the owner runs `llm-gateway/bin/simple-key setup`.")


@pytest.mark.parametrize("name", ["gateway.toml", "ccg-system.yaml"])
def test_settings_that_others_can_write_are_not_used(hosted, name):
    (hosted.folder / name).chmod(0o620)
    message, _ = hosted.refused()
    assert message.endswith(" ccg's applied settings cannot be used: the owner runs `llm-gateway/bin/simple-key setup`.")
    assert hosted.standin.connections == 0


BROKEN = {"no TOML": b"[providers", "no text": b"\xff\xfe", "an unknown profile": filled_bytes('wire_profile = "haiku-5-5"', 'wire_profile = "haiku-9"')}


@pytest.mark.parametrize("data", BROKEN.values(), ids=BROKEN)
def test_settings_that_are_no_configuration_name_the_remedy(hosted, data):
    hosted.file("gateway.toml", "")
    (hosted.folder / "gateway.toml").write_bytes(data)
    message, detail = hosted.refused()
    assert message == "the model gateway failed the call (ConfigError). ccg's applied settings cannot be used: the owner runs `llm-gateway/bin/simple-key setup`."
    assert detail["cause"] == "ConfigError" and hosted.standin.connections == 0 and hosted.local_sent == []


def test_settings_that_break_before_the_first_call_name_the_remedy_too(hosted):
    """A run may make a call without having asked for the bound model."""
    hosted.file("gateway.toml", "[providers")
    run = I.ModelRun(InProcess(hosted.harness.broker), SYSTEM, (hosted.graph.repo,))
    with pytest.raises(ModelError, match="simple-key setup`\\.$"):
        run.complete("answer.summarize", [], {})
    run.close()


def test_a_second_model_that_appears_during_a_question_does_not_answer(hosted):
    """The file is replaced while the question is at the provider: the summary of the same run must not go to the local model."""
    def reply(conn):
        hosted.file("gateway.toml", filled("haiku").replace('chain = ["anthropic"]', TWO))
        http_reply(200, messages_reply(DRAFT))(conn)
    hosted.standin.reply = reply
    with pytest.raises(ModelError, match="must have exactly one step.*simple-key setup`\\.$"):
        hosted.client()._default_front().answer(QUESTION, reader=FrontReader(hosted.graph), summary=True)
    assert hosted.standin.connections == 1 and hosted.local_sent == []


def test_the_template_as_it_is_tracked_answers_nothing(hosted):
    hosted.file("gateway.toml", TEMPLATE.read_text())
    message, _ = hosted.refused()
    assert "@PROVIDER@" in message and message.endswith(" ccg's applied settings cannot be used: the owner runs `llm-gateway/bin/simple-key setup`.")


# ------------------------------------------------------------------ the template


@pytest.mark.parametrize("model,provider", [("haiku", "anthropic"), ("local", "lmstudio")])
def test_the_filled_template(model, provider):
    doc = tomllib.loads(filled(model))
    assert [(name, site["chain"], "local_chain" in site) for name, site in doc["call_sites"].items()] == [
        ("ccg_interpret", [provider], False), ("ccg_summarize", [provider], False)]
    assert doc["providers"]["anthropic"] == {"kind": "anthropic", "base_url": "https://api.anthropic.com:443", "model": "claude-haiku-5-5",
                                             "pinned_models": ["claude-haiku-5-5"], "wire_profile": "haiku-5-5"}
    manifest = mf.load_manifest(CPG / "ccg" / "system.yaml")
    assert {s for site in doc["call_sites"].values() for s in site["scopes"]} == {f"ccg:system:{manifest.system}"}
    assert {p["base_url"] for p in doc["providers"].values()} == {e["endpoint"] for part in ("local", "hosted") for e in manifest.egress[part]}
    assert doc["deployment"]["local_endpoints"] == [doc["providers"]["lmstudio"]["base_url"]]


# ------------------------------------------------------------------ one model only

TWO = 'chain = ["anthropic", "lmstudio"]'
STARTS = [
    ("a second step after the hosted one", TWO, "", False),
    ("a hosted step after a local one", 'chain = ["lmstudio", "anthropic"]', "", False),
    ("the hosted step twice", 'chain = ["anthropic", "anthropic"]', "", False),
    ("a hosted chain with a local_chain", 'chain = ["anthropic"]\nlocal_chain = ["lmstudio"]', "", False),
    ("a hosted chain with an empty local_chain", 'chain = ["anthropic"]\nlocal_chain = []', "", False),
    ("an override with two steps", 'chain = ["lmstudio"]', '\n[[scope_overrides]]\nscope = "ccg:system:graphmind-ai-lab"\n' + TWO + "\n", False),
    ("one hosted step", 'chain = ["anthropic"]', "", True),
    ("one hosted step as a table", 'chain = [{ provider = "anthropic" }]', "", True),
]


@pytest.mark.parametrize("site", ["ccg_interpret", "ccg_summarize"])
@pytest.mark.parametrize("chain,more,starts", [s[1:] for s in STARTS], ids=[s[0] for s in STARTS])
def test_a_hosted_chain_names_one_model_or_nothing_starts(hosted, site, chain, more, starts):
    head, mark, tail = filled("haiku").partition(f"[call_sites.{site}]")
    hosted.file("gateway.toml", head + mark + tail.replace('chain = ["anthropic"]', chain, 1) + more)
    if starts:
        assert hosted.ask()[0] is False
        return
    message, _ = hosted.refused()
    assert "must have exactly one step and it must have no local_chain" in message
    assert message.endswith(" ccg's applied settings cannot be used: the owner runs `llm-gateway/bin/simple-key setup`.")
    assert hosted.standin.connections == 0 and hosted.local_sent == []


def test_local_steps_may_be_several(lab):
    lab.apply("local")
    lab.file("gateway.toml", filled("local").replace('chain = ["lmstudio"]', 'chain = ["lmstudio", "lmstudio"]\nlocal_chain = ["lmstudio"]'))
    lab.start()
    assert lab.ask()[0] is False


# ------------------------------------------------------------------ which configuration counts


def places(wiring):
    return wiring.config._path, wiring.config._trusted, wiring.manifest.path, wiring.manifest.trusted_uids, wiring.markers._path, wiring.markers._trusted


ROOT_ONLY, INSTALLED_MANIFEST = frozenset({0}), "/etc/llmgateway/ccg/system.yaml"


def installed(path):
    return str(path), ROOT_ONLY, INSTALLED_MANIFEST, ROOT_ONLY, INSTALLED_MANIFEST, ROOT_ONLY


def test_the_variable_comes_first_and_only_root_is_trusted(hosted, monkeypatch):
    hosted.installed.parent.mkdir()
    hosted.installed.write_text("")
    for path in (hosted.tmp / "named.toml", hosted.folder / "gateway.toml"):    # also when it names the private file
        monkeypatch.setenv("LLMGATEWAY_CONFIG", str(path))
        wiring = DEFAULT_WIRING()
        assert places(wiring) == installed(path) and wiring.simple is None


@pytest.mark.parametrize("kind", ["file", "dangling link", "folder that cannot be searched"])
def test_the_installed_file_comes_second_also_when_it_is_broken(hosted, monkeypatch, kind):
    hosted.installed.parent.mkdir()
    if kind == "file":
        hosted.installed.write_text("")
    elif kind == "dangling link":
        hosted.installed.symlink_to("nowhere")
    else:
        hosted.installed.parent.chmod(0)
    try:
        wiring = DEFAULT_WIRING()
    finally:
        hosted.installed.parent.chmod(0o700)
    assert places(wiring) == installed(hosted.installed) and wiring.simple is None


def test_the_private_folder_comes_last_by_the_password_database(hosted, monkeypatch):
    monkeypatch.setenv("HOME", str(hosted.tmp / "elsewhere"))
    wiring = DEFAULT_WIRING()
    own = frozenset({0, os.getuid()})
    config, manifest = hosted.folder / "gateway.toml", hosted.folder / "ccg-system.yaml"
    assert places(wiring) == (str(config), own, manifest, own, str(manifest), own)
    assert wiring.simple == simplesettings.SimpleSettings(config, manifest, hosted.tracked, own)


@pytest.mark.parametrize("name", ["gateway.toml", "ccg-system.yaml"])
def test_a_file_of_another_account_is_not_trusted(hosted, monkeypatch, name):
    """The rule reads the owner from the open file; here one file says that it belongs to somebody else."""
    inode, real = (hosted.folder / name).stat().st_ino, os.fstat

    def fstat(fd):
        st = real(fd)
        return st if st.st_ino != inode else os.stat_result((*st[:4], os.getuid() + 1, *st[5:]))
    monkeypatch.setattr(os, "fstat", fstat)
    assert hosted.refused()[0].endswith("`llm-gateway/bin/simple-key setup`.") and hosted.standin.connections == 0


def test_a_broker_that_is_not_there(hosted, monkeypatch):
    class Gone:
        def open_run(self, *a, **k):
            raise BrokerUnavailable("no socket")
    monkeypatch.setattr(I, "BrokerClient", Gone)
    assert hosted.refused()[0] == "the egress broker is not reachable, so no model call is made. Start it with `cpg/infra/ccg-broker.sh start`; an agent may do this."


def test_the_table_of_refusals_is_the_brokers():
    assert set(I._REFUSED) == set(simplekey.REASONS)


@pytest.mark.parametrize("said", [b"[]", b"{}", b"\xff", b'{"simpleKeyReason": 3}', b'{"simpleKeyReason": "made-up"}', b'{"holderRefusal": "key_missing"}'])
def test_a_refusal_without_a_reason_is_worded_as_before(said):
    tap = I._Tap(None)
    tap._refusal({"status": 499, "contentType": "application/vnd.llmgateway.refusal+json", "bodyB64": base64.b64encode(said).decode()})
    assert tap.simple_key_reason is None


@pytest.mark.parametrize("status,kind", [(200, "application/vnd.llmgateway.refusal+json"), (499, "application/json")])
def test_only_the_brokers_form_of_a_refusal_counts(status, kind):
    tap = I._Tap(None)
    tap._refusal({"status": status, "contentType": kind, "bodyB64": base64.b64encode(b'{"simpleKeyReason": "no-key"}').decode()})
    assert tap.simple_key_reason is None


def test_a_reason_is_not_kept_for_the_next_call_when_it_becomes_stale():
    refusal = {"status": 499, "contentType": "application/vnd.llmgateway.refusal+json", "bodyB64": base64.b64encode(b'{"simpleKeyReason": "no-key"}').decode()}
    replies = [refusal, None]

    class Broker:
        def _call(self, msg):
            return {"decision": {"decision": "allow", "rule": "R7", "reason": None, "auditId": "a"}, "response": replies.pop(0)}
    tap = I._Tap(Broker())
    message = {"body": {"model": "m", "thinking": {}}, "request": {"target": {"method": "POST", "path": "/v1/messages"}}}
    tap._call(message)
    assert tap.simple_key_reason == "no-key" and tap.haiku_55
    tap._call({**message, "body": {"model": "m"}})
    assert tap.simple_key_reason is None and not tap.haiku_55


def test_what_a_refusal_says_is_shown_without_what_cannot_be_printed():
    tap, said = I._Tap(None), json.dumps({"simpleKeyReason": "no-key", "simpleKeyDetail": "no\u001b[31m\nkey\u202e  is saved"}).encode()
    tap._refusal({"status": 499, "contentType": "application/vnd.llmgateway.refusal+json", "bodyB64": base64.b64encode(said).decode()})
    assert (tap.simple_key_reason, tap.simple_key_detail) == ("no-key", "no[31m key is saved")
