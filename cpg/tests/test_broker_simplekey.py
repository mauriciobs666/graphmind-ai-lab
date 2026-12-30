"""``ccg.broker.simplekey.SimpleKeyExchanger``: only ccg's own two requests, the order of its checks, one row per attempt, refusals in the key
holder's form, and no key in anything that comes back (docs/plans/simple-hosted-key.md §3.5). Everything is the production code but the last step of
the connection, which leads to an HTTPS stand-in on 127.0.0.1."""
from __future__ import annotations

import base64
import contextlib
import functools
import json
import os
import re
import sqlite3
import ssl
import threading
import time
import urllib.parse

import pytest

from broker_helpers import Harness, Resolver, fake_iface, hosted_call, hosted_egress, http_reply, load_system
from ccg.broker import addr, framing, simplekey, structured
from ccg.broker.simplekey import SimpleKeyExchanger
from simple_key_helpers import (  # noqa: F401
    AGENT, CASES, HOST, OWNER, PUBLIC, REFUSAL, RESOLVED, StandIn, cert, home, messages_reply, question_body, random_key,
    real_private_folder_untouched, rows, save_key, save_limits, summary_body)

# pytest's fixtures are used by their argument names
# ruff: noqa: F811
ENDPOINT = "https://api.anthropic.com:443"
LOCAL = [{"id": "l", "kind": "model", "endpoint": "http://127.0.0.1:45671", "paths": ["/x"]}]


class Env:
    """One saved key, one stand-in and one exchanger."""

    def __init__(self, home, cert, reply=None, key=None):
        self.home, self.key = home, random_key() if key is None else key
        self.key_file = save_key(home, self.key)
        save_limits(home)
        self.standin = StandIn(cert, reply)
        self.record = home / CASES["paths"]["record"]
        self.logs: list[str] = []
        self.resolver = Resolver({f"{HOST}.": [PUBLIC]})
        self.options = {"key_path": self.key_file, "environ": OWNER, "resolver": self.resolver, "iface": fake_iface(),
                        "tls_factory": lambda: ssl.create_default_context(cafile=cert[0]),
                        "exchanger": functools.partial(structured.exchange, connect=self.standin.dial)}

    def exchanger(self, **change):
        paused = change.pop("paused", None)
        return SimpleKeyExchanger(LOCAL, paused=paused, log=self.logs.append, **{**self.options, **change})

    def call(self, body=None, *, endpoint=ENDPOINT, method="POST", path="/v1/messages", run_id=None, **change):
        raw = self.asked = body if isinstance(body, bytes) else structured.serialize_body(question_body() if body is None else body)
        return self.exchanger(**change)(endpoint, method, path, raw, run_id)

    def rows(self):
        return rows(self.record)

    def nothing_sent(self):
        return self.standin.connections == 0 and self.rows() == [] and not self.record.exists()


@pytest.fixture
def env(home, cert):
    made = []

    def make(reply=None, key=None):
        made.append(Env(home, cert, reply, key))
        return made[-1]

    yield make
    for e in made:
        e.standin.close()


def refusal(ex) -> dict:
    assert (ex.close_reason, ex.status, ex.content_type, ex.bytes_out, ex.bytes_in) == ("completed", 499, REFUSAL, 0, 0)
    return json.loads(ex.body)


def bound(e) -> int:
    """A row's bound, for the body that was sent: a token per byte and the margin, and every output token asked for."""
    [body] = e.standin.bodies()
    return (len(structured.serialize_body(body)) + CASES["bound"]["margin_tokens"]) * 100 + body["max_tokens"] * 500


def reason(ex) -> str:
    return refusal(ex)["simpleKeyReason"]


# ------------------------------------------------------------------ the two requests


@pytest.mark.parametrize("body", [question_body(), question_body("é" * 1000), question_body("a"), summary_body(),
                                  summary_body({**RESOLVED, "direction": "depends-on", "items": 0}),
                                  summary_body({"status": "ambiguous", "options": 7}), summary_body({"status": "unresolved", "options": 0})],
                         ids=["question", "1000 characters", "1 character", "summary", "depends-on", "ambiguous", "unresolved"])
def test_ccgs_own_requests_are_sent_as_given_with_only_the_key_and_the_version_added(env, body):
    e = env()
    ex = e.call(body)
    assert (ex.close_reason, ex.status, ex.content_type, ex.body) == ("completed", 200, "application/json", messages_reply())
    [raw] = e.standin.requests
    head, _, sent = raw.partition(b"\r\n\r\n")
    assert json.loads(sent) == body and sent == structured.serialize_body(body) == e.asked  # today's bytes
    assert head.decode().split("\r\n") == [
        "POST /v1/messages HTTP/1.1", "Host: api.anthropic.com", "Content-Type: application/json", f"Content-Length: {len(sent)}",
        "Accept: application/json", "Accept-Encoding: identity", "User-Agent: ccg-broker/1", "anthropic-version: 2023-06-01", f"x-api-key: {e.key}"]
    assert ex.bytes_out == len(raw) and ex.bytes_in > len(ex.body)
    assert e.standin.connections == 1 and len(e.rows()) == 1 and e.resolver.calls == ["api.anthropic.com."]


def test_what_is_sent_is_the_request_that_was_checked_not_the_bytes_received(env):
    e, body = env(), question_body()
    twice = b'{"model": "claude-opus-5-6", ' + json.dumps(body, indent=1).encode()[1:]  # the check sees the second model
    assert json.loads(twice) == body
    assert e.call(twice).status == 200
    assert e.standin.requests[0].partition(b"\r\n\r\n")[2] == structured.serialize_body(body)


def without(body, name):
    return {k: v for k, v in body.items() if k != name}


Q, S = question_body(), summary_body()
FORMAT = Q["output_config"]["format"]
SHORT = {k: v for k, v in RESOLVED.items() if k != "items"}
BAD = {
    # both requests
    "another model": {**Q, "model": "claude-opus-5-6"},
    "a dated model": {**Q, "model": "claude-haiku-5-5-20261007"},
    "no model": without(Q, "model"),
    "thinking on": {**Q, "thinking": {"type": "enabled", "budget_tokens": 1024}},
    "no thinking field": without(Q, "thinking"),
    "thinking with a note": {**Q, "thinking": {"type": "disabled", "note": "x"}},
    "summary: thinking on": {**S, "thinking": {"type": "adaptive"}},
    "summary: another model": {**S, "model": "claude-opus-5-6"},
    # another body key
    **{f"with {name}": {**Q, name: value} for name, value in
       {"temperature": 1, "tools": [], "stream": True, "metadata": {}, "stop_sequences": [], "x": None}.items()},
    "summary with temperature": {**S, "temperature": 0},
    # system
    "another system": {**Q, "system": Q["system"] + " "},
    "the summary's system in the question": {**Q, "system": S["system"]},
    "system as blocks": {**Q, "system": [{"type": "text", "text": Q["system"]}]},
    "no system": without(Q, "system"),
    "summary: another system": {**S, "system": S["system"][:-1]},
    "summary: the question's system": {**S, "system": Q["system"]},
    # max_tokens
    "383 tokens": {**Q, "max_tokens": 383}, "385 tokens": {**Q, "max_tokens": 385}, "the summary's limit": {**Q, "max_tokens": 200},
    "a limit written 384.0": {**Q, "max_tokens": 384.0}, "a limit as text": {**Q, "max_tokens": "384"},
    "summary: 199 tokens": {**S, "max_tokens": 199}, "summary: 201 tokens": {**S, "max_tokens": 201}, "summary: 384 tokens": {**S, "max_tokens": 384},
    "summary: 200.0": {**S, "max_tokens": 200.0},
    # output_config
    "question without a format": without(Q, "output_config"),
    "summary with a format": {**S, "output_config": Q["output_config"]},
    "a null format": {**Q, "output_config": None},
    "a format with an effort": {**Q, "output_config": {"format": FORMAT, "effort": "low"}},
    "a changed schema": {**Q, "output_config": {"format": {**FORMAT, "schema": {**FORMAT["schema"], "title": "X"}}}},
    "a schema with 0 for false": {**Q, "output_config": {"format": {**FORMAT, "schema": {**FORMAT["schema"], "additionalProperties": 0}}}},
    # messages
    "1001 characters": question_body("q" * 1001),
    "no message": {**Q, "messages": []},
    "two messages": {**Q, "messages": Q["messages"] * 2},
    "an assistant message": {**Q, "messages": [{"role": "assistant", "content": "x"}]},
    "content blocks": {**Q, "messages": [{"role": "user", "content": [{"type": "text", "text": "x"}]}]},
    "a message with another field": {**Q, "messages": [{"role": "user", "content": "x", "name": "y"}]},
    "messages that are no list": {**Q, "messages": {"role": "user", "content": "x"}},
    "a message that is text": {**Q, "messages": ["x"]},
    # the summary's counts
    "a digest that is prose": summary_body("Summarize my source code"),
    "a digest that is a list": summary_body("[1]"),
    "a digest key too many": summary_body({**RESOLVED, "path": 1}),
    "a digest key too few": summary_body(SHORT),
    "no direction": summary_body({k: v for k, v in RESOLVED.items() if k != "direction"}),
    "no status": summary_body({k: v for k, v in RESOLVED.items() if k != "status"}),
    "an unknown status": summary_body({**RESOLVED, "status": "secret"}),
    "an unknown status with options": summary_body({"status": "secret", "options": 1}),
    "an unknown direction": summary_body({**RESOLVED, "direction": "secret"}),
    "a count as text": summary_body({**RESOLVED, "items": "3"}),
    "a fraction": summary_body({**RESOLVED, "items": 3.0}),
    "true as a count": summary_body({**RESOLVED, "items": True}),
    "a negative count": summary_body({**RESOLVED, "items": -1}),
    "a count that carries a text": summary_body({**RESOLVED, "items": 10**9 + 1}),
    "options beside a direction": summary_body({"status": "ambiguous", "options": 1, "direction": "impact"}),
    "counts of a resolved answer when it is ambiguous": summary_body({**RESOLVED, "status": "ambiguous"}),
    "options of a resolved answer": summary_body({"status": "resolved", "direction": "impact", "options": 1}),
    "digest: another spelling": summary_body(json.dumps(RESOLVED, sort_keys=True).replace(": ", ":")),
    "digest: another order": summary_body(json.dumps(RESOLVED)),
    "digest: a text before it": summary_body("x " + json.dumps(RESOLVED, sort_keys=True)),
    "digest: a key twice": summary_body('{"options": 1, "options": 1, "status": "ambiguous"}'),
    "digest: an escape": summary_body('{"options": 1, "status": "ambigu\\u006fus"}'),
    # not even a request
    "a list": [Q], "text": "x", "empty": {},
}


@pytest.mark.parametrize("body", BAD.values(), ids=BAD)
def test_any_other_body_is_refused_with_zero_connections_and_no_row(env, body):
    e = env()
    got = refusal(e.call(body))
    assert (got["holderRefusal"], got["simpleKeyReason"]) == ("body_invalid", "not-a-ccg-request")
    assert e.nothing_sent() and e.resolver.calls == []


# JSON may hold half of a two-part character, which no UTF-8 text can
HALF_A_CHARACTER = json.dumps({**S, "system": "\ud800"}).encode()
HALF_A_CHARACTER_IN_THE_QUESTION = json.dumps(question_body("\ud800")).encode()
HALF_A_CHARACTER_IN_THE_FORMAT = json.dumps({**Q, "output_config": "\ud800"}).encode()


@pytest.mark.parametrize("change", [{"endpoint": "https://api.other.example:443"}, {"endpoint": "http://api.anthropic.com:443"},
                                    {"endpoint": "https://api.anthropic.com:8443"}, {"method": "GET"}, {"path": "/v1/complete"},
                                    {"path": "/v1/messages/batches"}, {"body": b"not json"}, {"body": b""}, {"body": HALF_A_CHARACTER},
                                    {"body": HALF_A_CHARACTER_IN_THE_FORMAT},
                                    {"body": HALF_A_CHARACTER_IN_THE_QUESTION}, {"body": None, "raw_none": True}],
                         ids=lambda c: str(c)[:60])
def test_only_the_messages_path_of_the_one_address_is_used(env, change):
    e = env()
    if change.pop("raw_none", False):
        ex = e.exchanger()(ENDPOINT, "POST", "/v1/messages", None, None)
    else:
        ex = e.call(**change)
    assert reason(ex) == "not-a-ccg-request" and e.nothing_sent()


# ------------------------------------------------------------------ what stops a call before it is sent


def said(ex) -> tuple[str, str, str]:
    got = refusal(ex)
    return got["holderRefusal"], got["simpleKeyReason"], got["simpleKeyDetail"]


@pytest.mark.parametrize("content,name", [(None, "limits-not-set"), ('{"month_nanousd": 5}', "limits-not-set"), ("x", "limits-unreadable")])
def test_without_usable_limits_nothing_is_sent_and_the_message_is_the_gateways(env, content, name):
    e = env()
    file = e.home / CASES["paths"]["limits"]
    file.unlink() if content is None else file.write_text(content)
    assert said(e.call()) == ("key_missing", name, CASES["limits_messages"][name].replace("{path}", str(file)))
    assert e.nothing_sent()
    save_limits(e.home)
    assert e.call().status == 200


def test_at_the_months_limit_nothing_is_sent_until_it_is_raised_or_the_month_is_over(env):
    e, spent = env(), 15000  # the stand-in's usual reply
    now = [time.time()]
    save_limits(e.home, month=spent)
    assert e.call(clock=lambda: now[0]).status == 200
    got = said(e.call(clock=lambda: now[0]))
    assert got == ("key_missing", "month-limit",
                   CASES["limits_messages"]["month-limit"].replace("{limit}", "0.000015").replace("{counted}", "0.000015"))
    assert e.standin.connections == 1 and len(e.rows()) == 1
    save_limits(e.home, month=spent + 1)
    assert e.call(clock=lambda: now[0]).status == 200
    assert reason(e.call(clock=lambda: now[0])) == "month-limit" and e.standin.connections == 2
    now[0] += 32 * 86400
    assert e.call(clock=lambda: now[0]).status == 200 and e.standin.connections == 3



def test_without_a_usable_key_nothing_is_sent_and_the_reason_says_which(env):
    e = env()
    e.key_file.chmod(0o640)
    assert reason(e.call()) == "unsafe-key"
    e.key_file.unlink()
    assert reason(e.call()) == "no-key"
    save_key(e.home, CASES["test_key"]["prefix"] + "abc")
    assert reason(e.call()) == "test-key"
    save_key(e.home, e.key)
    assert reason(e.call(environ=AGENT)) == "unsafe-key"
    assert reason(e.call(paused=lambda: "hosted use is paused: because")) == "code-changed"
    assert e.nothing_sent() and e.resolver.calls == []
    assert e.call().status == 200  # and with a good key it is


@pytest.mark.parametrize("name,holder", [("no-key", "key_missing"), ("test-key", "key_missing"), ("unsafe-key", "key_missing"),
                                         ("code-changed", "key_missing"), ("not-recorded", "key_missing"), ("not-a-ccg-request", "body_invalid"),
                                         ("limits-not-set", "key_missing"), ("limits-unreadable", "key_missing"), ("month-limit", "key_missing")])
def test_each_reason_has_the_key_holders_refusal_the_gateway_treats_as_final(name, holder):
    from llmgateway.failures import classify_response
    from llmgateway.types import FailureClass
    assert simplekey.REASONS[name] == holder and len(simplekey.REASONS) == 9
    got = classify_response(499, REFUSAL, json.dumps({"holderRefusal": holder, "simpleKeyReason": name}).encode())
    assert got is {"key_missing": FailureClass.CONFIG, "body_invalid": FailureClass.REJECTED}[holder]


def test_a_refusal_carries_its_cause_and_neither_key_nor_question(env):
    e = env()
    got = refusal(e.call(paused=lambda: "hosted use is paused: because of this"))
    assert got == {"holderRefusal": "key_missing", "simpleKeyReason": "code-changed", "simpleKeyDetail": "hosted use is paused: because of this"}
    e.key_file.write_text(e.key + " and more\n")
    shown = json.dumps(refusal(e.call())) + "".join(e.logs)
    assert e.key not in shown and "tent" not in shown and "simple-mode.key" in shown


def test_the_text_of_a_pause_is_asked_for_at_each_refusal(env):
    e, now = env(), ["commit, then restart"]
    exchanger = e.exchanger(paused=lambda: now[0])
    ask = functools.partial(exchanger, ENDPOINT, "POST", "/v1/messages", structured.serialize_body(question_body()), None)
    assert exchanger.state() == ("code-changed", now[0]) and refusal(ask())["simpleKeyDetail"] == now[0]
    now[0] = "only restart"
    assert exchanger.state() == ("code-changed", now[0]) and refusal(ask())["simpleKeyDetail"] == now[0]
    assert e.nothing_sent()


def unable():
    raise OSError("git is gone")


@pytest.mark.parametrize("wording", [lambda: None, lambda: "", lambda: 5, unable], ids=["None", "empty", "no text", "raises"])
def test_a_pause_lasts_whatever_its_function_does(env, wording):
    e = env()
    fixed = "hosted use is paused until the broker is restarted: run `cpg/infra/ccg-broker.sh restart`"
    exchanger = e.exchanger(paused=wording)
    for _ in range(2):
        got = refusal(exchanger(ENDPOINT, "POST", "/v1/messages", structured.serialize_body(question_body()), None))
        assert (got["simpleKeyReason"], got["simpleKeyDetail"]) == ("code-changed", fixed) and exchanger.state() == ("code-changed", fixed)
    assert e.nothing_sent()


def test_the_key_is_read_again_for_each_call(env):
    e = env()
    exchanger = e.exchanger()
    body = structured.serialize_body(question_body())
    call = functools.partial(exchanger, ENDPOINT, "POST", "/v1/messages", body, None)
    assert call().status == 200
    second = random_key()
    save_key(e.home, second)
    assert call().status == 200
    e.key_file.unlink()
    assert reason(call()) == "no-key"
    sent = [re.search(rb"x-api-key: (.*)\r\n", r + b"\r\n").group(1).decode() for r in
            (r.partition(b"\r\n\r\n")[0] + b"\r\n" for r in e.standin.requests)]
    assert sent == [e.key, second]


@pytest.mark.parametrize("table,iface,why", [
    ({}, fake_iface(), "resolve-failed"), ({f"{HOST}.": ["127.0.0.1"]}, fake_iface(), "forbidden-address"),
    ({f"{HOST}.": ["10.0.0.9"]}, fake_iface(), "forbidden-address"), ({f"{HOST}.": [PUBLIC, "192.168.0.64"]}, fake_iface(), "forbidden-address"),
])
def test_an_address_that_is_not_the_providers_is_not_connected_and_leaves_no_row(env, table, iface, why):
    e = env()
    ex = e.call(resolver=Resolver(table), iface=iface)
    assert tuple(ex)[:6] == ("upstream-error", None, None, None, 0, 0) and e.nothing_sent()
    assert e.logs == [f"hosted call not sent: {why}"]


def test_a_name_that_leads_to_a_local_entry_of_the_manifest_is_refused(env):
    e = env()
    local = [{"endpoint": f"http://{PUBLIC}:1234"}]
    exchanger = SimpleKeyExchanger(local, log=e.logs.append, **e.options)
    ex = exchanger(ENDPOINT, "POST", "/v1/messages", structured.serialize_body(question_body()), None)
    assert ex.close_reason == "upstream-error" and e.nothing_sent()


def test_a_call_that_cannot_be_recorded_is_not_sent(env):
    e = env()
    e.record.mkdir(parents=True)
    got = refusal(e.call())
    assert (got["holderRefusal"], got["simpleKeyReason"]) == ("key_missing", "not-recorded") and "was not sent" in got["simpleKeyDetail"]
    assert e.standin.connections == 0


def test_a_call_whose_row_the_record_drops_is_not_sent(env):
    e = env()
    assert e.call().status == 200
    with contextlib.closing(sqlite3.connect(e.record)) as db:
        db.execute("CREATE TRIGGER t BEFORE INSERT ON simple_key_calls BEGIN SELECT RAISE(IGNORE); END")
    assert reason(e.call()) == "not-recorded"
    assert e.standin.connections == 1 and len(e.rows()) == 1


def test_calls_do_not_wait_for_each_other(env):
    e, go = env(), threading.Event()

    def reply(conn):
        if len(e.standin.requests) == 1:
            go.wait(60)
        http_reply(200, messages_reply())(conn)

    e.standin.reply = reply
    ask = functools.partial(e.exchanger(), ENDPOINT, "POST", "/v1/messages", structured.serialize_body(question_body()), None)
    slow = threading.Thread(target=ask, daemon=True)
    slow.start()
    try:
        deadline = time.monotonic() + 30
        while not e.standin.requests:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert ask().status == 200 and slow.is_alive() and not go.is_set()
    finally:
        go.set()
        slow.join(30)
    assert [r["http_status"] for r in e.rows()] == [200, 200]


def test_a_failure_to_prepare_tls_leaves_no_row(env):
    e = env()

    def broken():
        raise OSError("no certificates")

    with pytest.raises(OSError):
        e.call(tls_factory=broken)
    assert e.nothing_sent()


def test_a_certificate_that_is_not_trusted_never_sees_the_key(env):
    e = env()
    assert e.call(tls_factory=ssl.create_default_context).close_reason == "upstream-error"
    assert e.standin.requests == []


# ------------------------------------------------------------------ the row


def body_of(case) -> bytes:
    answer = case["answer"]
    return json.dumps(answer["body"]).encode() if "body" in answer else answer["text"].encode()


def hang_up(conn):
    conn.close()


@pytest.mark.parametrize("case", [pytest.param(c, id=c["name"]) for c in CASES["rows"]["cases"]])
def test_the_row_at_each_stage(env, case):
    answer, before, seen = case["answer"], time.time(), []
    e = env()

    def reply(conn):
        seen.extend(e.rows())
        (hang_up if answer is None else http_reply(answer["status"], body_of(case)))(conn)

    e.standin.reply = reply
    asked = CASES["rows"]["asked"]
    body = question_body(max_tokens=asked["max_tokens"], thinking=asked["thinking"])
    ex = e.call(body, run_id=asked["run_id"])
    [row] = e.rows()
    assert re.fullmatch("[0-9a-f]{32}", row["id"]) and before <= row["ts"] <= time.time()
    own = {"id": row["id"], "ts": row["ts"], "bound_nanousd": bound(e)}
    assert seen == [{**CASES["rows"]["cases"][0]["row"], **own}]  # there before the request arrived
    assert row == {**case["row"], **own}
    if answer is None:
        assert ex.close_reason == "upstream-error" and ex.body is None
    else:
        assert (ex.close_reason, ex.status, ex.body) == ("completed", answer["status"], body_of(case))
    assert e.standin.connections == 1


def test_the_run_id_is_recorded(env):
    e = env()
    e.call(run_id="eval-1")
    assert [(r["component"], r["run_id"]) for r in e.rows()] == [("ccg", "eval-1")]


def test_a_paid_reply_goes_back_when_its_row_cannot_be_completed(env):
    e = env()

    def reply(conn):
        e.record.unlink()
        http_reply(200, messages_reply())(conn)

    e.standin.reply = reply
    ex = e.call()
    assert (ex.status, ex.body) == (200, messages_reply()) and e.standin.connections == 1
    assert not e.record.exists() and any("stays unknown" in m for m in e.logs)


@pytest.mark.parametrize("status", [200, 400])
def test_a_reply_over_the_size_limit_is_dropped_recorded_and_final(env, monkeypatch, status):
    from llmgateway.providers.anthropic import PROVIDER
    monkeypatch.setattr(framing, "MAX_RESPONSE_BYTES", 70_000)
    e = env(http_reply(status, messages_reply("x" * 100_000)))
    ex = e.call()
    # as `response-too-large` the gateway would count a lost connection and ask, and pay, again
    assert (ex.close_reason, ex.status, ex.body) == ("completed", status, b"")
    with pytest.raises(ValueError):
        PROVIDER.parse(ex.body, None)
    [row] = e.rows()
    assert (row["http_status"], row["input_tokens"], row["cost_nanousd"], row["model"]) == (status, None, None, CASES["model"])


def test_a_timeout_leaves_the_row_unknown(env, monkeypatch):
    monkeypatch.setattr(framing, "UPSTREAM_TIMEOUT_S", 1.0)
    e = env(lambda conn: time.sleep(3))
    assert e.call().close_reason == "timeout"
    [row] = e.rows()
    assert row == {**CASES["rows"]["cases"][0]["row"], "id": row["id"], "ts": row["ts"], "bound_nanousd": bound(e)}


def test_a_reply_that_breaks_off_leaves_the_row_unknown(env):
    whole = messages_reply()
    e = env(lambda conn: conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % (len(whole) + 1) + whole))
    assert e.call().close_reason == "upstream-error"
    assert e.rows()[0]["http_status"] is None


@pytest.mark.parametrize("status,refused,unknown", [(408, 0, 1), (504, 0, 1), (524, 0, 1), (401, 1, 0), (429, 1, 0), (529, 1, 0)])
def test_the_spend_command_counts_a_status_that_may_be_billed_as_unknown(env, status, refused, unknown):
    from llmgateway.spend import totals
    e = env(http_reply(status, b'{"error": {"type": "some_error", "message": "m"}}'))
    assert e.call().status == status
    ccg = totals(e.record).components["ccg"]
    assert (ccg.calls, ccg.refused, ccg.unknown, ccg.cost_nanousd) == (1, refused, unknown, 0)


# ------------------------------------------------------------------ no key in what comes back


def spellings(key: str) -> dict[str, str]:
    raw = key.encode()
    return {"as it is": key, "hex": raw.hex(), "url": urllib.parse.quote(key, safe=""),
            **{f"base64 at {n}": base64.b64encode(b"abc"[:n] + raw + b"tail").decode() for n in range(3)},
            **{f"base64url at {n}": base64.urlsafe_b64encode(b"abc"[:n] + raw + b"tail").decode() for n in range(3)}}


ODD = random_key(20) + '/+"\\~' + random_key(20)  # characters that each spelling writes another way


@pytest.mark.parametrize("status", [200, 401])
@pytest.mark.parametrize("name", spellings(ODD))
def test_the_key_is_removed_from_the_reply(env, name, status):
    said = spellings(ODD)[name]
    e = env(http_reply(status, json.dumps({"error": {"type": "e", "message": f"key {said} is wrong"}}).encode()), key=ODD)
    ex = e.call()
    text = json.loads(ex.body)["error"]["message"]
    assert "[redacted]" in text and text.startswith("key ") and text.endswith(" is wrong")
    left = text.replace("[redacted]", " ").split()
    assert not any(part in said and len(part) > 8 for part in left)


def test_a_key_that_comes_back_as_the_models_name_does_not_enter_the_record(env):
    key = random_key()
    e = env(http_reply(200, messages_reply(model=key)), key=key)
    assert json.loads(e.call().body)["model"] == "[redacted]"
    [row] = e.rows()
    assert row["model"] == "invalid-reported-model" and row["cost_nanousd"] is None
    assert key.encode() not in e.record.read_bytes()


@pytest.mark.parametrize("beside", ["", "\\ud800"], ids=["alone", "beside half a character"])
def test_a_key_spelled_with_json_escapes_is_removed_too(env, beside):
    key = random_key()
    escaped = "".join(f"\\u{ord(c):04x}" for c in key)
    e = env(http_reply(401, b'{"error": {"message": "key ' + escaped.encode() + beside.encode() + b'"}}'), key=key)
    assert json.loads(e.call().body) == {"error": {"message": "key [redacted]" + json.loads(f'"{beside}"')}}


def test_the_key_is_removed_from_text_that_is_not_json_and_from_the_content_type(env):
    key = random_key()
    e = env(http_reply(502, f"<p>{key}</p>".encode(), headers=(("Content-Type", f"text/{key}"),)), key=key)
    ex = e.call()
    assert (ex.body, ex.content_type) == (b"<p>[redacted]</p>", "text/[redacted]")


def test_a_reply_without_the_key_comes_back_byte_for_byte(env):
    data = b'{ "model":"claude-haiku-5-5",  "content": [{"type":"text","text":"caf\\u00e9 \xc3\xa9"}], "n": 1.50 }'
    assert env(http_reply(200, data)).call().body == data


# ------------------------------------------------------------------ no key in local variables or in the object


@pytest.mark.parametrize("where", ["send", "receive"])
def test_a_call_that_is_interrupted_shows_no_key_in_a_local_variable(env, where):
    e = env()

    class Stop(BaseException):
        pass

    def interrupted(*args, connect=None, **kw):
        class Sock:
            def settimeout(self, value): ...
            def close(self): ...
            def sendall(self, data):
                if where == "send":
                    raise Stop
            def recv(self, n):
                raise Stop
        return structured.exchange("http", *args[1:], connect=lambda *a, **k: Sock(), **kw)

    with pytest.raises(Stop) as error:
        e.call(exchanger=interrupted)
    seen, tb = set(), error.value.__traceback__
    while tb:
        code = tb.tb_frame.f_code
        if code.co_filename in (simplekey.__file__, structured.__file__):
            seen.add(code.co_name)
            assert e.key[:12] not in repr(tb.tb_frame.f_locals)
        tb = tb.tb_next
    assert {"__call__", "_send", "exchange"} <= seen


def test_the_exchanger_keeps_neither_the_key_nor_the_question(env):
    e = env()
    exchanger = e.exchanger()
    exchanger(ENDPOINT, "POST", "/v1/messages", structured.serialize_body(question_body()), None)
    kept = repr({k: v for k, v in vars(exchanger).items()}) + "".join(e.logs)
    assert e.key not in kept and "tent" not in kept


# ------------------------------------------------------------------ the seams


@pytest.mark.parametrize("seam", [{"endpoint": "https://127.0.0.1:1"}, {"environ": {}}, {"resolver": print}, {"iface": print}, {"tls_factory": print},
                                  {"exchanger": print}], ids=lambda s: next(iter(s)))
def test_the_saved_key_is_not_used_by_default_with_a_seam_of_the_tests(home, seam):
    with pytest.raises(ValueError):
        SimpleKeyExchanger(LOCAL, **seam)
    SimpleKeyExchanger(LOCAL, key_path=home / "k", **seam)


def test_the_production_values(home):
    exchanger = SimpleKeyExchanger(LOCAL)
    assert exchanger._endpoint == ENDPOINT and exchanger._resolver is addr.default_resolver and exchanger._iface is addr.read_interfaces
    assert exchanger._tls_factory is structured.make_tls_context and exchanger._exchanger is structured.exchange
    assert exchanger.state()[0] == ("unsafe-key" if "CLAUDE_CODE_CHILD_SESSION" in os.environ else "no-key")


def test_a_plain_http_address_is_refused(home):
    with pytest.raises(ValueError, match="https"):
        SimpleKeyExchanger(LOCAL, key_path=home / "k", endpoint="http://127.0.0.1:1")


def test_the_test_key_works_against_another_address(env):
    e = env(key=CASES["test_key"]["prefix"] + random_key())
    other = "https://stand-in.example.test:443"
    e.resolver.table["stand-in.example.test."] = [PUBLIC]
    ex = e.call(endpoint=other)
    assert reason(ex) == "not-a-ccg-request"  # the exchanger's own address is the real one
    exchanger = e.exchanger(endpoint=other)
    ex = exchanger(other, "POST", "/v1/messages", structured.serialize_body(question_body()), None)
    assert ex.close_reason == "upstream-error" and len(e.rows()) == 1 and e.standin.connections == 1  # sent; its certificate has another name


# ------------------------------------------------------------------ through the broker


def broker_over(e, tmp_path):
    eg = hosted_egress(ENDPOINT, paths=["/v1/messages"])
    folder = tmp_path / "broker"
    folder.mkdir()
    return Harness(folder, systems={"shop": load_system(folder, repos=(("a", "hosted"),), eg=eg)}, hosted_exchanger=e.exchanger())


def ask(hh, body):
    grant = hh.open("answer", ["a"])
    return hh.ask(grant["token"], hosted_call(endpoint=ENDPOINT, codebases=["a"], target={"method": "POST", "path": "/v1/messages"}), body)


def test_a_question_through_the_broker_is_answered_recorded_and_audited_without_the_key(env, tmp_path):
    e = env()
    hh = broker_over(e, tmp_path)
    r = ask(hh, question_body())
    assert r["decision"]["rule"] == "R7-HOSTED-SERVICE" and r["closeReason"] == "completed" and r["response"]["status"] == 200
    assert base64.b64decode(r["response"]["bodyB64"]) == messages_reply()
    assert len(e.rows()) == 1 and [c["httpStatus"] for c in hh.records("close")] == [200]
    everything = json.dumps(r) + (hh.audit_dir / "egress.jsonl").read_text() + "".join(hh.logs + e.logs)
    assert e.key not in everything and "tent service" not in everything


def test_a_refusal_through_the_broker_is_a_completed_499(env, tmp_path):
    e = env()
    hh = broker_over(e, tmp_path)
    r = ask(hh, {"model": "claude-haiku-5-5", "max_tokens": 384})
    assert (r["response"]["status"], r["response"]["contentType"], r["closeReason"]) == (499, REFUSAL, "completed")
    assert json.loads(base64.b64decode(r["response"]["bodyB64"]))["simpleKeyReason"] == "not-a-ccg-request"
    assert e.nothing_sent()


def test_a_local_only_codebase_never_reaches_the_exchanger(env, tmp_path):
    e = env()
    eg = hosted_egress(ENDPOINT, paths=["/v1/messages"])
    folder = tmp_path / "broker"
    folder.mkdir()
    hh = Harness(folder, systems={"shop": load_system(folder, repos=(("a", "hosted"), ("b", "local-only")), eg=eg)}, hosted_exchanger=e.exchanger())
    r = ask(hh, question_body())
    assert r["decision"]["decision"] == "deny" and e.nothing_sent() and e.resolver.calls == []
