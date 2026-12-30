"""`llmgateway.simplekey.SimpleKeyTransport`: the order of its checks, one row per attempt, and
what may go wrong on the wire (docs/plans/simple-hosted-key.md §3.3)."""

import base64
import http.client
import json
import pathlib
import socket
import ssl
import time
import traceback

import pytest
from gwstandin import StandIn, anthropic, anthropic_error
from simple_key_env import (  # noqa: F401
    CASES,
    cases,
    chain,
    home,
    random_key,
    save_key,
    save_limits,
)
from simple_key_wire import answer_with, cert, network, provider, wire_body  # noqa: F401

from llmgateway import simplekey
from llmgateway.failures import Condition
from llmgateway.simplekey import ENDPOINT, SimpleKeyTransport
from llmgateway.transport import TransportFailure, WireRequest
from llmgateway.types import CallFailed

# pytest's fixtures are used by their argument names
# ruff: noqa: F811


def request(endpoint, body=None, **change):
    values = {
        "provider_id": "anthropic",
        "kind": "anthropic",
        "base_url": endpoint,
        "path": "/v1/messages",
        "body": wire_body() if body is None else body,
        "hosted": True,
        "run_id": "run-1",
        "component": "model-bench",
        "timeout_s": 5.0,
        **change,
    }
    return WireRequest(**values)


def exchange(env, body=None, options=None, **change):
    transport = SimpleKeyTransport(**{**env.options, **(options or {})})
    return transport.exchange(request(env.standin.url, body, **change))


def stopped(env, body=None, options=None, **change):
    """The call is stopped with a reason of its own; nothing was sent and there is no row."""
    with pytest.raises(CallFailed) as error:
        exchange(env, body, options, **change)
    assert env.connections == 0 and env.rows() == []
    assert env.key not in chain(error.value) and "tent" not in chain(error.value)
    return error.value.code


def failed(env, **change):
    with pytest.raises(TransportFailure) as error:
        exchange(env, **change)
    assert env.key not in chain(error.value) and "tent" not in chain(error.value)
    return error.value.condition


# --- a call ---


def test_the_request_goes_out_as_given_with_only_the_key_and_version_added(provider):
    env = provider()
    reply = exchange(env, headers={"x-extra": "1"})
    assert reply.status == 200 and json.loads(reply.body)["content"][0]["text"] == "hi"
    (sent,) = env.sent
    assert (sent["path"], sent["body"]) == ("/v1/messages", wire_body())
    headers = {k.lower(): v for k, v in sent["headers"].items()}
    assert headers.pop("x-api-key") == env.key
    assert headers.pop("anthropic-version") == "2023-06-01"
    assert headers.pop("content-type") == "application/json"
    assert set(headers) == {"host", "accept-encoding", "content-length"}


def test_the_row_is_there_before_the_request_arrives_and_completed_after(provider):
    during = []
    env = provider(answer_with(anthropic(), before=lambda: during.extend(env.rows())))
    exchange(env)
    (begun,), (done,) = during, env.rows()
    assert begun["http_status"] is begun["input_tokens"] is begun["cost_nanousd"] is None
    assert (begun["component"], begun["run_id"]) == ("model-bench", "run-1")
    assert begun["id"] == done["id"] and done["http_status"] == 200
    assert (done["input_tokens"], done["output_tokens"], done["cost_nanousd"]) == (100, 10, 15000)


@pytest.mark.parametrize("case", cases("settings"))
def test_the_settings_of_the_row_are_picked_from_the_body(provider, case):
    env, messages = provider(), json.loads(wire_body())["messages"]
    body = json.dumps({"model": CASES["model"], "messages": messages, **case["body"]}).encode()
    if case["recorded"] is None:
        assert stopped(env, body) == "not-recorded"
        return
    exchange(env, body)
    assert [r["settings"] for r in env.rows()] == [case["recorded"]]


@pytest.mark.parametrize("case", [pytest.param(c, id=c["name"]) for c in CASES["rows"]["cases"]])
def test_the_row_at_each_stage(provider, case):
    asked, answer, before = CASES["rows"]["asked"], case["answer"], time.time()
    if answer is None:
        reply = drop
    else:
        text = answer["text"] if "text" in answer else json.dumps(answer["body"])
        reply = (answer["status"], "application/json", text.encode())
    env, begun = provider(answer_with(anthropic()), reply), []
    if answer is not None:
        env.standin.replies[1] = answer_with(reply, before=lambda: begun.extend(env.rows()))
    exchange(env, component="other")
    names = {"component": asked["component"], "run_id": asked["run_id"]}
    body = wire_body(max_tokens=asked["max_tokens"], thinking=asked["thinking"])
    try:
        exchange(env, body, **names)
    except (TransportFailure, CallFailed):
        pass
    other, row = env.rows()
    assert other["component"] == "other" and other["cost_nanousd"] == 15000
    if answer is not None:
        assert begun == [
            other,
            {
                **CASES["rows"]["cases"][0]["row"],
                "id": row["id"],
                "ts": row["ts"],
                "bound_nanousd": row["bound_nanousd"],
            },
        ]
    assert len({other["id"], row.pop("id")}) == 2
    assert before <= other["ts"] <= row.pop("ts") <= time.time()
    bound = (len(body) + 1024) * 100 + asked["max_tokens"] * 500
    assert row.pop("bound_nanousd") == bound
    assert row == case["row"]


@pytest.mark.parametrize("usage", [c.values[0] for c in cases("usage")], ids=lambda c: c["name"])
def test_usage_that_is_missing_or_malformed_is_recorded_as_unknown(provider, usage):
    reply = json.loads(anthropic()[2])
    del reply["usage"]
    if "reply" in usage:
        reply["usage"] = usage["reply"]
    env = provider((200, "application/json", json.dumps(reply).encode()))
    assert exchange(env).status == 200
    (row,) = env.rows()
    for name in ("input_tokens", "output_tokens", "cost_nanousd"):
        assert row[name] == usage[name]
    assert row["http_status"] == 200


# --- refused before a connection, with no row ---


@pytest.mark.parametrize(
    "change",
    [
        {"base_url": "https://api.anthropic.com.evil.example:443"},
        {"base_url": ENDPOINT + "/"},
        {"path": "/v1/messages/batches"},
        {"path": "/v1/messages?beta=true"},
        {"method": "GET"},
        {"hosted": False},
        {"body": wire_body(model="claude-opus-5-6")},
        {"body": wire_body(model="claude-haiku-5-5-20261007")},
        {"body": wire_body(model=None)},
        {"body": b"not json"},
        {"body": b"[]"},
        {"body": b""},
    ],
)
def test_only_the_one_model_at_the_one_address_is_sent(provider, change):
    env = provider()
    assert stopped(env, **change) == "rejected"


def test_a_plain_http_address_is_refused(provider):
    env = provider()
    address = env.standin.url.replace("https:", "http:")
    assert stopped(env, options={"endpoint": address}, base_url=address) == "rejected"


@pytest.mark.parametrize(
    "change", [{"max_tokens": "tent"}, {"thinking": {"type": "enabled"}}, {"thinking": None}]
)
def test_settings_that_cannot_be_recorded_are_not_sent(provider, change):
    assert stopped(provider(), wire_body(**change)) == "not-recorded"


def test_without_a_usable_key_nothing_is_sent(provider):
    env = provider()
    env.key_file.chmod(0o640)
    assert stopped(env) == "key-unsafe"
    env.key_file.unlink()
    assert stopped(env) == "key-missing"


def test_in_an_agent_session_nothing_is_sent(provider, monkeypatch):
    env = provider()
    assert stopped(env, options={"environ": {"CLAUDE_CODE_CHILD_SESSION": "1"}}) == "key-unsafe"
    monkeypatch.setenv("CLAUDE_CODE_CHILD_SESSION", "1")
    assert stopped(env, options={"environ": None}) == "key-unsafe"


def test_a_client_made_for_an_agents_run_sends_in_an_agent_session(provider, monkeypatch):
    env = provider()
    monkeypatch.setenv("CLAUDE_CODE_CHILD_SESSION", "1")
    assert exchange(env, options={"environ": None, "agent_may_run": True}).status == 200
    assert env.connections == 1 and len(env.rows()) == 1


@pytest.mark.parametrize("case", CASES["test_key"]["cases"])
def test_the_test_key_never_goes_to_the_real_address(home, network, case):
    save_limits(home)
    path = save_key(home, case["key"])
    transport = SimpleKeyTransport(key_path=path, endpoint=case["endpoint"], environ={})
    record = home / CASES["paths"]["record"]
    if case["allowed"]:
        with pytest.raises(TransportFailure):
            transport.exchange(request(case["endpoint"]))
        assert network and record.exists()
        return
    with pytest.raises(CallFailed, match="only the test key is saved") as error:
        transport.exchange(request(case["endpoint"]))
    assert error.value.code == "test-key" and network == [] and not record.exists()


def test_another_spelling_of_the_real_address_does_not_let_the_test_key_through(home, network):
    path = save_key(home, CASES["test_key"]["prefix"] + "x")
    for endpoint in ("https://api.anthropic.com", "https://API.Anthropic.com:443"):
        transport = SimpleKeyTransport(key_path=path, endpoint=endpoint, environ={})
        with pytest.raises(CallFailed) as error:
            transport.exchange(request(endpoint))
        assert error.value.code == "test-key" and network == []


def test_the_defaults_are_the_real_address_and_a_verifying_context(home, network, monkeypatch):
    save_limits(home)
    key, made = random_key(), []
    save_key(home, key)
    monkeypatch.delenv("CLAUDE_CODE_CHILD_SESSION", raising=False)
    log = home / "keylog"
    monkeypatch.setenv("SSLKEYLOGFILE", str(log))
    real = simplekey._tls
    monkeypatch.setattr(simplekey, "_tls", lambda: made.append(real()) or made[0])
    with pytest.raises(TransportFailure):
        SimpleKeyTransport().exchange(request(ENDPOINT))
    assert [args[0] for args in network] == [("api.anthropic.com", 443)]
    (context,) = made
    assert context.verify_mode is ssl.CERT_REQUIRED and context.check_hostname
    assert context.minimum_version is ssl.TLSVersion.TLSv1_2
    assert context.keylog_filename is None and not log.exists()


@pytest.mark.parametrize("option", ["endpoint", "tls", "environ"])
def test_the_saved_key_is_not_used_by_default_with_a_seam_of_the_tests(provider, option):
    env = provider()
    with pytest.raises(ValueError, match="key_path"):
        SimpleKeyTransport(**{option: env.options[option]})
    SimpleKeyTransport(**{option: env.options[option]}, key_path=env.key_file)


def test_the_real_values_given_without_a_key_path_are_not_a_seam(home):
    SimpleKeyTransport(endpoint=ENDPOINT, tls=None, environ=None, record_path=home / "r")


# --- the record cannot be written ---


def test_a_call_that_cannot_be_recorded_is_not_sent(provider):
    env = provider()
    env.record.parent.mkdir(parents=True)
    env.record.symlink_to(env.home / "elsewhere")
    with pytest.raises(CallFailed, match="not sent") as error:
        exchange(env)
    assert error.value.code == "not-recorded" and env.connections == 0
    assert not (env.home / "elsewhere").exists()


def test_a_paid_reply_is_returned_when_its_row_cannot_be_completed(provider):
    env = provider(answer_with(anthropic("paid"), before=lambda: env.record.unlink()))
    assert b"paid" in exchange(env).body
    assert len(env.sent) == 1 and not env.record.exists()


def test_a_folder_that_became_unreadable_does_not_cost_the_paid_reply(provider, monkeypatch):
    """Python 3.12 raises this from `Path.is_symlink`; later versions answer False."""

    def denied(self):
        raise PermissionError(13, "Permission denied")

    def deny():
        monkeypatch.setattr(pathlib.Path, "is_symlink", denied)

    env = provider(answer_with(anthropic("paid"), before=deny))
    assert b"paid" in exchange(env).body and len(env.sent) == 1
    with pytest.raises(CallFailed) as error:
        exchange(env)
    assert error.value.code == "not-recorded" and len(env.sent) == 1


# --- the wire ---


def unknown_row(env):
    (row,) = env.rows()
    return row["http_status"] is row["cost_nanousd"] is row["input_tokens"] is None


def test_a_refused_connection_is_a_connection_failure_with_an_unknown_row(provider):
    env = provider()
    env.standin.close()
    assert failed(env) is Condition.CONNECTION_REFUSED_OR_RESET and unknown_row(env)
    provider()


def drop(handler):
    handler.connection.shutdown(socket.SHUT_RDWR)


def nonsense(handler):
    handler.wfile.write(b"tent \xff\x00 " + handler.headers["x-api-key"].encode() + b"\r\n\r\n")


def cut_short(handler):
    body = anthropic()[2]
    handler.send_response(200)
    handler.send_header("Content-Length", str(len(body) + 1))
    handler.end_headers()
    handler.wfile.write(body)
    handler.close_connection = True


@pytest.mark.parametrize("reply", [drop, nonsense, cut_short])
def test_a_broken_reply_is_a_connection_failure_with_an_unknown_row(provider, reply):
    env = provider(reply)
    assert failed(env) is Condition.CONNECTION_REFUSED_OR_RESET
    assert len(env.sent) == 1 and unknown_row(env)


def silent(handler):
    time.sleep(2)


def drip_headers(handler):
    handler.send_response(200)
    handler.flush_headers()
    for n in range(20):
        handler.wfile.write(f"x-{n}: 1\r\n".encode())
        time.sleep(0.1)


def drip_body(handler):
    handler.send_response(200)
    handler.send_header("Content-Length", "20")
    handler.end_headers()
    for _ in range(20):
        handler.wfile.write(b" ")
        time.sleep(0.1)


def drip_body_without_a_length(handler):
    handler.send_response(200)
    handler.end_headers()
    for _ in range(20):
        handler.wfile.write(b" ")
        time.sleep(0.1)


@pytest.mark.parametrize("reply", [silent, drip_headers, drip_body, drip_body_without_a_length])
def test_the_time_limit_covers_the_whole_attempt_however_slowly_it_answers(provider, reply):
    env = provider(reply)
    started = time.monotonic()
    assert failed(env, timeout_s=0.5) is Condition.SOCKET_TIMEOUT
    assert 0.4 < time.monotonic() - started < 1.5 and unknown_row(env)


def test_the_time_limit_includes_the_time_the_connection_took(provider, monkeypatch):
    real = socket.create_connection

    def slow(*args, **kw):
        time.sleep(0.5)
        return real(*args, **kw)

    monkeypatch.setattr(socket, "create_connection", slow)
    env = provider(silent)
    started = time.monotonic()
    assert failed(env, timeout_s=0.8) is Condition.SOCKET_TIMEOUT
    assert time.monotonic() - started < 1.15 and len(env.sent) == 1


def test_the_cut_off_does_not_first_drop_the_encryption(provider, monkeypatch):
    dropped = []
    monkeypatch.setattr(ssl.SSLSocket, "shutdown", lambda *args: dropped.append(args))
    assert failed(provider(silent), timeout_s=0.3) is Condition.SOCKET_TIMEOUT
    assert dropped == []


def test_a_redirect_is_not_followed(provider, cert):
    other = StandIn(anthropic(), tls=cert)

    def redirect(handler):
        handler.send_response(307)
        handler.send_header("Location", other.url + "/v1/messages")
        handler.send_header("Content-Length", "0")
        handler.end_headers()

    env = provider(redirect)
    try:
        assert exchange(env).status == 307 and other.connections == 0
    finally:
        other.close()
    (row,) = env.rows()
    assert row["http_status"] == 307 and row["cost_nanousd"] is None


def test_a_proxy_of_the_environment_is_not_used(provider, monkeypatch):
    for name in ("HTTPS_PROXY", "https_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:1")
    assert exchange(provider()).status == 200


def test_an_address_whose_certificate_is_not_trusted_never_sees_the_key(provider):
    env = provider()
    assert failed_with_default_trust(env) is Condition.CONNECTION_REFUSED_OR_RESET
    assert env.connections == 1 and env.sent == [] and unknown_row(env)


def test_an_address_whose_certificate_the_system_trusts_is_used(provider, cert, monkeypatch):
    monkeypatch.setenv("SSL_CERT_FILE", str(cert[0]))
    assert exchange(provider(), options={"tls": None}).status == 200


def failed_with_default_trust(env):
    with pytest.raises(TransportFailure) as error:
        exchange(env, options={"tls": None})
    return error.value.condition


@pytest.mark.parametrize("over", [1, 2, 50])
def test_a_reply_over_the_size_limit_is_dropped_and_not_asked_for_again(provider, over):
    size = len(anthropic()[2])
    assert exchange(provider(), options={"max_response_bytes": size}).status == 200
    env = provider()
    with pytest.raises(CallFailed, match="too large") as error:
        exchange(env, options={"max_response_bytes": size - over})
    assert error.value.code == "rejected"
    row = env.rows()[-1]
    assert row["http_status"] == 200 and row["cost_nanousd"] is None


@pytest.mark.parametrize("body", [b"", b"<html>", b"[]", b"null", b"[" * 200_000, b"\xff{}"])
def test_a_success_that_is_not_a_json_object_is_stopped_and_its_cost_unknown(provider, body):
    env = provider((200, "application/json", body))
    with pytest.raises(CallFailed, match="could not be read") as error:
        exchange(env)
    (row,) = env.rows()
    assert error.value.code == "rejected"
    assert row["http_status"] == 200 and row["cost_nanousd"] is None


# --- what the provider says when it refuses ---


def error_after(env, body=None):
    transport = SimpleKeyTransport(**env.options)
    reply = transport.exchange(request(env.standin.url, body))
    return reply, transport.last_error


def test_a_refusal_keeps_its_type_and_message_and_its_row_has_no_usage(provider):
    env = provider(anthropic_error(400, "invalid_request_error", "max_tokens: too large"))
    reply, said = error_after(env)
    assert reply.status == 400
    assert said == "HTTP 400, invalid_request_error: max_tokens: too large"
    (row,) = env.rows()
    assert row["http_status"] == 400
    assert row["input_tokens"] is row["cost_nanousd"] is row["stop_reason"] is None


def test_the_kept_error_is_the_last_exchanges_own(provider):
    env = provider(anthropic_error(529, "overloaded_error", "busy"), anthropic())
    transport = SimpleKeyTransport(**env.options)
    transport.exchange(request(env.standin.url))
    assert "busy" in transport.last_error
    transport.exchange(request(env.standin.url))
    assert transport.last_error is None


def test_an_error_is_cut_at_300_characters_and_stays_on_one_line(provider):
    env = provider(anthropic_error(400, "invalid_request_error", "a\n\x1b[31m" + "b" * 900))
    _, said = error_after(env)
    assert len(said) == 300 and said.isprintable()


def test_the_key_is_removed_from_an_error_before_it_is_cut(provider):
    env = provider()
    encoded = base64.b64encode(env.key.encode()).decode()
    # After 270 other characters a cut made first would leave a part of the key.
    for before, text in (("", env.key), ("", encoded), ("z" * 270, env.key)):
        env.standin.replies[:] = [anthropic_error(401, None, before + text)]
        reply, said = error_after(env)
        assert "[redacted]" in said
        assert text[:8] not in said and text[:8].encode() not in reply.body


def test_a_key_that_the_error_spells_with_json_escapes_is_removed_too(provider):
    env = provider()
    escaped = "".join(f"\\u{ord(c):04x}" for c in env.key)
    body = '{"error": {"type": "authentication_error", "message": "bad ' + escaped + '"}}'
    env.standin.replies[:] = [(401, "application/json", body.encode())]
    assert error_after(env)[1] == "HTTP 401, authentication_error: bad [redacted]"


@pytest.mark.parametrize("type_", [None, 5, "a private text", "A" * 70])
def test_an_error_type_that_is_not_a_plain_word_is_left_out(provider, type_):
    _, said = error_after(provider(anthropic_error(400, type_, "no")))
    assert said == "HTTP 400: no"


def test_a_long_error_is_compared_with_a_long_request_in_a_moment():
    said, asked = "ab " * 300_000, "cd " * 300_000
    started = time.monotonic()
    data = anthropic_error(400, "invalid_request_error", said)[2]
    shown = simplekey._error_text(400, data, {"messages": [{"content": asked}]}, "k" * 40)
    assert time.monotonic() - started < 2 and "error: ab ab" in shown


PROMPTS = {
    "a long text": "The customer Ana asks what the red tent weighs, please answer.",
    "a short one": "Ana's tent",
}


@pytest.mark.parametrize("where", ["messages", "system", "blocks"])
@pytest.mark.parametrize("prompt", PROMPTS.values(), ids=PROMPTS)
def test_an_error_that_quotes_the_request_is_not_shown(provider, where, prompt):
    quoted = prompt[10:40] if len(prompt) > 16 else prompt
    env = provider(anthropic_error(400, "invalid_request_error", f"cannot read '{quoted}'"))
    change = {
        "messages": {"messages": [{"role": "user", "content": prompt}]},
        "system": {"system": prompt},
        "blocks": {"messages": [{"role": "user", "content": [{"type": "text", "text": prompt}]}]},
    }[where]
    _, said = error_after(env, wire_body(**change))
    assert said.startswith("HTTP 400, invalid_request_error") and quoted[:12] not in said


TENT = "The customer Ana Souza asks what the red tent weighs."


def said_after(message, type_="invalid_request_error", **change):
    """What is shown of an error with this message, after a request with these fields."""
    data = anthropic_error(400, type_, message)[2]
    body = {"messages": [{"role": "user", "content": "hello there"}], **change}
    return simplekey._error_text(400, data, body, "k" * 40)


def called_with(arguments):
    use = {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": arguments}
    return {"messages": [{"role": "assistant", "content": [use]}]}


def tool(**change):
    schema = {"type": "object", "properties": {"name": {"type": "string", "description": TENT}}}
    return {
        "tools": [{"name": "lookup", "description": "Look up.", "input_schema": schema} | change]
    }


@pytest.mark.parametrize(
    "change",
    [
        called_with({"name": TENT}),
        called_with({"type": TENT}),
        called_with({"id": {"role": [TENT]}}),
        tool(),
        tool(input_schema={"type": "object"}, description=TENT),
        tool(input_schema={"type": "object", "properties": {"q": {"enum": [TENT]}}}),
        tool(input_schema={"type": "object", "default": {"name": TENT}}),
        tool(input_schema={"type": "object", "properties": {"type": {"description": TENT}}}),
        {"messages": [{"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t", "content": [{"type": "text", "text": TENT}]}
        ]}]},
    ],
)  # fmt: skip
def test_text_anywhere_in_the_request_is_not_shown(change):
    assert "Souza" not in said_after(f"cannot use {TENT!r}", **change)


@pytest.mark.parametrize(
    "said, text",
    [
        ("Your credit balance is too low", "credit"),
        ("messages: text content blocks must be non-empty", "text"),
        ("max_tokens: 1024 is too many", "1024"),
        ("Input should be 'user' or 'assistant'", "use"),
    ],
)
def test_a_prompt_of_one_word_hides_no_error_that_merely_has_the_word(said, text):
    assert said in said_after(said, system=text)


@pytest.mark.parametrize("mark", ["'", '"', "`"])
@pytest.mark.parametrize("text", ["Ana", "Souza-Lima", "11987654321"])
def test_a_short_text_in_quotation_marks_is_a_quote(mark, text):
    assert text not in said_after(f"cannot use {mark}{text}{mark} here", system=text)


def test_a_short_text_of_several_words_is_a_quote_without_quotation_marks_too():
    assert "Souza" not in said_after("cannot use Ana Souza here", system="Ana Souza")


@pytest.mark.parametrize(
    "said",
    [
        "tools.0: Input tag 'object' does not match",
        "`tool_use` ids were found without `tool_result` blocks: toolu_1",
        "tools.0: the name 'lookup' is taken",
    ],
)
def test_the_names_of_the_format_are_not_text_of_the_request(said):
    body = {**called_with({"q": "x"}), **tool(input_schema={"type": ["object", "null"]})}
    assert said in said_after(said, **body)


def test_sixteen_characters_in_a_row_are_a_quote_of_a_longer_text():
    assert TENT[4:20] not in said_after(f"at:{TENT[4:20]}", system=TENT)
    assert TENT[4:19] in said_after(f"at:{TENT[4:19]}!", system=TENT)


def test_a_quote_is_recognised_as_long_as_any_of_it_would_be_shown():
    for before in range(240, 300):  # without a type the message has the most room
        shown = said_after("-" * before + TENT, type_=None, system=TENT)
        assert "The" not in shown, before


def test_an_error_that_only_shares_words_with_the_request_is_shown(provider):
    env = provider(anthropic_error(400, "invalid_request_error", "role: must be user, not tool"))
    body = wire_body(messages=[{"role": "user", "content": "Which tool must a user have?"}])
    assert "must be user, not tool" in error_after(env, body)[1]


@pytest.mark.parametrize("body", [b"<html>no models loaded</html>", b"[" * 200_000, b"{}", b""])
def test_an_unreadable_error_is_named_by_its_status(provider, body):
    reply, said = error_after(provider((502, "text/html", body)))
    assert (reply.status, reply.body, said) == (502, b"{}" if body == b"{}" else b"", "HTTP 502")


# --- what the objects show ---


def test_the_debug_switch_of_the_http_library_does_not_print_the_call(provider, monkeypatch, capfd):
    monkeypatch.setattr(http.client.HTTPConnection, "debuglevel", 1)
    env = provider()
    assert exchange(env).status == 200
    out = "".join(capfd.readouterr())
    assert env.key not in out and "tent" not in out and out == ""


def locals_of(error):
    """The local variables of every frame, as a tool that prints them shows them; some first cut a
    long text."""
    found, shown = error.__traceback__, []
    assert error.__context__ is None
    while found is not None:
        for name, value in found.tb_frame.f_locals.items():
            if found.tb_frame.f_code.co_filename != __file__:
                shown.append(f"{name} = {value!r}")
                if isinstance(value, (str, bytes)):
                    shown.append(f"{name} = {value[:30]!r}")
        found = found.tb_next
    return "\n".join(shown)


@pytest.mark.parametrize("where", ["getresponse", "send"])
def test_a_call_that_is_interrupted_leaves_no_key_in_the_local_variables(
    provider, monkeypatch, where
):
    """`send` runs while the library itself holds the headers as bytes."""

    def interrupt(self, *args):
        raise KeyboardInterrupt

    monkeypatch.setattr(http.client.HTTPSConnection, where, interrupt)
    env = provider()
    with pytest.raises(KeyboardInterrupt) as error:
        exchange(env)
    shown = locals_of(error.value)
    assert "headers = " in shown and env.key[:20] not in shown
    assert env.key not in "".join(traceback.format_exception(error.value))


def test_nothing_the_transport_keeps_holds_the_key_or_the_request(provider):
    env = provider(anthropic_error(400, "invalid_request_error", "no"))
    transport = SimpleKeyTransport(**env.options)
    transport.exchange(request(env.standin.url))
    shown = repr(transport) + repr(vars(transport))
    assert env.key not in shown and "tent" not in shown
