"""`llmgateway.simplekey.SimpleKeyClient`: what an in-process component calls
(docs/plans/simple-hosted-key.md §3.3, §3.4)."""

import json
import logging
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
from gwstandin import anthropic, anthropic_error, refusal
from simple_key_env import CASES, cases, chain, home, random_key, save_key  # noqa: F401
from simple_key_wire import answer_with, cert, network, provider  # noqa: F401

from llmgateway import simplekey
from llmgateway.engine import AttemptsFailed
from llmgateway.simplekey import REASONS, HostedStopped, SimpleKeyClient
from llmgateway.types import FailureClass as F

# pytest's fixtures are used by their argument names
# ruff: noqa: F811

ASK = [{"role": "user", "content": "What does the tent weigh?"}]
TOOL = {
    "type": "function",
    "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}},
}
BUSY = anthropic_error(529, "overloaded_error", "Overloaded")
WAITS = [2, 8, 30]


class Chat:
    """A client against a stand-in; its waits are written down, not waited."""

    def __init__(self, env, run_id="run-1", sleep=None):
        self.env, self.slept = env, []
        self.client = SimpleKeyClient(
            "model-bench", run_id=run_id, sleep=sleep or self.slept.append, **env.options
        )

    def __call__(self, messages=ASK, **change):
        return self.client.chat(messages, **{"max_tokens": 64, "timeout_s": 5.0, **change})

    def stopped(self, messages=ASK, **change):
        with pytest.raises(HostedStopped) as error:
            self(messages, **change)
        shown = chain(error.value)
        assert self.env.key not in shown and "tent" not in shown
        assert error.value.__cause__ is error.value.__context__ is None
        assert error.value.message and error.value.message in str(error.value)
        return error.value


# --- a reply ---


def test_a_reply_carries_everything_the_component_stores(provider):
    env = provider(anthropic("7 kg", model="claude-haiku-5-5-20261007", stop="max_tokens"))
    reply = Chat(env)()
    assert reply.message == {"role": "assistant", "content": "7 kg"} and reply.tool_calls == ()
    assert (reply.model, reply.stop_reason) == ("claude-haiku-5-5-20261007", "max_tokens")
    assert (reply.usage.input_tokens, reply.usage.output_tokens) == (100, 10)
    assert reply.cost_nanousd == 15000
    assert reply.settings == {"max_tokens": 64, "thinking": {"type": "disabled"}}
    (row,) = env.rows()
    assert (row["component"], row["run_id"], row["model"], row["stop_reason"]) == (
        "model-bench",
        "run-1",
        "claude-haiku-5-5-20261007",
        "max_tokens",
    )


def test_the_exact_request(provider):
    env = provider()
    Chat(env)([{"role": "system", "content": "Be brief."}, *ASK], max_tokens=256)
    assert json.loads(env.sent[0]["body"]) == {
        "model": "claude-haiku-5-5",
        "max_tokens": 256,
        "system": "Be brief.",
        "messages": ASK,
        "thinking": {"type": "disabled"},
    }


def test_tools_go_out_and_tool_calls_come_back(provider):
    blocks = [{"type": "tool_use", "id": "t1", "name": "lookup", "input": {"q": "x"}}]
    env = provider(anthropic(content=blocks, stop="tool_use"))
    reply = Chat(env)(tools=[TOOL])
    assert json.loads(env.sent[0]["body"])["tools"][0]["name"] == "lookup"
    (call,) = reply.tool_calls
    assert call["id"] == "t1" and json.loads(call["function"]["arguments"]) == {"q": "x"}
    assert reply.message["tool_calls"] == [call] and reply.stop_reason == "tool_use"


@pytest.mark.parametrize("name", ["empty", "no input count beside a cached one"])
def test_unknown_usage_reaches_the_component_as_in_the_record(provider, name):
    (usage,) = [c for c in CASES["usage"] if c["name"] == name]
    env = provider(anthropic(usage=usage["reply"]))
    reply = Chat(env)()
    assert reply.usage.input_tokens is reply.usage.output_tokens is reply.cost_nanousd is None
    assert env.rows()[0]["cost_nanousd"] is None and reply.message["content"] == "hi"


def test_a_run_id_is_optional(provider):
    env = provider()
    Chat(env, run_id=None)()
    assert env.rows()[0]["run_id"] is None


def test_a_reply_whose_row_cannot_be_completed_is_returned_and_asked_for_once(provider):
    env = provider(answer_with(anthropic("paid"), before=lambda: env.record.unlink()))
    reply = Chat(env)()
    assert reply.message["content"] == "paid" and len(env.sent) == 1
    assert reply.cost_nanousd == 15000  # its own, although the record has none


def test_a_reply_far_over_the_size_limit_is_paid_for_once(provider):
    env = provider(anthropic("x" * 5000))
    env.options["max_response_bytes"] = 1000
    stopped = Chat(env).stopped()
    assert stopped.reason == "rejected" and "too large" in stopped.message and len(env.sent) == 1


# --- another model than the one asked ---


@pytest.mark.parametrize("case", cases("reported_models"))
def test_a_reply_of_another_model_is_never_used_and_stays_in_the_record(provider, case):
    env = provider(anthropic(model=case["reported"]))
    if case["same_model"]:
        assert Chat(env)().model == case["reported"]
    else:
        stopped = Chat(env).stopped()
        assert stopped.reason == "rejected"
        assert case["recorded"] in stopped.message or "could not be used" in stopped.message
    (row,) = env.rows()
    assert (row["model"], row["input_tokens"]) == (case["recorded"], 100)
    assert (row["cost_nanousd"] is not None) == case["same_model"]


# --- retries ---


def test_a_temporary_failure_is_retried_three_times_with_a_row_for_each_attempt(provider):
    env = provider(BUSY, anthropic_error(429, "rate_limit_error", "slow down"), BUSY, anthropic())
    chat = Chat(env)
    assert chat().message["content"] == "hi"
    assert chat.slept == WAITS
    rows = env.rows()
    assert [r["http_status"] for r in rows] == [529, 429, 529, 200]
    assert len({r["id"] for r in rows}) == 4
    assert [r["cost_nanousd"] for r in rows] == [None, None, None, 15000]


def test_after_the_last_retry_the_call_stops_as_temporary(provider):
    env = provider(BUSY)
    chat = Chat(env)
    stopped = chat.stopped()
    assert stopped.reason == "temporary" and chat.slept == WAITS and len(env.rows()) == 4
    assert "4 attempts" in stopped.message and "Overloaded" in stopped.message


def test_a_retry_that_ends_without_credit_says_so(provider):
    env = provider(BUSY, anthropic_error(402, "billing_error", "Pay."), anthropic())
    chat = Chat(env)
    assert chat.stopped().reason == "no-credit"
    assert chat.slept == [2] and [r["http_status"] for r in env.rows()] == [529, 402]


def test_every_attempt_reads_the_key_again(provider):
    env, second = provider(BUSY, BUSY, anthropic()), random_key()

    def between(seconds):
        save_key(env.home, second)

    Chat(env, sleep=between)()
    sent = [{k.lower(): v for k, v in s["headers"].items()}["x-api-key"] for s in env.sent]
    assert sent == [env.key, second, second]


def test_a_key_removed_between_attempts_or_calls_stops_the_next(provider):
    env = provider(anthropic(), BUSY, anthropic())
    chat = Chat(env, sleep=lambda seconds: env.key_file.unlink())
    chat()
    assert chat.stopped().reason == "key-missing" and len(env.rows()) == 2
    assert chat.stopped().reason == "key-missing" and len(env.sent) == 2
    save_key(env.home, env.key)
    assert chat().message["content"] == "hi"


def test_the_time_limit_is_for_each_attempt_not_for_the_retries(provider):
    def silent(handler):
        time.sleep(3)

    env = provider(silent, silent, anthropic())
    chat = Chat(env)
    started = time.monotonic()
    assert chat(timeout_s=0.3).message["content"] == "hi"
    assert 0.6 <= time.monotonic() - started < 2
    assert chat.slept == [2, 8] and [r["http_status"] for r in env.rows()] == [None, None, 200]


def test_the_waits_are_real_by_default(provider, monkeypatch):
    monkeypatch.setattr(simplekey, "RETRY_WAITS_S", (0.2, 0.2, 0.2))
    env = provider(BUSY, anthropic())
    client = SimpleKeyClient("model-bench", **env.options)
    started = time.monotonic()
    client.chat(ASK, max_tokens=64, timeout_s=5)
    assert time.monotonic() - started >= 0.2


# --- every way to stop ---

NO_CREDIT_400 = anthropic_error(
    400, "invalid_request_error", "Your credit balance is too low to access the Anthropic API."
)
SPEND_CAP = anthropic_error(
    429, "rate_limit_error", "m", details={"error_code": "enforced_spend_limit_reached"}
)


@pytest.mark.parametrize(
    "answer, reason, attempts",
    [
        (anthropic_error(401, "authentication_error", "invalid x-api-key"), "key-rejected", 1),
        (anthropic_error(403, "permission_error", "no"), "key-rejected", 1),
        (anthropic_error(402, "billing_error", "Pay."), "no-credit", 1),
        (NO_CREDIT_400, "no-credit", 1),
        (SPEND_CAP, "no-credit", 1),
        (anthropic_error(429, "rate_limit_error", "slow down"), "temporary", 4),
        (anthropic_error(500, "api_error", "boom"), "temporary", 4),
        (anthropic_error(504, "timeout_error", "late"), "temporary", 4),
        (lambda handler: handler.connection.shutdown(socket.SHUT_RDWR), "temporary", 4),
        (anthropic_error(400, "invalid_request_error", "bad"), "rejected", 1),
        (anthropic_error(404, "not_found_error", "model"), "rejected", 1),
        (anthropic_error(413, "request_too_large", "big"), "rejected", 1),
        (anthropic_error(400, "invalid_request_error", "no models loaded"), "rejected", 1),
        ((302, "text/plain", b""), "rejected", 1),
        (refusal("run_bound_reached"), "rejected", 1),
        (refusal("key_missing"), "rejected", 1),
        ((200, "application/json", b"not json"), "rejected", 1),
        ((200, "application/json", b'{"model": "claude-haiku-5-5"}'), "rejected", 1),
    ],
)
def test_a_failed_call_stops_with_its_reason(provider, answer, reason, attempts):
    env = provider(answer)
    chat = Chat(env)
    assert chat.stopped().reason == reason
    assert len(env.sent) == len(env.rows()) == attempts and chat.slept == WAITS[: attempts - 1]
    assert all(r["cost_nanousd"] is None for r in env.rows())


def test_the_message_names_the_status_and_the_providers_words(provider):
    env = provider(anthropic_error(401, "authentication_error", "invalid x-api-key"))
    message = Chat(env).stopped().message
    assert "rejected the saved key" in message
    assert "HTTP 401, authentication_error: invalid x-api-key" in message


def test_a_call_stopped_before_sending_has_its_reason_and_no_row(provider, network):
    env = provider()

    def reason(**options):
        client = SimpleKeyClient("model-bench", **{**env.options, **options})
        with pytest.raises(HostedStopped) as error:
            client.chat(ASK, max_tokens=64, timeout_s=5.0)
        assert env.key not in chain(error.value)
        assert error.value.__context__ is None
        return error.value.reason

    assert reason(environ={"CLAUDE_CODE_CHILD_SESSION": "1"}) == "key-unsafe"
    env.key_file.chmod(0o604)
    assert reason() == "key-unsafe"
    env.key_file.unlink()
    assert reason() == "key-missing"
    save_key(env.home, CASES["test_key"]["prefix"] + "abc")
    assert reason(endpoint=CASES["endpoint"]) == "test-key"
    save_key(env.home, env.key)
    assert reason(endpoint="http://127.0.0.1:1") == "rejected"
    assert env.rows() == []
    env.record.parent.mkdir(parents=True)
    env.record.symlink_to("/nowhere")
    assert reason() == "not-recorded"
    assert network == [] and env.sent == []


def test_a_request_that_cannot_be_written_as_json_is_stopped_before_sending(provider):
    env = provider()
    stopped = Chat(env).stopped([{"role": "user", "content": "tent \ud83d"}])
    assert stopped.reason == "rejected" and env.connections == 0 and env.rows() == []


def test_the_reasons_are_the_plans_closed_set():
    assert REASONS == {
        "key-missing", "test-key", "key-unsafe", "key-rejected",
        "no-credit", "temporary", "rejected", "not-recorded",
        "run-limit", "month-limit", "limits-not-set", "limits-unreadable",
    }  # fmt: skip
    with pytest.raises(ValueError):
        HostedStopped("another", "m")


WANTED = {
    F.RATE_LIMIT: "temporary",
    F.OUTAGE: "temporary",
    F.TIMEOUT: "temporary",
    F.CONNECTION: "temporary",
    F.OUT_OF_CREDIT: "no-credit",
    F.AUTH: "key-rejected",
    F.PERMISSION: "key-rejected",
    F.MODEL_NOT_LOADED: "rejected",
    F.REJECTED: "rejected",
    F.POLICY_REFUSED: "rejected",
    F.RUN_BOUND: "rejected",
    F.CONFIG: "rejected",
}


@pytest.mark.parametrize("failure", F)
def test_every_failure_class_has_one_reason(provider, monkeypatch, failure):
    def fail(self, request):
        raise AttemptsFailed("c", (failure,), "m", None)

    monkeypatch.setattr("llmgateway.engine.Gateway.call", fail)
    assert Chat(provider()).stopped().reason == WANTED[failure]


# --- wrong use ---


@pytest.mark.parametrize(
    "change",
    [{"max_tokens": 0}, {"max_tokens": True}, {"max_tokens": 1.5}, {"max_tokens": None},
     {"timeout_s": 0}, {"timeout_s": -1}, {"timeout_s": float("nan")},
     {"timeout_s": float("inf")}, {"timeout_s": None}, {"timeout_s": True}],
)  # fmt: skip
def test_impossible_limits_are_a_mistake_of_the_caller(provider, change):
    env = provider()
    with pytest.raises(ValueError):
        Chat(env)(**change)
    assert env.connections == 0


@pytest.mark.parametrize("option", ["endpoint", "tls", "environ"])
def test_the_saved_key_is_not_used_by_default_with_a_seam_of_the_tests(provider, option):
    env = provider()
    with pytest.raises(ValueError, match="key_path"):
        SimpleKeyClient("model-bench", **{option: env.options[option]})
    assert env.connections == 0


@pytest.mark.parametrize("names", [("a b", None), ("", None), ("ok", "a\nb"), ("ok", "")])
def test_component_and_run_id_are_plain_identifiers(names):
    with pytest.raises(ValueError):
        SimpleKeyClient(names[0], run_id=names[1])


# --- what is left behind ---


def test_no_text_of_the_call_or_the_key_is_shown_or_stored(provider, caplog, capfd):
    caplog.set_level(logging.DEBUG)
    env = provider(anthropic("SECRET-REPLY"))
    chat = Chat(env)
    reply = chat([{"role": "system", "content": "SECRET-SYSTEM"}, *ASK])
    shown = repr(reply) + repr(chat.client) + repr(vars(chat.client)) + caplog.text
    shown += "".join(capfd.readouterr())
    stored = b"".join(p.read_bytes() for p in env.record.parent.iterdir())
    for text in (env.key, "SECRET-REPLY", "SECRET-SYSTEM", "tent"):
        assert text not in shown and text.encode() not in stored
    assert "claude-haiku-5-5" in shown and b"claude-haiku-5-5" in stored


def test_the_client_needs_no_configuration_of_the_installation(provider, monkeypatch):
    monkeypatch.setenv("LLMGATEWAY_CONFIG", "/nowhere")
    env = provider()
    Chat(env)()
    found = {p.name for p in env.home.rglob("*") if p.is_file()}
    assert found == {"simple-mode.key", "limits.json", "simple-key.sqlite3"}


CRASH = """
import os, sys
sys.path[:0] = sys.argv[5:]
import private_dir_block
private_dir_block.install_in_child()
import pwd
real = pwd.getpwuid(os.getuid())
entry = pwd.struct_passwd((*real[:5], sys.argv[4], real[6]))
pwd.getpwuid = lambda uid: entry
import ssl
from llmgateway.simplekey import SimpleKeyClient
client = SimpleKeyClient("crash", key_path=sys.argv[1], record_path=sys.argv[2],
    endpoint=sys.argv[3], environ={}, tls=ssl._create_unverified_context())
client.chat([{"role": "user", "content": "x"}], max_tokens=8, timeout_s=30)
"""


def test_a_process_killed_while_it_waits_leaves_an_unknown_row(provider):
    def kill(handler):
        child.kill()
        child.wait()

    env = provider(kill)
    here = Path(__file__).resolve().parent
    child = subprocess.Popen(
        [sys.executable, "-c", CRASH, str(env.key_file), str(env.record), env.standin.url,
         str(env.home), str(here.parent / "src"), str(here)]
    )  # fmt: skip
    assert child.wait(timeout=30) == -9
    (row,) = env.rows()
    assert row["component"] == "crash" and row["http_status"] is row["cost_nanousd"] is None
