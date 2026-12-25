"""The Anthropic adapter's `wire_profile = "haiku-5-5"` (docs/plans/simple-hosted-key.md §3.3), and
the proof that a provider without the key is untouched.

`anthropic_no_profile_vectors.json` was written by the adapter of commit aa323525, before the
profile existed. Never regenerate it with later code: that would compare the code with itself.
"""

import json
from pathlib import Path

import pytest
from provider_env import SCHEMA_RF, Env, json_reply

from llmgateway.providers import REGISTRY
from llmgateway.providers.base import BuildContext
from llmgateway.types import CallFailed, Request
from llmgateway.types import FailureClass as F

P = REGISTRY.get("anthropic")
MODEL = "claude-pinned-1"
OFF = {"key_ref": "k1", "pinned_models": [MODEL]}
ON = {**OFF, "wire_profile": "haiku-5-5"}
USER = {"role": "user", "content": "hello"}
AGAIN = {"role": "user", "content": "again"}


def ctx(messages=(USER,), config=ON, settings=None, tools=None, **kw):
    settings = {"max_tokens": 64} if settings is None else settings
    return BuildContext("p", config, MODEL, tuple(messages), settings, tools=tools, **kw)


def body(*args, **kw):
    return json.loads(P.build(ctx(*args, **kw)).body)


def sent(*messages):
    return body(messages)["messages"]


def refused(*messages, tools=None):
    with pytest.raises(CallFailed) as exc:
        P.build(ctx(messages, tools=tools))
    assert exc.value.failure_class is F.REJECTED and str(exc.value).startswith("provider 'p': ")
    return str(exc.value)


# --- without the key: exactly the adapter of aa323525 ---

VECTORS = json.loads((Path(__file__).parent / "anthropic_no_profile_vectors.json").read_text())


def rows(section, count):
    assert len(VECTORS[section]) == count
    return [pytest.param(r, id=r["name"]) for r in VECTORS[section]]


@pytest.mark.parametrize("row", rows("build", 20))
def test_without_the_key_every_body_is_byte_identical_to_before(row):
    req = row["request"]
    c = BuildContext(
        "p",
        OFF,
        req["model"],
        tuple(req["messages"]),
        req["settings"],
        frozenset(req.get("optional", ())),
        tuple(req["tools"]) if "tools" in req else None,
        req.get("response_format"),
    )
    if "refused" in row:
        with pytest.raises(CallFailed) as exc:
            P.build(c)
        assert [exc.value.failure_class.value, str(exc.value)] == row["refused"]
    else:
        built = P.build(c)
        assert built.body == row["body"].encode()
        assert (built.path, built.headers) == (row["path"], row["headers"])


@pytest.mark.parametrize("row", rows("parse", 6))
def test_without_the_key_every_reply_reads_as_before(row):
    got = P.parse(json.dumps(row["reply"]).encode(), ctx(config=OFF))
    assert got.message == row["message"] and got.detail == row["detail"]
    assert [got.usage.input_tokens, got.usage.output_tokens] == row["usage"]


@pytest.mark.parametrize("row", rows("classify", 8))
def test_without_the_key_every_failure_class_is_as_before(row):
    got = P.classify(row["status"], "application/json", row["body"].encode(), OFF)
    assert got.value == row["class"]


def test_without_the_key_what_cannot_be_written_as_json_fails_or_passes_as_before():
    """The adapter of aa323525 did `json.dumps(...).encode("utf-8")` and nothing about it."""
    with pytest.raises(UnicodeEncodeError):
        P.build(ctx([{"role": "user", "content": "tent \ud83d"}], config=OFF))
    settings = {"max_tokens": 9, "temperature": float("inf")}
    assert b'"temperature":Infinity' in P.build(ctx(config=OFF, settings=settings)).body


# --- settings ---


def test_the_minimal_body_only_gains_disabled_thinking():
    assert P.build(ctx()).body == (
        b'{"model":"claude-pinned-1","max_tokens":64,'
        b'"messages":[{"role":"user","content":"hello"}],"thinking":{"type":"disabled"}}'
    )


@pytest.mark.parametrize("name", ["temperature", "top_p", "top_k"])
def test_each_sampler_setting_is_left_out(name):
    assert body(settings={"max_tokens": 64, name: 0}) == body()


def test_other_settings_and_the_reply_schema_still_reach_the_wire():
    got = body(settings={"max_tokens": 9, "stop": "x"}, response_format=SCHEMA_RF)
    assert got["max_tokens"] == 9 and got["stop_sequences"] == ["x"]
    assert got["output_config"]["format"]["schema"] == SCHEMA_RF["json_schema"]["schema"]


def test_an_unsupported_setting_still_fails_and_max_tokens_is_still_required():
    for settings, named in (({"max_tokens": 9, "seed": 1}, "seed"), ({}, "max_tokens")):
        with pytest.raises(CallFailed, match=named) as exc:
            P.build(ctx(settings=settings))
        assert exc.value.failure_class is F.CONFIG


@pytest.mark.parametrize("value", ["haiku-5-6", "", True, ["haiku-5-5"]])
def test_a_config_built_in_code_with_an_unknown_profile_is_refused(value):
    """`SimpleKeyClient` builds its configuration in code, past `ConfigSource`'s check."""
    with pytest.raises(CallFailed, match="wire_profile") as exc:
        P.build(ctx(config={**OFF, "wire_profile": value}))
    assert exc.value.failure_class is F.CONFIG


# --- tool definitions ---

PARAMS = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
TOOL = {
    "type": "function",
    "function": {"name": "lookup_product_fact", "description": "Look up.", "parameters": PARAMS},
}


def test_tool_definitions_map_to_name_description_input_schema_in_order():
    second = {"type": "function", "function": {"name": "view_cart"}}
    assert body(tools=(TOOL, second))["tools"] == [
        {"name": "lookup_product_fact", "description": "Look up.", "input_schema": PARAMS},
        {"name": "view_cart", "input_schema": {"type": "object"}},
    ]


def test_no_tools_and_an_empty_list_send_no_tools_field():
    assert "tools" not in body() and "tools" not in body(tools=())


@pytest.mark.parametrize(
    "tool",
    [
        {"type": "function"},
        {"type": "retrieval", "function": {"name": "f"}},
        {"type": "function", "function": {"description": "no name"}},
        {"type": "function", "function": {"name": ""}},
        {"type": "function", "function": {"name": "f", "parameters": "{}"}},
        {"type": "function", "function": {"name": "f", "strict": True}},
        "f",
    ],
)
def test_a_tool_definition_that_cannot_be_mapped_is_refused_not_trimmed(tool):
    assert "tool definition 1" in refused(USER, tools=(TOOL, tool))


def test_the_neutral_request_cannot_carry_a_tool_choice():
    with pytest.raises(ValueError, match="tool_choice"):
        Request.from_dict({"call_site": "c", "messages": [USER], "tool_choice": "auto"})
    with pytest.raises(ValueError, match="tool_choice"):
        Request("c", (USER,), settings={"tool_choice": "auto"})


# --- the conversation: shapes model-bench replays (`modelbench/convo.py:_iteration_exchange`) ---


def call(id_, name="lookup_product_fact", arguments='{"name": "Tent"}'):
    return {"id": id_, "type": "function", "function": {"name": name, "arguments": arguments}}


def use(id_, name="lookup_product_fact", input_=None):
    input_ = {"name": "Tent"} if input_ is None else input_
    return {"type": "tool_use", "id": id_, "name": name, "input": input_}


def asks(*calls, content=None):
    return {"role": "assistant", "content": content, "tool_calls": list(calls)}


def result(id_, content):
    return {
        "role": "tool",
        "tool_call_id": id_,
        "name": "lookup_product_fact",
        "content": content,
    }


def test_parallel_calls_and_their_results_keep_order_and_ids_in_one_user_message():
    got = sent(
        USER,
        asks(call("toolu_b"), call("toolu_a", "view_cart", "{}")),
        result("toolu_b", '{"price": 10}'),
        result("toolu_a", "[]"),
    )
    assert got == [
        USER,
        {"role": "assistant", "content": [use("toolu_b"), use("toolu_a", "view_cart", {})]},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_b", "content": '{"price": 10}'},
                {"type": "tool_result", "tool_use_id": "toolu_a", "content": "[]"},
            ],
        },
    ]


def test_results_of_two_successive_steps_stay_in_two_messages():
    got = sent(USER, asks(call("a")), result("a", "1"), asks(call("b")), result("b", "2"))
    assert [m["role"] for m in got] == ["user", "assistant", "user", "assistant", "user"]
    assert [b["tool_use_id"] for m in got[2::2] for b in m["content"]] == ["a", "b"]


def test_a_user_text_after_tool_results_is_the_next_message_unchanged():
    """A turn that hit the iteration cap ends on tool results. The API joins consecutive user
    messages (https://platform.claude.com/docs/en/api/messages/create), so results come first."""
    got = sent(USER, asks(call("a")), result("a", "1"), AGAIN)
    assert got[2]["content"] == [{"type": "tool_result", "tool_use_id": "a", "content": "1"}]
    assert got[3:] == [AGAIN]


def test_assistant_text_comes_before_its_tool_calls():
    got = sent(USER, asks(call("a"), content="Let me look."), result("a", "1"))
    assert got[1]["content"] == [{"type": "text", "text": "Let me look."}, use("a")]


def test_assistant_content_blocks_are_kept_before_the_tool_calls():
    block = {"type": "text", "text": "t"}
    assert sent(USER, asks(call("a"), content=[block]))[1]["content"] == [block, use("a")]


@pytest.mark.parametrize("empty", ["", None, " \n", []])
def test_a_tool_call_without_text_sends_no_text_block(empty):
    assert sent(USER, asks(call("a"), content=empty))[1]["content"] == [use("a")]


@pytest.mark.parametrize("empty", ["", None, " \n", []])
@pytest.mark.parametrize("extra", [{}, {"tool_calls": []}, {"tool_calls": None}])
def test_an_assistant_message_with_neither_text_nor_calls_is_left_out(empty, extra):
    assert sent(USER, {"role": "assistant", "content": empty, **extra}, AGAIN) == [USER, AGAIN]


def test_a_reply_without_tool_calls_is_sent_as_it_is():
    reply = {"role": "assistant", "content": "Yes."}
    assert sent(USER, reply, AGAIN) == [USER, reply, AGAIN]
    assert sent(USER, {**reply, "tool_calls": []}, AGAIN) == [USER, reply, AGAIN]


def test_system_messages_still_move_to_the_top_level_field():
    got = body([{"role": "system", "content": "be terse"}, USER, asks(call("a")), result("a", "1")])
    assert got["system"] == "be terse"
    assert [m["role"] for m in got["messages"]] == ["user", "assistant", "user"]


def test_a_system_message_between_results_does_not_split_them():
    both = asks(call("a"), call("b"))
    note = {"role": "system", "content": "s"}
    got = sent(USER, both, result("a", "1"), note, result("b", "2"))
    assert [b["tool_use_id"] for b in got[2]["content"]] == ["a", "b"] and len(got) == 3


def test_a_result_after_a_user_text_is_never_moved_before_it():
    got = sent(USER, asks(call("a"), call("b")), result("a", "1"), AGAIN, result("b", "2"))
    assert got[3] == AGAIN and [b["tool_use_id"] for b in got[4]["content"]] == ["b"]


@pytest.mark.parametrize("empty", ["", None, []])
def test_an_empty_tool_result_is_still_answered_without_content(empty):
    """The documented form: a `tool_result` block with no `content`."""
    got = sent(USER, asks(call("a")), result("a", empty))
    assert got[2]["content"] == [{"type": "tool_result", "tool_use_id": "a"}]


def test_a_failed_tool_result_is_sent_as_the_text_the_caller_wrote():
    """The neutral message has no error flag, and none is guessed from the text."""
    text = '{"error": "tool-call-not-dispatched", "reason": "unparseable-arguments"}'
    got = sent(USER, asks(call("a")), result("a", text))
    assert got[2]["content"] == [{"type": "tool_result", "tool_use_id": "a", "content": text}]


def test_a_tool_result_of_content_blocks_is_passed_on():
    blocks = [{"type": "text", "text": "15 degrees"}]
    assert sent(USER, asks(call("a")), result("a", blocks))[2]["content"][0]["content"] == blocks


@pytest.mark.parametrize("content", [{"price": 1}, 5, 0, False, ["text"]])
def test_a_tool_result_of_another_type_is_refused(content):
    assert "message 2" in refused(USER, asks(call("a")), result("a", content))


@pytest.mark.parametrize(
    "change", [{"tool_call_id": None}, {"tool_call_id": ""}, {"is_error": True}]
)
def test_a_tool_message_without_an_id_or_with_an_unknown_field_is_refused(change):
    assert "message 2" in refused(USER, asks(call("a")), {**result("a", "1"), **change})


@pytest.mark.parametrize("arguments", ["{oops", "", "[1]", "5", "null", None, '{"a": NaN}'])
def test_call_arguments_that_are_not_a_json_object_are_refused_and_never_sent(arguments):
    said = refused(USER, asks(call("toolu_7", arguments=arguments)))
    assert "message 1" in said and "arguments" in said and "oops" not in said


# Python reads these three from a model's reply and from a caller, but they are not JSON or UTF-8.
LONE = "PRIVATE \ud83d"
UNSENDABLE = {
    "text": ((USER, {"role": "user", "content": LONE}), None),
    "a number in call arguments": ((USER, asks(call("a", arguments='{"q": 1e999}'))), None),
    "text in call arguments": ((USER, asks(call("a", arguments='{"q": "\\ud83d"}'))), None),
    "a tool result": ((USER, asks(call("a")), result("a", LONE)), None),
    "a tool definition": (
        (USER,),
        ({**TOOL, "function": {**TOOL["function"], "parameters": {"maximum": float("inf")}}},),
    ),
}


@pytest.mark.parametrize("where", UNSENDABLE)
def test_a_value_the_wire_cannot_carry_is_a_classified_refusal_that_quotes_nothing(where):
    messages, tools = UNSENDABLE[where]
    with pytest.raises(CallFailed, match="cannot be written") as exc:
        P.build(ctx(messages, tools=tools))
    assert exc.value.failure_class is F.REJECTED and "PRIVATE" not in str(exc.value)
    # A UnicodeEncodeError holds the whole request.
    assert exc.value.__context__ is None and exc.value.__cause__ is None


def test_large_numbers_and_paired_surrogates_are_still_sent():
    (_, wire) = sent(USER, asks(call("a", arguments='{"q": 1e300, "s": "\\ud83d\\ude00"}')))
    assert wire["content"][0]["input"] == {"q": 1e300, "s": "\U0001f600"}


def test_a_lone_surrogate_ends_a_gateway_call_as_a_recorded_failure(tmp_path):
    e = Env(tmp_path, "anthropic", hosted=True, model=MODEL, extra='wire_profile = "haiku-5-5"\n')
    try:
        got = e.fail(settings={"max_tokens": 64}, tools=({**TOOL, "function": {"name": LONE}},))
        assert got.failure_class is F.REJECTED and e.sent == []
        assert [r["failure_class"] for r in e.records.attempts()] == ["rejected"]
    finally:
        e.close()


@pytest.mark.parametrize(
    "bad",
    [
        "f",
        {"id": "a", "type": "function"},
        {"type": "function", "function": {"name": "f", "arguments": "{}"}},
        {"id": "a", "type": "function", "function": {"arguments": "{}"}},
    ],
)
def test_a_malformed_tool_call_is_refused(bad):
    assert "message 1" in refused(USER, asks(bad))


def test_a_message_position_counts_the_callers_messages_system_included():
    system = {"role": "system", "content": "s"}
    assert "message 2" in refused(system, USER, asks(call("a", arguments="x")))


def test_assistant_content_that_is_neither_text_nor_blocks_is_refused_beside_calls():
    assert "message 1" in refused(USER, asks(call("a"), content={"text": "x"}))


# --- replies ---


def reply(*blocks, stop="tool_use", usage=None):
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": MODEL,
        "content": list(blocks),
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": usage or {"input_tokens": 11, "output_tokens": 7},
    }


def read(wire):
    return P.parse(json.dumps(wire).encode(), ctx())


TEXT = {"type": "text", "text": "Let me look."}


def test_a_tool_use_reply_becomes_neutral_tool_calls_with_json_text_arguments():
    got = read(reply(TEXT, use("toolu_b", input_={"q": "caf\u00e9", "n": 2}), use("toolu_a", "g")))
    assert got.message["role"] == "assistant" and got.message["content"] == "Let me look."
    first, second = got.message["tool_calls"]
    assert (first["id"], first["type"], first["function"]["name"]) == (
        "toolu_b",
        "function",
        "lookup_product_fact",
    )
    assert isinstance(first["function"]["arguments"], str)
    assert json.loads(first["function"]["arguments"]) == {"q": "caf\u00e9", "n": 2}
    assert (second["id"], second["function"]["name"]) == ("toolu_a", "g")
    assert got.detail == {"stop_reason": "tool_use"}
    assert (got.usage.input_tokens, got.usage.output_tokens) == (11, 7)


def test_an_empty_input_object_becomes_an_empty_json_object_not_missing_arguments():
    (got,) = read(reply(use("a", input_={}))).message["tool_calls"]
    assert got["function"]["arguments"] == "{}"


def test_a_plain_reply_has_no_tool_calls_field():
    assert read(reply(TEXT, stop="end_turn")).message == {
        "role": "assistant",
        "content": "Let me look.",
    }


@pytest.mark.parametrize("stop", ["max_tokens", "refusal", "model_context_window_exceeded"])
def test_calls_are_handed_on_only_when_the_model_stopped_to_use_a_tool(stop):
    """A reply cut off inside a call carries partial input that reads as a valid call. It is kept
    in `raw`, with the stop reason saying why, and is not offered for running."""
    cut = {"type": "tool_use", "id": "b", "name": "f", "input": {}}
    wire = reply(TEXT, use("a"), cut, stop=stop)
    got = read(wire)
    assert got.message == {"role": "assistant", "content": "Let me look."}
    assert got.detail == {"stop_reason": stop} and got.raw == wire
    assert got.usage.output_tokens == 7


def test_a_reply_of_only_a_thinking_block_is_an_empty_text_that_replays_as_nothing():
    block = {"type": "thinking", "thinking": "", "signature": "s"}
    got = read(reply(block, stop="max_tokens"))
    assert got.message == {"role": "assistant", "content": ""}
    assert got.detail == {"stop_reason": "max_tokens"}
    assert sent(USER, got.message, AGAIN) == [USER, AGAIN]


def test_a_refusal_is_a_reply_with_its_stop_reason_not_a_failure():
    wire = {**reply(stop="refusal"), "stop_details": {"type": "refusal", "category": "cyber"}}
    got = read(wire)
    assert got.message == {"role": "assistant", "content": ""}
    assert got.detail == {"stop_reason": "refusal"}
    assert got.raw["stop_details"]["category"] == "cyber"


@pytest.mark.parametrize(
    "change",
    [{"id": None}, {"id": ""}, {"name": 5}, {"name": ""}, {"input": "{}"}, {"input": None}],
)
def test_a_malformed_tool_use_block_makes_the_reply_malformed(change):
    with pytest.raises(ValueError, match="tool_use"):
        read(reply({**use("a"), **change}))


# --- a whole two-call tool turn through the gateway ---


def test_a_two_call_tool_turn_round_trips_through_the_gateway(tmp_path):
    """The second request is built the way `modelbench/convo.py:_iteration_exchange` builds it:
    content as returned, `tool_calls` verbatim, one `tool` message per call in order."""
    uses = [use("toolu_01B"), use("toolu_01A", "view_cart", {})]
    e = Env(
        tmp_path,
        "anthropic",
        [json_reply(reply(*uses)), json_reply(reply(TEXT, stop="end_turn"))],
        hosted=True,
        model=MODEL,
        extra='wire_profile = "haiku-5-5"\n',
    )
    view_cart = {"type": "function", "function": {"name": "view_cart", "parameters": PARAMS}}
    settings = {"temperature": 0.0, "max_tokens": 1024}
    prologue = [{"role": "system", "content": "You sell tents."}, USER]

    def ask(messages):
        return e.gateway.call(
            Request("cs", tuple(messages), tools=(TOOL, view_cart), settings=settings)
        )

    try:
        first = ask(prologue)
        calls = list(first.message["tool_calls"])
        outcomes = ['{"price": 10}', "[]"]
        replay = [
            *prologue,
            {"role": "assistant", "content": first.message.get("content"), "tool_calls": calls},
            *(
                {
                    "role": "tool",
                    "tool_call_id": c["id"],
                    "name": c["function"]["name"],
                    "content": text,
                }
                for c, text in zip(calls, outcomes, strict=True)
            ),
        ]
        second = ask(replay)
        one, two = (json.loads(r["body"]) for r in e.sent)
    finally:
        e.close()
    assert set(one) == {"model", "max_tokens", "system", "messages", "tools", "thinking"}
    assert one["thinking"] == {"type": "disabled"} and one["system"] == "You sell tents."
    assert [t["name"] for t in one["tools"]] == ["lookup_product_fact", "view_cart"]
    assert {k: v for k, v in two.items() if k != "messages"} == {
        k: v for k, v in one.items() if k != "messages"
    }
    assert two["messages"] == [
        USER,
        {"role": "assistant", "content": uses},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_01B", "content": '{"price": 10}'},
                {"type": "tool_result", "tool_use_id": "toolu_01A", "content": "[]"},
            ],
        },
    ]
    assert second.message == {"role": "assistant", "content": "Let me look."}


# --- failures ---

# The documented texts, copied from https://platform.claude.com/docs/en/api/rate-limits and
# https://platform.claude.com/docs/en/about-claude/api-credits-for-subscribers (2026-12-24).
CREDIT = (
    "Your credit balance is too low to access the Anthropic API. "
    "Please go to Plans & Billing to upgrade or purchase credits."
)
ORG_LIMIT = (
    "You have reached your specified API usage limits. You will regain access on 2027-01-01."
)
WORKSPACE_LIMIT = "You have reached your specified workspace API usage limits. Access resumes soon."
CAP = "You have reached your API usage limits: your organization has crossed its monthly threshold."
BAD = "invalid_request_error"
RATE = "rate_limit_error"
SPENT = {"error_code": "enforced_spend_limit_reached"}


def failure(status, type_, message, config=ON, content_type="application/json", **more):
    wire = {"type": "error", "error": {"type": type_, "message": message, **more}}
    return P.classify(status, content_type, json.dumps(wire).encode(), config)


@pytest.mark.parametrize("message", [CREDIT, ORG_LIMIT, WORKSPACE_LIMIT, CREDIT.upper()])
def test_the_documented_credit_and_spend_limit_400s_are_out_of_credit(message):
    assert failure(400, BAD, message) is F.OUT_OF_CREDIT


@pytest.mark.parametrize(
    "message",
    [
        "messages.0.content: Input should be a valid list",
        f"messages.1: unexpected text '{CREDIT}'",
        f"tools.0.custom.name: '{ORG_LIMIT}' does not match the pattern",
        "This model does not support assistant message prefill.",
        "Your credit",
        "",
        None,
        [CREDIT],
    ],
)
def test_another_400_stays_rejected_even_when_it_quotes_those_words(message):
    assert failure(400, BAD, message) is F.REJECTED


@pytest.mark.parametrize("status, want", [(403, F.PERMISSION), (422, F.REJECTED), (500, F.OUTAGE)])
def test_the_credit_texts_count_on_a_400_only(status, want):
    assert failure(status, "api_error", CREDIT) is want


def test_a_spend_cap_429_is_out_of_credit_by_its_error_code():
    assert failure(429, RATE, CAP, details=SPENT) is F.OUT_OF_CREDIT
    assert failure(429, RATE, "other words", details=SPENT) is F.OUT_OF_CREDIT


@pytest.mark.parametrize(
    "more",
    [
        {},
        {"details": None},
        {"details": "enforced_spend_limit_reached"},
        {"details": {"error_code": "schema_compilation_rate_limit_exceeded"}},
        {"details": {"error_code": ["enforced_spend_limit_reached"]}},
        {"error_code": "enforced_spend_limit_reached"},
    ],
)
def test_any_other_429_is_an_ordinary_rate_limit(more):
    assert failure(429, RATE, CAP, **more) is F.RATE_LIMIT


@pytest.mark.parametrize("raw", [b"", b"not json", b"[]", b'{"error": "x"}', b"\xff"])
@pytest.mark.parametrize("status, want", [(400, F.REJECTED), (429, F.RATE_LIMIT)])
def test_an_unreadable_error_body_keeps_the_class_of_its_status(raw, status, want):
    assert P.classify(status, "application/json", raw, ON) is want


@pytest.mark.parametrize(
    "status, type_, want",
    [
        (402, "billing_error", F.OUT_OF_CREDIT),
        (529, "overloaded_error", F.OUTAGE),
        (401, "authentication_error", F.AUTH),
        (504, "timeout_error", F.TIMEOUT),
    ],
)
def test_the_other_failures_follow_the_shared_table(status, type_, want):
    assert failure(status, type_, "m", details=SPENT) is want


def test_a_holder_refusal_and_the_owner_patterns_keep_their_meaning():
    refusal = "application/vnd.llmgateway.refusal+json"
    assert failure(400, BAD, CREDIT, content_type=refusal) is F.CONFIG
    config = {**ON, "out_of_credit_patterns": ["pay up"]}
    assert failure(400, BAD, "please pay up", config) is F.OUT_OF_CREDIT


def test_the_profile_reaches_failure_classification_through_the_gateway(tmp_path):
    wire = {"type": "error", "error": {"type": BAD, "message": CREDIT}}
    for extra, want in (('wire_profile = "haiku-5-5"\n', F.OUT_OF_CREDIT), ("", F.REJECTED)):
        e = Env(
            tmp_path / want.value,
            "anthropic",
            [json_reply(wire, 400)],
            hosted=True,
            model=MODEL,
            extra=extra,
        )
        try:
            assert e.fail(settings={"max_tokens": 64}).failure_class is want
        finally:
            e.close()
