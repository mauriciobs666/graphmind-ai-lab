"""Anthropic Messages provider (docs/plans/llm-gateway.md §3.2, §3.4; FR-4, FR-9, FR-15, FR-18).

Always hosted: the key holder sends the request and adds `x-api-key` and `anthropic-version`
(so this adapter sets no header). Wire facts verified 2026-11-24:
  * `POST /v1/messages`: `model, max_tokens` and `messages` required; `system` (string or text
    blocks), `stop_sequences`, `output_config.format = {"type": "json_schema", "schema": ...}`
    for structured outputs, stable, no beta header
    (https://platform.claude.com/docs/en/api/messages,
    https://platform.claude.com/docs/en/build-with-claude/structured-outputs).
  * `system` is top-level: `role: "system"` messages move there; the rest pass unchanged.
  * Usage: `input_tokens` EXCLUDES cache tokens; the total input is `cache_read_input_tokens +
    cache_creation_input_tokens + input_tokens`
    (https://platform.claude.com/docs/en/build-with-claude/prompt-caching). `Usage.input_tokens`
    is that total and `output_tokens` is `usage.output_tokens`, the sum the holder settles on
    (plan §3.4 table). A null cache field counts as absent.
  * Errors: 400 invalid_request (also a spend limit), 401, 402 billing_error, 403, 404, 413,
    429, 500, 504 timeout_error, 529 overloaded_error
    (https://platform.claude.com/docs/en/api/errors): the shared §3.3 table covers each by
    status; the profile below adds two forms.
NOT verified (the fetched pages were truncated or silent): `temperature`, `top_p` and `top_k` as
Messages parameters (taken from the holder table, plan §3.4), that `output_tokens` includes
thinking tokens, and whether an unpinned alias form exists for a given model (pinning is exact
membership in `pinned_models`, never inferred from the id).
Without `wire_profile`, `tools` are not translated: a call with tools fails naming them.

`wire_profile = "haiku-5-5"` (docs/plans/simple-hosted-key.md §3.3), verified 2026-12-24:
  * Neutral messages and tools are the OpenAI function shape. Calls become `tool_use` blocks, a
    run of `tool` messages one `user` message of `tool_result` blocks
    (https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls), and
    `tool_use` blocks come back as `tool_calls` only on stop reason `tool_use`.
  * An assistant message with neither text nor calls is left out; the `user` messages around it
    may stand next to each other: consecutive turns of one role are combined
    (https://platform.claude.com/docs/en/api/messages/create).
  * `temperature`, `top_p` and `top_k` are left out, as this model requires, and thinking is
    disabled, because it is on by default and counts toward `max_tokens`
    (https://platform.claude.com/docs/en/models/haiku-5-5/migration-guide).
  * Out of credit: a 429 by `error.details.error_code`, and a 400 by how `error.message` starts:
    an owner-set limit (https://platform.claude.com/docs/en/api/rate-limits) or exhausted credit
    (https://platform.claude.com/docs/en/about-claude/api-credits-for-subscribers, which gives
    the text but not its status).
  * The key holder refuses these bodies unless its `extra_body_keys` lists `thinking` and `tools`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from llmgateway.config import WIRE_PROFILES, is_wire_profile
from llmgateway.failures import error_object
from llmgateway.providers.base import (
    BuildContext,
    BuiltRequest,
    ParsedReply,
    Provider,
    encode_body,
    map_settings,
)
from llmgateway.providers.openai_compat import reported_count, require_pinned
from llmgateway.types import CallFailed, FailureClass, Usage

PATH = "/v1/messages"
SETTINGS: Mapping[str, str | None] = {
    "temperature": "temperature",
    "top_p": "top_p",
    "top_k": "top_k",
    "min_p": None,
    "repeat_penalty": None,
    "frequency_penalty": None,
    "presence_penalty": None,
    "max_tokens": "max_tokens",
    "seed": None,
    "stop": "stop_sequences",
}
SAMPLERS = ("temperature", "top_p", "top_k")
SPEND_CAP_CODE = "enforced_spend_limit_reached"
OUT_OF_CREDIT_400_STARTS = (  # lower case
    "your credit balance is too low",
    "you have reached your specified api usage limits",
    "you have reached your specified workspace api usage limits",
)
CACHE_KEYS = ("cache_creation_input_tokens", "cache_read_input_tokens")


def _system_and_messages(
    messages: tuple[Mapping[str, Any], ...],
) -> tuple[Any, list[Mapping[str, Any]]]:
    blocks: list[Any] = []
    rest: list[Mapping[str, Any]] = []
    for m in messages:
        if m.get("role") != "system":
            rest.append(m)
            continue
        content = m["content"]
        if isinstance(content, str):
            blocks.append({"type": "text", "text": content})
        else:
            blocks.extend(content)
    if not blocks:
        return None, rest
    if len(blocks) == 1 and set(blocks[0]) == {"type", "text"} and blocks[0]["type"] == "text":
        return blocks[0]["text"], rest
    return blocks, rest


def _profiled(config: Mapping[str, Any]) -> bool:
    return is_wire_profile(config.get("wire_profile"))


def _bad_input(ctx: BuildContext, where: str, what: str) -> CallFailed:
    """Caller input with no Anthropic equivalent. `what` never quotes conversation text."""
    return CallFailed(FailureClass.REJECTED, f"provider {ctx.provider_id!r}: {where}: {what}")


def _encode(ctx: BuildContext, payload: Mapping[str, Any]) -> bytes:
    """A model can write a lone surrogate or a number that reads as infinite, and the caller then
    replays it."""
    try:
        return encode_body(payload, allow_nan=False)
    except ValueError:
        pass  # raised below: the error at hand may hold the whole request
    raise _bad_input(ctx, "request", "a text or number in it cannot be written as JSON in UTF-8")


def _wire_tools(ctx: BuildContext) -> list[dict[str, Any]]:
    out = []
    for i, tool in enumerate(ctx.tools or ()):
        where = f"tool definition {i}"
        spec = tool.get("function") if isinstance(tool, Mapping) else None
        if not isinstance(spec, Mapping) or tool.get("type") != "function":
            raise _bad_input(ctx, where, "not a function tool")
        unknown = set(spec) - {"name", "description", "parameters"}
        if unknown:
            raise _bad_input(ctx, where, f"unknown fields {sorted(unknown)}")
        if not isinstance(spec.get("name"), str) or not spec["name"]:
            raise _bad_input(ctx, where, "no name")
        # A function without `parameters` takes none; Anthropic requires the schema's `type`.
        schema = {"type": "object"} if spec.get("parameters") is None else spec["parameters"]
        if not isinstance(schema, Mapping):
            raise _bad_input(ctx, where, "parameters is not a JSON schema object")
        wire = {"name": spec["name"], "input_schema": schema}
        if spec.get("description") is not None:
            wire["description"] = spec["description"]
        out.append(wire)
    return out


def _not_json(token: str) -> None:
    raise ValueError(f"{token} is not JSON")


def _tool_use(ctx: BuildContext, where: str, call: Any) -> dict[str, Any]:
    spec = call.get("function") if isinstance(call, Mapping) else None
    if not isinstance(spec, Mapping):
        raise _bad_input(ctx, where, "a tool call is not a function call")
    for value in (call.get("id"), spec.get("name")):
        if not isinstance(value, str) or not value:
            raise _bad_input(ctx, where, "a tool call has no id or no name")
    arguments = spec.get("arguments")
    try:
        arguments = json.loads(arguments, parse_constant=_not_json)
    except (TypeError, ValueError):
        arguments = None
    if not isinstance(arguments, dict):
        raise _bad_input(ctx, where, "tool call arguments are not a JSON object")
    return {"type": "tool_use", "id": call["id"], "name": spec["name"], "input": arguments}


def _tool_result(ctx: BuildContext, where: str, message: Mapping[str, Any]) -> dict[str, Any]:
    """`name` is dropped: the `tool_use` block with the same id carries it. An empty result has
    no `content`, the documented form. The text is the caller's; no error flag is guessed."""
    unknown = set(message) - {"role", "tool_call_id", "name", "content"}
    if unknown:
        raise _bad_input(ctx, where, f"unknown fields {sorted(unknown)} in a tool message")
    call_id, content = message.get("tool_call_id"), message.get("content")
    if not isinstance(call_id, str) or not call_id:
        raise _bad_input(ctx, where, "a tool message has no tool_call_id")
    block: dict[str, Any] = {"type": "tool_result", "tool_use_id": call_id}
    if content is None or content == "" or content == []:
        return block
    is_blocks = isinstance(content, list) and all(isinstance(b, Mapping) for b in content)
    if not isinstance(content, str) and not is_blocks:
        raise _bad_input(ctx, where, "tool result content is neither text nor content blocks")
    return {**block, "content": content}


def _assistant(ctx: BuildContext, where: str, message: Mapping[str, Any]) -> dict[str, Any] | None:
    """The wire message, or None for one with neither text nor tool calls."""
    wire = {k: v for k, v in message.items() if k != "tool_calls"}
    content = message.get("content")
    empty = not content or (isinstance(content, str) and not content.strip())
    calls = [_tool_use(ctx, where, c) for c in message.get("tool_calls") or ()]
    if not calls:
        return None if empty else wire
    if empty:
        content = []
    elif isinstance(content, str):
        content = [{"type": "text", "text": content}]
    elif not isinstance(content, list):
        raise _bad_input(ctx, where, "assistant content is neither text nor content blocks")
    return {**wire, "content": [*content, *calls]}


def _wire_messages(ctx: BuildContext) -> tuple[Mapping[str, Any], ...]:
    """Neutral messages with tool calls and results as content blocks. A run of `tool` messages
    is one `user` message; a user text after it stays its own message, which the API joins to the
    results (consecutive `user` turns are combined). `system` messages are left for the caller."""
    out: list[Mapping[str, Any]] = []
    results: list[dict[str, Any]] | None = None
    for i, message in enumerate(ctx.messages):
        where, role = f"message {i}", message.get("role")
        if role == "tool":
            if results is None:
                results = []
                out.append({"role": "user", "content": results})
            results.append(_tool_result(ctx, where, message))
        elif role == "assistant":
            wire = _assistant(ctx, where, message)
            if wire is not None:
                results = None
                out.append(wire)
        else:
            if role != "system":
                results = None
            out.append(message)
    return tuple(out)


def _tool_calls(content: list[Any]) -> list[dict[str, Any]]:
    out = []
    for block in content:
        if block.get("type") != "tool_use":
            continue
        call_id, name, arguments = block.get("id"), block.get("name"), block.get("input")
        named = all(isinstance(v, str) and v for v in (call_id, name))
        if not named or not isinstance(arguments, dict):
            raise ValueError("tool_use block is malformed")
        function = {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}
        out.append({"id": call_id, "type": "function", "function": function})
    return out


def _is_out_of_credit(status: int, body: bytes) -> bool:
    """The two forms the shared table cannot tell apart by status. A 400 is recognised by the
    start of `error.message`: a validation message starts with its own words or a field path, so
    one that quotes these texts from the request does not match."""
    error = error_object(body)
    if status == 429:
        details = error.get("details")
        return isinstance(details, dict) and details.get("error_code") == SPEND_CAP_CODE
    message = error.get("message")
    return (
        status == 400
        and isinstance(message, str)
        and message.lower().startswith(OUT_OF_CREDIT_400_STARTS)
    )


class AnthropicProvider(Provider):
    kind = "anthropic"

    def build(self, ctx: BuildContext) -> BuiltRequest:
        require_pinned(ctx)
        profiled = _profiled(ctx.config)
        if not profiled and ctx.config.get("wire_profile") is not None:
            raise CallFailed(
                FailureClass.CONFIG,
                f"provider {ctx.provider_id!r}: wire_profile must be one of "
                f"{sorted(WIRE_PROFILES)}",
            )
        if ctx.tools is not None and not profiled:
            raise CallFailed(
                FailureClass.CONFIG,
                f"provider {ctx.provider_id!r}: tools are not supported by this adapter",
            )
        if "max_tokens" not in ctx.settings:
            raise CallFailed(
                FailureClass.CONFIG,
                f"provider {ctx.provider_id!r} requires setting 'max_tokens'",
            )
        system, messages = _system_and_messages(_wire_messages(ctx) if profiled else ctx.messages)
        mapped = map_settings(ctx.provider_id, ctx.settings, SETTINGS, ctx.optional)
        if isinstance(mapped.get("stop_sequences"), str):
            mapped["stop_sequences"] = [mapped["stop_sequences"]]
        payload: dict[str, Any] = {
            "model": ctx.model,
            "max_tokens": mapped.pop("max_tokens"),
        }
        if system is not None:
            payload["system"] = system
        payload["messages"] = messages
        if profiled:
            for name in SAMPLERS:
                mapped.pop(name, None)
            if ctx.tools:
                payload["tools"] = _wire_tools(ctx)
            payload["thinking"] = {"type": "disabled"}
        payload.update(mapped)
        rf = ctx.response_format
        if rf is not None:
            if rf.get("type") != "json_schema":
                raise CallFailed(
                    FailureClass.REJECTED,
                    f"provider {ctx.provider_id!r}: response_format type {rf.get('type')!r} "
                    "has no Anthropic equivalent",
                )
            payload["output_config"] = {
                "format": {"type": "json_schema", "schema": rf["json_schema"]["schema"]}
            }
        return BuiltRequest(PATH, _encode(ctx, payload) if profiled else encode_body(payload))

    def parse(self, body: bytes, ctx: BuildContext) -> ParsedReply:
        data = json.loads(body)
        model, content, usage = data["model"], data["content"], data["usage"]
        if not isinstance(model, str) or not model or not isinstance(content, list):
            raise ValueError("reply model or content is malformed")
        text = ""
        for block in content:
            if block.get("type") == "text":
                if not isinstance(block["text"], str):
                    raise ValueError("text block is not a string")
                text += block["text"]
        parts = [reported_count(usage, k) for k in ("input_tokens", *CACHE_KEYS)]
        known = [p for p in parts if p is not None]
        counts = Usage(sum(known) if known else None, reported_count(usage, "output_tokens"))
        detail = {k: data[k] for k in ("stop_reason", "stop_sequence") if data.get(k) is not None}
        message: dict[str, Any] = {"role": "assistant", "content": text}
        # Any other stop can leave a call cut off, with partial input that reads as a valid one.
        if _profiled(ctx.config) and data.get("stop_reason") == "tool_use":
            calls = _tool_calls(content)
            if calls:
                message["tool_calls"] = calls
        return ParsedReply(model, message, counts, detail, data)

    def classify(
        self, status: int, content_type: str | None, body: bytes, config: Mapping[str, Any]
    ) -> FailureClass:
        shared = super().classify(status, content_type, body, config)
        if (
            _profiled(config)
            and shared in (FailureClass.REJECTED, FailureClass.RATE_LIMIT)
            and _is_out_of_credit(status, body)
        ):
            return FailureClass.OUT_OF_CREDIT
        return shared


PROVIDER = AnthropicProvider()
