"""Change A of ``docs/plans/llm-gateway-hosted-ccg.md`` §3A: what a *hosted* bound step sends (the stripped grammar, the ``temperature``-only sampler, the question limit) and what a
*local* one still sends (byte-identical to before). Loopback stand-ins only, no network, no real key.

    cd cpg && .venv/bin/python -m pytest tests/test_front_hosted_request.py
"""
from __future__ import annotations

import hashlib
import json

import pytest
from front_model_helpers import GATEWAY_TOML, FakeBroker, draft_reply, gateway_wiring
from test_front_documents import FrontReader, world
from test_front_gateway import front_over
from test_front_gateway_hosted import CLAUDE, HOSTED_TOML, HostedBroker, prov_of
from test_front_interpret import SYSTEM

from ccg import answer
from ccg.front import ModelError
from ccg.front import interpret as I
from llmgateway.providers.base import encode_body

# independent literals: the pre-change local values for QUESTION, and the sha256 of the shipped grammar file (taken from ``sha256sum``, not from the code under test)
QUESTION = "if I touch m.py::A who gets hit"
LOCAL_SAMPLING_HASH = "b8aec053101d64e35199a6a0371e9c44"
LOCAL_CACHE_KEY = "897944cd0bc8032132ff0c49ba06dfdb"
LOCAL_BODY_SHA256 = "1df891284ccf98aca6e902b48e4ba9fcd96d6b41b313775e5ae89d869c8cedab"
GRAMMAR_FILE_SHA256 = "d6e3830237b58d5929cb527ef4154af683ca30f33daa4ccc3a4aada3ac2ce54f"
LOCAL_SAMPLER = {"temperature": 0, "top_p": 1, "top_k": 0, "repeat_penalty": 1.0, "frequency_penalty": 0, "presence_penalty": 0, "max_tokens": 384, "seed": 0}
#: Anthropic's structured-output page (read 2026-12-20): string and numeric constraints and array constraints beyond ``minItems`` 0/1 are a 400; ``$schema`` is stripped defensively
UNSUPPORTED = frozenset({"minLength", "maxLength", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "maxItems", "$schema"})
NAME_CONTAINERS = ("properties", "$defs", "definitions")
RUN_BOUND = 12000


def keyword_hits(node, found=None):
    """Every key in the schema that is a *keyword* (a name under ``properties``/``$defs`` is a name, not a keyword), plus a ``minItems`` above 1."""
    found = set() if found is None else found
    if isinstance(node, dict):
        for k, v in node.items():
            if k in UNSUPPORTED or (k == "minItems" and isinstance(v, int) and v > 1):
                found.add(k)
            if k in NAME_CONTAINERS and isinstance(v, dict):
                for sub in v.values():
                    keyword_hits(sub, found)
            elif k not in ("enum", "const", "default", "examples", "required"):
                keyword_hits(v, found)
    elif isinstance(node, list):
        for v in node:
            keyword_hits(v, found)
    return found


def hosted_run(tmp_path, replies=(), question=QUESTION):
    b = HostedBroker(list(replies) or [draft_reply()])
    run = I.ModelRun(b, SYSTEM, ("shop",), gateway_wiring(tmp_path, toml=HOSTED_TOML))
    return b, run


def interpret(tmp_path, question=QUESTION, replies=()):
    b, run = hosted_run(tmp_path, replies)
    return b, I.Interpreter().interpret(question, "snap1", run)


# ------------------------------------------------------------------------------------------------------------------ local: untouched

def test_a_local_step_sends_the_pre_change_body_and_records_the_pre_change_hashes(tmp_path):
    b = FakeBroker([draft_reply()])
    result = I.Interpreter().interpret(QUESTION, "snap1", I.ModelRun(b, SYSTEM, ("shop",), gateway_wiring(tmp_path)))
    prov, body = result.provenance, b.completions[0][2]
    assert hashlib.sha256(json.dumps(body).encode()).hexdigest() == LOCAL_BODY_SHA256
    assert (prov["samplingHash"], prov["cacheKey"], prov["grammarHash"]) == (LOCAL_SAMPLING_HASH, LOCAL_CACHE_KEY, GRAMMAR_FILE_SHA256)
    assert {k: body[k] for k in LOCAL_SAMPLER} == LOCAL_SAMPLER
    assert body["response_format"]["json_schema"]["schema"] == json.loads((I.HERE / "grammar" / "interpret.json").read_text(encoding="utf-8"))


def test_the_local_arguments_are_the_full_grammar_and_the_full_sampler_for_any_non_hosted_model():
    it = I.Interpreter()
    for model in ({}, {"id": "m"}, {"id": "m", "hosted": False}):
        messages, settings, rf = it.call_arguments(QUESTION, model)
        assert settings == LOCAL_SAMPLER and rf["json_schema"]["schema"] == I.grammar()


def test_call_arguments_has_no_default_for_the_bound_model():
    with pytest.raises(TypeError):
        I.Interpreter().call_arguments(QUESTION)


def test_a_local_question_over_the_hosted_limit_is_sent(tmp_path):
    g, _ = world()
    b = FakeBroker([draft_reply()])
    front_over(g, b, gateway_wiring(tmp_path))("who is hit if I touch m.py::A " + "x" * 1200, reader=FrontReader(g))
    assert len(b.completions) == 1


# ------------------------------------------------------------------------------------------------------------------ hosted: what is sent

def test_a_hosted_step_sends_the_stripped_grammar_and_only_temperature_and_max_tokens(tmp_path):
    b, _ = interpret(tmp_path)
    body = b.hosted[0][2]
    assert set(body) == {"model", "max_tokens", "system", "messages", "temperature", "output_config"}
    assert (body["temperature"], body["max_tokens"]) == (0, 384)
    schema = body["output_config"]["format"]["schema"]
    assert schema == I.hosted_grammar() and keyword_hits(schema) == set()
    assert "maxItems" in json.dumps(I.grammar())                                              # the full grammar does have them: the strip is what removed them


def test_the_hosted_provenance_keeps_the_full_file_grammar_hash_and_a_hosted_sampling_hash(tmp_path):
    _, result = interpret(tmp_path)
    prov = result.provenance
    assert prov["grammarHash"] == GRAMMAR_FILE_SHA256
    assert prov["samplingHash"] == answer.sampling_hash(0, {"max_tokens": 384}) != LOCAL_SAMPLING_HASH
    assert prov["cacheKey"] != LOCAL_CACHE_KEY
    assert (prov["endpoint"], prov["modelFingerprint"], "quantization" in prov) == ("hosted", f"anthropic|{CLAUDE}", False)
    assert prov["temperatureMilli"] == 0


def test_the_cache_key_is_built_from_the_same_hashes_the_provenance_reports(tmp_path):
    from ccg.front.cache import key_of
    from ccg.front.resolve import RESOLVER_VERSION
    _, result = interpret(tmp_path)
    p = result.provenance
    assert p["cacheKey"] == key_of(QUESTION, "snap1", p["modelFingerprint"], p["promptHash"], p["grammarHash"], p["samplingHash"], RESOLVER_VERSION)


@pytest.mark.parametrize("reply,why", [
    (draft_reply(groups=(("a", "symbol"),) * 1) | {"anchors": [{"spans": [{"text": "a", "kindHint": "symbol"}]}] * 4}, "four anchors"),
    (draft_reply(groups=(("x" * 301, "symbol"),)), "a 301-character span"),
    (draft_reply(groups=(("", "symbol"),)), "an empty span"),
    (draft_reply() | {"readings": [{"useCase": "impact", "direction": None}] * 4}, "four readings"),
    (draft_reply(scope="s" * 301), "a 301-character scope"),
])
def test_the_local_validator_still_refuses_a_hosted_reply_the_provider_could_not_constrain(tmp_path, reply, why):
    _, result = interpret(tmp_path, replies=[reply])
    assert result.draft is None, why


def test_a_hosted_reply_inside_every_limit_is_accepted(tmp_path):
    _, result = interpret(tmp_path)
    assert result.draft is not None


# ------------------------------------------------------------------------------------------------------------------ the question limit

def test_a_hosted_question_of_1001_characters_is_refused_before_any_send(tmp_path):
    b, run = hosted_run(tmp_path)
    with pytest.raises(ModelError, match="1000") as e:
        I.Interpreter().interpret("q" * 1001, "snap1", run)
    assert b.requests == [] or all(r[1]["target"]["path"] != "/v1/messages" for r in b.requests)
    assert b.hosted == [] and "qqqq" not in str(e.value)


def test_a_hosted_question_of_exactly_1000_characters_is_sent(tmp_path):
    b, _ = interpret(tmp_path, question="q" * 1000)
    assert len(b.hosted) == 1


def test_the_hosted_question_limit_counts_characters_not_bytes(tmp_path):
    b, _ = interpret(tmp_path, question="\u00e9" * 1000)
    assert len(b.hosted) == 1


DATED = "claude-haiku-4-5-20251001"
DATED_TOML = HOSTED_TOML.replace(CLAUDE, DATED)


def reserve(question, tmp_path):
    """The holder's reservation for the real hosted body (``max_tokens + len(body)`` bytes, ``keyholder.py``), the body built through ``call_arguments`` and the real adapter encoder, under the dated model id."""
    b = HostedBroker([draft_reply()])
    run = I.ModelRun(b, SYSTEM, ("shop",), gateway_wiring(tmp_path, toml=DATED_TOML))
    I.Interpreter().interpret(question, "snap1", run)
    body = b.hosted[0][2]
    assert body["model"] == DATED
    return body["max_tokens"] + len(encode_body(body))


@pytest.mark.parametrize("question", ["a" * 1000, "\U0001F600" * 1000, '"' * 1000, "\\" * 1000, "\n" * 1000])
def test_one_admission_of_every_ordinary_maximal_question_fits_the_run_bound_alone(tmp_path, question):
    """(i) the limit admits only questions whose reservation is within the bound."""
    assert reserve(question, tmp_path) <= RUN_BOUND


@pytest.mark.parametrize("char", ["\x00", "\x01"])
def test_a_maximal_control_character_question_is_the_actual_boundary_case(tmp_path, char):
    """A control character encodes as six bytes (``\\u00XX``): the measured reservation sits just under the bound, with a small positive margin, and the holder's fail-closed
    ``run_bound_reached`` is the accepted outcome for anything past it (stakeholder-accepted 2026-12-20, no byte rule)."""
    margin = RUN_BOUND - reserve(char * 1000, tmp_path)
    assert 0 < margin < 300


def test_a_settled_run_leaves_room_for_the_next_admission_for_the_smoke_question(tmp_path):
    """(ii) ``settled + reserve(next) <= bound``: one 300-character question settles at up to 2000 tokens (plan §4), and a second fits."""
    r = reserve("x" * 300, tmp_path)
    assert 2000 + r <= RUN_BOUND and 2 * 2000 + r <= RUN_BOUND


def test_a_question_that_cannot_be_encoded_is_a_model_error_echoing_nothing_and_nothing_is_sent(tmp_path):
    b, run = hosted_run(tmp_path)
    with pytest.raises(ModelError, match="encoded") as e:
        I.Interpreter().interpret("secret-" + "\ud800" + "-tail", "snap1", run)
    assert b.hosted == [] and "secret" not in str(e.value) and "ud800" not in str(e.value).lower() and "tail" not in str(e.value)


def test_a_local_step_does_not_check_encodability(tmp_path):
    g, _ = world()
    I.Interpreter().call_arguments("a\ud800b", {"id": "m"})


# ------------------------------------------------------------------------------------------------------------------ the stripper, per composition axis

def planted():
    """One keyword of each stripped kind at each place a schema can put a subschema, plus a property whose *name* is a keyword."""
    kw = {"minLength": 1, "maxLength": 9, "maxItems": 2}
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema", **kw, "title": "T", "type": "object", "required": ["maxLength"],
        "properties": {
            "maxLength": {"type": "string", **kw},                                            # a property NAMED like a keyword
            "minLength": {"type": "array", "items": {"type": "string", **kw}, **kw},
            "u": {"anyOf": [{"type": "string", **kw}, {"type": "null"}]},
            "o": {"oneOf": [{"type": "string", **kw}]},
            "a": {"allOf": [{"type": "string", **kw}]},
            "r": {"$ref": "#/$defs/d"},
            "n": {"type": "array", "items": {"type": "array", "items": {"type": "object", "additionalProperties": {"type": "string", **kw}, "properties": {"maxItems": {"type": "integer", "maximum": 3, "minimum": 0, "multipleOf": 1}}}, **kw}, "minItems": 1, **kw},
            "e": {"enum": ["maxLength", "minLength", None]},
            "c": {"const": {"maxLength": 5, "$schema": "x"}, "default": {"maxItems": 1}},
        },
        "$defs": {"d": {"type": "string", **kw}, "maxItems": {"type": "string", **kw}},
        "additionalProperties": {"type": "string", **kw},
    }


def test_the_stripper_removes_the_keywords_on_every_axis_and_nothing_else():
    out = I.hosted_grammar(planted())
    assert keyword_hits(out) == set()
    assert set(out) == {"title", "type", "required", "properties", "$defs", "additionalProperties"}
    p = out["properties"]
    assert set(p) == {"maxLength", "minLength", "u", "o", "a", "r", "n", "e", "c"}                  # names survive
    assert p["maxLength"] == {"type": "string"}
    assert p["minLength"] == {"type": "array", "items": {"type": "string"}}
    assert p["u"] == {"anyOf": [{"type": "string"}, {"type": "null"}]} and p["o"] == {"oneOf": [{"type": "string"}]} and p["a"] == {"allOf": [{"type": "string"}]}
    assert p["r"] == {"$ref": "#/$defs/d"}
    assert out["$defs"] == {"d": {"type": "string"}, "maxItems": {"type": "string"}}
    assert out["additionalProperties"] == {"type": "string"} and out["required"] == ["maxLength"]
    inner = p["n"]["items"]
    assert p["n"]["minItems"] == 1 and inner["type"] == "array" and "maxItems" not in inner and inner["items"]["additionalProperties"] == {"type": "string"}
    assert inner["items"]["properties"] == {"maxItems": {"type": "integer"}}      # a property named maxItems survives; its own numeric constraints (page: "such as minimum, maximum, multipleOf") do not
    assert p["e"] == {"enum": ["maxLength", "minLength", None]}
    assert p["c"] == {"const": {"maxLength": 5, "$schema": "x"}, "default": {"maxItems": 1}}      # instance data (const, default) is not a schema: not walked


def test_the_stripper_does_not_modify_its_input():
    s = planted()
    before = json.dumps(s, sort_keys=True)
    I.hosted_grammar(s)
    assert json.dumps(s, sort_keys=True) == before


def test_the_shipped_hosted_grammar_has_no_keyword_the_provider_rejects_and_keeps_every_name():
    full, stripped = I.grammar(), I.hosted_grammar()
    assert keyword_hits(full) >= {"minLength", "maxLength", "maxItems", "$schema"} and keyword_hits(stripped) == set()
    names = lambda s: {k: set(v["properties"]) if "properties" in v else None for k, v in [("root", s), ("anchors", s["properties"]["anchors"]["items"]), ("span", s["properties"]["anchors"]["items"]["properties"]["spans"]["items"])]}  # noqa: E731
    assert names(stripped) == names(full)
    assert stripped["properties"]["anchors"]["minItems"] == 1 and stripped["properties"]["scope"]["type"] == ["string", "null"]


def test_the_hosted_sampler_is_exactly_temperature_zero_and_max_tokens_384():
    assert I.hosted_sampler() == {"temperature": 0, "max_tokens": 384}


# ------------------------------------------------------------------------------------------------------------------ D11/D12 still hold for a hosted step

def test_a_hosted_step_still_refuses_a_call_site_setting_the_sampler_does_not_pin(tmp_path):
    toml = HOSTED_TOML.replace('chain = ["claude"]\nbind_loaded = true\n', 'chain = ["claude"]\nbind_loaded = true\nsettings = {{ top_p = 0.9 }}\n', 1)
    b = HostedBroker([draft_reply()])
    run = I.ModelRun(b, SYSTEM, ("shop",), gateway_wiring(tmp_path, toml=toml))
    with pytest.raises(ModelError, match="top_p"):
        I.Interpreter().interpret(QUESTION, "snap1", run)
    assert b.hosted == []


def test_a_hosted_400_is_worded_as_unexpected_and_names_the_holder_log(tmp_path):
    bad = (400, "application/json", b'{"type":"error","error":{"type":"invalid_request_error","message":"schema"}}')
    b = HostedBroker([draft_reply()], hosted_replies=[bad])
    run = I.ModelRun(b, SYSTEM, ("shop",), gateway_wiring(tmp_path, toml=HOSTED_TOML))
    with pytest.raises(ModelError, match="HTTP 400") as e:
        I.Interpreter().interpret(QUESTION, "snap1", run)
    text = str(e.value)
    assert "holder" in text and "removed by design" in text
    assert "may exceed" not in text and "neither verified" not in text and "together with top_p" not in text
    assert e.value.detail == {"cause": "rejected", "status": 400}


def test_the_local_gateway_toml_used_here_is_the_shared_one():
    assert 'chain = ["lmstudio"]' in GATEWAY_TOML                                             # guards the HOSTED_TOML replace chain this file builds on
