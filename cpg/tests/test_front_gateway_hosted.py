"""D12 (S18, ``docs/plans/llm-gateway.md`` §3.5, §4, §6): a hosted first step is bound without a residency read, ``endpoint`` in the provenance is the gateway's record of the
call (``hosted`` or ``local``), the run id comes from ``CCG_GATEWAY_RUN_ID``, a key-holder refusal names its code, and the start-up check compares the call-site endpoints with the
installed manifest's allow-list. No socket is opened: a stand-in broker answers.

    cd cpg && .venv/bin/python -m pytest tests/test_front_gateway_hosted.py
"""
from __future__ import annotations

import json
import sys

import pytest
from front_model_helpers import FINGERPRINT, GATEWAY_TOML, MANIFEST, MODEL, FakeBroker, draft_reply, gateway_wiring
from jsonschema import Draft202012Validator
from test_front_documents import FrontReader, world
from test_front_gateway import GOLDEN_CACHE_KEY, QUESTION, front_over
from test_front_interpret import FRONT_DIR, Q, SYSTEM
from test_render import b_notice

from ccg.broker.client import Decision, Response
from ccg.front import ModelError
from ccg.front import interpret as I
from ccg.front.summary import digest, summarize
from llmgateway.types import FailureClass

CLAUDE = "claude-x"
HOSTED_PROVIDER = f'''[providers.claude]
kind = "anthropic"
base_url = "https://api.anthropic.com:443"
key_ref = "/var/lib/llmholder/keys/anthropic.key"
model = "{CLAUDE}"
pinned_models = ["{CLAUDE}"]
max_tokens_ceiling = 4096

[scope_sources'''
#: the interpreter's sampler names Anthropic has no field for are optional on a hosted step (the sample configuration says the same)
OPTIONAL = 'optional_settings = ["seed", "repeat_penalty", "frequency_penalty", "presence_penalty"]\n'
HOSTED_TOML = (GATEWAY_TOML.replace("[scope_sources", HOSTED_PROVIDER, 1)
               .replace('chain = ["lmstudio"]\nbind_loaded = true\n', f'chain = ["claude"]\nbind_loaded = true\n{OPTIONAL}', 1)
               .replace('chain = ["lmstudio"]\nbind_loaded = true\n', 'chain = ["claude"]\nbind_loaded = true\n', 1))
REFUSAL = "application/vnd.llmgateway.refusal+json"


class Restricted:
    """Every ccg scope is local-only."""

    def marker(self, scope_id):
        return "restricted"


class HostedBroker(FakeBroker):
    """A stand-in broker that answers ``/v1/messages`` like Anthropic through the holder (rule R7). ``hosted_replies``: ``(status, content type, body bytes)`` per hosted request
    (the last repeats); with none, a 200 whose text is the next ``replies`` entry."""

    def __init__(self, replies=(), *, hosted_replies=(), **k):
        super().__init__(replies, **k)
        self.hosted_replies, self.hosted_n = list(hosted_replies), 0

    def request(self, token, request, body=None):
        if request["target"]["path"] != "/v1/messages":
            return super().request(token, request, body)
        self.requests.append((token, request, body))
        decision = Decision("allow", "R7-HOSTED-MODEL", None, "d" * 32)
        if self.hosted_replies:
            status, ctype, payload = self.hosted_replies[min(self.hosted_n, len(self.hosted_replies) - 1)]
            self.hosted_n += 1
            return decision, Response(status, ctype, payload)
        reply = self.replies[min(self._chat, len(self.replies) - 1)]
        self._chat += 1
        text = reply if isinstance(reply, str) else json.dumps(reply)
        payload = {"id": "msg_1", "type": "message", "role": "assistant", "model": CLAUDE, "stop_reason": "end_turn",
                   "content": [{"type": "text", "text": text}], "usage": {"input_tokens": 11, "output_tokens": 7}}
        return decision, Response(200, "application/json", json.dumps(payload).encode())

    @property
    def hosted(self):
        return [r for r in self.requests if r[1]["target"]["path"] == "/v1/messages"]

    @property
    def gets(self):
        return [r for r in self.requests if r[1]["target"]["path"] == "/api/v0/models"]


def run_question(g, broker, wiring):
    return front_over(g, broker, wiring)(Q, reader=FrontReader(g))


def prov_of(doc):
    return doc["interpretation"]["provenance"]


def provenance_validator():
    schema = json.loads((FRONT_DIR.parent / "schemas" / "answer-v1.schema.json").read_text(encoding="utf-8"))
    return Draft202012Validator((schema.get("$defs") or schema["definitions"])["Provenance"])


# ------------------------------------------------------------------------------------------------------------------ a hosted first step

def test_a_hosted_first_step_is_interpreted_with_no_residency_read_and_is_marked_hosted(tmp_path):
    g, _ = world()
    b = HostedBroker([draft_reply()])
    doc = run_question(g, b, gateway_wiring(tmp_path, toml=HOSTED_TOML))
    prov = prov_of(doc)
    assert prov["endpoint"] == "hosted" and prov["modelFingerprint"] == f"anthropic|{CLAUDE}" and "quantization" not in prov
    assert b.gets == [] and len(b.hosted) == 1 and b.completions == []
    assert not list(provenance_validator().iter_errors(prov))                                  # the answer schema's hosted shape: no quantization
    assert prov["cacheKey"] != GOLDEN_CACHE_KEY and prov["samplingHash"] == I.sampling_hash()


def test_the_hosted_call_is_recorded_hosted_under_the_pinned_model_and_audited_as_the_hosted_endpoint(tmp_path):
    g, _ = world()
    wiring = gateway_wiring(tmp_path, toml=HOSTED_TOML)
    b = HostedBroker([draft_reply()])
    run_question(g, b, wiring)
    req = b.hosted[0][1]
    assert (req["component"], req["purpose"], req["endpoint"]) == ("answer.interpret", "model-call", "https://api.anthropic.com:443")
    body = b.hosted[0][2]
    assert body["model"] == CLAUDE and "seed" not in body and "frequency_penalty" not in body and body["temperature"] == 0 and body["max_tokens"] == 384
    rows = wiring.records.attempts()
    assert [(r["provider"], r["model"], r["hosted"], r["outcome"]) for r in rows] == [("claude", CLAUDE, True, "ok")]


def test_a_hosted_summary_call_site_binds_without_a_residency_read(tmp_path):
    doc = b_notice()
    b = HostedBroker([f"It lists {digest(doc)['items']} items."])
    s = summarize(doc, I.ModelRun(b, SYSTEM, ("r",), gateway_wiring(tmp_path, toml=HOSTED_TOML)))
    assert b.gets == [] and len(b.hosted) == 1 and not s.dropped


def test_a_restricted_scope_keeps_the_call_local_through_the_local_chain_and_the_provenance_says_local(tmp_path):
    g, _ = world()
    toml = HOSTED_TOML.replace('chain = ["claude"]\nbind_loaded = true\n', 'chain = ["claude"]\nlocal_chain = ["lmstudio"]\nbind_loaded = true\n', 1)
    b = HostedBroker([draft_reply()])
    doc = run_question(g, b, gateway_wiring(tmp_path, toml=toml, markers=Restricted()))
    prov = prov_of(doc)
    assert (prov["endpoint"], prov["modelFingerprint"], prov["quantization"]) == ("local", FINGERPRINT, "Q4_K_M") and b.hosted == []


def test_a_restricted_scope_with_no_local_chain_refuses_a_hosted_default_and_sends_nothing(tmp_path):
    g, _ = world()
    b = HostedBroker([draft_reply()])
    with pytest.raises(ModelError, match="refused"):
        run_question(g, b, gateway_wiring(tmp_path, toml=HOSTED_TOML, markers=Restricted()))
    assert b.requests == []


def test_a_hosted_step_falling_back_to_a_local_model_fails_naming_the_different_model(tmp_path):
    g, _ = world()
    toml = HOSTED_TOML.replace('chain = ["claude"]\nbind_loaded = true\n', 'chain = ["claude", "lmstudio"]\nbind_loaded = true\n', 1)
    outage = (503, "application/json", b'{"type":"error","error":{"type":"api_error"}}')
    b = HostedBroker([draft_reply()], hosted_replies=[outage])
    with pytest.raises(ModelError, match="different model answered") as e:
        run_question(g, b, gateway_wiring(tmp_path, toml=toml))
    assert e.value.detail["bound"] == CLAUDE and e.value.detail["called"] == MODEL["id"] and len(b.hosted) == 2      # one retry, then the fallback step


def test_a_fallback_from_hosted_to_a_local_model_of_the_same_id_is_still_a_different_endpoint(tmp_path):
    g, _ = world()
    toml = (HOSTED_TOML.replace('chain = ["claude"]\nbind_loaded = true\n', 'chain = ["claude", "lmstudio"]\nbind_loaded = true\n', 1)
            .replace('model = "qwen/qwen3-4b-2507"', f'model = "{CLAUDE}"', 1))
    outage = (503, "application/json", b'{"type":"error","error":{"type":"api_error"}}')
    b = HostedBroker([draft_reply()], hosted_replies=[outage], models=({**MODEL, "id": CLAUDE},))
    with pytest.raises(ModelError, match="different model answered"):
        run_question(g, b, gateway_wiring(tmp_path, toml=toml))
    assert b.completions[0][2]["model"] == CLAUDE


def test_the_interpreter_grammar_exceeds_the_anthropic_structured_output_subset_and_the_gateways_answer_is_a_rejected_call(tmp_path):
    """Plan §6: ``interpret.json`` uses keywords the provider's subset lacks (checked against its schema rules 2026-12-20), FR-18 forbids editing it, so a 400 is a ``rejected`` call:
    one request, no retry, nothing cached, a message naming the likely cause."""
    unsupported = {"minLength", "maxLength", "maxItems", "minimum", "maximum", "multipleOf", "oneOf", "not", "$ref"}
    found = set()

    def walk(node):
        if isinstance(node, dict):
            found.update(k for k in node if k in unsupported)
            for k, v in node.items():
                if k != "properties":
                    walk(v)
            for v in node.get("properties", {}).values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    walk(I.grammar())
    assert found == {"minLength", "maxLength", "maxItems"}
    g, _ = world()
    bad = (400, "application/json", b'{"type":"error","error":{"type":"invalid_request_error","message":"schema"}}')
    b = HostedBroker([draft_reply()], hosted_replies=[bad])
    front = front_over(g, b, gateway_wiring(tmp_path, toml=HOSTED_TOML))
    with pytest.raises(ModelError, match="structured-output subset") as e:
        front(Q, reader=FrontReader(g))
    assert "temperature together with top_p" in str(e.value)
    assert e.value.detail == {"cause": "rejected", "status": 400} and len(b.hosted) == 1 and len(front._interpreter.cache) == 0


# ------------------------------------------------------------------------------------------------------------------ the run id

def test_the_run_id_from_the_environment_rides_every_request_including_the_residency_read(tmp_path, monkeypatch):
    monkeypatch.setenv(I.RUN_ID_ENV, "ccg-eval-7")
    g, _ = world()
    b = FakeBroker([draft_reply()])
    run_question(g, b, gateway_wiring(tmp_path))
    assert b.requests and all(r[1].get("gatewayRunId") == "ccg-eval-7" for r in b.requests)


def test_the_run_id_is_recorded_on_the_attempt(tmp_path, monkeypatch):
    monkeypatch.setenv(I.RUN_ID_ENV, "ccg-eval-7")
    g, _ = world()
    wiring = gateway_wiring(tmp_path)
    run_question(g, FakeBroker([draft_reply()]), wiring)
    assert [r["run_id"] for r in wiring.records.attempts()] == ["ccg-eval-7"]


@pytest.mark.parametrize("value", [None, ""])
def test_no_run_id_in_the_environment_sends_no_gateway_run_id(tmp_path, monkeypatch, value):
    monkeypatch.delenv(I.RUN_ID_ENV, raising=False)
    if value is not None:
        monkeypatch.setenv(I.RUN_ID_ENV, value)
    g, _ = world()
    b = FakeBroker([draft_reply()])
    run_question(g, b, gateway_wiring(tmp_path))
    assert b.requests and all("gatewayRunId" not in r[1] for r in b.requests)


def test_a_run_id_the_gateway_would_refuse_is_a_model_error_before_any_send(tmp_path, monkeypatch):
    monkeypatch.setenv(I.RUN_ID_ENV, "has space|and bar")
    g, _ = world()
    b = FakeBroker([draft_reply()])
    with pytest.raises(ModelError, match=I.RUN_ID_ENV) as e:
        run_question(g, b, gateway_wiring(tmp_path))
    assert b.completions == [] and "has space" not in str(e.value)


@pytest.mark.parametrize("value", ["ccg/eval@1", "ccg+eval", "_lead", "-lead", ".lead", "a" * 129])
def test_a_run_id_the_broker_would_null_is_a_model_error_before_any_send(tmp_path, monkeypatch, value):
    """The broker nulls a ``gatewayRunId`` outside its own pattern, so the holder would see none and refuse ``run_id_missing``: the interpreter refuses it first."""
    monkeypatch.setenv(I.RUN_ID_ENV, value)
    g, _ = world()
    b = FakeBroker([draft_reply()])
    with pytest.raises(ModelError, match=I.RUN_ID_ENV):
        run_question(g, b, gateway_wiring(tmp_path))
    assert b.completions == []


@pytest.mark.parametrize("value", ["ccg-eval-7", "A", "a.b_c:d-e", "a" * 128])
def test_a_run_id_the_broker_admits_is_not_refused_by_the_interpreter(monkeypatch, value):
    monkeypatch.setenv(I.RUN_ID_ENV, value)
    assert I.ModelRun._run_id() == value


@pytest.mark.parametrize("code,klass", [("run_unmatched", FailureClass.RUN_BOUND), ("run_bound_reached", FailureClass.RUN_BOUND), ("run_id_missing", FailureClass.RUN_BOUND)])
def test_a_key_holder_refusal_names_its_code_and_is_not_retried(tmp_path, code, klass):
    g, _ = world()
    refusal = (499, REFUSAL, json.dumps({"holderRefusal": code}).encode())
    b = HostedBroker([draft_reply()], hosted_replies=[refusal])
    with pytest.raises(ModelError, match=code) as e:
        run_question(g, b, gateway_wiring(tmp_path, toml=HOSTED_TOML))
    assert e.value.detail == {"reason": code, "class": klass.value} and len(b.hosted) == 1


# ------------------------------------------------------------------------------------------------------------------ the start-up check through the run

UNLISTED = GATEWAY_TOML.replace('base_url = "http://127.0.0.1:1234"', 'base_url = "http://127.0.0.1:4321"', 1)


def test_a_call_site_endpoint_the_installed_manifest_does_not_list_fails_the_run_naming_it_and_sends_nothing(tmp_path):
    g, _ = world()
    b = FakeBroker([draft_reply()])
    with pytest.raises(ModelError, match=r"http://127\.0\.0\.1:4321") as e:
        run_question(g, b, gateway_wiring(tmp_path, toml=UNLISTED))
    assert e.value.detail == {"endpoints": ["http://127.0.0.1:4321"]} and b.requests == []


def test_the_check_runs_when_the_gateway_is_built_even_without_a_prior_bound_model(tmp_path):
    b = FakeBroker([draft_reply()])
    run = I.ModelRun(b, SYSTEM, ("r",), gateway_wiring(tmp_path, toml=UNLISTED))
    with pytest.raises(ModelError, match=r"4321"):
        run.complete(I.COMPONENT, [{"role": "user", "content": "x"}], I.SAMPLING)
    assert b.completions == []


def test_a_summary_only_run_is_checked_too(tmp_path):
    b = FakeBroker(["x"])
    with pytest.raises(ModelError, match=r"4321"):
        summarize(b_notice(), I.ModelRun(b, SYSTEM, ("r",), gateway_wiring(tmp_path, toml=UNLISTED)))
    assert b.requests == []


def test_a_manifest_that_lists_more_than_the_call_sites_use_starts(tmp_path):
    g, _ = world()
    assert prov_of(run_question(g, FakeBroker([draft_reply()]), gateway_wiring(tmp_path)))["endpoint"] == "local"      # the helper manifest also lists the unused hosted entry


def test_a_manifest_missing_a_hosted_endpoint_the_call_site_uses_fails_the_start(tmp_path):
    g, _ = world()
    local_only = MANIFEST.split("  hosted:")[0] + "  hosted: []\nrepos:\n  - {repoId: shop, path: ., policy: {egress: hosted}}\n"
    b = HostedBroker([draft_reply()])
    with pytest.raises(ModelError, match=r"api\.anthropic\.com:443"):
        run_question(g, b, gateway_wiring(tmp_path, toml=HOSTED_TOML, manifest=local_only))
    assert b.requests == []


def test_the_default_wiring_reads_the_installed_manifest_as_root_owned(tmp_path, monkeypatch):
    """The conftest replaces ``default_wiring`` in the imported module; a fresh copy of the module file is the production one."""
    import importlib.util
    from ccg.gateway.manifestmarkers import DEFAULT_MANIFEST
    spec = importlib.util.spec_from_file_location("interpret_fresh", I.__file__)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "interpret_fresh", mod)
    spec.loader.exec_module(mod)
    mod.default_state_dir = lambda: tmp_path / "state"
    m = mod.default_wiring().manifest
    assert (str(m.path), set(m.trusted_uids), m.anchor) == (DEFAULT_MANIFEST, {0}, None)
