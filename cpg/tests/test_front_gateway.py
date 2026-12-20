"""D11 (S17, ``docs/plans/llm-gateway.md`` §3.4 "ccg path", §4): the interpreter's and the summary's model calls go through the gateway, and what the interpreter
produces is unchanged. Goldens are literals taken from the broker-direct implementation before the swap (its ``samplingHash``, ``cacheKey`` and request body) and, for the
body, a frozen copy of how that implementation built it. The one body difference is deliberate: the provider adapter adds nothing (FR-18), so ``stream: false`` is no longer sent
(LM Studio's default is no streaming).

    cd cpg && .venv/bin/python -m pytest tests/test_front_gateway.py
"""
from __future__ import annotations

import hashlib
import json
import logging

import pytest
from front_model_helpers import FINGERPRINT, MODEL, FakeBroker, GATEWAY_TOML, draft_reply, gateway_wiring
from test_front_documents import FrontReader, world
from test_front_interpret import FRONT_DIR, Q, SYSTEM, ask
from test_render import b_notice

from ccg.engine.answer_build import build_answer
from ccg.front import Front, ModelError
from ccg.front import interpret as I
from ccg.front.cache import key_of
from ccg.front.resolve import RESOLVER_VERSION
from ccg.front.summary import digest, summarize

QUESTION = "if I touch m.py::A who gets hit"
GOLDEN_SAMPLING_HASH = "b8aec053101d64e35199a6a0371e9c44"
GOLDEN_CACHE_KEY = "897944cd0bc8032132ff0c49ba06dfdb"                    # QUESTION, snapshot "snap1", FINGERPRINT
GOLDEN_BODY_SHA256 = "1df891284ccf98aca6e902b48e4ba9fcd96d6b41b313775e5ae89d869c8cedab"   # json.dumps of the pre-swap body for QUESTION without its ``stream`` key


def pre_swap_body(model_id, question):
    """The request body the broker-direct ``Interpreter.request_body`` built, frozen."""
    return {"model": model_id, "messages": [{"role": "system", "content": (FRONT_DIR / "prompts" / "interpret.txt").read_text(encoding="utf-8")},
                                            {"role": "user", "content": question}],
            "temperature": 0, "top_p": 1, "top_k": 0, "repeat_penalty": 1.0, "frequency_penalty": 0, "presence_penalty": 0, "max_tokens": 384, "seed": 0, "stream": False,
            "response_format": {"type": "json_schema", "json_schema": {"name": "interpret_draft", "strict": True,
                                                                         "schema": json.loads((FRONT_DIR / "grammar" / "interpret.json").read_text(encoding="utf-8"))}}}


def front_over(g, broker, wiring):
    """The front over ``broker``, its runs built over ``wiring`` (which the test can read back)."""
    return Front((g.repo,), lambda anchor, direction: build_answer(FrontReader(g), anchor, question=direction), interpreter=I.Interpreter(),
                 run_factory=I.run_factory(SYSTEM, (g.repo,), broker, wiring))


# ------------------------------------------------------------------------------------------------------------------ goldens: what the interpreter produces

def test_the_hashes_and_the_cache_key_are_the_pre_swap_literals():
    assert I.sampling_hash() == GOLDEN_SAMPLING_HASH
    assert key_of(QUESTION, "snap1", FINGERPRINT, I.prompt_hash(), I.grammar_hash(), I.sampling_hash(), RESOLVER_VERSION) == GOLDEN_CACHE_KEY


def test_the_request_body_the_broker_receives_is_the_pre_swap_body_without_stream():
    g, _ = world()
    broker = FakeBroker([draft_reply()])
    ask(g, broker, QUESTION)
    body = broker.completions[0][2]
    expected = pre_swap_body(MODEL["id"], QUESTION)
    del expected["stream"]
    assert body == expected and list(body) == list(expected)                                  # same keys, same order
    assert hashlib.sha256(json.dumps(body).encode()).hexdigest() == GOLDEN_BODY_SHA256


def test_the_provenance_of_a_fresh_interpretation_is_the_pre_swap_one():
    g, _ = world()
    prov = ask(g, FakeBroker([draft_reply()]), QUESTION)["interpretation"]["provenance"]
    assert prov["modelFingerprint"] == FINGERPRINT and prov["quantization"] == "Q4_K_M" and prov["endpoint"] == "local"
    assert (prov["samplingHash"], prov["temperatureMilli"], prov["resolverVersion"]) == (GOLDEN_SAMPLING_HASH, 0, RESOLVER_VERSION)
    assert (prov["promptHash"], prov["grammarHash"]) == (I.prompt_hash(), I.grammar_hash())
    assert set(prov) == {"modelFingerprint", "promptHash", "grammarHash", "samplingHash", "resolverVersion", "endpoint", "temperatureMilli", "quantization", "cacheKey", "cacheHit"}


def test_the_summary_request_is_the_pre_swap_body_without_stream():
    doc = b_notice()
    broker = FakeBroker([f"It lists {digest(doc)['items']} items."])
    summarize(doc, I.ModelRun(broker, "shop", ("r",)))
    body = broker.completions[0][2]
    prompt = (FRONT_DIR / "prompts" / "summary.txt").read_text(encoding="utf-8")
    assert body == {"model": MODEL["id"], "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": json.dumps(digest(doc), sort_keys=True)}],
                    "temperature": 0, "max_tokens": 200}


def test_the_call_is_audited_and_recorded_under_its_component_and_the_local_model(tmp_path):
    g, _ = world()
    wiring = gateway_wiring(tmp_path)
    broker = FakeBroker([draft_reply(), "one item."])
    front = front_over(g, broker, wiring)
    front.answer(Q, reader=FrontReader(g), summary=True)
    assert [(r[1]["component"], r[1]["purpose"], r[1]["endpoint"]) for r in broker.completions] == [("answer.interpret", "model-call", "http://127.0.0.1:1234"),
                                                                                                     ("answer.summarize", "model-call", "http://127.0.0.1:1234")]
    rows = wiring.records.attempts()
    assert [(r["component"], r["call_site"], r["provider"], r["model"], r["hosted"], r["outcome"]) for r in rows] == \
        [("answer.interpret", "ccg_interpret", "lmstudio", MODEL["id"], False, "ok"), ("answer.summarize", "ccg_summarize", "lmstudio", MODEL["id"], False, "ok")]
    assert all(r["scopes"] == (f"ccg:system:{SYSTEM}", f"ccg:repo:{g.repo}") for r in rows)


# ------------------------------------------------------------------------------------------------------------------ failure and retry behaviour

class Scripted(FakeBroker):
    """Answers each request from ``script`` (a list of reply dicts for ``_call``), then as the base class does."""

    def __init__(self, script, *a, **k):
        super().__init__(*a, **k)
        self.script = list(script)

    def _call(self, msg):
        return self.script.pop(0) if self.script else super()._call(msg)


def closed(reason):
    return {"decision": {"decision": "allow", "rule": "R1-LOCAL-ENDPOINT", "reason": None, "auditId": "c" * 32}, "response": None, "closeReason": reason}


@pytest.mark.parametrize("reason", ["upstream-error", "timeout", "response-too-large"])
def test_a_close_without_a_completed_exchange_is_retried_once(reason, caplog):
    g, _ = world()
    b = Scripted([closed(reason)], [draft_reply()])
    with caplog.at_level(logging.WARNING, logger="ccg.front.model"):
        assert ask(g, b)["interpretation"]["status"] == "resolved"
    assert len(b.requests) == 3 and [r.message for r in caplog.records].count("model call transport failure (GET /api/v0/models)") == 1


def test_two_closes_without_an_exchange_fail_the_call_as_not_answered():
    g, _ = world()
    b = Scripted([closed("timeout"), closed("timeout")], [draft_reply()])
    with pytest.raises(ModelError, match="did not answer") as e:
        ask(g, b)
    assert e.value.detail == {"status": None}


def test_a_rate_limit_is_not_retried_and_names_its_status():
    g, _ = world()
    b = FakeBroker([draft_reply()], statuses=[429])
    with pytest.raises(ModelError, match="HTTP 429") as e:
        ask(g, b)
    assert len(b.requests) == 1 and e.value.detail == {"status": 429}


def test_a_denial_names_the_rule_and_the_reason_in_the_detail():
    g, _ = world()
    with pytest.raises(ModelError, match="refused by egress policy") as e:
        ask(g, FakeBroker([draft_reply()], allow=False))
    assert e.value.detail == {"rule": "R6-STICKY-LOCAL", "reason": "sticky-local-only"}


def test_a_call_site_the_configuration_lacks_is_refused_by_the_gateway(tmp_path):
    g, _ = world()
    wiring = gateway_wiring(tmp_path, toml=GATEWAY_TOML.replace("[call_sites.ccg_interpret]", "[call_sites.other]"))
    b = FakeBroker([draft_reply()])
    f = front_over(g, b, wiring)
    with pytest.raises(ModelError, match="unknown_call_site") as e:
        f(Q, reader=FrontReader(g))
    assert e.value.detail == {"reason": "unknown_call_site"} and b.requests == []


def test_a_call_site_with_a_hosted_first_step_is_not_bound_here(tmp_path):
    g, _ = world()
    hosted = GATEWAY_TOML.replace('chain = ["lmstudio"]\nbind_loaded = true', 'chain = ["claude"]', 1).replace("[scope_sources", '''[providers.claude]
kind = "anthropic"
base_url = "https://api.hosted.example.com:443"
key_ref = "/var/lib/llmholder/keys/anthropic.key"
model = "claude-x"
pinned_models = ["claude-x"]
max_tokens_ceiling = 4096

[scope_sources''', 1)
    wiring = gateway_wiring(tmp_path, toml=hosted)
    b = FakeBroker([draft_reply()])
    f = front_over(g, b, wiring)
    with pytest.raises(ModelError, match="hosted") as e:
        f(Q, reader=FrontReader(g))
    assert b.requests == [] and isinstance(e.value, ModelError)


# ------------------------------------------------------------------------------------------------------------------ the fingerprint names the model called

class Swapping(FakeBroker):
    """The loaded model changes after the run's first residency read: the fingerprint is taken from the first, the gateway binds on the second."""

    def __init__(self, *a, after, **k):
        super().__init__(*a, **k)
        self.after, self.gets = after, 0

    def request(self, token, request, body=None):
        if request["target"]["path"] == "/api/v0/models":
            self.gets += 1
            if self.gets > 1:
                self.models = [self.after]
        return super().request(token, request, body)


def test_a_model_swapped_between_the_two_residency_reads_fails_the_call_instead_of_caching_under_the_wrong_fingerprint():
    g, _ = world()
    b = Swapping([draft_reply()], after={**MODEL, "id": "other/model"})
    front = front_for_cache(g, b)
    with pytest.raises(ModelError, match="different model answered") as e:
        front(Q, reader=FrontReader(g))
    assert e.value.detail == {"bound": MODEL["id"], "called": "other/model"} and b.completions[0][2]["model"] == "other/model"
    assert len(front._interpreter.cache) == 0                                                    # nothing was cached under qwen's key


OTHER = {**MODEL, "id": "zzz/other"}
OWN_SUMMARY_SITE = ('[providers.second]\nkind = "lmstudio"\nbase_url = "http://127.0.0.1:1234"\nmodel = "zzz/other"\n\n'
                    '[call_sites.ccg_summarize]\ncomponent = "answer.summarize"\nscopes = ["ccg:system:{{system}}"]\nchain = ["second"]\nbind_loaded = true\n'
                    'retry = {{ max = 1, on = ["connection", "timeout", "outage"] }}\n')


def test_a_summary_call_site_on_its_own_model_is_not_held_to_the_interpreters_bound_model(tmp_path):
    g, _ = world()
    head = GATEWAY_TOML.split("[call_sites.ccg_summarize]")[0]
    toml = head + OWN_SUMMARY_SITE.replace("{{system}}", "{system}")
    b = FakeBroker([draft_reply(), "one item."], models=(MODEL, OTHER))
    got = front_over(g, b, gateway_wiring(tmp_path, toml=toml)).answer(Q, reader=FrontReader(g), summary=True)
    assert [c[2]["model"] for c in b.completions] == [MODEL["id"], OTHER["id"]]
    assert got.summary is not None


def test_a_fallback_step_answering_with_another_model_says_a_different_model_answered(tmp_path):
    g, _ = world()
    toml = (GATEWAY_TOML.replace('[providers.lmstudio]', '[providers.second]\nkind = "lmstudio"\nbase_url = "http://127.0.0.1:1234"\nmodel = "zzz/other"\n\n[providers.lmstudio]')
            .replace('chain = ["lmstudio"]\nbind_loaded = true\nretry', 'chain = ["lmstudio", "second"]\nbind_loaded = true\nretry', 1))
    b = FakeBroker([draft_reply()], models=(MODEL, OTHER), statuses=[200, 200, 503, 200, 503])   # the first step's call fails twice (one retry), the second step answers
    with pytest.raises(ModelError, match="different model answered") as e:
        front_over(g, b, gateway_wiring(tmp_path, toml=toml))(Q, reader=FrontReader(g))
    assert e.value.detail["called"] == OTHER["id"]


def front_for_cache(g, broker):
    from test_front_interpret import front_for
    return front_for(g, broker)


def test_a_stable_model_passes_the_called_model_check():
    g, _ = world()
    b = Swapping([draft_reply()], after=MODEL)
    assert ask(g, b)["interpretation"]["provenance"]["modelFingerprint"] == FINGERPRINT


# ------------------------------------------------------------------------------------------------------------------ the sampler is the whole sampler

def test_a_call_site_setting_the_interpreter_does_not_pin_is_refused_before_anything_is_sent(tmp_path):
    g, _ = world()
    toml = GATEWAY_TOML.replace('bind_loaded = true\nretry', 'bind_loaded = true\nsettings = {{ stop = ["X"] }}\nretry', 1)
    b = FakeBroker([draft_reply()])
    with pytest.raises(ModelError, match="stop") as e:
        front_over(g, b, gateway_wiring(tmp_path, toml=toml))(Q, reader=FrontReader(g))
    assert e.value.detail == {"settings": ["stop"]} and not b.completions


def test_a_per_provider_setting_the_interpreter_does_not_pin_is_refused_too(tmp_path):
    g, _ = world()
    toml = GATEWAY_TOML.replace('bind_loaded = true\nretry', 'bind_loaded = true\nprovider_settings = {{ lmstudio = {{ min_p = 0.1 }} }}\nretry', 1)
    with pytest.raises(ModelError, match="min_p"):
        front_over(g, FakeBroker([draft_reply()]), gateway_wiring(tmp_path, toml=toml))(Q, reader=FrontReader(g))


def test_call_site_settings_the_interpreter_pins_are_accepted_and_overridden(tmp_path):
    g, _ = world()
    toml = GATEWAY_TOML.replace('bind_loaded = true\nretry', 'bind_loaded = true\nsettings = {{ temperature = 0.9, max_tokens = 5 }}\nretry', 1)
    b = FakeBroker([draft_reply()])
    front_over(g, b, gateway_wiring(tmp_path, toml=toml))(Q, reader=FrontReader(g))
    assert (b.completions[0][2]["temperature"], b.completions[0][2]["max_tokens"]) == (0, 384)


# ------------------------------------------------------------------------------------------------------------------ the cause is named

def test_no_installed_configuration_is_named_as_such_not_as_an_unknown_call_site(tmp_path):
    from llmgateway.config import ConfigSource
    from ccg.front.interpret import GatewayWiring
    g, _ = world()
    absent = GatewayWiring(ConfigSource(tmp_path / "nowhere" / "gateway.toml"), None, gateway_wiring(tmp_path / "x").records)
    b = FakeBroker([draft_reply()])
    with pytest.raises(ModelError, match="no usable owner configuration") as e:
        front_over(g, b, absent)(Q, reader=FrontReader(g))
    assert "unknown_call_site" not in str(e.value) and e.value.detail["reason"] and b.requests == []


def test_a_repository_name_that_normalizes_to_nothing_is_a_model_error_not_a_manifest_error(tmp_path):
    run = I.ModelRun(FakeBroker([draft_reply()]), "shop", ("!!!",), gateway_wiring(tmp_path))
    with pytest.raises(ModelError):
        run.complete("answer.interpret", [{"role": "user", "content": "q"}], {"temperature": 0})
    with pytest.raises(ModelError):
        I.ModelRun(FakeBroker([draft_reply()]), "shop", ("!!!",), gateway_wiring(tmp_path / "b")).bound_model()


# ------------------------------------------------------------------------------------------------------------------ no transport of its own

def test_the_interpreter_module_names_no_transport_but_the_brokers_and_opens_no_socket():
    import ast
    tree = ast.parse((FRONT_DIR / "interpret.py").read_text(encoding="utf-8"))
    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    from_names = {(n.module, a.name) for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    assert not imported & {"socket", "http", "http.client", "urllib", "urllib.request", "requests", "httpx", "ssl"}
    assert not {name for _, name in from_names if "Transport" in name} - {"BrokerTransport"}
    assert not {mod for mod, _ in from_names if mod in {"llmgateway.transport", "llmgateway.client", "socket", "http.client", "urllib.request"}}
    assert ("ccg.gateway.brokertransport", "BrokerTransport") in from_names
