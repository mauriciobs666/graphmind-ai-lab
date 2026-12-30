"""The interpreter of the plain-language front (C-1001 P1-26 behaviours (2), (4), (6); ``docs/plans/connected-code-graph-p1-ml.md`` §4.2, ``-egress-spec3.md`` §2.1).

For free prose (what the deterministic parsers did not read) one model call, through the egress broker and nothing else, extracts an ``InterpretDraft`` (spans, never ids).
The reply is grammar-constrained by LM Studio's ``response_format`` ``json_schema`` (``grammar/interpret.json``; for GGUF models LM Studio's documentation says llama.cpp's
grammar-based sampling enforces it, and it warns that models under 7B are not all capable of it) and validated against that same schema here. A reply that is not valid
JSON, or does not validate, is **not repaired by a second call**: the question is read as naming nothing (:class:`Interpretation` with ``draft=None``). The fabrication
guard (every span a verbatim substring of the question) lives in ``ccg.front.resolve`` and runs on every draft, cached or fresh.

* **Run.** :class:`ModelRun` is one question's broker ``answer`` run: opened at the first model call (a loaded-models read, a completion, a summary) and reused for every later
  one, never opened for a question the parsers resolve; :meth:`ModelRun.close` closes it. Every call goes through the gateway (``llmgateway.Gateway`` over
  ``ccg.gateway.brokertransport.BrokerTransport``) and so through the broker, nothing else: a broker that is absent, latched or refusing fails the call with :class:`ModelError`;
  there is no direct connection in this module. The provider, model, endpoint and retry rule come from the owner's gateway configuration, the call sites :data:`CALL_SITES`.
* **Sampling.** :data:`SAMPLING` is the one table both the request settings and ``samplingHash`` are built from; the request carries it, so it overrides a call site's own settings.
  The configured call site retries once on ``connection``, ``timeout`` and ``outage`` (no completed exchange, or a 5xx); every failed exchange is logged.
* **Hosted.** A call site whose first step is hosted is bound with no residency read: the provider pins the exact model id, and the fingerprint is ``<provider kind>|<model id>``.
  ``endpoint`` in the provenance is ``hosted`` or ``local`` from the bound step, and every fingerprinted call is checked against the gateway's own record of it (a fallback to the other
  kind fails the call); a hosted interpretation has no ``quantization`` and is not comparable with a local one (the answer schema's ``hosted`` shape). A hosted step sends :func:`hosted_grammar` and :data:`HOSTED_SAMPLING` (``samplingHash`` follows the sampler sent; ``grammarHash`` stays the full file's, which still validates every reply). ``CCG_GATEWAY_RUN_ID`` is the
  run id of every request.
* **Simple key mode** (``docs/plans/simple-hosted-key.md`` §3.5). A step whose provider has ``wire_profile = "haiku-5-5"`` uses :data:`HAIKU_55_SAMPLING`, and its provenance says what was
  sent (``settingsSent``, answer schema 1.5). Only the model that was asked may answer. A refusal or failure of such a call says why, what helps and that no other model was used.
  The first use of a run runs :func:`ccg.gateway.startup.check` (the call-site endpoints against the installed manifest's allow-list).
* **Provenance.** The fingerprint ``id|publisher|arch|quantization|loaded_context_length`` is read from the loaded-models record (``LoadedModel.raw``) at call time (the bound model is
  the one the gateway binds: the configured model when loaded, else the first loaded chat model); the prompt and grammar hashes are sha256 of the files; ``cacheKey`` is :func:`ccg.front.cache.key_of`.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from ccg import answer
from ccg.broker.client import BrokerClient, BrokerError, BrokerUnavailable, Decision, RunGrant
from ccg.front import cache as cache_mod
from ccg.front.draft import Draft, Group, Reading, Span
from ccg.front.errors import ModelError
from ccg.front.resolve import RESOLVER_VERSION
from ccg.gateway.brokertransport import BrokerTransport
from ccg.gateway import startup
from ccg.gateway.simplesettings import UNUSABLE, SimpleSettings, simple_settings
from ccg.gateway.manifestmarkers import ManifestMarkers, repo_scope
from ccg.manifest import ManifestError
from llmgateway.config import DEFAULT_PATH, ConfigError, ConfigSource, GatewayConfig, resolve_path
from llmgateway.engine import DEFAULT_TIMEOUT_S, Gateway
from llmgateway.failures import REFUSAL_CONTENT_TYPE, REFUSAL_STATUS
from llmgateway.load import LoadResidency, Residency, bind_loaded
from llmgateway.policy import PolicyRefused, ScopeMarkerSource, resolve
from llmgateway.providers import REGISTRY
from llmgateway.records import RecordStore
from llmgateway.service import default_state_dir
from llmgateway.types import IDENT, CallFailed, FailureClass, GatewayError, Request

HERE = Path(__file__).resolve().parent
COMPONENT = "answer.interpret"
#: the call site (a ``[call_sites.<name>]`` table of the owner's gateway configuration) each ccg component calls through; the table names the component recorded and audited
CALL_SITES: dict[str, str] = {"answer.interpret": "ccg_interpret", "answer.summarize": "ccg_summarize"}
#: the sampler of the interpreter (``-p1-ml.md`` §4.2): the request body and ``samplingHash`` both come from this table. Every parameter LM Studio's chat-completions
#: documentation lists that shapes decoding is sent explicitly at its neutral value (``top_k`` 0 and ``repeat_penalty`` 1.0 are the llama.cpp "off" values), so a model
#: preset's own default is never in effect. ``min_p`` is not in that documentation's list, so it is not sent.
SAMPLING: dict[str, int | float] = {"temperature": 0, "top_p": 1, "top_k": 0, "repeat_penalty": 1.0, "frequency_penalty": 0, "presence_penalty": 0,
                                    "max_tokens": 384, "seed": 0}
#: the fractional parameters, hashed in milli-units as ``<name>_milli`` (the temperature is hashed first-class)
MILLI_PARAMS = frozenset({"top_p", "repeat_penalty", "frequency_penalty", "presence_penalty"})
#: the sampler of a *hosted* step (``docs/plans/llm-gateway-hosted-ccg.md`` §3A): Anthropic's adapter has wire fields for ``top_p`` and ``top_k``, and the newer models refuse them, so only these two are sent
HOSTED_SAMPLING: dict[str, int | float] = {"temperature": 0, "max_tokens": 384}
#: the provider table's ``wire_profile`` of the simple key mode, and the sampler of its step: ``temperature`` 1 is the provider's own fixed value (the adapter sends none) and ``thinking`` 0
#: says that it is switched off (the adapter does it, so it is hashed and recorded, not requested)
HAIKU_55 = "haiku-5-5"
HAIKU_55_SAMPLING: dict[str, int | float] = {"temperature": 1, "max_tokens": 384, "thinking": 0}
#: the schema keywords Anthropic's structured outputs answer 400 to (its schema-rules page): string and array-size limits and the numeric constraints it names (``minimum``, ``maximum``, ``multipleOf``); ``$schema`` is dropped defensively. The full grammar still validates every reply here.
HOSTED_UNSUPPORTED = frozenset({"minLength", "maxLength", "maxItems", "minimum", "maximum", "multipleOf", "$schema"})
#: keys whose value maps *names* to subschemas (a property may be called ``maxLength``) and keys whose value is data, not schema: neither is read as keywords
_NAME_MAPS = frozenset({"properties", "$defs", "definitions"})
_DATA_KEYS = frozenset({"enum", "const", "default", "examples", "required"})
#: a free-prose question longer than this is refused before a hosted send, so the body provably fits the holder's run bound (plan §4)
HOSTED_QUESTION_LIMIT = 1000
RETRIES = 1
#: the environment variable the harness or a human session names the gateway run id in; it rides every call as the request's ``run_id`` (the holder's per-run token bound
#: matches it, and a hosted call no bound matches is refused there)
RUN_ID_ENV = "CCG_GATEWAY_RUN_ID"
# a private copy of the broker's run-id pattern (importing ccg.broker.policy would load the broker's outbound exchange into this process); tests/test_front_run_id_pattern.py pins the two equal
GATEWAY_RUN_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
#: the failure classes one retry covers (the configured call sites' ``retry.on`` says the same; the loaded-models read has no call site, so this is its rule)
RETRY_ON = frozenset({FailureClass.CONNECTION, FailureClass.TIMEOUT, FailureClass.OUTAGE})
LOG = logging.getLogger("ccg.front.model")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prompt_text() -> str:
    return (HERE / "prompts" / "interpret.txt").read_text(encoding="utf-8")


def grammar() -> dict[str, Any]:
    return json.loads((HERE / "grammar" / "interpret.json").read_text(encoding="utf-8"))


def _strip(node: Any) -> Any:
    if isinstance(node, list):
        return [_strip(v) for v in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key in HOSTED_UNSUPPORTED:
            continue
        if key in _NAME_MAPS and isinstance(value, dict):
            out[key] = {name: _strip(sub) for name, sub in value.items()}
        else:
            out[key] = value if key in _DATA_KEYS else _strip(value)
    return out


def hosted_grammar(schema: dict[str, Any] | None = None) -> dict[str, Any]:
    """``schema`` (default: the grammar file) with the :data:`HOSTED_UNSUPPORTED` keywords removed everywhere they are keywords; a copy."""
    return _strip(grammar() if schema is None else schema)


def check_hosted_question(question: str) -> None:
    """:class:`ModelError` (echoing none of the question) for a question a hosted step is not sent: over :data:`HOSTED_QUESTION_LIMIT` characters, or not encodable as UTF-8 (a lone surrogate)."""
    if len(question) > HOSTED_QUESTION_LIMIT:
        raise ModelError(f"the question is longer than {HOSTED_QUESTION_LIMIT} characters, which a hosted model is not sent")
    try:
        question.encode("utf-8")
    except UnicodeEncodeError:
        raise ModelError("the question cannot be encoded as UTF-8, so it is not sent to a hosted model") from None


def hosted_sampler() -> dict[str, int | float]:
    return dict(HOSTED_SAMPLING)


def _sampling_of(model: Mapping[str, Any]) -> dict[str, int | float]:
    """The sampler that is hashed and recorded for the bound ``model``."""
    if not model.get("hosted"):
        return SAMPLING
    return HAIKU_55_SAMPLING if model.get("profile") == HAIKU_55 else HOSTED_SAMPLING


def _same_model(asked: Any, answered: str) -> bool:
    """The model that was asked, or the dated name of its snapshot."""
    return isinstance(asked, str) and re.fullmatch(re.escape(asked) + r"(-[0-9]{8})?", answered) is not None


def prompt_hash() -> str:
    return _sha256(HERE / "prompts" / "interpret.txt")


def grammar_hash() -> str:
    return _sha256(HERE / "grammar" / "interpret.json")


def sampling_hash(sampling: dict[str, int | float] | None = None) -> str:
    """``ccg.answer.sampling_hash`` over the sampler: the temperature in milli-units, every other parameter as an integer (the :data:`MILLI_PARAMS` in milli-units as ``<name>_milli``)."""
    s = dict(SAMPLING if sampling is None else sampling)
    temperature = s.pop("temperature")
    params = {(f"{k}_milli" if k in MILLI_PARAMS else k): round(v * 1000) if k in MILLI_PARAMS else int(v) for k, v in s.items()}
    return answer.sampling_hash(round(temperature * 1000), params)


def fingerprint(model: dict[str, Any]) -> str:
    """A local model: ``id|publisher|arch|quantization|loaded_context_length`` of its loaded-models record. A hosted model (:meth:`ModelRun.bound_model` builds its record without
    a residency read; the provider pins the exact id) is ``<provider kind>|<model id>``."""
    if model.get("hosted"):
        return f"{model['kind']}|{model['id']}"
    return "|".join(str(model.get(k, "")) for k in ("id", "publisher", "arch", "quantization", "loaded_context_length"))


@dataclass(frozen=True)
class GatewayWiring:
    """What a run builds its ``Gateway`` from: the owner configuration (re-read and owner-checked per call), the scope-marker source, the record sink and the installed manifest the start-up check compares the configuration with."""
    config: ConfigSource | GatewayConfig
    markers: ScopeMarkerSource | None
    records: Any
    manifest: startup.InstalledManifest
    #: the simple key mode's files when the configuration is that of the private folder, else None
    simple: SimpleSettings | None = None

    def current(self) -> GatewayConfig:
        return self.config.get() if isinstance(self.config, ConfigSource) else self.config


def _is_there(path: str) -> bool:
    """Also when it may not be looked at, or is a dangling link: an installation that is broken is reported, never passed over."""
    try:
        os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        pass
    return True


def default_wiring() -> GatewayWiring:
    """The installed configuration (``LLMGATEWAY_CONFIG``, or ``/etc/llmgateway/gateway.toml`` when it is there) with the installed manifest, both root-owned; else the simple key mode's two
    files in the owner's private folder, which the account itself may own at that one place. The record store is the caller's own."""
    path, records = resolve_path(library=True), RecordStore(default_state_dir())
    if path != DEFAULT_PATH or _is_there(path):
        return GatewayWiring(ConfigSource(path), ManifestMarkers(), records, startup.InstalledManifest())
    simple = simple_settings()
    return GatewayWiring(ConfigSource(simple.config, simple.trusted_uids), ManifestMarkers(simple.manifest, simple.trusted_uids), records,
                         startup.InstalledManifest(simple.manifest, simple.trusted_uids), simple)


#: where the clients cut a message (``clients/common.py``); a remedy after that would be lost
MESSAGE_LIMIT = 300
_SAVE_KEY = "The owner saves one with `llm-gateway/bin/simple-key key`."
_NO_OTHER = "No other model was used."
_NO_BROKER = "the egress broker is not reachable, so no model call is made. Start it with `cpg/infra/ccg-broker.sh start`; an agent may do this."
#: per ``simpleKeyReason`` of the broker (``ccg.broker.simplekey.REASONS``): what comes before its own ``simpleKeyDetail``, and the remedy where that has none
_REFUSED = {"no-key": ("no usable key (key_missing): ", ""), "test-key": ("no usable key (key_missing): ", ""), "unsafe-key": ("no usable key (key_missing): ", _SAVE_KEY),
            "code-changed": ("", ""), "limits-not-set": ("", ""), "limits-unreadable": ("", ""), "month-limit": ("", ""), "not-recorded": ("", "Ask again; if it stays, the owner checks that file."),
            "not-a-ccg-request": ("the broker sent nothing (body_invalid): ", "Run `cpg/infra/ccg-broker.sh restart` and restart ccg's client: one of them runs older code.")}
_FAILED = {FailureClass.AUTH: ("key-rejected", "the hosted provider rejected the saved key (HTTP {}). The owner saves a valid one with `llm-gateway/bin/simple-key key`."),
           FailureClass.OUT_OF_CREDIT: ("no-credit", "no credit is left at the hosted provider, or its spending limit is reached (HTTP {}). The owner adds credit or raises the limit there."),
           FailureClass.RATE_LIMIT: ("temporary", "the hosted provider did not answer the question (HTTP {}). Ask again later.")}
_FAILED |= {FailureClass.PERMISSION: _FAILED[FailureClass.AUTH], **dict.fromkeys(RETRY_ON, _FAILED[FailureClass.RATE_LIMIT])}


def _shortened(text: str, room: int) -> str:
    """At most ``room`` characters. The middle goes: a cause comes first and its remedy last."""
    if len(text) <= room:
        return text
    tail = min(room * 2 // 3, 110)
    return text[:room - tail - 3] + "..." + text[-tail:]


def _message(cause: str, *then: str) -> str:
    """``cause`` and the sentences after it, within :data:`MESSAGE_LIMIT`; only the cause is shortened."""
    rest = "".join(f" {s}" for s in then if s)
    if rest and not cause.endswith("."):
        cause += "."
    return _shortened(cause, MESSAGE_LIMIT - len(rest)) + rest


class _Tap:
    """Between :class:`BrokerTransport` and the broker client: keeps what the last exchanges said, which the gateway's failure classes alone do not carry (the broker's error
    code, the refusing rule, the HTTP status), and logs each failed exchange. ``_call`` is the one method ``BrokerTransport`` uses."""

    def __init__(self, broker: Any):
        self._broker = broker
        self.reset()

    def reset(self) -> None:
        self.error: BrokerError | BrokerUnavailable | None = None
        self.denial: Decision | None = None
        self.status: int | None = None
        self.sent_model: Any = None
        self.haiku_55 = False                                               # the last request was built with that profile, the only one that sends `thinking`
        self.simple_key_reason: str | None = None
        self.simple_key_detail = ""

    def _refusal(self, resp: Mapping[str, Any]) -> None:
        """Keep what the broker's simple key mode says about a call it did not send; the gateway keeps only the code of the key holder's form."""
        if (resp["status"], resp["contentType"]) != (REFUSAL_STATUS, REFUSAL_CONTENT_TYPE):
            return
        try:
            said = json.loads(base64.b64decode(resp["bodyB64"]))
        except ValueError:
            return
        reason = said.get("simpleKeyReason") if isinstance(said, dict) else None
        if isinstance(reason, str) and reason in _REFUSED:                  # a provider could send this form too: only known reasons, and nothing that cannot be printed
            self.simple_key_reason = reason
            self.simple_key_detail = "".join(c for c in " ".join(str(said.get("simpleKeyDetail") or "").split()) if c.isprintable())

    def _call(self, msg: dict) -> dict:
        self.reset()
        body = msg.get("body")
        if isinstance(body, dict) and msg["request"]["target"]["method"] == "POST":
            self.sent_model, self.haiku_55 = body.get("model"), "thinking" in body
        try:
            reply = self._broker._call(msg)
        except (BrokerUnavailable, BrokerError) as exc:
            self.error = exc
            raise
        decision, resp = reply["decision"], reply.get("response")
        if decision["decision"] != "allow":
            self.denial = Decision(decision["decision"], decision["rule"], decision["reason"], decision["auditId"])
        elif resp is None or resp["status"] >= 500:
            target = msg["request"]["target"]
            LOG.warning("model call transport failure (%s %s)", target["method"], target["path"])
        self.status = resp["status"] if resp else None
        if resp:
            self._refusal(resp)
        return reply


class ModelRun:
    """One question's broker run and its model calls (opened lazily, reused, closed by :meth:`close`). ``broker`` is a ``BrokerClient`` (or a double of its ``open_run``,
    ``close_run`` and ``_call``); ``wiring`` defaults to :func:`default_wiring`, built at the first call."""

    def __init__(self, broker: BrokerClient, system: str | None, repos: Sequence[str], wiring: GatewayWiring | None = None):
        self._broker, self._system, self._repos, self._wiring = broker, system, tuple(repos), wiring
        self._grant: RunGrant | None = None
        self._model: dict[str, Any] | None = None
        self._tap = _Tap(broker)
        self._transport = BrokerTransport(self._tap, lambda: self._grant.token)  # type: ignore[arg-type,union-attr]
        self._gateway: Gateway | None = None
        self._started = False
        self.opened = 0

    def _open(self) -> None:
        if self._grant is None:
            if not self._system or not self._repos:
                raise ModelError("no system with repositories is known, so no model run can be opened")
            try:
                self._grant = self._broker.open_run("answer", self._system, "*")
            except BrokerUnavailable as exc:
                raise ModelError(_NO_BROKER, detail={"cause": type(exc).__name__}) from None
            except BrokerError as exc:
                raise self._noted(ModelError(f"the egress broker refused the run ({exc.code})", detail={"cause": exc.code})) from None
            self.opened += 1

    @staticmethod
    def _run_id() -> str | None:
        """``CCG_GATEWAY_RUN_ID`` (unset or empty: no run id), read at each call; a value the gateway or the broker would refuse as a run id is a :class:`ModelError` before any send."""
        value = os.environ.get(RUN_ID_ENV) or None
        if value is not None:
            try:
                Request("x", (), run_id=value)
                if not GATEWAY_RUN_ID_RE.fullmatch(value):                   # the broker nulls any other id, and the holder would then refuse the call as run_id_missing
                    raise ValueError(value)
            except ValueError:
                raise ModelError(f"{RUN_ID_ENV} is not a valid gateway run id: 1-128 characters of letters, digits, '.', '_', ':' and '-', starting with a letter or digit") from None
        return value

    @property
    def endpoint(self) -> str:
        """``hosted`` or ``local``: the bound step's kind, which :meth:`complete` checks against the gateway's own record of every call it makes for the fingerprinted interpretation."""
        return "hosted" if (self._model or {}).get("hosted") else "local"

    def _scopes(self) -> tuple[str, ...]:
        return tuple(repo_scope(r) for r in self._repos)

    def _wired(self) -> GatewayWiring:
        if self._wiring is None:
            try:
                self._wiring = default_wiring()
            except (GatewayError, OSError) as exc:
                raise ModelError("the model gateway cannot be set up", detail={"cause": type(exc).__name__}) from None
        return self._wiring

    def _config(self, wiring: GatewayWiring) -> GatewayConfig:
        """The owner configuration, or the cause when there is none to trust: a file that is absent, or not owner-protected, leaves no call site to call through. The first
        use of a run also runs the start-up check (every call-site endpoint is in the installed manifest's allow-list); a failed check is a failed start, repeated on the next call.
        In the simple key mode every call checks that no second model can answer: the file is read again for each, and may have changed since the last."""
        try:
            config = wiring.current()
        except ConfigError as exc:
            raise self._fail(exc) from None
        if not config.protected:
            raise self._noted(ModelError("the model gateway has no usable owner configuration (gateway.toml absent or not owner-protected)", detail={"reason": config.reason[:120]}))
        try:
            if not self._started:
                startup.check(config, wiring.manifest, CALL_SITES.values())
            if wiring.simple is not None:
                startup.check_one_model(config, CALL_SITES.values())
        except startup.StartupError as exc:
            raise self._noted(ModelError(str(exc), detail={"endpoints": list(exc.endpoints)}), otherwise=UNUSABLE) from None
        self._started = True
        return config

    def _noted(self, error: ModelError, *then: str, otherwise: str | None = None) -> ModelError:
        """``error`` with the sentences after it and, in the simple key mode, what the owner still has to do about ccg's settings (``otherwise`` when nothing is found): a refusal may
        come from settings that moved on."""
        fault = self._wiring.simple.fault() or otherwise if self._wiring is not None and self._wiring.simple is not None else None
        if fault is None and not any(then):
            return error
        return ModelError(_message(str(error), *then, fault or ""), detail={**error.detail, **({"settings": fault} if fault else {})})

    def _fail_simple_key(self, exc: Exception) -> ModelError | None:
        """The failure of a hosted call of the simple key mode; None for any other. The classes are the gateway's own, which tells no credit from other 400 and 429 replies.
        A ``simpleKeyReason`` comes from a broker in that mode, whatever configuration is read here; what the provider answered concerns the saved key in that wiring only."""
        tap = self._tap
        if tap.simple_key_reason is not None:
            before, remedy = _REFUSED[tap.simple_key_reason]
            detail = {"reason": tap.simple_key_reason, "simpleKeyDetail": tap.simple_key_detail}
            return self._noted(ModelError(before + (tap.simple_key_detail or tap.simple_key_reason), detail=detail), remedy, _NO_OTHER)
        if self._wiring is None or self._wiring.simple is None or not tap.haiku_55 or tap.error is not None or tap.denial is not None or getattr(exc, "code", None):
            return None
        failure = getattr(exc, "failure_class", None)
        cause, text = _FAILED.get(failure, ("rejected", "the hosted provider refused the request, or its reply could not be used (HTTP {})."))
        error = ModelError(_message(text.format(tap.status or "none"), _NO_OTHER), detail={"cause": cause, "status": tap.status})
        return error if cause == "temporary" else self._noted(error)

    def _fail(self, exc: Exception) -> ModelError:
        """The :class:`ModelError` for a failed call."""
        simple = self._fail_simple_key(exc)
        if simple is not None:
            return simple
        error = self._fail_other(exc)
        if self._wiring is None or self._wiring.simple is None or getattr(exc, "failure_class", None) in RETRY_ON:
            return error
        return self._noted(error, _NO_OTHER if self._tap.denial is not None or isinstance(exc, PolicyRefused) else "", otherwise=UNUSABLE if isinstance(exc, ConfigError) else None)

    def _fail_other(self, exc: Exception) -> ModelError:
        """The :class:`ModelError` for a gateway failure, worded as the broker-direct call worded it."""
        tap = self._tap
        if isinstance(tap.error, BrokerUnavailable):
            return ModelError(_NO_BROKER, detail={"cause": type(tap.error).__name__})
        if isinstance(tap.error, BrokerError):
            return ModelError(f"the egress broker refused the call ({tap.error.code})", detail={"cause": tap.error.code})
        if tap.denial is not None:
            return ModelError(tap.denial.refusal(), detail={"rule": tap.denial.rule, "reason": tap.denial.reason})
        if isinstance(exc, PolicyRefused) and exc.reason == "restricted_hosted" and self._wiring is not None and self._wiring.simple is not None:
            return ModelError("a codebase of this system is marked local-only, so nothing is sent to the hosted model (restricted_hosted).", detail={"reason": exc.reason})
        if isinstance(exc, PolicyRefused):
            return ModelError(f"the model gateway refused the call ({exc.reason})", detail={"reason": exc.reason})
        failure = getattr(exc, "failure_class", None)
        code = getattr(exc, "code", None)
        if code:                                                            # a key-holder refusal (run_unmatched, run_bound_reached, ...): the code is the cause
            return ModelError(f"the model gateway refused the call ({code})", detail={"reason": code, "class": getattr(failure, "value", None)})
        if failure is FailureClass.REJECTED and self.endpoint == "hosted":
            return ModelError(f"the hosted provider rejected the request (HTTP {tap.status}); the schema keywords and sampler parameters it is known to refuse are removed by design, so this is unexpected: read the key holder's call log (status and tokens)",
                              detail={"cause": "rejected", "status": tap.status})
        if failure in RETRY_ON:
            return ModelError("the model endpoint did not answer", detail={"status": tap.status})
        if failure is FailureClass.MODEL_NOT_LOADED:
            return ModelError("the model endpoint reports no loaded chat model", detail={"endpoint": "local"})
        if tap.status == 200:
            return ModelError("the model endpoint sent a reply that is not a usable chat completion")
        if tap.status is not None:
            return ModelError(f"the model endpoint answered HTTP {tap.status}", detail={"status": tap.status})
        return ModelError(f"the model gateway failed the call ({getattr(failure, 'value', type(exc).__name__)})", detail={"cause": type(exc).__name__})

    def _the_gateway(self) -> Gateway:
        if self._gateway is None:
            wiring = self._wired()
            self._config(wiring)                                            # the start-up check runs when the Gateway is built
            self._gateway = Gateway(wiring.config, self._transport, wiring.records, marker_source=wiring.markers, residency=LoadResidency(self._transport))
        return self._gateway

    def bound_model(self, component: str = COMPONENT) -> dict[str, Any]:
        """The loaded model's record (``LoadedModel.raw``) the gateway binds for ``component``'s call site, read once per run and shared by the interpreter and the summary."""
        if self._model is not None:
            return self._model
        self._open()
        wiring = self._wired()
        self._tap.reset()
        try:
            config = self._config(wiring)
            resolution = resolve(config, Request(CALL_SITES[component], (), scopes=self._scopes()), wiring.markers)
            step = resolution.chain[0]
            site, pconf = config.call_sites[resolution.call_site], config.providers[step.provider]
            if step.hosted:                                                 # no residency to read: the provider pins the exact model id (FR-9), which is the identity
                model_id = step.model or pconf.get("model")
                if not isinstance(model_id, str) or not model_id:
                    raise ModelError(f"the call site {resolution.call_site!r} names a hosted provider with no model")
                self._model = {"id": model_id, "hosted": True, "kind": str(pconf.get("kind", "")), "provider": step.provider, "profile": pconf.get("wire_profile")}
                return self._model
            residency = Residency(self._transport, REGISTRY.get(pconf.get("kind", "")), step.provider, pconf, component=resolution.component, scopes=resolution.scopes,
                                  run_id=self._run_id(), timeout_s=float(site.get("timeout_s", pconf.get("timeout_s", DEFAULT_TIMEOUT_S))))
            for attempt in range(RETRIES + 1):
                try:
                    loaded = residency.loaded()
                    break
                except CallFailed as exc:
                    if attempt == RETRIES or exc.failure_class not in RETRY_ON:
                        raise
            self._model = dict(bind_loaded(loaded, step.model or pconf.get("model")).raw)
        except (GatewayError, OSError, ManifestError) as exc:
            raise self._fail(exc) from None
        return self._model

    def complete(self, component: str, messages: Sequence[Mapping[str, Any]], settings: Mapping[str, Any], response_format: Mapping[str, Any] | None = None) -> str:
        """One chat completion through ``component``'s call site; the reply's message content."""
        self._open()
        gateway = self._the_gateway()
        self._tap.reset()
        try:
            self._require_pinned(self._config(self._wired()), CALL_SITES[component], settings)
            reply = gateway.call(Request(CALL_SITES[component], tuple(messages), scopes=self._scopes(), run_id=self._run_id(), settings=settings, response_format=response_format))
        except (GatewayError, OSError, ManifestError) as exc:
            raise self._fail(exc) from None
        if component == COMPONENT and self._model is not None and (self._tap.sent_model != self._model.get("id") or reply.hosted != self._model.get("hosted", False)):
            # only the interpretation is fingerprinted
            raise ModelError("a different model answered than the one bound for this run's fingerprint",
                             detail={"bound": self._model.get("id"), "called": self._tap.sent_model if isinstance(self._tap.sent_model, str) else None})
        if self._tap.haiku_55 and not _same_model(self._tap.sent_model, reply.model):
            name = reply.model if IDENT.fullmatch(reply.model) else "a name that cannot be shown"
            raise ModelError(_message(f"another model than {self._tap.sent_model} answered ({name}), so its reply is not used. The spending record has the call, its cost unknown."),
                             detail={"cause": "other-model", "asked": self._tap.sent_model, "answered": name})
        content = reply.message.get("content")
        if not isinstance(content, str):
            raise ModelError("the model endpoint's reply has no text")
        return content

    @staticmethod
    def _require_pinned(config: GatewayConfig, call_site: str, settings: Mapping[str, Any]) -> None:
        """Every generation setting that reaches the body is one ``settings`` pins (and so ``samplingHash`` covers): a call site naming another would change decoding unrecorded."""
        site = config.call_sites.get(call_site) or {}
        named = set(site.get("settings") or {})
        for per_provider in (site.get("provider_settings") or {}).values():
            named |= set(per_provider or {})
        extra = sorted(named - set(settings))
        if extra:
            raise ModelError(f"the call site {call_site!r} sets {', '.join(extra)}, which the interpreter's sampler does not pin", detail={"settings": extra})

    def close(self) -> None:
        grant, self._grant = self._grant, None
        if grant is not None:
            try:
                self._broker.close_run(grant.token)
            except Exception:  # noqa: BLE001 - closing is best effort; the run also expires
                LOG.warning("closing the model run failed")


def run_factory(system: str | None, repos: tuple[str, ...], broker: BrokerClient | None = None, wiring: GatewayWiring | None = None):
    """``() -> ModelRun``: a fresh run per question over the broker client (the default socket unless ``broker`` is given); no connection is made until the first call."""
    return lambda: ModelRun(broker or BrokerClient(), system, tuple(repos), wiring)


def _no_constant(name: str):
    raise ValueError(name)


@dataclass(frozen=True)
class Interpretation:
    """``draft`` is None when the reply was unusable (not JSON, or not valid against the grammar); ``provenance`` is the answer's ``interpretation.provenance``."""
    draft: Draft | None
    provenance: dict[str, Any]


def to_draft(reply: dict[str, Any]) -> Draft | None:
    try:
        return Draft(reply["useCase"], reply["direction"],
                     tuple(Group(tuple(Span(s["text"], s["kindHint"]) for s in g["spans"])) for g in reply["anchors"]),
                     scope=reply["scope"], readings=tuple(Reading(r["useCase"], r["direction"]) for r in reply["readings"]))
    except (KeyError, TypeError, ValueError):
        return None


class Interpreter:
    """Free prose to an :class:`Interpretation`: the cache, then one model call. ``cache`` is shared by the questions of one process."""

    def __init__(self, cache: cache_mod.InterpretCache | None = None):
        self.cache = cache if cache is not None else cache_mod.InterpretCache()
        self._validator = Draft202012Validator(grammar())

    def call_arguments(self, question: str, model: Mapping[str, Any]) -> tuple[list[dict[str, str]], dict[str, int | float], dict[str, Any]]:
        """``(messages, settings, response_format)`` of the one call: the prompt, the pinned sampler and the grammar-constrained reply. For a hosted bound ``model`` the sampler is
        :data:`HOSTED_SAMPLING` (:data:`HAIKU_55_SAMPLING` with that profile), the grammar its :func:`hosted_grammar` and a question over :data:`HOSTED_QUESTION_LIMIT` characters is a :class:`ModelError` (nothing is sent)."""
        hosted = bool(model.get("hosted"))
        if hosted:
            check_hosted_question(question)
        return ([{"role": "system", "content": prompt_text()}, {"role": "user", "content": question}], {k: v for k, v in _sampling_of(model).items() if k != "thinking"},
                {"type": "json_schema", "json_schema": {"name": "interpret_draft", "strict": True, "schema": hosted_grammar() if hosted else grammar()}})

    def _valid_reply(self, content: str) -> dict[str, Any] | None:
        try:
            reply = json.loads(content, parse_constant=_no_constant)
        except ValueError:
            return None
        return reply if isinstance(reply, dict) and not any(self._validator.iter_errors(reply)) else None

    def interpret(self, question: str, snapshot_id: str, run: ModelRun, *, bypass: bool = False) -> Interpretation:
        """``question`` is the normalized question. With ``bypass`` the cache is neither read nor written, the interpreter is called, and the provenance records it."""
        model = run.bound_model()
        fp = fingerprint(model)
        if model.get("hosted"):                                              # before the cache key, which hashes the question's bytes
            check_hosted_question(question)
        sampler = _sampling_of(model)
        sampling = sampling_hash(sampler)
        key = cache_mod.key_of(question, snapshot_id, fp, prompt_hash(), grammar_hash(), sampling, RESOLVER_VERSION)
        reply = None if bypass else self.cache.get(key, snapshot_id)
        hit = reply is not None
        if reply is None:
            reply = self._valid_reply(run.complete(COMPONENT, *self.call_arguments(question, model)))
            if reply is not None and not bypass:
                self.cache.put(key, snapshot_id, reply)
        prov: dict[str, Any] = {"modelFingerprint": fp, "promptHash": prompt_hash(), "grammarHash": grammar_hash(), "samplingHash": sampling,
                                "resolverVersion": RESOLVER_VERSION, "endpoint": run.endpoint, "temperatureMilli": round(sampler["temperature"] * 1000),
                                "cacheKey": key, "cacheHit": hit}
        if not model.get("hosted"):                                          # a hosted model has no quantization to report (the answer schema forbids the key)
            prov["quantization"] = str(model.get("quantization") or "unknown")
        if sampler is HAIKU_55_SAMPLING:
            prov["settingsSent"] = {"maxTokens": sampler["max_tokens"], "thinking": "disabled"}
        if bypass:
            prov["cacheBypass"] = True
        return Interpretation(to_draft(reply) if reply is not None else None, prov)
