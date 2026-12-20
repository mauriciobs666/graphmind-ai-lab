"""Shared assembly for the plan 5.2 "verification by execution" suites (`test_gateway_suite_fr3.py`, `_fr8.py`, `_fr10.py`;
docs/plans/llm-gateway.md section 5.2).

`CcgStack` is the ccg path end to end, every part real except where a logging stand-in must be the thing that is reached:

    Gateway (ccg's process) -> `BrokerTransport` -> `BrokerClient` -> `BrokerServer` -> the real `Broker` (R1 exchange to a real
    loopback HTTP stand-in; R7 forward through a `hosted_exchanger`)

The default hosted forward is a `ScriptedHolder` that counts and logs every connection (a stand-in for the holder's wire); a
suite that needs the real key holder passes a `HolderClient` aimed at one. The gateway's installed manifest (read by
`ManifestMarkers`) and the broker's start-time manifest are separate files, as in production.

Only fake keys of the planted form `sk-ant-FAKE-...` exist anywhere here, and nothing connects to a real host: the only
network is the loopback stand-ins started by the test, always on an OS-assigned port.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

from broker_helpers import Harness, Upstream, hosted_egress, http_reply, load_system, write_manifest
from gateway_helpers import ScriptedHolder, load_vectors, secret_of
from gwstandin import write_config
from ccg.broker import client as client_mod
from ccg.broker import structured
from ccg.broker.holderclient import HolderClient
from ccg.broker.server import BrokerServer
from ccg.gateway.brokertransport import BrokerTransport
from ccg.gateway.manifestmarkers import ManifestMarkers
from llmgateway import framing as gw
from llmgateway.config import ConfigSource
from llmgateway.engine import Gateway
from llmgateway.records import RecordStore
from llmgateway.client import CallFailed as ClientCallFailed
from llmgateway.types import CallFailed as CallFailedBase
from llmgateway.types import Request

UID = os.getuid()
HOSTED = "https://api.hosted.example.com:443"
MSGS = ({"role": "user", "content": "hi"},)
LM_OK = json.dumps({"model": "m", "choices": [{"message": {"role": "assistant", "content": "local"}}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 2}}).encode()
CLAUDE_OK = json.dumps({"id": "msg_1", "model": "claude-x", "content": [{"type": "text", "text": "hosted"}],
                        "usage": {"input_tokens": 11, "output_tokens": 7}}).encode()
HOSTED_REPOS = (("docs", "hosted"), ("lib", "hosted"))
MIXED_REPOS = (("front", "local-only"), ("docs", "hosted"))


def gateway_toml(local_url: str, hosted_endpoint: str = HOSTED, *, model: str = "claude-x", extra: str = "") -> str:
    """The gateway's owner configuration for the ccg path: one local provider, one hosted provider, four call sites."""
    return f"""
[deployment]
local_endpoints = ["{local_url}"]

[providers.lm]
kind = "lmstudio"
base_url = "{local_url}"
model = "m"

[providers.claude]
kind = "anthropic"
base_url = "{hosted_endpoint}"
key_ref = "/var/lib/llmholder/keys/anthropic.key"
model = "{model}"
pinned_models = ["{model}"]
max_tokens_ceiling = 4096

[scope_sources.ccg-manifest]
prefix = "ccg:"

[call_sites.local]
component = "answer.interpret"
scopes = ["ccg:system:shop"]
chain = ["lm"]
retry = {{ max = 1, on = ["connection", "timeout", "outage"] }}
settings = {{ max_tokens = 64 }}

[call_sites.hosted]
component = "answer.interpret"
scopes = ["ccg:system:shop"]
chain = ["claude"]
retry = {{ max = 1, on = ["connection", "timeout", "outage"] }}
settings = {{ max_tokens = 64 }}

[call_sites.hosted_or_local]
component = "answer.summarize"
scopes = ["ccg:system:shop"]
chain = ["claude"]
local_chain = ["lm"]
settings = {{ max_tokens = 64 }}

[call_sites.hosted_then_local]
component = "answer.interpret"
scopes = ["ccg:system:shop"]
chain = ["claude", "lm"]
retry = {{ max = 1, on = ["connection", "timeout", "outage"] }}
settings = {{ max_tokens = 64 }}
{extra}
"""


class CcgStack:
    """See the module docstring. ``hosted_exchanger`` is the broker's R7 forward (default: a scripted, counting holder)."""

    def __init__(self, tmp_path: Path, *, broker_repos=HOSTED_REPOS, gateway_repos=None, hosted_endpoint: str = HOSTED,
                 hosted_exchanger=None, model: str = "claude-x", toml_extra: str = "", config_mode: int = 0o644,
                 trusted=None, clock=None, broker_manifest_endpoint: str | None = None):
        self.tmp = tmp_path
        self.secret = secret_of(load_vectors())
        self.holder_seen: list = []
        self.holder = ScriptedHolder(tmp_path / "run", self._script)
        self.local = Upstream(http_reply(200, LM_OK))
        self.local_url = f"http://127.0.0.1:{self.local.port}"
        eg = hosted_egress(broker_manifest_endpoint or hosted_endpoint, port=self.local.port, paths=["/v1/messages"])
        eg["local"][0]["paths"] = ["/v1/chat/completions"]
        d = tmp_path / "broker"
        d.mkdir()
        forward = hosted_exchanger or HolderClient(self.holder.path, UID, self.secret, timeout=10)
        extra = {"clock": clock} if clock is not None else {}
        self.hh = Harness(d, systems={"shop": load_system(d, repos=broker_repos, eg=eg)}, exchanger=structured.exchange,
                          hosted_exchanger=forward, **extra)
        self.srv = BrokerServer(self.hh.broker, d / "b.sock", log=self.hh.logs.append)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.client = client_mod.BrokerClient(str(d / "b.sock"), timeout=30)
        self.grant = self.client.open_run("answer", "shop", "*")
        self.root = tmp_path / "root"
        (self.root / "etc" / "llmgateway" / "ccg").mkdir(parents=True)
        for p in (self.root, self.root / "etc", self.root / "etc" / "llmgateway", self.root / "etc" / "llmgateway" / "ccg"):
            p.chmod(0o755)
        self.installed = self.root / "etc" / "llmgateway" / "ccg" / "system.yaml"
        self.install(gateway_repos or broker_repos)
        self.markers = ManifestMarkers(self.installed, {UID}, anchor=self.root)
        self.records = RecordStore(tmp_path / "state")
        write_config(self.root, gateway_toml(self.local_url, hosted_endpoint, model=model, extra=toml_extra))
        self.config_path = self.root / "etc" / "gateway.toml"
        self.config_path.chmod(config_mode)
        self.config = ConfigSource(self.config_path, frozenset(trusted if trusted is not None else {UID}), anchor=self.root)
        self.gateway = self._gateway()

    def _gateway(self) -> Gateway:
        return Gateway(self.config, BrokerTransport(self.client, lambda: self.grant.token), self.records, marker_source=self.markers)

    def reset_records(self) -> list[str]:
        """The caller deletes its own record store (its files), then starts with an empty one. Returns the file names removed."""
        gone = []
        for f in (self.tmp / "state").glob("records.sqlite3*"):
            f.unlink()
            gone.append(f.name)
        self.records = RecordStore(self.tmp / "state")
        self.gateway = self._gateway()
        return gone

    def _script(self, payload: bytes) -> bytes:
        hdr, body = gw.parse_request(payload)
        self.holder_seen.append((hdr, body))
        return gw.build_response(self.secret, request_nonce=hdr.nonce, close_reason="completed", status=200,
                                 content_type="application/json", body=CLAUDE_OK)

    def install(self, repos) -> None:
        p = write_manifest(self.installed.parent, repos=repos)
        os.replace(p, self.installed)
        self.installed.chmod(0o644)

    def call(self, site: str = "local", *repos: str, **kw):
        return self.gateway.call(Request(site, MSGS, scopes=tuple(f"ccg:repo:{r}" for r in repos), **kw))

    def attempts(self) -> list:
        return self.records.attempts()

    @property
    def sent_local(self) -> int:
        """Requests the local logging stand-in received."""
        return len(self.local.requests)

    @property
    def sent_hosted(self) -> int:
        """Connections the scripted holder received (the hosted stand-in's log)."""
        return self.holder.connections

    def decisions(self) -> list[dict]:
        return self.hh.records("decision")

    def close(self) -> None:
        self.srv.sock.close()
        self.holder.close()
        self.local.close()


# ------------------------------------------------------------------ the real key holder, the real service and the ccg broker, one ledger


class OffsetClock:
    """Wall clock plus an adjustable offset: the in-process holder's ledger clock, also the broker's signing clock, so a
    jump of the offset rolls the window without making a signed request stale. (The service subprocess signs with real time:
    suites that jump the clock call the holder through the broker only.)"""

    def __init__(self) -> None:
        self.offset = 0.0

    def __call__(self) -> float:
        return time.time() + self.offset


class HolderStack:
    """One real `Holder` (in this process, on its real Unix socket, with an injected clock) behind both callers: a real service
    subprocess (`service_harness`) and the ccg broker stack (`CcgStack`, whose R7 forward is a real `HolderClient`). A logging
    HTTPS stand-in plays the provider (it holds the only copy of what the holder sends: the fake key, the body) and a logging HTTP
    stand-in plays the local model for both callers.

    ``standin.responder`` scripts the provider; ``outcome_via_broker`` / ``outcome_via_service`` run one call and return the
    refusal code, ``"ok"``, or the failure class value of an unrefused failure."""

    def __init__(self, tmp_path: Path, cert, *, holder: dict | None = None, run_bounds=None, upstream_timeout: int = 5,
                 with_service: bool = True):
        import holder_harness as hh
        import service_harness as sh
        self.tmp = tmp_path
        self.hh, self.sh = hh, sh
        self.clock = OffsetClock()
        self.standin = hh.StandIn(*cert)
        self.env = hh.Env(tmp_path / "root", self.standin, cert[0])
        self.local = sh.LocalStandIn()
        self.svc = sh.Stack(self.env, self.local)
        self.run_bounds = run_bounds if run_bounds is not None else [{"match": "eval-*", "max_tokens": 1_000_000}]
        self.holder_table = {"upstream_timeout_seconds": upstream_timeout, **(holder or {})}
        self.configure()
        self.env.add_caller("service", hh.CALLER_SECRET)
        self.holder = None
        self.start_holder()
        self.service_proc = self.svc.start_service() if with_service else None
        self.ccg = CcgStack(tmp_path / "ccg", hosted_endpoint=self.env.endpoint, model=hh.MODEL,
                            hosted_exchanger=HolderClient(self.env.socket_path, UID, hh.CALLER_SECRET, timeout=30, now=self.clock))

    # configuration is re-read by the holder on every call
    def configure(self, *, holder: dict | None = None, run_bounds=None, provider: dict | None = None) -> None:
        if provider is not None:
            self.provider_over = {**getattr(self, "provider_over", {}), **provider}
        if holder is not None:
            self.holder_table = {**self.holder_table, **holder}
        if run_bounds is not None:
            self.run_bounds = run_bounds
        env = self.env
        env.write_config(
            providers={"anth": {**env.provider(), "model": self.hh.MODEL, **getattr(self, "provider_over", {})}, "lm": {"kind": "lmstudio", "base_url": self.local.url, "model": "m1"}},
            holder=env.holder_table(**self.holder_table), run_bounds=self.run_bounds,
            deployment={"holder_socket": env.socket_path, "holder_uid": UID, "local_endpoints": [self.local.url]})
        with open(env.config_path, "a") as fh:
            fh.write(self.sh.SITES)

    def start_holder(self) -> None:
        self.holder = self.env.holder(clock=self.clock)
        self.holder.bind()
        threading.Thread(target=self.holder.serve_forever, daemon=True).start()

    def restart_holder(self) -> None:
        self.holder.stop()
        self.holder.close()
        self.start_holder()

    # one hosted call from each caller
    def outcome_via_broker(self, run_id: str | None, site: str = "hosted", repos=("docs",)) -> str:
        try:
            self.ccg.call(site, *repos, **({} if run_id is None else {"run_id": run_id}))
        except CallFailedBase as exc:
            return exc.code or getattr(exc.failure_class, "value", exc.failure_class)
        return "ok"

    def outcome_via_service(self, run_id: str | None, site: str = "hosted") -> str:
        try:
            self.svc.client().call(site, self.sh.MSGS, run_id=run_id)
        except ClientCallFailed as exc:                                               # the client.py copy has its own class
            return exc.code or exc.failure_class
        return "ok"

    @property
    def ledger(self):
        return self.holder.ledger

    @property
    def sent(self) -> int:
        """Requests the provider stand-in received."""
        return len(self.standin.seen)

    def close(self) -> None:
        self.ccg.close()
        self.svc.close()                                                              # service, local and provider stand-ins
        if self.holder is not None:
            self.holder.stop()
            self.holder.close()
