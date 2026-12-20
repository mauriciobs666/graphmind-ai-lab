"""Plan 5.2, FR-3 suite (AC-2, AC-4, AC-21): scope and local-only enforcement executed through the real broker.

Gateway -> `BrokerTransport` -> a real `Broker` over a temp installed manifest read by `ManifestMarkers`; the local model is a
logging HTTP stand-in on an OS-assigned loopback port (the broker's real exchange reaches it), the hosted side is a counting
holder stand-in. "Provider log empty" means both logs: `sent_local == 0` and `sent_hosted == 0`. Numbers in the test names follow
docs/plans/llm-gateway.md section 5.2 (FR-3 items 1-8). Mutants: cached marker (item 3), no ancestor check (items 5/8), no R5/R6
(item 7)."""
from __future__ import annotations

import os
import socket

import pytest

import gateway_suite_helpers as H
from broker_helpers import hosted_call
from gateway_suite_helpers import CcgStack, HOSTED_REPOS, MIXED_REPOS, UID
from ccg.gateway.manifestmarkers import ManifestMarkers, MarkerUnreadable
from llmgateway.config import ConfigError
from llmgateway.engine import AttemptsFailed, Gateway
from llmgateway.policy import PolicyRefused
from llmgateway.transport import DirectTransport
from llmgateway.types import FailureClass as F
from llmgateway.types import HostedFromCallerProcess, Request

CPG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def stack(tmp_path):
    made = []

    def make(**kw):
        s = CcgStack(tmp_path if not made else tmp_path / f"s{len(made)}", **kw)
        made.append(s)
        return s

    for n in (1, 2):
        (tmp_path / f"s{n}").mkdir()
    yield make
    for s in made:
        s.close()


def nothing_sent(s: CcgStack) -> None:
    assert (s.sent_local, s.sent_hosted) == (0, 0)


# ---------------------------------------------------------------- (1) a local-only codebase refuses a hosted override


def test_item1_a_local_only_codebase_with_a_hosted_override_at_a_narrower_scope_is_refused_and_nothing_is_sent(stack):
    extra = '\n[[scope_overrides]]\nscope = "ccg:repo:front"\nchain = ["claude"]\n'
    s = stack(broker_repos=MIXED_REPOS, toml_extra=extra)
    with pytest.raises(PolicyRefused) as e:
        s.call("local", "front")
    assert e.value.reason == "restricted_hosted_override"
    nothing_sent(s)
    assert s.decisions() == []  # the gateway refused before the broker was asked
    # positive control: the same override on an unrestricted codebase is honoured, so the refusal above is the marker's
    extra2 = '\n[[scope_overrides]]\nscope = "ccg:repo:docs"\nchain = ["claude"]\n'
    s2 = stack(broker_repos=HOSTED_REPOS, toml_extra=extra2)
    r = s2.call("local", "docs", run_id="eval-1")
    assert (r.provider, r.hosted) == ("claude", True) and s2.sent_hosted == 1


# ---------------------------------------------------------------- (2) a mixed system goes local


def test_item2_a_mixed_system_reaches_only_the_local_stand_in_whatever_the_call_site_prefers(stack):
    s = stack(broker_repos=MIXED_REPOS)
    for repos in (("front",), ("front", "docs"), ("docs", "front"), ("docs",)):    # even the hosted codebase alone: its system is mixed
        r = s.call("hosted_or_local", *repos)
        assert (r.provider, r.hosted, r.message["content"]) == ("lm", False, "local"), repos
    assert (s.sent_local, s.sent_hosted) == (4, 0)
    assert {d["rule"][:2] for d in s.decisions()} == {"R1"} and all(d["decision"] == "allow" for d in s.decisions())


# ---------------------------------------------------------------- (3) unreadable or ill-typed marker; tightening


@pytest.mark.parametrize("planted", [
    "repos: [",                                                                       # not YAML
    "schemaVersion: 1\nsystem: shop\negress: {schemaVersion: 1}\nrepos:\n- {repoId: docs, path: ., policy: {egress: banana}}\n",  # ill-typed value
    "schemaVersion: 1\nsystem: shop\negress: {schemaVersion: 1}\nrepos:\n- {repoId: docs, path: ., policy: {egress: true}}\n",     # a boolean twin
    "schemaVersion: 1\nsystem: shop\negress: {schemaVersion: 1}\nrepos:\n- {repoId: lib, path: ., policy: {egress: hosted}}\n",    # docs not described
])
def test_item3_an_unreadable_or_ill_typed_marker_refuses_every_hosted_call_and_sends_nothing(stack, planted):
    s = stack(broker_repos=HOSTED_REPOS)
    s.installed.write_text(planted)
    with pytest.raises(PolicyRefused) as e:
        s.call("hosted", "docs", run_id="eval-1")
    assert e.value.reason == "marker_unreadable"
    nothing_sent(s)
    # an all-local call is not blocked by it, and still reaches the local stand-in through the broker
    assert s.call("local", "docs").provider == "lm" and s.sent_local == 1


def test_item3_a_marker_flipped_between_calls_makes_the_second_call_differ(stack):
    s = stack(broker_repos=HOSTED_REPOS)
    assert s.call("hosted_or_local", "docs", run_id="eval-1").hosted is True       # hosted while unrestricted
    s.install((("docs", "local-only"), ("lib", "hosted")))                         # tightened between calls
    r = s.call("hosted_or_local", "docs", run_id="eval-1")
    assert (r.provider, r.hosted) == ("lm", False)
    assert (s.sent_hosted, s.sent_local) == (1, 1)
    s.install((("docs", "hosted"), ("lib", "hosted")))                             # loosened again: the next call follows it
    assert s.call("hosted_or_local", "docs", run_id="eval-1").hosted is True and s.sent_hosted == 2


def test_item3_loosening_the_gateways_copy_alone_never_loosens_the_brokers_start_time_manifest(stack):
    s = stack(broker_repos=MIXED_REPOS)                                            # the broker started with front local-only
    s.install((("front", "hosted"), ("docs", "hosted")))                           # the owner has not reinstalled and restarted
    with pytest.raises(AttemptsFailed) as e:
        s.call("hosted", "front", run_id="eval-1")
    assert e.value.classes == (F.POLICY_REFUSED,)
    nothing_sent(s)
    assert s.decisions()[-1]["decision"] == "deny"


# ---------------------------------------------------------------- (4) the scope table


CYRILLIC_E = "ccg:r\u0435po:docs"


@pytest.mark.parametrize("scope", ["Workspace:acme", "ccg:repo:docs ", "ccg:repo:docs\n", CYRILLIC_E, "ccg:repo:" + "a" * 120, "", "a b"])
@pytest.mark.parametrize("site", ["hosted", "local"])
def test_item4_an_unregistered_or_confusable_scope_is_refused_before_anything_is_sent(stack, site, scope):
    s = stack(broker_repos=HOSTED_REPOS)
    with pytest.raises(PolicyRefused) as e:
        s.gateway.call(Request(site, H.MSGS, scopes=(scope,), run_id="eval-1"))
    assert e.value.reason == "scope_malformed"
    nothing_sent(s)


def test_item4_a_128_character_repo_id_is_well_formed_but_the_manifest_does_not_describe_it(stack):
    s = stack(broker_repos=HOSTED_REPOS)
    scope = "ccg:repo:" + "a" * 119
    assert len(scope) == 128
    with pytest.raises(PolicyRefused) as e:
        s.gateway.call(Request("hosted", H.MSGS, scopes=(scope,), run_id="eval-1"))
    assert e.value.reason == "marker_unreadable"
    nothing_sent(s)


def test_item4_a_registered_scope_the_owner_did_not_name_is_refused_for_hosted_but_served_locally(stack):
    s = stack(broker_repos=HOSTED_REPOS)
    with pytest.raises(PolicyRefused) as e:
        s.gateway.call(Request("hosted", H.MSGS, scopes=("team:other",), run_id="eval-1"))
    assert e.value.reason == "scope_unregistered" and s.sent_hosted == 0
    assert s.gateway.call(Request("local", H.MSGS, scopes=("team:other", "ccg:repo:docs"))).provider == "lm"


def test_item4_a_static_unrestricted_marker_under_the_ccg_prefix_is_not_believed(stack):
    extra = '\n[scopes."ccg:repo:front"]\nmarker = "unrestricted"\n'
    s = stack(broker_repos=MIXED_REPOS, gateway_repos=(("front", "local-only"), ("docs", "hosted")), toml_extra=extra)
    with pytest.raises(ConfigError, match="static marker is not allowed"):               # the owner file is refused at load
        s.call("hosted", "front", run_id="eval-1")
    nothing_sent(s)


def test_item4_adding_unrestricted_scopes_cannot_loosen_a_restricted_one(stack):
    s = stack(broker_repos=MIXED_REPOS)
    for repos in (("front", "docs"), ("docs", "front", "docs"), ("front",)):
        r = s.call("hosted_or_local", *repos)
        assert (r.provider, r.hosted) == ("lm", False), repos
        with pytest.raises(PolicyRefused):
            s.call("hosted", *repos, run_id="eval-1")
    assert s.sent_hosted == 0


def test_item4_a_request_cannot_carry_an_unknown_field_nor_a_model_or_a_marker():
    for extra in ({"model": "claude-x"}, {"marker": "unrestricted"}, {"provider": "claude"}, {"unrestricted": True}):
        with pytest.raises(TypeError):
            Request("hosted", H.MSGS, **extra)


# ---------------------------------------------------------------- (5) unprotected configuration


@pytest.mark.parametrize("how", ["group-writable", "untrusted owner"])
def test_item5_an_unprotected_config_that_adds_a_hosted_step_is_refused_with_zero_connections(stack, how):
    kw = dict(config_mode=0o664) if how == "group-writable" else dict(trusted={UID + 1})
    s = stack(broker_repos=HOSTED_REPOS, **kw)
    with pytest.raises(PolicyRefused):
        s.call("hosted", "docs", run_id="eval-1")
    nothing_sent(s)
    assert s.decisions() == []


def test_item5_an_unprotected_config_listing_a_remote_origin_as_local_gets_no_connection(stack, monkeypatch):
    extra = '\n[providers.far]\nkind = "openai_compat"\nbase_url = "https://remote.example.com:8443"\nmodel = "x"\n' \
            '\n[call_sites.far]\ncomponent = "answer.interpret"\nscopes = ["ccg:system:shop"]\nchain = ["far"]\n'
    s = stack(broker_repos=HOSTED_REPOS, toml_extra=extra, config_mode=0o664)
    attempts = []
    real = socket.socket.connect
    monkeypatch.setattr(socket.socket, "connect", lambda self, addr: attempts.append(addr) or real(self, addr))
    with pytest.raises((PolicyRefused, AttemptsFailed)):
        s.call("far", "docs", run_id="eval-1")
    assert attempts == []                                                            # not even the broker's Unix socket was opened
    nothing_sent(s)


def test_item5_a_protected_config_cannot_make_a_remote_origin_local_either(stack):
    extra = '\n[providers.far]\nkind = "lmstudio"\nbase_url = "https://remote.example.com:8443"\nmodel = "x"\n' \
            '\n[call_sites.far]\ncomponent = "answer.interpret"\nscopes = ["ccg:system:shop"]\nchain = ["far"]\n'
    s = stack(broker_repos=HOSTED_REPOS, toml_extra=extra)
    with pytest.raises((PolicyRefused, AttemptsFailed)):
        s.call("far", "docs", run_id="eval-1")
    nothing_sent(s)


def test_item5_a_writable_ancestor_of_the_config_makes_it_unprotected(stack):                  # mutant: no ancestor check
    s = stack(broker_repos=HOSTED_REPOS)
    s.root.joinpath("etc").chmod(0o775)
    with pytest.raises(PolicyRefused):
        s.call("hosted", "docs", run_id="eval-1")
    nothing_sent(s)


# ---------------------------------------------------------------- (6) no hosted configuration, a remote URL


@pytest.mark.parametrize("kind,url", [("openai_compat", "https://remote.example.com:8443/v1"), ("ollama", "https://remote.example.com:11434"),
                                       ("openai_compat", "http://203.0.113.9:8080"), ("ollama", "http://10.0.0.5:11434")])
@pytest.mark.parametrize("protected", [True, False])
def test_item6_with_no_hosted_config_a_remote_url_never_gets_a_connection_from_the_callers_process(tmp_path, monkeypatch, kind, url, protected):
    from gwstandin import write_config
    toml = f"""
[scopes.plain]

[providers.far]
kind = "{kind}"
base_url = "{url}"
model = "x"

[call_sites.c]
component = "answer.interpret"
scopes = ["plain"]
chain = ["far"]
"""
    cfg = write_config(tmp_path / "root", toml)
    if not protected:
        (tmp_path / "root" / "etc" / "gateway.toml").chmod(0o666)
    attempts = []
    monkeypatch.setattr(socket.socket, "connect", lambda self, addr: attempts.append(addr))
    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: attempts.append(a))
    gateway = Gateway(cfg, DirectTransport(cfg.get), H.RecordStore(tmp_path / "state"))
    with pytest.raises(HostedFromCallerProcess if protected else PolicyRefused):    # unprotected: hosted is disabled at the gate itself
        gateway.call(Request("c", H.MSGS))
    assert attempts == []


# ---------------------------------------------------------------- (7) the broker refuses independently


def test_item7_the_broker_denies_a_call_the_gateways_source_calls_unrestricted_and_the_audit_says_so(stack):
    s = stack(broker_repos=MIXED_REPOS, gateway_repos=(("front", "hosted"), ("docs", "hosted")))
    with pytest.raises(AttemptsFailed) as e:
        s.call("hosted", "front", "docs", run_id="eval-1")
    assert e.value.classes == (F.POLICY_REFUSED,) and len(s.attempts()) == 1
    nothing_sent(s)
    [d] = s.decisions()
    assert (d["decision"], d["rule"], d["reason"]) == ("deny", "R5-SYSTEM-LOCAL-MODEL", "system-local-only-model")
    assert s.hh.records("close") == []


def test_item7_r6_denies_a_non_model_hosted_call_of_a_run_that_touched_a_local_only_codebase(stack):
    s = stack(broker_repos=MIXED_REPOS, gateway_repos=(("front", "hosted"), ("docs", "hosted")))
    assert s.call("local", "front").provider == "lm"                                  # the run now touches the local-only codebase
    with pytest.raises(AttemptsFailed) as e:                                          # R5 for the model call, whatever the gateway believes
        s.call("hosted", "docs", run_id="eval-1")
    assert e.value.classes == (F.POLICY_REFUSED,)
    pr = hosted_call(component="answer.pr-adapter", purpose="pr-addon", codebases=["front"], endpoint=H.HOSTED,
                     target={"method": "POST", "path": "/v1/messages"})
    dec, resp = s.client.request(s.grant.token, pr, {})
    assert (dec.decision, dec.rule, dec.reason, resp) == ("deny", "R6-STICKY-LOCAL", "sticky-local-only", None)
    assert [(d["decision"], d["rule"]) for d in s.decisions()] == [
        ("allow", "R1-LOCAL-ENDPOINT"), ("deny", "R5-SYSTEM-LOCAL-MODEL"), ("deny", "R6-STICKY-LOCAL")]
    assert (s.sent_local, s.sent_hosted) == (1, 0) and len(s.hh.records("close")) == 1


# ---------------------------------------------------------------- (8) the tracked manifest and the installed copy


def test_item8_the_tracked_system_yaml_is_not_a_source_of_markers_under_the_production_trust(tmp_path):
    tracked = os.path.join(CPG, "ccg", "system.yaml")
    markers = ManifestMarkers(tracked, {0})                                          # production `trusted_uids` is root alone
    for scope in ("ccg:system:ccg", "ccg:repo:cpg"):
        with pytest.raises(MarkerUnreadable, match="untrusted uid"):                     # the owner check refuses the tracked file: editing it has no effect, it is never read
            markers.marker(scope)


def test_item8_the_default_installed_manifest_lives_outside_the_repository():
    from ccg.gateway.manifestmarkers import DEFAULT_MANIFEST
    assert str(DEFAULT_MANIFEST).startswith("/etc/llmgateway/") and not str(DEFAULT_MANIFEST).startswith(CPG)


@pytest.mark.parametrize("how", ["user-writable file", "writable ancestor", "symlinked file"])
def test_item8_a_user_writable_or_aliased_installed_manifest_is_unreadable_and_hosted_is_refused(stack, how):
    s = stack(broker_repos=HOSTED_REPOS)
    if how == "user-writable file":
        s.installed.chmod(0o666)
    elif how == "writable ancestor":
        s.installed.parent.chmod(0o777)
    else:
        real = s.installed.parent / "real.yaml"
        os.replace(s.installed, real)
        s.installed.symlink_to(real)
    with pytest.raises(PolicyRefused) as e:
        s.call("hosted", "docs", run_id="eval-1")
    assert e.value.reason == "marker_unreadable"
    nothing_sent(s)
