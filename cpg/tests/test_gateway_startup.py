"""D12 (S18): ``ccg.gateway.startup`` (the §3.5 start-up check, AC-14) and ``ccg/gateway/gateway.sample.toml``, the owner's starting configuration for ccg's two call sites.

    cd cpg && .venv/bin/python -m pytest tests/test_gateway_startup.py
"""
from __future__ import annotations

import os
import shutil
import tomllib
from pathlib import Path

import pytest
from front_model_helpers import MANIFEST

from ccg.front import interpret as I
from ccg.gateway import startup
from ccg.gateway.manifestmarkers import ManifestMarkers, repo_scope, system_scope
from llmgateway.config import ConfigSource, parse_origin
from llmgateway.policy import resolve
from llmgateway.providers import REGISTRY
from llmgateway.types import Request

CCG = Path(__file__).resolve().parent.parent / "ccg"
SAMPLE = CCG / "gateway" / "gateway.sample.toml"
TRACKED_MANIFEST = CCG / "system.yaml"
SITES = tuple(I.CALL_SITES.values())
UID = frozenset({os.getuid()})


def protected(tmp_path, name, text=None, source=None):
    """``name`` under an owner-protected anchored directory (the test's own uid is the owner); returns ``(path, anchor)``."""
    root = tmp_path / "root"
    (root / "etc").mkdir(parents=True, exist_ok=True)
    for d in (root, root / "etc"):
        d.chmod(0o755)
    f = root / "etc" / name
    if source is not None:
        shutil.copy(source, f)
    else:
        f.write_text(text)
    f.chmod(0o644)
    return f, root


def installed(tmp_path, text=MANIFEST):
    f, root = protected(tmp_path, "system.yaml", text)
    return startup.InstalledManifest(f, UID, root)


def config_of(tmp_path, toml_text, name="gateway.toml"):
    f, root = protected(tmp_path / "cfg", name, toml_text)
    return ConfigSource(f, UID, anchor=root).get()


TOML = """
[providers.local]
kind = "lmstudio"
base_url = "http://127.0.0.1:1234"
[providers.other]
kind = "lmstudio"
base_url = "http://127.0.0.1:9999"
[providers.hosted]
kind = "anthropic"
base_url = "https://api.anthropic.com:443"
key_ref = "/k"
[call_sites.a]
component = "answer.interpret"
chain = ["local"]
[call_sites.b]
component = "answer.summarize"
chain = [{provider = "local"}]
"""


# ------------------------------------------------------------------------------------------------------------------ the check

def test_endpoints_the_manifest_lists_pass_and_unused_manifest_entries_do_not_matter(tmp_path):
    startup.check(config_of(tmp_path, TOML), installed(tmp_path), ["a", "b"])                 # the manifest also lists the hosted entry no step names


def test_an_unlisted_endpoint_is_named_with_its_provider(tmp_path):
    toml = TOML.replace('chain = ["local"]', 'chain = ["local", "other"]')
    with pytest.raises(startup.StartupError, match=r"other \(http://127\.0\.0\.1:9999\)") as e:
        startup.check(config_of(tmp_path, toml), installed(tmp_path), ["a"])
    assert e.value.endpoints == ("http://127.0.0.1:9999",)


def test_every_unlisted_endpoint_is_named_not_only_the_first(tmp_path):
    toml = TOML.replace('chain = ["local"]', 'chain = ["other", "hosted"]')
    with pytest.raises(startup.StartupError) as e:
        startup.check(config_of(tmp_path, toml), installed(tmp_path, MANIFEST.replace("anthropic", "x").replace("api.anthropic.com", "x.example.com")), ["a"])
    assert set(e.value.endpoints) == {"http://127.0.0.1:9999", "https://api.anthropic.com:443"}


@pytest.mark.parametrize("where", ["local_chain", "scope_override"])
def test_a_provider_only_a_local_chain_or_an_override_names_is_checked_too(tmp_path, where):
    extra = 'local_chain = ["other"]\n' if where == "local_chain" else ""
    toml = TOML.replace('chain = ["local"]\n', f'chain = ["local"]\n{extra}', 1)
    if where == "scope_override":
        toml += '\n[[scope_overrides]]\nscope = "s"\nchain = ["other"]\n'
    with pytest.raises(startup.StartupError, match="9999"):
        startup.check(config_of(tmp_path, toml), installed(tmp_path), ["a"])


def test_an_override_naming_another_call_site_does_not_count(tmp_path):
    toml = TOML + '\n[[scope_overrides]]\nscope = "s"\nchain = ["other"]\ncall_site = "zzz"\n'
    startup.check(config_of(tmp_path, toml), installed(tmp_path), ["a"])


def test_a_call_site_not_asked_about_is_not_checked(tmp_path):
    toml = TOML.replace('component = "answer.summarize"\nchain = [{provider = "local"}]', 'component = "answer.summarize"\nchain = ["other"]')
    startup.check(config_of(tmp_path, toml), installed(tmp_path), ["a"])


def test_a_call_site_the_configuration_lacks_fails_the_start(tmp_path):
    with pytest.raises(startup.StartupError, match="no call site 'zzz'"):
        startup.check(config_of(tmp_path, TOML), installed(tmp_path), ["a", "zzz"])


@pytest.mark.parametrize("chain", ['chain = "local"', 'chain = 5', 'chain = { provider = "local" }'])
def test_a_call_site_whose_chain_is_not_a_list_fails_the_start(tmp_path, chain):
    with pytest.raises(startup.StartupError, match="no chain list"):
        startup.check(config_of(tmp_path, TOML.replace('chain = ["local"]', chain)), installed(tmp_path), ["a"])


def test_a_call_site_with_no_chain_fails_the_start(tmp_path):
    with pytest.raises(startup.StartupError, match="no chain list"):
        startup.check(config_of(tmp_path, TOML.replace('chain = ["local"]\n', "", 1)), installed(tmp_path), ["a"])


@pytest.mark.parametrize("spelling", ["http://127.0.0.1:1234/", "http://127.0.0.1", "HTTP://127.0.0.1:1234", "http://localhost:1234"])
def test_only_the_exact_canonical_spelling_of_a_listed_endpoint_passes(tmp_path, spelling):
    toml = TOML.replace('base_url = "http://127.0.0.1:1234"', f'base_url = "{spelling}"', 1)
    with pytest.raises(startup.StartupError):
        startup.check(config_of(tmp_path, toml), installed(tmp_path), ["a"])


def test_a_provider_with_no_base_url_is_reported(tmp_path):
    with pytest.raises(startup.StartupError, match="no base_url"):
        startup.check(config_of(tmp_path, TOML.replace('base_url = "http://127.0.0.1:1234"\n', "", 1)), installed(tmp_path), ["a"])


def test_only_model_entries_of_the_local_and_hosted_sections_are_allowed_endpoints(tmp_path):
    m = MANIFEST.replace("  outbound: []", '  outbound:\n    - {id: idp, kind: idp, endpoint: "https://idp.example.com:443", paths: [/t]}')
    assert installed(tmp_path, m).allowed_endpoints() == {"http://127.0.0.1:1234", "https://api.anthropic.com:443"}
    svc = MANIFEST.replace("kind: model, endpoint: \"http://127.0.0.1:1234\"", "kind: service, endpoint: \"http://127.0.0.1:1234\"")
    assert installed(tmp_path / "s", svc).allowed_endpoints() == {"https://api.anthropic.com:443"}


@pytest.mark.parametrize("bad", ["not: [valid", "schemaVersion: 1\nsystem: x\n", MANIFEST.replace("kind: model", "kind: nope", 1)])
def test_a_manifest_that_cannot_be_used_fails_the_start(tmp_path, bad):
    with pytest.raises(startup.StartupError, match="cannot be used"):
        installed(tmp_path, bad).allowed_endpoints()


def test_a_manifest_that_is_not_owner_protected_fails_the_start(tmp_path):
    f, root = protected(tmp_path, "system.yaml", MANIFEST)
    f.chmod(0o666)
    with pytest.raises(startup.StartupError, match="not owner-protected"):
        startup.InstalledManifest(f, UID, root).allowed_endpoints()
    other = startup.InstalledManifest(f, frozenset({os.getuid() + 1}), root)
    f.chmod(0o644)
    with pytest.raises(startup.StartupError, match="not owner-protected"):
        other.allowed_endpoints()


def test_a_missing_manifest_fails_the_start(tmp_path):
    with pytest.raises(startup.StartupError):
        startup.InstalledManifest(tmp_path / "nowhere" / "system.yaml", UID, tmp_path).allowed_endpoints()


# ------------------------------------------------------------------------------------------------------------------ the sample configuration

def sample_config(tmp_path):
    f, root = protected(tmp_path, "gateway.toml", source=SAMPLE)
    return ConfigSource(f, UID, anchor=root).get()


def test_the_sample_parses_with_the_shared_parser_and_is_protected(tmp_path):
    cfg = sample_config(tmp_path)
    assert cfg.protected and cfg.warnings == () and set(cfg.providers) == {"lmstudio", "anthropic"}
    assert set(cfg.call_sites) == set(SITES) and cfg.is_local(cfg.providers["lmstudio"]["base_url"]) and not cfg.provider_is_hosted("lmstudio")
    assert cfg.provider_is_hosted("anthropic") and cfg.scope_sources["ccg-manifest"]["prefix"] == "ccg:"
    assert tomllib.loads(SAMPLE.read_text(encoding="utf-8"))["providers"]["anthropic"]["key_ref"].endswith(".key")


def test_the_sample_defines_both_call_sites_as_the_interpreter_calls_them(tmp_path):
    cfg = sample_config(tmp_path)
    for component, site in I.CALL_SITES.items():
        t = cfg.call_sites[site]
        assert t["component"] == component and t["bind_loaded"] is True and t["chain"] == ["lmstudio"]
        assert t["retry"] == {"max": 1, "on": ["connection", "timeout", "outage"]}
        assert t["scopes"] == [system_scope("graphmind-ai-lab")]


def test_the_sample_uses_the_tracked_manifests_system_id_and_its_endpoints_are_all_listed_there(tmp_path):
    cfg = sample_config(tmp_path)
    tracked, root = protected(tmp_path / "m", "system.yaml", source=TRACKED_MANIFEST)
    manifest = startup.InstalledManifest(tracked, UID, root)
    startup.check(cfg, manifest, SITES)
    from dataclasses import replace
    hosted = replace(cfg, call_sites={s: {**dict(cfg.call_sites[s]), "chain": ["anthropic"]} for s in SITES})
    startup.check(hosted, manifest, SITES)                                                      # with the hosted alternative as the chain, still listed
    system = next(line.split(":", 1)[1].strip() for line in TRACKED_MANIFEST.read_text().splitlines() if line.startswith("system:"))
    assert cfg.call_sites["ccg_interpret"]["scopes"] == [system_scope(system)]


def test_every_sample_endpoint_is_in_the_canonical_spelling_the_broker_requires(tmp_path):
    from ccg.manifest import canonical_endpoint
    cfg = sample_config(tmp_path)
    for p in cfg.providers.values():
        assert p["base_url"] == canonical_endpoint(p["base_url"])
    assert parse_origin(cfg.providers["lmstudio"]["base_url"]) in cfg.local_origins


def test_the_sample_carries_no_key_only_a_credential_file_path():
    text = SAMPLE.read_text(encoding="utf-8")
    assert "sk-" not in text and 'key_ref = "/var/lib/llmholder/keys/anthropic.key"' in text


def test_over_the_tracked_manifest_the_sample_still_resolves_a_local_chain_for_the_hosted_repository(tmp_path):
    cfg = sample_config(tmp_path)
    tracked, root = protected(tmp_path / "m", "system.yaml", source=TRACKED_MANIFEST)
    markers = ManifestMarkers(tracked, UID, anchor=root)
    res = resolve(cfg, Request("ccg_interpret", (), scopes=(repo_scope("graphmind-ai-lab"),)), markers)
    assert [s.provider for s in res.chain] == ["lmstudio"] and not res.has_hosted and res.markers[repo_scope("graphmind-ai-lab")] == "unrestricted"


def test_over_the_tracked_hosted_manifest_a_hosted_chain_is_allowed_and_a_local_only_copy_refuses_it(tmp_path):
    from dataclasses import replace
    from llmgateway.policy import PolicyRefused
    cfg = sample_config(tmp_path)
    hosted = replace(cfg, call_sites={s: {**dict(cfg.call_sites[s]), "chain": ["anthropic"]} for s in SITES})
    request = Request("ccg_interpret", (), scopes=(repo_scope("graphmind-ai-lab"),))
    tracked, root = protected(tmp_path / "m", "system.yaml", source=TRACKED_MANIFEST)
    res = resolve(hosted, request, ManifestMarkers(tracked, UID, anchor=root))
    assert [s.provider for s in res.chain] == ["anthropic"] and res.has_hosted
    flipped = TRACKED_MANIFEST.read_text(encoding="utf-8").replace("egress: hosted", "egress: local-only")
    assert flipped != TRACKED_MANIFEST.read_text(encoding="utf-8")
    local_only, root2 = protected(tmp_path / "n", "system.yaml", text=flipped)
    with pytest.raises(PolicyRefused):
        resolve(hosted, request, ManifestMarkers(local_only, UID, anchor=root2))


def test_the_sample_hosted_step_can_carry_the_interpreters_sampler_to_the_anthropic_adapter(tmp_path):
    """The names Anthropic has no field for are the sample's ``optional_settings``; every other name of the sampler maps (``top_k`` 0 and ``top_p`` 1 are sent)."""
    cfg = sample_config(tmp_path)
    optional = set(cfg.call_sites["ccg_interpret"]["optional_settings"])
    from llmgateway.providers.anthropic import SETTINGS
    assert {k for k in I.SAMPLING if SETTINGS[k] is None} == optional
    assert REGISTRY.get("anthropic") is not None


def test_the_tracked_manifest_lists_only_the_paths_the_call_sites_use():
    """``system.yaml`` gains only the hosted Anthropic entry, and only its adapter's one path; the local entry stays the two paths the interpreter's LM Studio calls use."""
    import yaml
    from llmgateway.providers import anthropic
    egress = yaml.safe_load(TRACKED_MANIFEST.read_text(encoding="utf-8"))["egress"]
    assert [(e["id"], e["kind"], e["endpoint"], e["paths"]) for e in egress["hosted"]] == [("anthropic", "model", "https://api.anthropic.com:443", [anthropic.PATH])]
    assert [e["paths"] for e in egress["local"]] == [["/api/v0/models", "/v1/chat/completions"]] and egress["outbound"] == []


def test_the_sample_run_bound_applies_to_a_local_run_too(tmp_path):
    """``check_run_bound`` is keyed on the run id alone, so a local run carrying a ``ccg-eval-*`` id is stopped at the bound; the sample's comment says so."""
    from llmgateway.policy import PolicyRefused, check_run_bound

    class Records:
        def __init__(self, used):
            self.used = used

        def tokens_used(self, run_id):
            return self.used

    cfg = sample_config(tmp_path)
    (bound,) = cfg.run_bounds
    assert bound["match"] == "ccg-eval-*" and set(bound) == {"match", "max_tokens"}
    check_run_bound(cfg, "ccg-eval-1", Records(bound["max_tokens"] - 1))
    check_run_bound(cfg, "other-run", Records(10**9))
    with pytest.raises(PolicyRefused) as e:
        check_run_bound(cfg, "ccg-eval-1", Records(bound["max_tokens"]))
    assert e.value.reason == "run_bound_reached"
    text = SAMPLE.read_text(encoding="utf-8")
    assert "also stops a LOCAL run" in text and "REFUSED" in text and "0700" in text
