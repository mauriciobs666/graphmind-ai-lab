"""The start-up check of ccg's gateway (``docs/plans/llm-gateway.md`` §3.5, AC-14).

A provider URL is written once in the owner's ``gateway.toml`` and again, as authorization, in the egress allow-list of the installed ccg manifest. When ccg's ``Gateway`` is
built, :func:`check` fails the start naming every call-site endpoint the allow-list does not list. **One direction only**: a manifest entry no call site uses is fine.

An endpoint is compared as the broker sees it: ``BrokerTransport`` sends the provider's ``base_url`` verbatim and the broker admits only the canonical ``scheme://host:port``
spelling of an allow-listed endpoint, so a ``base_url`` that is not exactly a listed canonical endpoint is reported (it would be refused at the first call otherwise).
The manifest is the installed, owner-protected copy (read through ``llmgateway.ownercheck``, validated by ``ccg.manifest``), never the tracked, agent-writable file.
"""
from __future__ import annotations

import os
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from ccg.gateway.manifestmarkers import DEFAULT_MANIFEST
from ccg.manifest import ManifestError, load_manifest_text
from llmgateway.config import GatewayConfig
from llmgateway.ownercheck import read_owner_file


class StartupError(Exception):
    """The gateway configuration and the installed manifest disagree, or the manifest cannot be read. ``endpoints`` are the unlisted call-site endpoints."""

    def __init__(self, message: str, endpoints: tuple[str, ...] = ()):
        super().__init__(message)
        self.endpoints = endpoints


@dataclass(frozen=True)
class InstalledManifest:
    """Where the installed manifest is, who may own it (production ``{0}``) and ``read_owner_file``'s test anchor."""
    path: str | os.PathLike[str] = DEFAULT_MANIFEST
    trusted_uids: Collection[int] = frozenset({0})
    anchor: str | os.PathLike[str] | None = None

    def allowed_endpoints(self) -> frozenset[str]:
        """The endpoints of the manifest's ``local`` and ``hosted`` model entries (canonical spellings, as the schema pins them)."""
        res = read_owner_file(os.fspath(self.path), frozenset(self.trusted_uids), anchor=self.anchor)
        if not res.ok:
            raise StartupError(f"the installed manifest is not owner-protected: {res.reason}")
        try:
            egress = load_manifest_text(res.data.decode("utf-8")).egress
        except (ManifestError, UnicodeDecodeError) as exc:
            raise StartupError(f"the installed manifest cannot be used: {type(exc).__name__}") from None
        return frozenset(e["endpoint"] for section in ("local", "hosted") for e in egress.get(section, ()) if e.get("kind") == "model")


def _provider(step: object) -> str | None:
    if isinstance(step, str):
        return step
    return step["provider"] if isinstance(step, Mapping) and isinstance(step.get("provider"), str) else None


def call_site_providers(config: GatewayConfig, call_sites: Iterable[str]) -> dict[str, str]:
    """``{provider id: base_url}`` of every provider any step of the named call sites can reach: the ``chain``, the ``local_chain`` and the chain of each ``[[scope_overrides]]``
    entry that applies to the call site (one naming it, or none)."""
    names = tuple(call_sites)
    chains: list[Any] = []
    for name in names:
        site = config.call_sites.get(name) or {}
        chains += [site.get("chain"), site.get("local_chain")]
    chains += [o.get("chain") for o in config.scope_overrides if o.get("call_site") is None or o.get("call_site") in names]
    ids = {p for chain in chains if isinstance(chain, list) for p in map(_provider, chain) if p}
    return {p: str(config.providers.get(p, {}).get("base_url", "")) for p in sorted(ids)}


def check_one_model(config: GatewayConfig, call_sites: Iterable[str]) -> None:
    """The simple key mode's own rule (``docs/plans/simple-hosted-key.md`` §3.5): a chain that names a hosted provider has exactly one step, and its call site no
    ``local_chain``, so no other model can answer in place of the hosted one. A chain of local steps is free. Raises :class:`StartupError`."""
    for name in call_sites:
        site = config.call_sites.get(name) or {}
        chains = [site.get("chain"), *(o.get("chain") for o in config.scope_overrides if o.get("call_site") in (None, name))]
        for steps in (c for c in chains if isinstance(c, list)):
            hosted = any(p in config.providers and config.provider_is_hosted(p) for p in map(_provider, steps))
            if hosted and (len(steps) != 1 or "local_chain" in site):
                raise StartupError(f"the call site {name!r} uses a hosted model, so its chain must have exactly one step and it must have no local_chain")


def check(config: GatewayConfig, manifest: InstalledManifest, call_sites: Iterable[str]) -> None:
    """Raise :class:`StartupError` naming each endpoint of ``call_sites`` the installed manifest's allow-list does not list, and any call site that is not configured or whose
    ``chain`` is not a list (it could not be checked, so it must not pass)."""
    names = tuple(call_sites)
    for name in names:
        site = config.call_sites.get(name)
        if not isinstance(site, Mapping):
            raise StartupError(f"the gateway configuration has no call site {name!r}")
        if not isinstance(site.get("chain"), list):
            raise StartupError(f"the gateway configuration's call site {name!r} has no chain list")
    allowed = manifest.allowed_endpoints()
    missing = {pid: url for pid, url in call_site_providers(config, names).items() if url not in allowed}
    if missing:
        listed = ", ".join(f"{pid} ({url or 'no base_url'})" for pid, url in missing.items())
        raise StartupError(f"the gateway configuration names endpoints the installed manifest's egress allow-list does not list, spelled as its canonical scheme://host:port: {listed}",
                           tuple(missing.values()))
