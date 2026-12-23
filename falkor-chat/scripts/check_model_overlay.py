#!/usr/bin/env python3
"""Check this machine's model overlay before a bring-up uses it (GAL-F0077).

Run through `check_model_overlay` in `scripts/shlib/model_overlay.sh`, which calls it only
when `FALKORCHAT_MODEL_CONFIG` came from the per-machine file. Offline and read-only: it
parses the overlay, the shipped overlay and the providers file
(`FALKORCHAT_OPENCODE_CONFIG`) with the server's own `falkorchat.modelconfig`.

Chat models may differ per machine; the embedding model and its settings may not, because
stored vectors are searchable only with the model and settings that made them. In order,
first failure wins:

  1. the overlay loads;
  2. it has a default for every kind the shipped file has one for;
  3. its embedding model is the shipped one;
  4. every shipped model entry that declares `dim` is unchanged (`timeout` and `protocol`
     aside, which never reach the request), and so are the `baseURL` and `protocol`
     overrides of those entries' providers and of the embedding default's;
  5. it builds a gateway and every default and role resolves. This runs against a stand-in
     for the providers file with the same provider ids and nothing else, so a failure can
     only be the overlay's. A fault in the real providers file is a NOTE, not a refusal:
     the server itself refuses that file when it needs it. The exception is a providers
     file without the shipped embedding provider, which the server would only discover at
     its first embedding.

Exit codes: 0 = usable (a WARNING names shipped entries the overlay lacks); 1 = refused,
with one ERROR line on stderr.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# Fallback for a direct run outside the venv, as in `embedding_migration.py`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))

from falkorchat import config, modelconfig  # noqa: E402
from falkorchat.modelconfig import (  # noqa: E402
    ModelConfigError,
    ModelGateway,
    ModelResolutionError,
    Overlay,
    ProviderCatalog,
)

_REMEDY = "Fix it, remove it, or set FALKORCHAT_MODEL_CONFIG."

# Settings the gateway keeps to itself: they never reach the embedding request.
_FREE_EMBEDDING_SETTINGS = ("timeout", "protocol")
# The only `providers.<id>` override keys the gateway reads.
_PROVIDER_OVERRIDE_KEYS = ("baseURL", "protocol")


class Refusal(Exception):
    """The bring-up must stop; the text is the complete ERROR line."""


def _overlay_refusal(overlay_path: str, message: str) -> Refusal:
    return Refusal(f"per-machine model overlay {overlay_path}: {message}. {_REMEDY}")


def _describe(exc: Exception) -> str:
    """`exc` on one line, with its type when the message was not written for a reader."""
    text = " ".join(str(exc).split())
    if isinstance(exc, (ModelConfigError, ModelResolutionError)):
        return text
    return f"{type(exc).__name__}: {text}"


def _canonical(value: Any) -> str:
    """JSON text, because Python's `==` calls 1024, 1024.0 and (for 1) true equal while the
    gateway drops a `dim` that is not an int."""
    return json.dumps(value, sort_keys=True)


def _first_model(overlay: Overlay, ref: str) -> str | None:
    """The model an embedder for `ref` uses: `ref` itself, or a role's first element."""
    if "/" in ref:
        return ref
    role = overlay.roles.get(ref)
    return role.models[0] if role else None


def _load_shipped() -> tuple[Overlay, str]:
    """The shipped overlay and the embedding model it resolves to."""
    path = str(modelconfig.DEFAULT_MODEL_CONFIG_PATH)
    try:
        shipped = Overlay.load(path)
        model = _first_model(shipped, shipped.default_for("embedding") or "")
        if model is None:
            raise ModelConfigError("has no usable embedding default")
    except Exception as exc:
        raise Refusal(f"shipped model overlay {path}: {_describe(exc)}") from exc
    return shipped, model


def _check_kinds(local: Overlay, shipped: Overlay) -> None:
    missing = [
        f"{kind} (shipped: {shipped.default_for(kind)})"
        for kind in shipped.defaults
        if shipped.default_for(kind) and not local.default_for(kind)
    ]
    if missing:
        raise _overlay_refusal(local.path, f"missing defaults: {', '.join(missing)}")


def _check_embedding_model(local: Overlay, shipped: Overlay, shipped_model: str) -> None:
    shipped_ref = shipped.default_for("embedding")
    local_ref = local.default_for("embedding")
    if local_ref != shipped_ref or _first_model(local, local_ref) != shipped_model:
        expected = shipped_ref if shipped_ref == shipped_model else (
            f"role {shipped_ref} starting with {shipped_model}"
        )
        raise _overlay_refusal(
            local.path, f"embedding model must stay {expected}, the shipped default"
        )


def _check_embedding_settings(local: Overlay, shipped: Overlay, shipped_model: str) -> None:
    def settings(overlay: Overlay, ref: str) -> dict[str, Any]:
        entry = overlay.model_settings(ref)
        return {k: v for k, v in entry.items() if k not in _FREE_EMBEDDING_SETTINGS}

    embedders = [ref for ref in shipped.models if "dim" in shipped.model_settings(ref)]
    for ref in embedders:
        expected = _canonical(settings(shipped, ref))
        if _canonical(settings(local, ref)) != expected:
            raise _overlay_refusal(
                local.path, f"embedding settings of {ref} must stay {expected}, as shipped"
            )

    for provider in sorted({ref.split("/", 1)[0] for ref in (*embedders, shipped_model)}):
        for key in _PROVIDER_OVERRIDE_KEYS:
            expected = shipped.provider_override(provider).get(key)
            if _canonical(local.provider_override(provider).get(key)) != _canonical(expected):
                wanted = "absent" if expected is None else _canonical(expected)
                raise _overlay_refusal(
                    local.path,
                    f"embedding provider {provider}: providers.{provider}.{key} must stay "
                    f"{wanted}, as shipped (its address belongs in the providers file)",
                )


def _check_references(local: Overlay, embedding_provider: str) -> None:
    path = config.OPENCODE_CONFIG_PATH
    try:
        if not path:
            raise ModelConfigError("FALKORCHAT_OPENCODE_CONFIG is not set")
        catalog = ProviderCatalog.load(path)
    except Exception as exc:
        _note_providers_file(path, exc)
        return
    if embedding_provider not in catalog.provider_ids():
        raise Refusal(
            f"providers file {path}: does not declare {embedding_provider}, "
            f"the shipped embedding provider"
        )

    stand_in = ProviderCatalog(
        {pid: {"options": {"baseURL": "http://stand-in.invalid"}}
         for pid in catalog.provider_ids()},
        path=catalog.path,
    )
    try:
        gateway = ModelGateway(stand_in, local)
        for kind in local.defaults:
            gateway.resolve(kind)
        for role in local.roles:
            gateway.resolve("step", requested=role)  # the kind only picks a timeout
    except Exception as exc:
        raise _overlay_refusal(
            local.path, f"unusable provider or reference: {_describe(exc)}"
        ) from exc

    try:
        ModelGateway(catalog, local)
    except Exception as exc:
        _note_providers_file(path, exc)


def _note_providers_file(path: str | None, exc: Exception) -> None:
    print(f"NOTE: providers file {path or '(none)'}: {_describe(exc)}", file=sys.stderr)


def _warn_missing_entries(local: Overlay, shipped: Overlay) -> None:
    missing = [
        f"{section}.{key}"
        for section in ("models", "roles", "providers")
        for key in getattr(shipped, section)
        if key not in getattr(local, section)
    ]
    if missing:
        print(
            f"WARNING: per-machine model overlay {local.path}: lacks shipped "
            f"{', '.join(missing)}; those settings no longer apply",
            file=sys.stderr,
        )


def check(path: str) -> None:
    """Apply rules 1-5 to the overlay at `path`; raise `Refusal` on the first failure."""
    shipped, shipped_model = _load_shipped()
    try:
        local = Overlay.load(path)
    except Exception as exc:
        raise _overlay_refusal(path, f"cannot be loaded: {_describe(exc)}") from exc
    _check_kinds(local, shipped)
    _check_embedding_model(local, shipped, shipped_model)
    _check_embedding_settings(local, shipped, shipped_model)
    _check_references(local, shipped_model.split("/", 1)[0])
    _warn_missing_entries(local, shipped)


def main() -> int:
    try:
        check(config.MODEL_CONFIG_PATH)
    except Refusal as refusal:
        print(f"ERROR: {refusal}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
