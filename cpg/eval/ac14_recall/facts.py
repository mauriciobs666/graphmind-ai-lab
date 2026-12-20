"""The facts record (plan `docs/plans/connected-code-graph-p3-tests-recall.md` 2.2) and its reader.

The plugin of U2a writes it (``--ccg-facts <file>``, JSON, sorted keys); the throwaway Q0 plugin writes the same shape without the
post-processing keys. This reader is the one consumer, so a writer that drifts fails here::

    {"commit": str, "component": str, "unattributedChildren": int,
     "unmeasuredTests": [<nodeid>, ...]   (optional),
     "stateCoupledTests": [<nodeid>, ...]   (optional; the sorted node ids of the declared state-coupled class),
     "tests": {"<nodeid>": {"fixtures": [{"name", "scope", "repoDefined": bool}],
                            "launches": [{"argv0", "kind": "popen"|"fork"|"system", "pid", "pythonCapable": bool,
                                          "dataFile": bool, "attributed": bool}]}}}

``dataFile`` and ``attributed`` are set by post-processing; in plain facts mode (Q0) they are absent, and an absent ``dataFile`` means
"unknown", never "none". ``unattributedChildren`` absent also means unknown (the classifier then trusts no PU label).

``unmeasuredTests`` (optional, additive, U0b): the node ids behind the notice's counts, written by U2a's post-processing. When absent the
classifier derives the set from the records (``derive_unmeasured``): a PU launch, a repository-defined package/session fixture or ``"stateCoupled": true``.

``stateCoupledTests`` and the per-test ``stateCoupled`` flag (optional, additive, `docs/plans/connected-code-graph-p3-tests-recall-state-coupled.md` 2.2):
the plugin writes both, the flag only where true. An absent list means "not stated" (an old record), an empty list "none"; the unmeasured set includes them.
"""
from __future__ import annotations

import json
from typing import Any

SCOPES = ("function", "class", "module", "package", "session")
KINDS = ("popen", "fork", "system")
SHARED_SCOPES = ("class", "module", "package", "session")
UNATTRIBUTED_SCOPES = ("package", "session")


class FactsError(ValueError):
    """The facts record does not have the shape of 2.2."""


def _need(cond: bool, where: str, what: str) -> None:
    if not cond:
        raise FactsError(f"{where}: {what}")


def validate(doc: Any) -> dict[str, Any]:
    _need(isinstance(doc, dict), "facts", "not an object")
    for key in ("commit", "component", "tests"):
        _need(key in doc, "facts", f"missing key {key!r}")
    _need(isinstance(doc["commit"], str) and doc["commit"] != "", "commit", "not a non-empty string")
    _need(isinstance(doc["component"], str) and doc["component"] != "", "component", "not a non-empty string")
    uc = doc.get("unattributedChildren", 0)
    _need(isinstance(uc, int) and not isinstance(uc, bool) and uc >= 0, "unattributedChildren", "not a non-negative integer")
    um = doc.get("unmeasuredTests")
    _need(um is None or (isinstance(um, list) and all(isinstance(n, str) for n in um)), "unmeasuredTests", "not a list of node ids")
    _need("stateCoupledTests" not in doc or (isinstance(doc["stateCoupledTests"], list) and all(isinstance(n, str) for n in doc["stateCoupledTests"])),
          "stateCoupledTests", "not a list of node ids")
    _need(isinstance(doc["tests"], dict), "tests", "not an object")
    for nodeid, rec in doc["tests"].items():
        where = f"tests[{nodeid!r}]"
        _need(isinstance(rec, dict), where, "not an object")
        _need(isinstance(rec.get("fixtures"), list), where, "fixtures is not a list")
        _need(isinstance(rec.get("launches"), list), where, "launches is not a list")
        _need("stateCoupled" not in rec or isinstance(rec["stateCoupled"], bool), where, "stateCoupled is not a boolean")
        for fx in rec["fixtures"]:
            _need(isinstance(fx, dict) and isinstance(fx.get("name"), str), where, "fixture without a name")
            _need(fx.get("scope") in SCOPES, where, f"fixture scope {fx.get('scope')!r} is not one of {SCOPES}")
            _need(isinstance(fx.get("repoDefined"), bool), where, "fixture repoDefined is not a boolean")
        for ln in rec["launches"]:
            _need(isinstance(ln, dict), where, "launch is not an object")
            _need(ln.get("kind") in KINDS, where, f"launch kind {ln.get('kind')!r} is not one of {KINDS}")
            _need(isinstance(ln.get("pythonCapable"), bool), where, "launch pythonCapable is not a boolean")
            for opt in ("dataFile", "attributed"):
                _need(opt not in ln or isinstance(ln[opt], bool), where, f"launch {opt} is not a boolean")
    return doc


def read_facts(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return validate(json.load(fh))


def unattributed_children(doc: dict[str, Any]) -> int | None:
    """The component's count, or ``None`` when the record does not state it (unknown is not zero)."""
    return doc.get("unattributedChildren")


def derive_unmeasured(tests: dict[str, Any]) -> set[str]:
    """Node ids with a PU launch (Python-capable or opaque, data post-processed, no data file), a repository-defined package/session fixture or ``stateCoupled`` true."""
    out: set[str] = set()
    for nid, rec in tests.items():
        pu = any((ln["pythonCapable"] or ln["kind"] in ("fork", "system")) and ln.get("dataFile") is False for ln in rec["launches"])
        fs = any(f["repoDefined"] and f["scope"] in UNATTRIBUTED_SCOPES for f in rec["fixtures"])
        if pu or fs or rec.get("stateCoupled") is True:
            out.add(nid)
    return out


def unmeasured_set(doc: dict[str, Any]) -> set[str]:
    """The record's own ``unmeasuredTests`` when written, else derived."""
    if doc.get("unmeasuredTests") is not None:
        return set(doc["unmeasuredTests"])
    return derive_unmeasured(doc["tests"])


def state_coupled_set(doc: dict[str, Any]) -> set[str] | None:
    """The component's own ``stateCoupledTests`` node ids, or ``None`` when the record does not state them (unknown is not none)."""
    lst = doc.get("stateCoupledTests")
    return None if lst is None else set(lst)
