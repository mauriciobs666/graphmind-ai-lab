"""The AC-14 recall classifier and the M1 to M5 arithmetic (plan `docs/plans/connected-code-graph-p3-tests-recall.md` 2.2 and 2.5, step U0b).

A truth test that the default answer does not list (a *miss*) gets two things, both from recorded facts and none from reading source.

**Labels** (a set, reported as attributes; never one label by precedence) say why runtime evidence is absent::

    W   cap: the test is in the lifted window listing of the same snapshot
    PM  process, measured, unattributed: a Python-capable or shell launch whose child data file exists but could not be given to this test
    PU  process, unmeasured: such a launch that wrote no data file
    P?  such a launch when the facts have no data-file information (plain facts mode, Q0): neither PM nor PU
    F   a repository-defined fixture of scope class, module, package or session in the test's closure (builtin and plugin fixtures such as
        ``tmp_path`` do not count)
    S   state-coupled: the facts record flags the test (it judges code by reading what other tests recorded or the source text; plan
        `docs/plans/connected-code-graph-p3-tests-recall-state-coupled.md` 2.4)
    X   none of the above (a launch of another binary, such as ``git``, is neither PM, PU nor P?)

**Disclosure class** (exactly one, decided by what the answer discloses for that test, never by label precedence)::

    N noticed  every label other than W is PU, S or F at scope package/session (at least one present), the test is in the facts record's
               unmeasured set, the answer carries the typed notice with the run field above 0 for each such label, and, when PU is among them,
               the component's ``unattributedChildren`` is 0 (a measured child whose pid ancestry failed would otherwise look unmeasured); when S is
               among them, a merged run has ``stateCoupledTests`` above 0 and the test's own component's facts list the node id
    C cap      not N, and the test is W: only the cap sentence says anything
    U          not N and not W: in neither the answer nor the window listing

A gap in the measurement can only move a test toward C or U, never into N.
"""
from __future__ import annotations

import json
import re
from typing import Any, Iterable

import facts as fx

W, PM, PU, PQ, F, S, X = "W", "PM", "PU", "P?", "F", "S", "X"
NOTICE_CODE = "test-evidence-not-measured"
OPAQUE_KINDS = ("fork", "system")
#: The five C6 anchors' answer-size bound (rework plan 2.2), in bytes.
M5_BYTES_BOUND = 600_000

Key = tuple[str, str]  # (repo-relative test file, test function name without [params])


def truth_key(path: str, qname_or_name: str) -> Key:
    """The (file, function) pair a truth test is counted by: params stripped, last name part."""
    bare = re.sub(r"\[.*$", "", qname_or_name)  # parameters first: they may hold "." or "::"
    return (path, bare.split("::")[-1].split(".")[-1])


def answer_info(doc: dict[str, Any]) -> dict[str, Any]:
    """The facts of one ``tests-for-change`` answer the disclosure rule reads."""
    tm = doc.get("testMap") or {}
    runs = [r for r in (tm.get("runs") or []) if r.get("status") == "merged"]
    return {
        "capSentence": "possibleTestsNotListed" in tm,
        "notice": any(n.get("code") == NOTICE_CODE for n in doc.get("notices") or []),
        "runs": [{"processTests": r.get("processTests"), "unmeasuredProcessTests": r.get("unmeasuredProcessTests"),
                  "unattributedFixtureTests": r.get("unattributedFixtureTests"), "stateCoupledTests": r.get("stateCoupledTests")} for r in runs],
    }


def listed_of(doc: dict[str, Any]) -> dict[Key, list[tuple[str, str]]]:
    """key -> [(status, evidence)] of the tests an answer lists."""
    out: dict[Key, list[tuple[str, str]]] = {}
    for t in (doc.get("testMap") or {}).get("tests") or []:
        out.setdefault(truth_key(t["path"], t["qname"]), []).append((t["status"], t["evidence"]))
    return out


def launch_counts(launch: dict[str, Any]) -> bool:
    """A launch that is Python-capable or a shell (the facts record's ``pythonCapable``), or opaque (``os.system``, ``fork``)."""
    return bool(launch["pythonCapable"]) or launch["kind"] in OPAQUE_KINDS


def labels_of(key: Key, nodeids: Iterable[str], window_keys: set[Key], facts_tests: dict[str, Any]) -> tuple[set[str], set[str], int]:
    """(labels, F scopes, node ids with no facts). Unioned over a key's node ids (parametrized instances)."""
    labels: set[str] = set()
    fscopes: set[str] = set()
    nofacts = 0
    if key in window_keys:
        labels.add(W)
    for nid in nodeids:
        rec = facts_tests.get(nid)
        if rec is None:
            nofacts += 1
            continue
        for ln in rec["launches"]:
            if not launch_counts(ln):
                continue
            if "dataFile" not in ln:
                labels.add(PQ)
            elif not ln["dataFile"]:
                labels.add(PU)
            elif not ln.get("attributed", False):
                labels.add(PM)
        for f in rec["fixtures"]:
            if f["repoDefined"] and f["scope"] in fx.SHARED_SCOPES:
                labels.add(F)
                fscopes.add(f["scope"])
        if rec.get("stateCoupled") is True:
            labels.add(S)
    if not labels:
        labels.add(X)
    return labels, fscopes, nofacts


def foreign_launch(nodeids: Iterable[str], facts_tests: dict[str, Any]) -> bool:
    """The test starts another binary (``git``): that launch is no label, but the test's in-process side is then unexplained (G1)."""
    return any(not launch_counts(ln) for n in nodeids for ln in (facts_tests.get(n) or {"launches": []})["launches"])


def _run_field_above_zero(info: dict[str, Any], field: str) -> bool:
    """Some merged run carries ``field`` and it is above 0. An absent field is unknown, never a count."""
    return any(r.get(field) is not None and r[field] > 0 for r in info["runs"])


def disclosure_class(labels: set[str], fscopes: set[str], in_set: bool, info: dict[str, Any], unattributed_children: int | None,
                     foreign: bool = False, s_listed: bool = False) -> tuple[str, list[str]]:
    """(``N``/``C``/``U``, reasons the test is not N). ``unattributedChildren`` is ``None`` when the component's record does not state it."""
    non_w = labels - {W}
    blockers: list[str] = []
    if not non_w:
        blockers.append("no label other than W: nothing the notice could explain")
    for lb in sorted(non_w):
        if lb in (PU, S):
            continue
        if lb == F and fscopes and fscopes <= set(fx.UNATTRIBUTED_SCOPES):
            continue
        blockers.append(f"label {lb}" + (f" at scope {'/'.join(sorted(fscopes - set(fx.UNATTRIBUTED_SCOPES)))}" if lb == F else "") + " is not unmeasurable by design")
    if foreign:
        blockers.append("the test also launches another binary: its in-process side is unexplained")
    if not in_set:
        blockers.append("not in the facts record's unmeasured set")
    if not info["notice"]:
        blockers.append("the answer carries no notice")
    if PU in non_w:
        if not _run_field_above_zero(info, "unmeasuredProcessTests"):
            blockers.append("no merged run has unmeasuredProcessTests above 0")
        if unattributed_children != 0:
            blockers.append(f"unattributedChildren is {unattributed_children!r}, not 0: PU not trusted")
    if S in non_w:
        if not _run_field_above_zero(info, "stateCoupledTests"):
            blockers.append("no merged run has stateCoupledTests above 0")
        if not s_listed:
            blockers.append("the test's own component's facts do not list it in stateCoupledTests")
    if F in non_w and not _run_field_above_zero(info, "unattributedFixtureTests"):
        blockers.append("no merged run has unattributedFixtureTests above 0")
    if not blockers:
        return "N", []
    return ("C" if W in labels else "U"), blockers


def classify_function(fn: dict[str, Any], facts_tests: dict[str, Any], unattributed_children: int | None = None,
                      unmeasured: set[str] | None = None, state_coupled: set[str] | None = None) -> dict[str, Any]:
    """One function. ``fn``: ``truth`` {key: [nodeids]}, ``listed`` {key: [(status, evidence)]}, ``windowKeys`` set of keys, ``answer`` answer_info.

    ``unattributed_children``: the component's count (``None``: not stated, so PU is not trusted). ``unmeasured``: the node ids of the facts record's
    unmeasured set (``None``: derived from ``facts_tests`` by ``facts.derive_unmeasured``). ``state_coupled``: the component's own ``stateCoupledTests``
    node ids (``None``: not stated, so S is not trusted).
    """
    if unmeasured is None:
        unmeasured = fx.derive_unmeasured(facts_tests)
    misses = []
    nofacts = 0
    for key in sorted(fn["truth"]):
        if key in fn["listed"]:
            continue
        labels, fscopes, nf = labels_of(key, fn["truth"][key], fn["windowKeys"], facts_tests)
        nofacts += nf
        in_set = any(n in unmeasured for n in fn["truth"][key])
        cls, blockers = disclosure_class(labels, fscopes, in_set, fn["answer"], unattributed_children, foreign_launch(fn["truth"][key], facts_tests),
                                       state_coupled is not None and all(n in state_coupled for n in fn["truth"][key] if (facts_tests.get(n) or {}).get("stateCoupled") is True))
        misses.append({"test": f"{key[0]}::{key[1]}", "labels": sorted(labels), "fixtureScopes": sorted(fscopes), "class": cls, "notNBecause": blockers})
    return {"comp": fn["comp"], "qname": fn["qname"], "truth": len(fn["truth"]), "listed": sum(1 for k in fn["truth"] if k in fn["listed"]),
            "confirmed": sum(1 for k in fn["truth"] if any(s == "confirmed" for s, _ in fn["listed"].get(k, []))),
            "staticFound": sum(1 for k in fn["truth"] if any(e in ("static", "both") for _, e in fn["listed"].get(k, []))),
            "misses": misses, "nodeidsWithoutFacts": nofacts}


def _rate(n: int, d: int) -> float | None:
    return None if d == 0 else round(n / d, 6)


def _measure(rows: list[dict[str, Any]], c_ceiling: float, total_ceiling: float) -> dict[str, Any]:
    truth = sum(r["truth"] for r in rows)
    misses = [m for r in rows for m in r["misses"]]
    u = [m for m in misses if m["class"] == "U"]
    c = [m for m in misses if m["class"] == "C"]
    n = [m for m in misses if m["class"] == "N"]
    w_any = [m for m in misses if W in m["labels"]]
    w_only = [m for m in misses if m["labels"] == [W]]
    confirmed = sum(r["confirmed"] for r in rows)
    static_found = sum(r["staticFound"] for r in rows)
    c_over = len(c) > c_ceiling * truth
    total_over = len(c) + len(n) > total_ceiling * truth
    return {
        "functions": len(rows), "truthTests": truth, "listed": sum(r["listed"] for r in rows), "missing": len(misses),
        "classes": {"N": len(n), "C": len(c), "U": len(u)},
        "M1": {"undisclosed": len(u), "gate": 0, "pass": len(u) == 0, "undisclosedTests": [m["test"] for m in u]},
        "M2": {"numerator": confirmed, "denominator": truth - len(n), "recall": _rate(confirmed, truth - len(n)), "excludedClassN": len(n)},
        "M3": {"C": len(c), "N": len(n), "cShare": _rate(len(c), truth), "cCeiling": c_ceiling, "cOverCeiling": c_over,
               "cPlusN": len(c) + len(n), "cPlusNShare": _rate(len(c) + len(n), truth), "totalCeiling": total_ceiling, "totalOverCeiling": total_over,
               "pass": not c_over and not total_over,
               "wAny": len(w_any), "wAnyShare": _rate(len(w_any), truth), "wOnly": len(w_only), "wOnlyShare": _rate(len(w_only), truth)},
        "M4": {"staticFound": static_found, "notFoundByStatic": truth - static_found, "truthTests": truth},
        "nByStateCoupledAlone": sum(1 for m in n if set(m["labels"]) - {W} == {S}),
        "labelSets": _label_sets(misses),
    }


def _label_sets(misses: list[dict[str, Any]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for m in misses:
        k = "+".join(m["labels"])
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def m5(anchor_answers: dict[str, dict[str, Any]], ran_counts: dict[str, int] | None = None) -> dict[str, Any]:
    """The precision guard: bytes, confirmed count and (when given) the ``RAN`` edge count per anchor answer; a Q1 gate on the bytes."""
    rows = {}
    for name, doc in sorted(anchor_answers.items()):
        size = len(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode())
        tests = (doc.get("testMap") or {}).get("tests") or []
        rows[name] = {"bytes": size, "confirmed": sum(1 for t in tests if t["status"] == "confirmed"),
                      "ran": None if ran_counts is None else ran_counts.get(name), "overBound": size > M5_BYTES_BOUND}
    return {"anchors": rows, "boundBytes": M5_BYTES_BOUND, "pass": all(not r["overBound"] for r in rows.values())}


def summarize(results: list[dict[str, Any]], c_ceiling: float = 0.01, total_ceiling: float = 0.03,
              anchors: dict[str, dict[str, Any]] | None = None, ran_counts: dict[str, int] | None = None,
              unattributed_children: dict[str, int | None] | None = None) -> dict[str, Any]:
    """M1 to M5 over classified functions: overall and per suite (component). ``unattributed_children`` is only reported (per component)."""
    out = _measure(results, c_ceiling, total_ceiling)
    comps = sorted({r["comp"] for r in results})
    out["bySuite"] = {c: _measure([r for r in results if r["comp"] == c], c_ceiling, total_ceiling) for c in comps}
    out["nodeidsWithoutFacts"] = sum(r["nodeidsWithoutFacts"] for r in results)
    out["misses"] = [dict(m, comp=r["comp"], qname=r["qname"]) for r in results for m in r["misses"]]
    if unattributed_children is not None:
        out["unattributedChildren"] = dict(sorted(unattributed_children.items()))
    if anchors is not None:
        out["M5"] = m5(anchors, ran_counts)
    return out
