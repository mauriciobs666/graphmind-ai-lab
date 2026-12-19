"""The AC-14 recall classifier and the M1 to M5 arithmetic (plan `docs/plans/connected-code-graph-p3-tests-recall.md` 2.2 and 2.5).

A truth test that the default answer does not list (a *miss*) gets a **set** of labels, each from recorded facts and none from reading
source (never one class by precedence)::

    W   cap: the test is in the lifted window listing of the same snapshot
    PM  process, measured, unattributed: a Python-capable or shell launch whose child data file exists but could not be given to this test
    PU  process, unmeasured: such a launch that wrote no data file
    P?  such a launch when the facts have no data-file information (plain facts mode, Q0): neither PM nor PU, never disclosed
    F   a repository-defined fixture of scope class, module, package or session in the test's closure (builtin and plugin fixtures such as
        ``tmp_path`` do not count)
    X   none of the above (a launch of another binary, such as ``git``, is neither PM, PU nor P?)

A miss is **disclosed** only if every label it carries is disclosed by a mechanism visible in the answer for that function: W by the
cap sentence (``possibleTestsNotListed`` present); PU by the typed notice with the process line printed (some merged run has
``unmeasuredProcessTests`` absent or above 0); F at ``package``/``session`` only (every F scope of the test), by the notice with some merged run's
``unattributedFixtureTests`` above 0. PM, P?, X and F at class/module are never disclosed.
"""
from __future__ import annotations

import json
import re
from typing import Any, Iterable

import facts as fx

W, PM, PU, PQ, F, X = "W", "PM", "PU", "P?", "F", "X"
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
                  "unattributedFixtureTests": r.get("unattributedFixtureTests")} for r in runs],
    }


def listed_of(doc: dict[str, Any]) -> dict[Key, list[tuple[str, str]]]:
    """key -> [(status, evidence)] of the tests an answer lists."""
    out: dict[Key, list[tuple[str, str]]] = {}
    for t in (doc.get("testMap") or {}).get("tests") or []:
        out.setdefault(truth_key(t["path"], t["qname"]), []).append((t["status"], t["evidence"]))
    return out


def _process_line(info: dict[str, Any]) -> bool:
    return any(r["unmeasuredProcessTests"] is None or r["unmeasuredProcessTests"] > 0 for r in info["runs"])


def _fixture_line(info: dict[str, Any]) -> bool:
    return any(r["unattributedFixtureTests"] is not None and r["unattributedFixtureTests"] > 0 for r in info["runs"])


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
    if not labels:
        labels.add(X)
    return labels, fscopes, nofacts


def label_disclosed(label: str, fscopes: set[str], info: dict[str, Any]) -> bool:
    if label == W:
        return info["capSentence"]
    if label == PU:
        return info["notice"] and _process_line(info)
    if label == F:
        return bool(fscopes) and fscopes <= set(fx.UNATTRIBUTED_SCOPES) and info["notice"] and _fixture_line(info)
    return False  # PM, P?, X: never


def classify_function(fn: dict[str, Any], facts_tests: dict[str, Any]) -> dict[str, Any]:
    """One function. ``fn``: ``truth`` {key: [nodeids]}, ``listed`` {key: [(status, evidence)]}, ``windowKeys`` set of keys, ``answer`` answer_info."""
    misses = []
    nofacts = 0
    for key in sorted(fn["truth"]):
        if key in fn["listed"]:
            continue
        labels, fscopes, nf = labels_of(key, fn["truth"][key], fn["windowKeys"], facts_tests)
        nofacts += nf
        undisclosed = sorted(lb for lb in labels if not label_disclosed(lb, fscopes, fn["answer"]))
        misses.append({"test": f"{key[0]}::{key[1]}", "labels": sorted(labels), "fixtureScopes": sorted(fscopes),
                       "disclosed": not undisclosed, "undisclosedLabels": undisclosed})
    return {"comp": fn["comp"], "qname": fn["qname"], "truth": len(fn["truth"]), "listed": sum(1 for k in fn["truth"] if k in fn["listed"]),
            "confirmed": sum(1 for k in fn["truth"] if any(s == "confirmed" for s, _ in fn["listed"].get(k, []))),
            "staticFound": sum(1 for k in fn["truth"] if any(e in ("static", "both") for _, e in fn["listed"].get(k, []))),
            "misses": misses, "nodeidsWithoutFacts": nofacts}


def _rate(n: int, d: int) -> float | None:
    return None if d == 0 else round(n / d, 6)


def _measure(rows: list[dict[str, Any]], ceiling: float, w_ceiling: float) -> dict[str, Any]:
    truth = sum(r["truth"] for r in rows)
    misses = [m for r in rows for m in r["misses"]]
    undisclosed = [m for m in misses if not m["disclosed"]]
    only_p_unresolved = [m for m in undisclosed if set(m["undisclosedLabels"]) == {PQ}]
    unmeasurable = [m for m in misses if PU in m["labels"] or (F in m["labels"] and set(m["fixtureScopes"]) & set(fx.UNATTRIBUTED_SCOPES))]
    confirmed = sum(r["confirmed"] for r in rows)
    disclosed = [m for m in misses if m["disclosed"]]
    w_any = [m for m in misses if W in m["labels"]]
    w_only = [m for m in misses if m["labels"] == [W]]
    static_found = sum(r["staticFound"] for r in rows)
    return {
        "functions": len(rows), "truthTests": truth, "listed": sum(r["listed"] for r in rows), "missing": len(misses),
        "M1": {"undisclosed": len(undisclosed), "gate": 0, "pass": len(undisclosed) == 0,
               "ofWhichOnlyPUnresolved": len(only_p_unresolved), "undisclosedTests": [m["test"] for m in undisclosed]},
        "M2": {"numerator": confirmed, "denominator": truth - len(unmeasurable), "recall": _rate(confirmed, truth - len(unmeasurable)),
               "excludedUnmeasurable": len(unmeasurable)},
        "M3": {"disclosed": len(disclosed), "share": _rate(len(disclosed), truth), "ceiling": ceiling,
               "overCeiling": len(disclosed) > ceiling * truth,
               "wAny": len(w_any), "wAnyShare": _rate(len(w_any), truth), "wOnly": len(w_only), "wOnlyShare": _rate(len(w_only), truth),
               "wCeiling": w_ceiling, "wOverCeiling": len(w_any) > w_ceiling * truth},
        "M4": {"staticFound": static_found, "notFoundByStatic": truth - static_found, "truthTests": truth},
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


def summarize(results: list[dict[str, Any]], ceiling: float = 0.03, w_ceiling: float = 0.01,
              anchors: dict[str, dict[str, Any]] | None = None, ran_counts: dict[str, int] | None = None) -> dict[str, Any]:
    """M1 to M5 over classified functions: overall and per suite (component)."""
    out = _measure(results, ceiling, w_ceiling)
    comps = sorted({r["comp"] for r in results})
    out["bySuite"] = {c: _measure([r for r in results if r["comp"] == c], ceiling, w_ceiling) for c in comps}
    out["nodeidsWithoutFacts"] = sum(r["nodeidsWithoutFacts"] for r in results)
    out["misses"] = [dict(m, comp=r["comp"], qname=r["qname"]) for r in results for m in r["misses"]]
    if anchors is not None:
        out["M5"] = m5(anchors, ran_counts)
    return out
