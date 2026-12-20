"""QA-side S4 reports of the closing re-run Q1b (plan `docs/plans/connected-code-graph-p3-tests-recall-state-coupled.md` 2.4, Pass 13 finding Q2).

Not part of the frozen chain and not imported by ``classify.py`` or ``score.py``; it reads a ``score.py --run`` result and the sample it scored
and prints, as JSON, for one sample:

* ``pTests``: every test of the three components that predicate P holds at the commit ``--ref`` (blobs read with ``git show``), with its clause;
* ``pPairs``: the truth pairs (a truth test = (file, function) of the sample's function) whose test is in P: listed or missing, class, labels;
* ``nByStateCoupledAlone``: the N pairs whose labels without W are exactly ``S``, each with its clause and the test's ``RAN`` edges (optional, from a
  read-only ``ccg raw`` query via ``--ran``); a ``RAN`` edge to the injected function is an instrument defect, counted U here;
* ``truthPairs``: the sample's truth-pair total, so the P share is stated.

Usage (from ``cpg/``)::

    .venv/bin/python eval/ac14_recall/q1b_reports.py --sample DIR --score score.json --ref F [--ran]
    .venv/bin/python eval/ac14_recall/q1b_reports.py --scan --ref F      # only the P list per component (no sample)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
CPG = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.dirname(CPG)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(CPG, "importers", "coveragepy"))

import score as sc  # noqa: E402
import ccg_statecoupled as P  # noqa: E402

TEST_DIRS = {"falkor-chat": "falkor-chat/server/tests", "llm-gateway": "llm-gateway/tests", "model-bench": "model-bench/tests"}


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout


def scan_tree(ref: str) -> dict[str, Any]:
    """P over every ``test_*.py`` under the three test trees at ``ref``: ``{comp: {"tests": {path::[Class.]name: clause}, "unparsable": n}}``."""
    out: dict[str, Any] = {}
    for comp, d in TEST_DIRS.items():
        files = [f for f in _git("ls-tree", "-r", "--name-only", ref, "--", d).splitlines() if f.endswith(".py") and os.path.basename(f).startswith("test_")]
        tests: dict[str, str] = {}
        unparsable = 0
        for f in files:
            scan = P.scan_source(_git("show", f"{ref}:{f}"))
            unparsable += scan.unparsable
            for (cls, name), clause in scan.clauses.items():
                tests[f"{f}::{cls + '.' if cls else ''}{name}"] = clause
        out[comp] = {"tests": dict(sorted(tests.items())), "unparsable": unparsable, "count": len(tests)}
    return out


def _split_nid(nid: str) -> tuple[str, str | None, str]:
    """node id ``file::[Class::]name[params]`` (component-relative) -> (file, class, name without params)."""
    import re
    p, _, rest = nid.partition("::")
    parts = re.sub(r"\[.*$", "", rest).split("::")
    return p, (parts[0] if len(parts) > 1 else None), parts[-1]


def _raw(ccg_cli: list[str], cy: str) -> list[Any]:
    p = subprocess.run([*ccg_cli, "raw", "--cypher", cy], cwd=CPG, capture_output=True, text=True)
    try:
        return json.loads(p.stdout)["rows"]
    except (json.JSONDecodeError, KeyError):
        raise RuntimeError(f"raw failed: rc {p.returncode} {p.stderr.strip()[:200]}")


def ran_edges(ccg_cli: list[str], test_symbol_qnames: list[str]) -> dict[str, list[str]]:
    """``{test qname: [target qnames of its RAN edges]}`` by a read-only raw query (the test symbol's qname is ``path::[Class.]name``).

    Raises when the test symbol itself is not in the store (a wrong qname would read as "0 edges")."""
    out: dict[str, list[str]] = {}
    for q in test_symbol_qnames:
        lit = q.replace("\\", "\\\\").replace("'", "\\'")
        if _raw(ccg_cli, f"MATCH (t:Symbol {{qname: '{lit}'}}) RETURN count(t)")[0][0] < 1:
            raise RuntimeError(f"test symbol not found in the store: {q}")
        cy = f"MATCH (t:Symbol {{qname: '{lit}'}})-[:RAN]->(s:Symbol) RETURN DISTINCT s.qname"
        p = subprocess.run([*ccg_cli, "raw", "--cypher", cy], cwd=CPG, capture_output=True, text=True)
        try:
            doc = json.loads(p.stdout)
        except json.JSONDecodeError:
            raise RuntimeError(f"raw failed for {q}: rc {p.returncode} {p.stderr.strip()[:200]}")
        rows = doc.get("rows") if isinstance(doc, dict) else None
        if rows is None:
            raise RuntimeError(f"raw answer without rows for {q}: {str(doc)[:200]}")
        out[q] = sorted(r[0] if isinstance(r, list) else r for r in rows)
    return out


def report(sample: str, score: dict[str, Any], ref: str, ran_cli: list[str] | None) -> dict[str, Any]:
    scan = scan_tree(ref)
    p_by_comp = {c: set(v["tests"]) for c, v in scan.items()}
    functions, _ = sc.load_sample(sample)
    misses = {}
    for m in score["misses"]:
        misses[(m["comp"], m["qname"], m["test"])] = m
    pairs: list[dict[str, Any]] = []
    total = 0
    for fn in functions:
        comp = fn["comp"]
        cdir = sc.COMPONENT_DIR[comp]
        for key, nids in sorted(fn["truth"].items()):
            total += 1
            hit = None
            for nid in nids:
                f, cls, name = _split_nid(nid)
                full = f"{cdir}/{f}"
                tid = f"{full}::{cls + '.' if cls else ''}{name}"
                if tid in p_by_comp[comp]:
                    hit = (tid, scan[comp]["tests"][tid], full, cls, name)
                    break
            if hit is None:
                continue
            m = misses.get((comp, fn["qname"], f"{key[0]}::{key[1]}"))
            pairs.append({"comp": comp, "function": fn["qname"], "test": hit[0], "clause": hit[1],
                          "status": "missing" if m else "listed", "class": m["class"] if m else None, "labels": m["labels"] if m else None,
                          "_symq": f"{hit[2]}::{hit[3] + '.' if hit[3] else ''}{hit[4]}"})
    nby = [dict(p) for p in pairs if p["class"] == "N" and set(p["labels"]) - {"W"} == {"S"}]
    if ran_cli is not None and nby:
        edges = ran_edges(ran_cli, sorted({p["_symq"] for p in nby}))
        for p in nby:
            tg = edges[p["_symq"]]
            p["ranEdges"] = len(tg)
            p["ranToInjected"] = p["function"] in tg
    for p in pairs:
        p.pop("_symq", None)
    for p in nby:
        p.pop("_symq", None)
    return {
        "ref": ref, "truthPairs": total, "pPairs": len(pairs), "pPairShare": round(len(pairs) / total, 6) if total else None,
        "pPairsListed": sum(1 for p in pairs if p["status"] == "listed"), "pPairsMissing": sum(1 for p in pairs if p["status"] == "missing"),
        "pPairsDistinctTests": len({(p["comp"], p["test"]) for p in pairs}),
        "pPairsPerSample": pairs, "nByStateCoupledAlone": nby,
        "ranToInjectedCount": sum(1 for p in nby if p.get("ranToInjected")),
        "pTestsPerComponent": {c: v["count"] for c, v in scan.items()}, "unparsable": {c: v["unparsable"] for c, v in scan.items()},
        "pTests": {c: v["tests"] for c, v in scan.items()},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample")
    ap.add_argument("--score")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--ran", action="store_true", help="read the RAN edges of each N-by-S test from the live store (ccg raw; env as for the CLI)")
    a = ap.parse_args(argv)
    if a.scan:
        print(json.dumps(scan_tree(a.ref), indent=1, sort_keys=True))
        return 0
    if not (a.sample and a.score):
        ap.error("--sample and --score are required")
    with open(a.score, encoding="utf-8") as fh:
        score = json.load(fh)
    cli = [sys.executable, "-m", "clients.cli.main"] if a.ran else None
    print(json.dumps(report(a.sample, score, a.ref, cli), indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
