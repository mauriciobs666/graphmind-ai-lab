"""The sample driver of AC-14 recall (plan `docs/plans/connected-code-graph-p3-tests-recall.md` 2.5): ranked candidates in, ``inj_results.json`` out.

Takes the candidates of ``draw.json`` in order, runs ``inject.py`` on each (a raise as the function's first statement, the whole component suite)
and keeps it as a ``truth`` row when a test failed under injection that passed both baseline runs; every other try is a reported skip
(``skip-no-failing-test``, ``skip-hang-timeout``, ``skip-collection``, ``skip-function-not-found``) and the next candidate replaces it, until each
component has its quota (10 on the fresh sample). The skips stay in the output. A ranking exhausted before its quota is a shortfall: reported, exit 1.

The real run needs the scratch copy and the venvs of ``inject.py`` (``AC14_WORK``, ``AC14_VENVS``, ``FC_DB_PORT``) and the two baseline runs
(``baseline.py``) in ``--baselines``::

    .venv/bin/python eval/ac14_recall/sample.py --draw draw.json --dry [--quota COMP=N ...]
    .venv/bin/python eval/ac14_recall/sample.py --draw draw.json --baselines DIR --out DIR/inj_results.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile
from typing import Any, Callable

HERE = os.path.dirname(os.path.abspath(__file__))
COMPONENTS = ("llm-gateway", "model-bench", "falkor-chat")
DEFAULT_QUOTA = 10


class SampleError(RuntimeError):
    """The inputs of the driver are incomplete."""


def inject_argv(comp: str, cand: dict[str, Any], out: str) -> list[str]:
    """``inject.py COMP RELFILE FUNCQNAME LINE OUTJSON``: the file relative to the repository root, the qualified name after ``::``, the first line."""
    return [os.path.join(HERE, "inject.py"), comp, cand["path"], cand["qname"].split("::", 1)[1], str(cand["l0"]), out]


def inject(comp: str, cand: dict[str, Any]) -> dict[str, Any]:
    """The real run: one ``inject.py`` process, its JSON result."""
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "inj.json")
        argv = inject_argv(comp, cand, out)
        subprocess.run([sys.executable] + argv, check=True, capture_output=True, text=True)
        with open(out, encoding="utf-8") as fh:
            return json.load(fh)


def read_baselines(directory: str) -> dict[str, set[str]]:
    """The union of the failing node ids of every ``base_<component>_<n>.json``; a component without two runs is refused."""
    out: dict[str, set[str]] = {}
    for comp in COMPONENTS:
        paths = sorted(glob.glob(os.path.join(directory, f"base_{comp}_*.json")))
        if len(paths) < 2:
            raise SampleError(f"{comp}: {len(paths)} baseline run(s) in {directory}, two are required")
        failed: set[str] = set()
        for p in paths:
            with open(p, encoding="utf-8") as fh:
                failed |= set(json.load(fh)["failed"])
        out[comp] = failed
    return out


def _row(comp: str, cand: dict[str, Any], status: str, truth: list[str], tail: str) -> dict[str, Any]:
    return {"comp": comp, "qname": cand["qname"], "id": cand["id"], "status": status, "truth": truth, "tail": tail}


def classify_try(comp: str, cand: dict[str, Any], res: dict[str, Any], baseline: set[str]) -> dict[str, Any]:
    if "skip" in res:
        return _row(comp, cand, "skip-function-not-found", [], res["skip"])
    tail = res.get("tail", "")
    if tail == "TIMEOUT":
        return _row(comp, cand, "skip-hang-timeout", [], tail)
    if res.get("rc") in (2, 3, 4):  # pytest: interrupted (collection errors), internal error, usage error
        return _row(comp, cand, "skip-collection", [], tail)
    truth = sorted(set(res.get("failed", [])) - baseline)
    return _row(comp, cand, "truth" if truth else "skip-no-failing-test", truth, tail)


def build(draw: dict[str, list[dict[str, Any]]], quota: dict[str, int], run: Callable[[str, dict[str, Any]], dict[str, Any]],
          baseline: dict[str, set[str]], log: Callable[[str], None] = lambda s: None) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """``(rows, shortfall)``: every try in order, and per component the missing count when its ranking ran out."""
    rows: list[dict[str, Any]] = []
    short: dict[str, int] = {}
    for comp in COMPONENTS:
        if comp not in quota:
            continue
        have = 0
        for cand in draw.get(comp, []):
            if have >= quota[comp]:
                break
            row = classify_try(comp, cand, run(comp, cand), baseline.get(comp, set()))
            rows.append(row)
            have += row["status"] == "truth"
            log(f"{comp} {cand['qname']} {row['status']} ({len(row['truth'])} truth)")
        if have < quota[comp]:
            short[comp] = quota[comp] - have
    return rows, short


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draw", required=True, help="draw.json: {component: [candidate, ...]} in rank order")
    ap.add_argument("--quota", action="append", default=[], metavar="COMP=N", help=f"truth functions wanted per component (default {DEFAULT_QUOTA} each)")
    ap.add_argument("--dry", action="store_true", help="print the candidate order and the counts; run nothing")
    ap.add_argument("--baselines", help="directory with base_<component>_{1,2}.json")
    ap.add_argument("--out", help="inj_results.json to write")
    a = ap.parse_args(argv)
    quota = {c: DEFAULT_QUOTA for c in COMPONENTS}
    for spec in a.quota:
        comp, _, n = spec.partition("=")
        quota[comp] = int(n)
    with open(a.draw, encoding="utf-8") as fh:
        draw = json.load(fh)
    if a.dry:
        for comp in COMPONENTS:
            cands = draw.get(comp, [])
            print(f"{comp}: candidates {len(cands)}, quota {quota[comp]}")
            for i, c in enumerate(cands):
                print(f"  {i + 1:3} {c['qname']}  line {c['l0']}")
        return 0
    if not a.baselines or not a.out:
        ap.error("--baselines and --out are required (or --dry)")
    baseline = read_baselines(a.baselines)
    rows, short = build(draw, quota, inject, baseline, log=lambda s: print(s, flush=True))
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=1)
    print(json.dumps({"tries": len(rows), "truth": sum(r["status"] == "truth" for r in rows),
                      "skips": [(r["qname"], r["status"]) for r in rows if r["status"] != "truth"], "shortfall": short}, sort_keys=True))
    return 1 if short else 0


if __name__ == "__main__":
    sys.exit(main())
