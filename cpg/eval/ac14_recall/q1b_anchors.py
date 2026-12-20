"""QA-side M5 anchor check (Q1b report section 10): asks ``tests-for-change`` for six anchors and applies ``classify.m5`` (each answer under 600,000
bytes, ``RAN`` fan-in beside it).

Needs a **live ccg store** built at the commit under test (``ccg ask`` and read-only ``ccg raw``; run from ``cpg/``). The anchor qnames are the
recorded ``cpg/tests/data/ac14_recall/v3/anchor_qnames.json``. Not part of the frozen chain.

    .venv/bin/python eval/ac14_recall/q1b_anchors.py --out DIR [--qnames FILE] [--cli "python -m clients.cli.main"]
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CPG = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

import classify  # noqa: E402

DEFAULT_CLI = f"{shlex.quote(sys.executable)} -m clients.cli.main"
DEFAULT_QNAMES = os.path.join(CPG, "tests", "data", "ac14_recall", "v3", "anchor_qnames.json")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="directory for anchors.json / ran_raw.json")
    ap.add_argument("--qnames", default=DEFAULT_QNAMES)
    ap.add_argument("--cli", default=DEFAULT_CLI, help="the ccg CLI command (default: this venv's clients.cli.main)")
    a = ap.parse_args(argv)
    cli = shlex.split(a.cli)
    with open(a.qnames, encoding="utf-8") as fh:
        qn = json.load(fh)
    os.makedirs(a.out, exist_ok=True)
    ans: dict = {}
    ran: dict = {}
    for name, q in qn.items():
        req = {"useCase": "tests-for-change", "anchor": {"kind": "symbol", "repo": "graphmind-ai-lab", "qname": q}}
        p = subprocess.run([*cli, "ask", "--request", json.dumps(req)], cwd=CPG, capture_output=True, text=True)
        ans[name] = json.loads(p.stdout)
        lit = q.replace("'", "\\'")
        cy = f"MATCH (t:Symbol)-[:RAN]->(s:Symbol {{qname: '{lit}'}}) RETURN count(DISTINCT t)"
        r = subprocess.run([*cli, "raw", "--cypher", cy], cwd=CPG, capture_output=True, text=True)
        ran[name] = json.loads(r.stdout)["rows"]
        print(name, len(p.stdout), ran[name], flush=True)
    with open(os.path.join(a.out, "anchors.json"), "w", encoding="utf-8") as fh:
        json.dump(ans, fh)
    with open(os.path.join(a.out, "ran_raw.json"), "w", encoding="utf-8") as fh:
        json.dump(ran, fh)
    m = classify.m5(ans, {k: (v[0][0] if v and v[0] else None) for k, v in ran.items()})
    print(json.dumps(m, indent=1, sort_keys=True))
    return 0 if m.get("pass") else 1


if __name__ == "__main__":
    sys.exit(main())
