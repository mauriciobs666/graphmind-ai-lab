"""QA-side readback guard (plan `docs/plans/connected-code-graph-p3-tests-recall-state-coupled.md` 2.6): the merged coverage runs of one
``tests-for-change`` answer must read ``stateCoupledTests`` 11 / 4 / 5 (falkor-chat / llm-gateway / model-bench) and the markdown form must render.

Needs a **live ccg store** built at the commit under test (``ccg ask``; env as for the CLI, run from ``cpg/``). Exit 1 when a count differs. Not part
of the frozen chain.

    .venv/bin/python eval/ac14_recall/q1b_readback.py --out DIR [--symbol QNAME] [--cli "python -m clients.cli.main"]
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys

CPG = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_CLI = f"{shlex.quote(sys.executable)} -m clients.cli.main"
DEFAULT_SYMBOL = "llm-gateway/src/llmgateway/keyholder.py::check_deployment"
WANT = {"falkor-chat": 11, "llm-gateway": 4, "model-bench": 5}
ROOTS = {"falkor-chat/server/falkorchat": "falkor-chat", "llm-gateway/src/llmgateway": "llm-gateway", "model-bench/modelbench": "model-bench"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="directory for readback_answer.json / .md")
    ap.add_argument("--symbol", default=DEFAULT_SYMBOL)
    ap.add_argument("--cli", default=DEFAULT_CLI, help="the ccg CLI command (default: this venv's clients.cli.main)")
    a = ap.parse_args(argv)
    cli = shlex.split(a.cli)
    req = json.dumps({"useCase": "tests-for-change", "anchor": {"kind": "symbol", "repo": "graphmind-ai-lab", "qname": a.symbol}})
    j = subprocess.run([*cli, "ask", "--request", req], cwd=CPG, capture_output=True, text=True)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "readback_answer.json"), "w", encoding="utf-8") as fh:
        fh.write(j.stdout)
    d = json.loads(j.stdout)
    print("rc", j.returncode, "stamp", d.get("stamp"))
    got = {}
    for r in d["testMap"]["runs"]:
        print(json.dumps({k: v for k, v in r.items() if k != "coverage"}, sort_keys=True))
        for root, comp in ROOTS.items():
            if root in (r.get("measuredRoots") or []):
                got[comp] = r.get("stateCoupledTests")
    md = subprocess.run([*cli, "ask", "--request", req, "--format", "markdown"], cwd=CPG, capture_output=True, text=True)
    with open(os.path.join(a.out, "readback_answer.md"), "w", encoding="utf-8") as fh:
        fh.write(md.stdout)
    print("md rc", md.returncode)
    ok = got == WANT and j.returncode == 0 and md.returncode == 0
    print("stateCoupledTests", got, "expected", WANT, "OK" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
