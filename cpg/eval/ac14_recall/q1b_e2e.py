"""QA-side e2e-kind population read (Q1b prediction 3): counts the symbols per ``testKind`` and lists the ``e2e`` ones.

Needs a **live ccg store** built at the commit under test (read-only ``ccg raw``; env as for the CLI, run from ``cpg/``). Not part of the frozen chain.

    .venv/bin/python eval/ac14_recall/q1b_e2e.py --out e2e_symbols.json [--cli "python -m clients.cli.main"]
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


def raw(cli: list[str], cypher: str) -> dict:
    p = subprocess.run([*cli, "raw", "--cypher", cypher], cwd=CPG, capture_output=True, text=True)
    return json.loads(p.stdout)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cli", default=DEFAULT_CLI, help="the ccg CLI command (default: this venv's clients.cli.main)")
    a = ap.parse_args(argv)
    cli = shlex.split(a.cli)
    for kind in ("e2e", "integration", "unit"):
        print(kind, raw(cli, f"MATCH (s:Symbol {{testKind: '{kind}'}}) RETURN count(s)")["rows"])
    r = raw(cli, "MATCH (s:Symbol {testKind: 'e2e'}) RETURN s.qname, s.path, s.lineStart, s.lineEnd, s.kind ORDER BY s.path, s.lineStart")
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(r, fh, indent=1)
    print(len(r["rows"]))
    for row in r["rows"]:
        print(row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
