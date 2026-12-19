"""The fresh draw of AC-14 recall (plan `docs/plans/connected-code-graph-p3-tests-recall.md` 2.5): the ranking rule, offline.

Rule (the one of ``cpg/tests/data/ac14_recall/README.md``): population = every non-test ``Symbol`` of kind ``function`` or ``method`` under
``llm-gateway/src/llmgateway``, ``model-bench/modelbench``, ``falkor-chat/server/falkorchat``, ranked ascending by ``sha256(seed + qname)``;
seed ``"ccg-p3-tests-v2|<buildCommit>"`` (the pipe is part of the string). The population is read from the built store at the build commit by the
caller (Q1) and handed in as JSON ``{component: [{"id", "qname", "path", "l0", "l1"}, ...]}``; this module needs no store::

    .venv/bin/python eval/ac14_recall/draw.py --population pop.json --commit <buildCommit> [--n 40] [--out draw.json]

``--seed S`` overrides the seed (the positive control: the stored v1 ``draw.json`` is reproduced with the v1 seed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from typing import Any

FIELDS = ("id", "qname", "path", "l0", "l1")


class DrawError(ValueError):
    """The population cannot be ranked."""


def seed_for(commit: str, version: str = "v2") -> str:
    return f"ccg-p3-tests-{version}|{commit}"


def rank(population: list[dict[str, Any]], seed: str) -> list[dict[str, Any]]:
    """The candidates in ascending ``sha256(seed + qname)`` order."""
    seen: set[str] = set()
    for c in population:
        for f in FIELDS:
            if f not in c:
                raise DrawError(f"candidate {c.get('qname')!r} has no {f!r}")
        if c["qname"] in seen:
            raise DrawError(f"qname repeated in the population: {c['qname']}")
        seen.add(c["qname"])
    return sorted(population, key=lambda c: hashlib.sha256((seed + c["qname"]).encode("utf-8")).hexdigest())


def draw(population: dict[str, list[dict[str, Any]]], seed: str, n: int = 40) -> dict[str, list[dict[str, Any]]]:
    """The first ``n`` ranked candidates per component."""
    return {comp: rank(rows, seed)[:n] for comp, rows in population.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--population", required=True, help="JSON {component: [candidate, ...]}")
    ap.add_argument("--commit", help="the frozen build commit (full hash); the seed is ccg-p3-tests-v2|<commit>")
    ap.add_argument("--seed", help="an explicit seed (overrides --commit)")
    ap.add_argument("--n", type=int, default=40, help="candidates kept per component (default 40)")
    ap.add_argument("--out", help="write the draw here (default: stdout)")
    a = ap.parse_args(argv)
    if not a.seed and not a.commit:
        ap.error("--commit or --seed is required")
    seed = a.seed or seed_for(a.commit)
    with open(a.population, encoding="utf-8") as fh:
        pop = json.load(fh)
    out = json.dumps(draw(pop, seed, a.n), indent=1)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(out + "\n")
    else:
        print(out)
    print(f"seed {seed!r}: " + ", ".join(f"{c} {min(a.n, len(r))} of {len(r)}" for c, r in sorted(pop.items())), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
