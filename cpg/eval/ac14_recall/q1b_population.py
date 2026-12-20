"""QA-side population extractor for the AC-14 draw (Q1b, Pass 13 finding Q3): no committed extractor existed.

Reads the three package roots at a commit with ``git show`` and ``ast`` (no store, no checkout): every ``def``/``async def`` that is not a
property accessor, nested ones included, qname ``<path>::<Class.>*<func>``, as ``draw.py`` expects
(``{component: [{id, qname, path, l0, l1}]}``; ``id`` is a ``src:`` placeholder, the ranking uses the qname only). Checked in Q1b: at
``8d1767cc`` it gives 273 / 514 / 697 (the stored v1 population sizes) and ``draw.py`` over it with the v1 seed reproduces the stored v1
``draw.json`` for all three components; ``@property``, ``cached_property``, ``setter``, ``getter``, ``deleter`` are excluded because the
store gives them another kind. Not part of the frozen chain; not imported by ``classify.py`` or ``score.py``. Usage (from ``cpg/``)::

    .venv/bin/python eval/ac14_recall/q1b_population.py <commit> <out.json> [--repo DIR]
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
from typing import Any, Iterator

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ROOTS = {"llm-gateway": "llm-gateway/src/llmgateway", "model-bench": "model-bench/modelbench", "falkor-chat": "falkor-chat/server/falkorchat"}
ACCESSORS = ("property", "cached_property", "setter", "getter", "deleter")


def _git(repo: str, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout


def is_accessor(node: ast.AST) -> bool:
    for d in node.decorator_list:  # type: ignore[attr-defined]
        x = d.func if isinstance(d, ast.Call) else d
        name = x.attr if isinstance(x, ast.Attribute) else getattr(x, "id", None)
        if name in ACCESSORS:
            return True
    return False


def walk(tree: ast.AST, prefix: str = "") -> Iterator[tuple[str, ast.AST]]:
    """Every non-accessor function under ``tree``, through classes, functions and any other statement (``with``, ``if``, ``try``...)."""
    for n in ast.iter_child_nodes(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not is_accessor(n):
                yield prefix + n.name, n
            yield from walk(n, prefix + n.name + ".")
        elif isinstance(n, ast.ClassDef):
            yield from walk(n, prefix + n.name + ".")
        else:
            yield from walk(n, prefix)


def population(commit: str, repo: str = REPO) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for comp, root in ROOTS.items():
        rows = []
        for f in _git(repo, "ls-tree", "-r", "--name-only", commit, "--", root).splitlines():
            if not f.endswith(".py"):
                continue
            tree = ast.parse(_git(repo, "show", f"{commit}:{f}"))
            for q, n in walk(tree):
                rows.append({"id": f"src:{f}::{q}", "qname": f"{f}::{q}", "path": f, "l0": n.lineno, "l1": n.end_lineno})
        out[comp] = rows
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("commit")
    ap.add_argument("out")
    ap.add_argument("--repo", default=REPO, help="the git repository to read (default: this one)")
    a = ap.parse_args(argv)
    pop = population(a.commit, a.repo)
    print({c: len(v) for c, v in pop.items()}, file=sys.stderr)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(pop, fh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
