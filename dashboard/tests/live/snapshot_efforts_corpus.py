"""Freeze the real corpus the efforts rules read into `tests/fixtures/efforts_corpus.json.gz`.

Run (read-only on the repo):   .venv/bin/python tests/live/snapshot_efforts_corpus.py

What is kept is exactly what the rules read: each document's path and header line, each history
file's `##`-`####` heading lines, the registry events and project file, and the unit and open
item rows. `tests/test_efforts_pinned.py` rebuilds a tree from it and asserts exact figures that
cannot move with the live repository. The registry is copied as the tracked JSONL only; the
legacy efforts the tests mint are minted in the rebuilt copy.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import effortfakes  # noqa: E402,F401  (pins wilib)
import measure_efforts as ind  # noqa: E402
from test_efforts_corpus import graph_rows  # noqa: E402

REPO = HERE.parents[2]
OUT = HERE.parent / "fixtures" / "efforts_corpus.json.gz"


def header_line(rel: str) -> str | None:
    for line in (REPO / rel).read_text(encoding="utf-8", errors="replace")[:16384].splitlines()[:4]:
        if line.startswith("> **Status:**"):
            return line
    return None


def has_unit_table(path: Path) -> bool:
    from coordgraph.parse.ledger import map_columns
    from coordgraph.parse.tables import find_tables

    text = path.read_text(encoding="utf-8", errors="replace")[:16384]
    return any({"unit", "status"} <= set(map_columns(t.header)) for t in find_tables(text))


def heading_lines(rel: str) -> list[str]:
    """The `#` lines outside fenced code (a fenced `#` line is a comment, not a heading)."""
    out, in_fence = [], False
    for line in (REPO / rel).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
        elif not in_fence and line.startswith("#"):
            out.append(line)
    return out


def main() -> None:
    units, items = graph_rows(REPO)
    data = {
        "docs": {p: header_line(p) for p in ind.doc_paths(REPO)},
        "ledger_tables": [
            p
            for p in ind.doc_paths(REPO)
            if p.endswith("-coordination.md") and has_unit_table(REPO / p)
        ],
        "histories": {p: heading_lines(p) for p in ind.history_paths(REPO)},
        "registry": (REPO / ".work-items" / "registry.jsonl").read_text(encoding="utf-8"),
        "project": (REPO / ".work-items" / "project.json").read_text(encoding="utf-8"),
        "units": units,
        "items": items,
    }
    OUT.parent.mkdir(exist_ok=True)
    with gzip.open(OUT, "wt", encoding="utf-8", compresslevel=9) as fh:
        json.dump(data, fh, separators=(",", ":"), sort_keys=True)
    print(
        OUT,
        OUT.stat().st_size,
        "bytes;",
        len(data["docs"]),
        "docs;",
        len(data["histories"]),
        "histories",
    )


if __name__ == "__main__":
    main()
