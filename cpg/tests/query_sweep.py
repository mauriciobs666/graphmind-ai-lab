"""C-1001 P3 M4: the "no query site disappears" sweep over assembled records (plan §4.1; review `p3-a-impl` M4).

A query site is a call whose callee is one of ``SWEEP_CALLEES``; it is *accounted for* when a pack gave it a fact (an edge, or the
keyless ``data:unresolved`` / ``env:unresolved`` point: both are accesses of its ``siteId``). :func:`unaccounted` lists the rest, as
``(path, function, callee)`` with a count; a prose mention in a Markdown prompt (``callKind: mention``) is no call; a checked-in exception list says why each of them is allowed to have none.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from ccg import ids
from ccg.packrt import run_packs
from ccg.rulepack import load_pack

SWEEP_CALLEES = frozenset({"query", "ro_query", "execute_command", "execute", "executemany", "executescript"})


def unaccounted(units: list[list[dict]], packs: list[dict]) -> dict[tuple[str, str, str], int]:
    """The query-site calls of ``units`` (lists of assembled records) that no pack of ``packs`` gives a fact, per
    ``(path, function, callee)``: how many (a count, so a sibling that starts to disappear next to a listed one shows)."""
    with_fact = {f["siteId"] for f in run_packs(units, packs).accesses}
    out: Counter = Counter()
    for records in units:
        symbols = {r["id"]: r for r in records if r["type"] == "symbol"}
        for r in records:
            if r["type"] == "callsite" and r["callKind"] != "mention" and r["calleeName"] in SWEEP_CALLEES and r["id"] not in with_fact:
                sym = symbols[r["symbolId"]]
                out[(sym["path"], sym["qname"].split("::")[-1], r["calleeName"])] += 1
    return dict(sorted(out.items()))


def load_bundle_units(directory: Path) -> list[list[dict]]:
    """The stored per-unit bundles of a build (``*.bundle.jsonl``), one record list each."""
    return [[json.loads(line) for line in p.read_text(encoding="utf-8").split("\n") if line]
            for p in sorted(directory.glob("*.bundle.jsonl"))]


def load_packs(root: Path, names) -> list[dict]:
    return [load_pack(root / "packs" / n / "pack.yaml") for n in names]
