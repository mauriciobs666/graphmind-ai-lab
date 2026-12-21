"""Live measurement of the `initiatives` check (plan `docs/plans/dashboard4.md` 5.4, unit U4).

Re-runnable:   .venv/bin/python tests/live/measure_initiatives.py [--cycles N]

Read-only: runs the real check against the real tree, the real registry and the `coordination`
graph on `DASHBOARD_COORD_HOST:PORT` (default 127.0.0.1:6379, the shared `falkordb-dev`; it only
issues `GRAPH.RO_QUERY` reads), plus the three read-only git calls. Prints wall time over N
cycles, row, stage and state counts, coverage, the notices, and the size of the `initiatives`
section and of the whole `/api/state` body as `compose` makes them. Needs no Docker.
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dashboard.compose import compose  # noqa: E402
from dashboard.config import load  # noqa: E402
from dashboard.registry import build_checks  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles", type=int, default=20)
    args = ap.parse_args()
    cfg = load({})
    checks = {c.source: c for c in build_checks(cfg)}
    check = checks["initiatives"]
    times, result = [], None
    for _ in range(args.cycles):
        start = time.monotonic()
        result = check.run()
        times.append(time.monotonic() - start)
    assert result is not None
    print(f"check timeout (DASHBOARD_CHECK_TIMEOUT_S): {cfg.check_timeout_s:g} s")
    print(
        f"cycles {args.cycles}: min {min(times):.3f} s  median {statistics.median(times):.3f} s  "
        f"max {max(times):.3f} s"
    )
    if result.unreadable is not None or result.initiatives is None:
        print(f"UNREADABLE: {result.unreadable}")
        return 1
    snap = compose({"initiatives": result}, {"initiatives": check}, now=result.observed_at)
    section = snap["initiatives"]
    rows = section["rows"]
    print(f"rows {len(rows)}  coverage {section['coverage']}")
    print("stages", dict(collections.Counter(r["stage"] for r in rows)))
    print("states", dict(collections.Counter(r["state"] for r in rows)))
    print(
        "flagged",
        sum(r["flagged"] for r in rows),
        " stale",
        sum(r["stale"] for r in rows),
        " blocked recorded",
        sum(r["blocked"] is not None for r in rows),
        " waiting",
        sum(bool(r["waiting"]) for r in rows),
    )
    print("notices", section["notices"], "findings", len(section["findings"]))
    print(f"initiatives section {len(json.dumps(section).encode())} bytes")
    print(f"first rows: {[(r['id'], r['stage'], r['changed']) for r in rows[:5]]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
