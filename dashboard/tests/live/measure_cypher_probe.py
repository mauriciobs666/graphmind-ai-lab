"""Re-runnable measurement of the cypher probe against the real wrapper (plan section 2).

Run with `dashboard/` as the working directory:
    .venv/bin/python tests/live/measure_cypher_probe.py [RUNS] [OUTPUT_FILE]
Prints one line per run (seconds, verdict) and a summary; writes the same JSON to OUTPUT_FILE.
Each run starts one short-lived `cypher-mcp=1` container, exactly like an agent session.
"""

from __future__ import annotations

import json
import statistics
import sys
import time

from dashboard.checks.probe_mcp import CypherMcpProbe
from dashboard.config import load


def main(argv: list[str]) -> int:
    runs = int(argv[1]) if len(argv) > 1 else 3
    out = argv[2] if len(argv) > 2 else None
    probe = CypherMcpProbe.from_config(load())
    rows = []
    for i in range(runs):
        start = time.monotonic()
        result = probe.run()
        seconds = round(time.monotonic() - start, 2)
        verdict = "healthy" if not result.findings else result.findings[0].detail["reason"]
        rows.append({"run": i + 1, "seconds": seconds, "verdict": verdict})
        print(f"run {i + 1}: {seconds:.2f} s  {verdict}", flush=True)
    secs = [r["seconds"] for r in rows]
    summary = {
        "runs": rows,
        "min": min(secs),
        "median": statistics.median(secs),
        "max": max(secs),
        "all_healthy": all(r["verdict"] == "healthy" for r in rows),
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "runs"}))
    if out:
        with open(out, "w") as fh:
            json.dump(summary, fh, indent=2)
    return 0 if summary["all_healthy"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
