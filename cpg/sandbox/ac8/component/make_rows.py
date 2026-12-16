"""make_rows.py -- writes the small assembled graph the AC-8 real run loads into its store (CO-10), as JSON.

    cpg/.venv/bin/python make_rows.py <out rows.json>

Host side, test venv: it reuses the engine's own live-test world (`tests/test_engine_answer.link_world_g`, ids rewritten to 32-hex by
`engine_answer_helpers.hexify`: one http contract `GET /x` provided by `srv/app.py::health`, one confirmed link, a call site, a config entry),
so the real component answers over a graph the engine's tests already vouch for. provision.py loads the file inside the scenario network.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = "graphmind-ai-lab"
TESTS = Path(__file__).resolve().parents[3] / "tests"


def main(out: str) -> int:
    sys.path.insert(0, str(TESTS))
    from engine_answer_helpers import hexify
    import test_engine_answer as TA
    g = TA.link_world_g()
    for nodes in g.rows.nodes.values():            # one repository, the proving system's own, so the component's anchors (its default manifest) resolve
        for n in nodes:
            if "repoId" in n:
                n["repoId"] = REPO
    g, _ = hexify(g)
    r = g.rows
    doc = {"nodes": r.nodes, "edges": [[s, t, d, rows] for (s, t, d), rows in sorted(r.edges.items())]}
    Path(out).write_text(json.dumps(doc, sort_keys=True))
    print(f"rows: {r.node_count()} nodes, {r.edge_count()} edges -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
