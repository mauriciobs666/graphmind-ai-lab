"""make_rows.py -- writes the small assembled graph the AC-8 real run loads into its store (CO-10), as JSON.

    cpg/.venv/bin/python make_rows.py <out rows.json>

Host side, test venv: it reuses the engine's own live-test world (`tests/test_engine_answer.link_world_g`, ids rewritten to 32-hex by
`engine_answer_helpers.hexify`: one http contract `GET /x` provided by `srv/app.py::health`, one confirmed link, a call site, a config entry),
so the real component answers over a graph the engine's tests already vouch for. provision.py loads the file inside the scenario network.
Beside it (``change.json``) it writes the two structured requests over the change of ``provision.world_patch()`` (a patch of ``srv/app.py``'s ``health``, lines 10-20): the impact ask and the review.
Every unit names ``plant_repo``'s commit as the one it was built from, so a patch ask can be held against the planted repository.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))   # the cpg directory: `-I` ignores PYTHONPATH and `ccg.answer` imports `importers`
from provision import APP_PATH, plant_repo, world_patch   # noqa: E402

REPO = "graphmind-ai-lab"
TESTS = Path(__file__).resolve().parents[3] / "tests"


def main(out: str) -> int:
    sys.path.insert(0, str(TESTS))
    from engine_answer_helpers import hexify, hid
    import test_engine_answer as TA
    g = TA.link_world_g()
    for nodes in g.rows.nodes.values():            # one repository, the proving system's own, so the component's anchors (its default manifest) resolve
        for n in nodes:
            if "repoId" in n:
                n["repoId"] = REPO
    with tempfile.TemporaryDirectory() as scratch:      # the commit the rows name is the one provision.py plants in the front container (same recipe, same id)
        commit = plant_repo(scratch)
    g, idmap = hexify(g)
    r = g.rows
    file_id = hid("f_app")                               # the repository and its served file, so a change anchor finds the file and the symbols it defines
    r.nodes["Repo"] = [{"repoId": REPO, "headCommit": commit}]
    r.nodes["File"] = [{"fileId": file_id, "repoId": REPO, "unitId": idmap["u_srv"], "path": APP_PATH}]
    r.edges[("File", "DEFINES", "Symbol")] = [{"s": file_id, "t": idmap["H"]}]
    for unit in r.nodes["Unit"]:
        unit.update(builtCommit=commit, builtAt="2026-01-01T00:00:00Z")
    doc = {"nodes": r.nodes, "edges": [[s, t, d, rows] for (s, t, d), rows in sorted(r.edges.items())]}
    Path(out).write_text(json.dumps(doc, sort_keys=True))
    anchor = {"kind": "change", "repo": REPO, "patch": world_patch()}
    Path(out).with_name("change.json").write_text(json.dumps({"impact": {"useCase": "impact", "anchor": anchor}, "review": {"useCase": "review", "anchor": anchor}}, sort_keys=True))
    print(f"rows: {r.node_count()} nodes, {r.edge_count()} edges -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
