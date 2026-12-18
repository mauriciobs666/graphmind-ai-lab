"""C-1001 P3 C3, LIVE on a throwaway instance only (``infra/ccg-falkordb.sh --throwaway up``; ``-m live``; see ``test_loader_live.py`` for the environment).

The coverage rows of ``test_coverage_rows.py`` through the real loader: the ``CoverageRun`` node, its index and constraint, and ``Test -RAN {runId}-> Symbol``
read back by Cypher.
"""
from __future__ import annotations

import pytest
from test_coverage_rows import SRC, key, merge, ran, run
from test_loader_live import _credentials_dir, _count, env, instance  # noqa: F401  (fixtures)

from ccg import sysname
from ccg.store import loader as L


@pytest.mark.live
def test_a_merged_run_and_a_stale_run_load_and_read_back(env, tmp_path):
    fresh = run({SRC: {3: [key("test_one")], 4: [key("test_one"), key("test_two")]}}, digest="1" * 64)
    stale = run({SRC: {3: [key("test_one")]}}, commit="9" * 40, digest="2" * 64)
    from test_assemble_rows import build
    from test_coverage_rows import world
    from test_assemble_tests import planted_tests
    rows = build(tmp_path, bundles=world(), facts=planted_tests("test_one", "test_two"), coverage=[fresh, stale], system=env.system)
    L.load(L.LiveStore(env.build_db, env.system), rows, env.system)
    bkey = sysname.build_key(env.system, rows.snapshot["snapshotId"])
    env.cleanup_keys.append(bkey)
    g = env.admin.select_graph(bkey)
    got = g.ro_query("MATCH (r:CoverageRun) RETURN r.status, r.edges ORDER BY r.status").result_set
    assert got == [["merged", 2], ["stale", None]]
    edges = g.ro_query("MATCH (t:Symbol)-[e:RAN]->(s:Symbol) RETURN t.name, s.name, e.runId ORDER BY t.name").result_set
    merged = next(n["runId"] for n in rows.nodes["CoverageRun"] if n["status"] == "merged")
    assert edges == [[t, s, r] for t, s, r in ran(rows)] and all(r == merged for _, _, r in edges) and len(edges) == 2
    assert _count(g, "MATCH (r:CoverageRun {runId: $x}) RETURN count(r)".replace("$x", f"'{merged}'")) == 1
    idx = {(r[0], p) for r in g.ro_query("CALL db.indexes()").result_set for p in r[1]}
    cons = {(c[1], c[2][0]) for c in g.ro_query("CALL db.constraints()").result_set}
    assert ("CoverageRun", "runId") in idx and ("CoverageRun", "runId") in cons
