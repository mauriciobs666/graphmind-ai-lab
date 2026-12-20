"""Live: the whole `coordination` check against a real FalkorDB (D4b).

Ephemeral container only for anything that builds data. The one test that touches the shared
`coordination` graph (`test_real_tree_positive_control`) sends read-only queries through
`ReadOnlyGraph`. Run with `.venv/bin/pytest -m live tests/live/test_coordination_live.py`.
"""

from __future__ import annotations

import json
import subprocess
import uuid
from pathlib import Path

import pytest

from dashboard.checks.coordination import CoordinationCheck
from dashboard.checks.drift import collect_drift
from dashboard.compose import compose
from dashboard.identity_ro import WILIB_REL, ReadOnlyIdentity, import_pinned_wilib
from dashboard.readonly import connect_readonly
from tests.graphfakes import build
from tests.live.waiting_env import EphemeralFalkorDB

pytestmark = pytest.mark.live

REPO = Path(__file__).resolve().parents[3]
PINNED = REPO / WILIB_REL
import_pinned_wilib(PINNED)
from wilib import alloc, project  # noqa: E402

HEAD = "| Unit | Owner | Status | Needs | Deliverable |\n|---|---|---|---|---|\n"
X = "a/docs/plans/x-coordination.md"
Y = "d/docs/plans/y-coordination.md"
BACKLOG = "a/docs/BACKLOG.md"


def ledger(status: str, rows: str) -> str:
    return f"# L\n\n> **Status:** {status} · **Owner:** `teco` · **Tracks:** —\n\n{HEAD}{rows}"


def backlog_item(ref: str, status: str, depends: str | None) -> str:
    dep = f"- **Depends on:** {depends}\n" if depends else ""
    return f"### {ref} — title {ref}\n\n- **Status:** {status}\n{dep}\n"


TREE = {
    X: ledger(
        "active",
        "| U1 | coder | **queued** | none | first |\n"
        "| U2 | coder | **queued** | x:U1 | blocked by U1 |\n"
        "| U3 | coder | **queued** | x:U9 | unresolvable need |\n"
        "| U4 | coder | **queued** |  | no needs recorded |\n"
        "| U5 | coder | **accepted** | x:U1 | not evaluated |\n",
    ),
    Y: ledger("archived", "| A1 | coder | **queued** | x:U1 | archived ledger |\n"),
    BACKLOG: "# Backlog\n\n"
    + backlog_item("K-001", "🔵 proposed", "K-002")
    + backlog_item("K-002", "🔵 proposed", "none")
    + backlog_item("K-003", "🔵 proposed", "K-004")
    + backlog_item("K-004", "⚪ rejected", None)
    + backlog_item("K-005", "🔵 proposed", "K-777"),
}


@pytest.fixture(scope="module")
def db():
    with EphemeralFalkorDB() as container:
        yield container


@pytest.fixture
def scratch(db, tmp_path, monkeypatch):
    from coordgraph.cli import main

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    project.init(tmp_path, "GAL", ["a", "d", "repo"])
    alloc.new(tmp_path, "I", title="one")
    pj = tmp_path / ".work-items" / "project.json"
    cfg = json.loads(pj.read_text())
    cfg["legacy_paths"] = {"*/docs/BACKLOG.md": "$1"}
    pj.write_text(json.dumps(cfg))
    build(tmp_path, TREE)
    key = f"t-{uuid.uuid4().hex[:10]}"
    for name, value in (
        ("COORDGRAPH_REPO_ROOT", str(tmp_path)),
        ("COORDGRAPH_FALKORDB_HOST", db.host),
        ("COORDGRAPH_FALKORDB_PORT", str(db.port)),
        ("COORDGRAPH_EPHEMERAL_PORT", str(db.port)),
        ("COORDGRAPH_KEY", key),
        ("COORDGRAPH_STATE_DIR", str(tmp_path / ".state")),
    ):
        monkeypatch.setenv(name, value)
    assert main(["bootstrap"]) == 0
    assert main(["sync", "--all"]) == 0

    def sync() -> None:
        assert main(["sync", "--all"]) == 0

    check = CoordinationCheck(
        tmp_path,
        db.host,
        db.port,
        key,
        identity=ReadOnlyIdentity(tmp_path, PINNED),
    )
    return tmp_path, check, sync, key


def test_blocked_units_items_and_coverage_over_a_synced_scratch_repo(scratch):
    _, check, _, _ = scratch
    r = check.run()
    assert r.unreadable is None
    by_kind: dict[str, list] = {}
    for f in r.findings:
        by_kind.setdefault(f.kind, []).append(f)
    assert [f.detail["unit"] for f in by_kind["blocked-unit"]] == ["U2"]  # not U3, U4, U5, A1
    assert [f.detail["ref"] for f in by_kind["blocked-item"]] == ["a:K-001"]  # not K-003/K-005
    assert "graph-drift" not in by_kind
    # units U1-U4 evaluated (U5 accepted, A1 archived); items K-001,2,3,5 (K-004 rejected)
    assert r.coverage[0] == "Needs recorded on 3 of 4 units; Depends on recorded on 4 of 4 items"
    assert "1 unit(s) and 1 item dependency token(s) could not be resolved" in r.coverage[1]


def test_planted_drift_appears_with_the_path_and_goes_after_a_sync(scratch):
    root, check, sync, _ = scratch
    (root / X).write_text((root / X).read_text() + "| U6 | coder | **queued** | none | new |\n")
    r = check.run()
    (f,) = [f for f in r.findings if f.kind == "graph-drift" and f.area == "execution"]
    assert f"{X} (changed)" in f.detail["files"]
    sync()
    assert not [f for f in check.run().findings if f.kind == "graph-drift"]


def test_an_existing_but_empty_graph_is_unreadable_in_both_areas(db, scratch):
    from falkordb import FalkorDB

    root, _, _, _ = scratch
    key = f"empty-{uuid.uuid4().hex[:8]}"
    g = FalkorDB(host=db.host, port=db.port).select_graph(key)
    g.query("CREATE (:Tmp)")
    g.query("MATCH (n:Tmp) DELETE n")
    check = CoordinationCheck(root, db.host, db.port, key, identity=ReadOnlyIdentity(root, PINNED))
    r = check.run()
    assert r.unreadable == "graph-unreadable"
    snap = compose({check.source: r}, {check.source: check}, now=r.observed_at)
    assert {a["id"]: a["state"] for a in snap["areas"]}["waiting"] == "unreadable"
    assert {a["id"]: a["state"] for a in snap["areas"]}["execution"] == "unreadable"


def test_an_unreachable_port_is_unreadable_not_clear(scratch):
    root, _, _, key = scratch
    check = CoordinationCheck(root, "127.0.0.1", 1, key, identity=ReadOnlyIdentity(root, PINNED))
    assert check.run().unreadable == "graph-unreadable"


def test_real_tree_positive_control():
    """The real tree has an unsynced coordination file; read through the read-only wrapper."""
    try:
        graph = connect_readonly("127.0.0.1", 6379, "coordination")
        found = collect_drift(graph, REPO)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"shared coordination graph not reachable: {exc}")
    if not found:
        pytest.skip("the real tree currently shows no drift: no positive control to read")
    assert found[0].kind == "graph-drift" and "(unsynced)" in found[0].detail["files"]
    assert str(REPO) not in repr(found[0])
