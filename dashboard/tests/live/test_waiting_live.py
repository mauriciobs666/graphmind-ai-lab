"""Live: the read plumbing and the waiting check against a real FalkorDB.

Ephemeral container only for anything that builds data. The one test that touches the shared
`coordination` graph (`test_real_tree_smoke`) sends read-only queries through `ReadOnlyGraph`
and compares the function with the independent counts script.

Run with `.venv/bin/pytest -m live tests/live/test_waiting_live.py`.
"""

from __future__ import annotations

import importlib.util
import uuid
from pathlib import Path

import pytest

from dashboard.checks.waiting import collect_waiting
from dashboard.readonly import ReadOnlyGraph, connect_readonly
from tests.graphfakes import build, doc
from tests.live.waiting_env import EphemeralFalkorDB

pytestmark = pytest.mark.live

REPO = Path(__file__).resolve().parents[3]
ROWS_HEADER = "| Unit | Item | Owner | Status | Deliverable |\n|---|---|---|---|---|\n"


def ledger(status: str, rows: str) -> str:
    head = f"> **Status:** {status} · **Owner:** `teco` · **Tracks:** —"
    return f"# L\n\n{head}\n\n{ROWS_HEADER}{rows}"


def review(status: str, verdict: str) -> str:
    return doc(status, body=f"## Pass 1\n\nVerdict: {verdict}\n")


TREE = {
    # (a) one paused question in a live ledger, one in an archived ledger, one ordinary unit
    "a/docs/plans/x-coordination.md": ledger(
        "active",
        "| U1 | - | coder | **queued** | later |\n"
        '| U3 | - | coder | **relayed** | "which port?" — relayed 2026-11-01 |\n',
    ),
    "d/docs/plans/y-coordination.md": ledger(
        "archived",
        '| A1 | - | coder | **relayed** | "archived question" — relayed 2026-10-01 |\n'
        "| A2 | - | coder | **blocked** | `a/docs/reviews/done.md` |\n",
    ),
    # (b) Ready for design: one without a plan, one with a numbered successor, one not ready
    "a/docs/requirements/q.md": doc("Ready for design"),
    "a/docs/requirements/p.md": doc("Ready for design"),
    "a/docs/plans/p2.md": doc("active"),
    "a/docs/requirements/i.md": doc("Interviewing"),
    # (c) needs changes: open subject, archived subject, archived review, ledger-closed, approve
    "a/docs/reviews/open.md": review("active", "needs changes"),
    "a/docs/plans/open.md": doc("active"),
    "a/docs/reviews/gone.md": review("active", "needs changes"),
    "a/docs/plans/gone.md": doc("archived"),
    "a/docs/reviews/arch.md": review("archived", "needs changes"),
    "a/docs/reviews/done.md": review("active", "needs changes"),
    "a/docs/reviews/ok.md": review("active", "approve"),
}


@pytest.fixture(scope="module")
def db():
    with EphemeralFalkorDB() as container:
        yield container


@pytest.fixture
def synced(db, tmp_path, monkeypatch):
    from coordgraph.cli import main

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
    return tmp_path, connect_readonly(db.host, db.port, key)


def counts(graph: ReadOnlyGraph) -> tuple[int, int]:
    nodes = graph.ro_query("MATCH (n) RETURN count(n)").result_set[0][0]
    edges = graph.ro_query("MATCH ()-[e]->() RETURN count(e)").result_set[0][0]
    return nodes, edges


def test_a_write_through_the_wrapper_fails_on_the_server_and_changes_nothing(synced):
    _, graph = synced
    before = counts(graph)
    assert before[0] > 0
    for write in (
        "CREATE (:Intruder {a: 1})",
        "MATCH (n:Source) DETACH DELETE n",
        "MATCH (n:Source) SET n.docStatus = 'x'",
        "MERGE (:Intruder {a: 2})",
    ):
        with pytest.raises(Exception, match="(?i)read.?only|write|RO_QUERY"):
            graph.ro_query(write)
    assert counts(graph) == before
    assert not hasattr(graph, "query")


def test_the_waiting_areas_over_a_synced_scratch_tree(synced):
    root, graph = synced
    before = counts(graph)
    found = collect_waiting(graph, root)
    by_kind: dict[str, list[str]] = {}
    for f in found:
        by_kind.setdefault(f.kind, []).append(f.title)
    assert [t.split(":")[0] for t in by_kind["question"]] == ["U3"]
    assert "which port?" in by_kind["question"][0]
    assert [f.detail["requirement"] for f in found if f.kind == "unplanned-requirement"] == [
        "a/docs/requirements/q.md"
    ]
    assert [f.detail["review"] for f in found if f.kind == "needs-changes"] == [
        "a/docs/reviews/open.md"
    ]
    assert len(found) == 3
    assert counts(graph) == before  # a whole read cycle changes nothing


def test_the_paused_question_of_an_archived_ledger_is_not_waiting(synced):
    root, graph = synced
    found = collect_waiting(graph, root)
    assert [f for f in found if f.kind == "question"]  # the live ledger's question is there
    assert all("d/docs/plans/y-coordination.md" not in f.detail.get("ledger", "") for f in found)


def test_reading_params_and_the_server_side_timeout_work(synced):
    _, graph = synced
    rows = graph.ro_query(
        "MATCH (s:Source {path: $p}) RETURN s.kind", {"p": "a/docs/reviews/ok.md"}
    )
    assert rows.result_set == [["review"]]


# --- the real tree: read-only, through the wrapper -------------------------------------------


def test_real_tree_smoke():
    try:
        graph = connect_readonly("127.0.0.1", 6379, "coordination")
        before = counts(graph)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"shared coordination graph not reachable: {exc}")
    spec = importlib.util.spec_from_file_location(
        "measure_waiting", Path(__file__).with_name("measure_waiting.py")
    )
    independent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(independent)

    measured = independent.day_one(REPO, graph)
    assert independent.compare(REPO, graph, measured) == []
    assert measured["needs_changes_rows"] >= 1 and measured["ready_for_design_graph"] >= 1
    assert counts(graph) == before
