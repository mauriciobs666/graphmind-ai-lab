"""The one `coordination` check: waiting, blocked and drift, or unreadable in both areas (D4b)."""

from __future__ import annotations

import hashlib
import logging
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
from coordfakes import ScriptedGraph, StubRegistry, item, sha, unit
from coordgraph.parse.source import PARSER_VERSION
from graphfakes import build, doc, paused_row

sys.path.insert(0, str(Path(__file__).parent / "fakes"))
from fake_tcp import FakeTcp, free_port  # noqa: E402

from dashboard import readonly  # noqa: E402
from dashboard.checks.blocked import SourceUnreadable  # noqa: E402
from dashboard.checks.coordination import CoordinationCheck, reason_for  # noqa: E402
from dashboard.compose import compose  # noqa: E402
from dashboard.identity_ro import WILIB_REL, ReadOnlyIdentity, import_pinned_wilib  # noqa: E402
from dashboard.model import REASON_CLASSES, CheckResult  # noqa: E402
from dashboard.readonly import ReadOnlyGraph  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
PINNED = REPO / WILIB_REL
import_pinned_wilib(PINNED)

from wilib import alloc, project  # noqa: E402

LEDGER = "a/docs/plans/x-coordination.md"
BACKLOG = "a/docs/BACKLOG.md"
REVIEW = "a/docs/reviews/one.md"


class FixedIdentity:
    """Stands in for `ReadOnlyIdentity`: `load()` returns what it was given."""

    def __init__(self, identity) -> None:
        self.identity = identity

    def load(self):
        return self.identity


def good_identity():
    from coordgraph.identity import Identity

    return Identity(StubRegistry({"a:K-1", "a:K-2"}))


def check_for(graph, root: Path, identity=None, **kw) -> CoordinationCheck:
    return CoordinationCheck(
        root,
        "127.0.0.1",
        1,
        connect=lambda host, port, key: ReadOnlyGraph(graph),
        identity=FixedIdentity(identity or good_identity()),
        **kw,
    )


@pytest.fixture
def tree(tmp_path):
    return build(tmp_path, {REVIEW: doc()})


def synced(root: Path) -> list[list]:
    return [[REVIEW, sha(root / REVIEW), 1, PARSER_VERSION]]


# --- assembly --------------------------------------------------------------------------------


def test_it_is_one_check_for_two_areas_with_no_dependency(tree):
    c = check_for(ScriptedGraph(sources=synced(tree)), tree)
    assert c.source == "coordination" and c.areas == ("waiting", "execution")
    assert c.depends_on == () and c.timeout_s > 0


def test_a_quiet_tree_is_readable_with_no_findings_and_a_coverage_line(tree):
    r = check_for(ScriptedGraph(sources=synced(tree)), tree).run()
    assert r.unreadable is None and r.findings == ()
    assert r.coverage and r.coverage[0].startswith("Needs recorded on 0 of 0 units")


def test_waiting_blocked_and_drift_findings_arrive_together(tree):
    g = ScriptedGraph(
        units=[unit(LEDGER, "U1", "queued"), unit(LEDGER, "U2", "queued", needs=["x:U1"])],
        items=[
            item(BACKLOG, "a:K-1", depends_on=["K-2"]),
            item(BACKLOG, "a:K-2"),
        ],
        sources=[["a/docs/reviews/gone.md", "x", 1, PARSER_VERSION]],  # review unsynced
        paused=[paused_row("U9", "which port?")],
    )
    r = check_for(g, tree).run()
    by_kind = sorted(f.kind for f in r.findings)
    assert by_kind == ["blocked-item", "blocked-unit", "graph-drift", "graph-drift", "question"]
    assert {f.area for f in r.findings} == {"waiting", "execution"}
    assert all(f.source == "coordination" for f in r.findings)


def test_coverage_is_the_blocked_report_and_reaches_the_execution_area_only(tree):
    g = ScriptedGraph(units=[unit(LEDGER, "U1", "queued", needs=["x:U1"])], sources=synced(tree))
    c = check_for(g, tree)
    r = c.run()
    snap = compose({c.source: r}, {c.source: c}, now=r.observed_at)
    areas = {a["id"]: a for a in snap["areas"]}
    assert areas["execution"]["coverage"] == list(r.coverage)
    assert areas["waiting"]["coverage"] == []


def test_a_clear_area_keeps_the_coverage_text_without_any_problem_marker(tree):
    c = check_for(ScriptedGraph(units=[unit(LEDGER, "U1", "queued")], sources=synced(tree)), tree)
    r = c.run()
    snap = compose({c.source: r}, {c.source: c}, now=r.observed_at)
    execution = next(a for a in snap["areas"] if a["id"] == "execution")
    assert execution["state"] == "clear" and execution["count"] == 0
    assert execution["findings"] == [] and execution["notices"] == []
    assert execution["coverage"] == [
        "Needs recorded on 0 of 1 units; Depends on recorded on 0 of 0 items"
    ]


def test_the_result_is_stamped_at_completion(tree):
    before = time.monotonic()
    r = check_for(ScriptedGraph(sources=synced(tree)), tree).run()
    assert before <= r.observed_at <= time.monotonic()


# --- unreadable, in both areas, with a fixed reason class only --------------------------------


def both_unreadable(result: CheckResult, check: CoordinationCheck) -> None:
    assert result.findings == () and result.unreadable in REASON_CLASSES
    snap = compose({check.source: result}, {check.source: check}, now=result.observed_at)
    states = {a["id"]: a["state"] for a in snap["areas"]}
    assert states["waiting"] == states["execution"] == "unreadable"
    for a in snap["areas"]:
        if a["id"] in ("waiting", "execution"):
            assert a["count"] == 1 and a["findings"] == []
            assert "coordination graph" in a["notices"][0]["text"]


def test_a_degraded_registry_makes_both_areas_unreadable(tree):
    from coordgraph.identity import Identity

    g = ScriptedGraph(sources=synced(tree))
    c = check_for(g, tree, identity=Identity(None, why="OSError: /home/x/.work-items"))
    r = c.run()
    assert r.unreadable == "registry-unreadable"
    both_unreadable(r, c)


def test_a_real_unreadable_registry_file_degrades_the_same_way(tmp_path, caplog):
    # a repo with no `.work-items`: the registry read fails and says so, never "nothing blocked"
    build(tmp_path, {REVIEW: doc()})
    c = CoordinationCheck(
        tmp_path,
        "127.0.0.1",
        1,
        connect=lambda *a: ReadOnlyGraph(ScriptedGraph(sources=synced(tmp_path))),
        identity=ReadOnlyIdentity(tmp_path, PINNED),
    )
    with caplog.at_level(logging.WARNING):
        r = c.run()
    assert r.unreadable == "registry-unreadable"
    both_unreadable(r, c)


def test_a_refused_connection_is_unreadable_in_both_areas(tree):
    c = CoordinationCheck(tree, "127.0.0.1", free_port(), identity=FixedIdentity(good_identity()))
    r = c.run()
    assert r.unreadable == "graph-unreadable"
    both_unreadable(r, c)


def test_a_connection_that_hangs_is_unreadable_within_the_socket_timeout(tree, monkeypatch):
    monkeypatch.setattr(readonly, "SOCKET_TIMEOUT_S", 0.5)
    monkeypatch.setattr(readonly, "CONNECT_TIMEOUT_S", 0.5)
    srv = FakeTcp(mode="silent")
    try:
        c = CoordinationCheck(tree, "127.0.0.1", srv.port, identity=FixedIdentity(good_identity()))
        start = time.monotonic()
        r = c.run()
        elapsed = time.monotonic() - start
    finally:
        srv.close()
    assert r.unreadable == "timeout" and elapsed < 5
    both_unreadable(r, c)


def test_raw_exception_text_never_reaches_the_result_but_is_logged(tree, caplog):
    raw = "boom /home/x/.docker/config.json unix:///var/run/docker.sock sk-ABCDEFGHIJKLMNOPQRSTUV"

    def explode(host, port, key):
        raise RuntimeError(raw)

    c = CoordinationCheck(
        tree, "127.0.0.1", 1, connect=explode, identity=FixedIdentity(good_identity())
    )
    with caplog.at_level(logging.WARNING, logger="dashboard.coordination"):
        r = c.run()
    assert r.unreadable == "unexpected"
    assert "/home/x" not in repr(r) and "sk-ABC" not in repr(r) and "docker.sock" not in repr(r)
    assert "/home/x/.docker/config.json" in caplog.text  # positive control: the log holds it


@pytest.mark.parametrize(
    ("exc", "reason"),
    [
        (SourceUnreadable("registry-unreadable"), "registry-unreadable"),
        (TimeoutError("x"), "timeout"),
        (ConnectionRefusedError("x"), "graph-unreadable"),
        (ConnectionResetError("x"), "graph-unreadable"),
        (ValueError("x"), "unexpected"),
        (PermissionError("/home/x"), "unexpected"),
    ],
)
def test_exceptions_map_to_a_closed_reason_class(exc, reason):
    assert reason_for(exc) == reason


def test_redis_errors_map_to_timeout_or_graph_unreadable():
    import redis.exceptions as rx

    assert reason_for(rx.TimeoutError("x")) == "timeout"
    assert reason_for(rx.ConnectionError("x")) == "graph-unreadable"
    assert reason_for(rx.ResponseError("x")) == "graph-unreadable"


# --- one whole cycle writes nothing ----------------------------------------------------------


def git_common_dir(root: Path) -> Path:
    out = subprocess.run(
        ["git", "rev-parse", "--git-common-dir"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    return (root / out.stdout.strip()).resolve()


def snapshot(root: Path) -> dict[str, str]:
    seen: dict[str, str] = {}
    for base in (root / ".work-items", git_common_dir(root)):
        for p in sorted(base.rglob("*")):
            if p.is_file():
                seen[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    return seen


@pytest.fixture
def scratch_repo(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    project.init(tmp_path, "GAL", ["a", "b", "repo"])
    initiative = alloc.new(tmp_path, "I", title="three")
    alloc.new(tmp_path, "F", parent=initiative, title="a feature")
    from wilib.store import Store

    Store(tmp_path, alloc.load_key(tmp_path)).flush()
    shutil.rmtree(git_common_dir(tmp_path) / "work-items")  # a fresh clone: tracked copy only
    build(tmp_path, {REVIEW: doc()})
    return tmp_path


def test_one_whole_cycle_in_a_scratch_repo_leaves_work_items_and_git_byte_identical(scratch_repo):
    g = ScriptedGraph(
        units=[unit(LEDGER, "U1", "queued"), unit(LEDGER, "U2", "queued", needs=["x:U1"])],
        items=[item(BACKLOG, "a:K-1", depends_on=["K-2"])],
        sources=[["a/docs/reviews/gone.md", "x", 1, PARSER_VERSION]],
        paused=[paused_row("U9", "which port?")],
    )
    c = CoordinationCheck(
        scratch_repo,
        "127.0.0.1",
        1,
        connect=lambda *a: ReadOnlyGraph(g),
        wilib_root=PINNED,  # the default registry reader, as the service builds it
    )
    before = snapshot(scratch_repo)
    assert before
    for _ in range(3):
        r = c.run()
        assert r.unreadable is None and r.findings
    assert snapshot(scratch_repo) == before
    assert g.write_calls == []


def test_the_snapshot_guard_sees_the_locking_loader_write(scratch_repo):
    """Positive control for the test above: coordgraph's own loader does change the tree."""
    from coordgraph.identity import load_identity

    before = snapshot(scratch_repo)
    assert load_identity(scratch_repo).registry is not None
    assert snapshot(scratch_repo) != before


def test_a_pinned_check_builds_its_own_registry_reader_by_default(scratch_repo):
    c = CoordinationCheck(
        scratch_repo,
        "127.0.0.1",
        1,
        connect=lambda *a: ReadOnlyGraph(ScriptedGraph(sources=synced(scratch_repo))),
        wilib_root=PINNED,
    )
    assert isinstance(c._identity, ReadOnlyIdentity)  # noqa: SLF001
    assert c.run().unreadable is None


def test_an_empty_graph_over_a_populated_tree_is_unreadable_never_clear(tree):
    c = check_for(ScriptedGraph(sources=[]), tree)
    r = c.run()
    assert r.unreadable == "graph-unreadable"
    both_unreadable(r, c)


def test_an_empty_graph_over_an_empty_tree_is_not_a_false_alarm(tmp_path):
    (tmp_path / "x.txt").write_text("nothing covered")
    r = check_for(ScriptedGraph(sources=[]), tmp_path).run()
    assert r.unreadable is None


def test_the_timeout_default_is_the_budgeted_twelve_seconds(tree):
    assert check_for(ScriptedGraph(sources=synced(tree)), tree).timeout_s == 12.0
