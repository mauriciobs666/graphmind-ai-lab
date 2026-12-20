"""Graph behind the files (FR-11): `drift.check` read-only, one finding with the paths (D4b)."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from coordfakes import ScriptedGraph, sha
from coordgraph import drift as cg_drift
from coordgraph.parse.source import PARSER_VERSION
from graphfakes import build, doc

from dashboard.checks import drift as dash_drift
from dashboard.checks.drift import collect_drift

REVIEW = "a/docs/reviews/one.md"
REVIEW2 = "a/docs/reviews/two.md"


def execution(findings):
    return [f for f in findings if f.area == "execution"]


def waiting(findings):
    return [f for f in findings if f.area == "waiting"]


def source_row(root: Path, rel: str, **over) -> list:
    row = [rel, sha(root / rel), 1, PARSER_VERSION]
    for i, v in over.items():
        row[{"sha": 1, "parser": 3}[i]] = v
    return row


@pytest.fixture
def tree(tmp_path):
    return build(tmp_path, {REVIEW: doc(), REVIEW2: doc()})


def test_a_graph_that_matches_the_files_gives_no_finding(tree):
    g = ScriptedGraph(sources=[source_row(tree, REVIEW), source_row(tree, REVIEW2)])
    assert collect_drift(g, tree) == []


def test_a_file_the_graph_never_saw_is_one_finding_with_its_path(tree):
    g = ScriptedGraph(sources=[source_row(tree, REVIEW)])
    (f,) = execution(collect_drift(g, tree))
    assert f.kind == "graph-drift" and f.area == "execution" and f.source == "coordination"
    assert "1 file" in f.title and "behind" in f.title
    assert REVIEW2 in f.detail["files"] and "unsynced" in f.detail["files"]


def test_a_file_edited_after_the_sync_is_changed(tree):
    g = ScriptedGraph(sources=[source_row(tree, REVIEW), source_row(tree, REVIEW2, sha="0" * 64)])
    (f,) = execution(collect_drift(g, tree))
    assert f"{REVIEW2} (changed)" in f.detail["files"]


def test_a_file_removed_after_the_sync_is_gone(tree):
    gone = "a/docs/reviews/deleted.md"
    g = ScriptedGraph(
        sources=[
            source_row(tree, REVIEW),
            source_row(tree, REVIEW2),
            [gone, "x", 1, PARSER_VERSION],
        ]
    )
    (f,) = execution(collect_drift(g, tree))
    assert f"{gone} (gone)" in f.detail["files"]


def test_a_source_written_by_an_older_parser_is_drift(tree):
    g = ScriptedGraph(
        sources=[source_row(tree, REVIEW), source_row(tree, REVIEW2, parser=PARSER_VERSION - 1)]
    )
    (f,) = execution(collect_drift(g, tree))
    assert "stale-parser" in f.detail["files"]


def test_several_drifted_files_are_one_finding_with_the_count(tree):
    g = ScriptedGraph(sources=[])
    (f,) = execution(collect_drift(g, tree))
    assert "2 files" in f.title and f.detail["count"] == "2"
    assert REVIEW in f.detail["files"] and REVIEW2 in f.detail["files"]


def test_the_listing_is_bounded_and_says_how_many_more(tmp_path):
    names = {f"a/docs/reviews/r{i:03d}.md": doc() for i in range(40)}
    root = build(tmp_path, names)
    (f,) = execution(collect_drift(ScriptedGraph(sources=[]), root))
    assert f.detail["count"] == "40" and "more" in f.detail["files"]
    assert "r039" not in f.detail["files"]


def test_the_finding_is_stable_across_cycles(tree):
    g = ScriptedGraph(sources=[])
    assert [f.id for f in collect_drift(g, tree)] == [f.id for f in collect_drift(g, tree)]


def test_raw_parse_text_goes_to_the_log_and_never_into_the_finding(tree, monkeypatch, caplog):
    raw = "does not parse: /home/x/.docker/config.json sk-ABCDEFGHIJKLMNOPQRSTUV"
    report = cg_drift.DriftReport(
        1, None, None, [cg_drift.SourceDrift(REVIEW, "changed", note=raw)]
    )
    monkeypatch.setattr(dash_drift.drift, "check", lambda *a, **k: report)
    with caplog.at_level(logging.WARNING, logger="dashboard.drift"):
        (f,) = execution(collect_drift(ScriptedGraph(), tree))
    blob = repr(f)
    assert "/home/x" not in blob and "sk-ABC" not in blob and "does not parse" not in blob
    assert "parse-error" in f.detail["files"]
    assert "/home/x/.docker/config.json" in caplog.text  # positive control: the log holds it


def test_paths_stay_repo_relative_and_controls_are_stripped(tmp_path, monkeypatch):
    report = cg_drift.DriftReport(
        1, None, None, [cg_drift.SourceDrift("a/docs/reviews/x\x1b[31m.md\u202e", "unsynced")]
    )
    monkeypatch.setattr(dash_drift.drift, "check", lambda *a, **k: report)
    (f,) = execution(collect_drift(ScriptedGraph(), tmp_path))
    assert "\x1b" not in f.detail["files"] and "\u202e" not in f.detail["files"]
    assert str(tmp_path) not in repr(f)


def test_drift_reads_only(tree):
    g = ScriptedGraph(sources=[])
    collect_drift(g, tree)
    assert g.write_calls == [] and g.ro_calls


def test_a_drifted_source_waiting_reads_adds_a_waiting_finding_with_the_path(tree):
    g = ScriptedGraph(sources=[source_row(tree, REVIEW)])  # REVIEW2 never synced
    (w,) = waiting(collect_drift(g, tree))
    assert w.kind == "graph-drift" and w.area == "waiting" and w.source == "coordination"
    assert "may be incomplete" in w.title and REVIEW2 in w.detail["files"]
    assert w.id != execution(collect_drift(g, tree))[0].id


@pytest.mark.parametrize(
    "rel",
    ["a/docs/requirements/r.md", "a/docs/plans/x-coordination.md"],
)
def test_requirements_and_ledgers_count_as_sources_waiting_reads(tmp_path, rel):
    root = build(tmp_path, {rel: doc()})
    assert len(waiting(collect_drift(ScriptedGraph(sources=[["z", "x", 1, 2]]), root))) == 1


def test_near_miss_an_unsynced_backlog_does_not_touch_waiting(tmp_path):
    root = build(tmp_path, {"a/docs/BACKLOG.md": "# Backlog\n"})
    found = collect_drift(ScriptedGraph(sources=[["z", "x", 1, 2]]), root)
    assert waiting(found) == [] and len(execution(found)) == 1


def test_near_miss_a_clean_graph_adds_nothing_to_waiting(tree):
    g = ScriptedGraph(sources=[source_row(tree, REVIEW), source_row(tree, REVIEW2)])
    assert waiting(collect_drift(g, tree)) == []


def test_max_listed_bounds_the_listing(tmp_path, monkeypatch):
    root = build(tmp_path, {f"a/docs/reviews/r{i}.md": doc() for i in range(10)})
    monkeypatch.setattr(dash_drift, "MAX_LISTED", 3)
    (f,) = execution(collect_drift(ScriptedGraph(sources=[]), root))
    assert f.detail["files"].count("(unsynced)") == 3 and "+7 more" in f.detail["files"]


def test_the_waiting_finding_counts_and_lists_only_the_sources_waiting_reads(monkeypatch, tmp_path):
    bad = "a/docs/reviews/x\x1b[31m\u202ey.md"
    report = cg_drift.DriftReport(
        2,
        None,
        None,
        [
            cg_drift.SourceDrift(bad, "changed"),
            cg_drift.SourceDrift("a/docs/BACKLOG.md", "unsynced"),
        ],
    )
    monkeypatch.setattr(dash_drift.drift, "check", lambda *a, **k: report)
    (w,) = waiting(collect_drift(ScriptedGraph(), tmp_path))
    assert "1 file " in w.title and w.detail["count"] == "1"
    assert "BACKLOG" not in w.detail["files"] and "(changed)" in w.detail["files"]
    assert "\x1b" not in w.detail["files"] and "\u202e" not in w.detail["files"]


def test_max_listed_also_bounds_the_waiting_listing(tmp_path, monkeypatch):
    root = build(tmp_path, {f"a/docs/reviews/r{i}.md": doc() for i in range(6)})
    monkeypatch.setattr(dash_drift, "MAX_LISTED", 2)
    (w,) = waiting(collect_drift(ScriptedGraph(sources=[]), root))
    assert w.detail["files"].count("(unsynced)") == 2 and w.detail["count"] == "6"
