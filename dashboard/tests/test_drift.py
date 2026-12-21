"""Graph behind the files (FR-11): `drift.check` read-only, one finding with the paths (D4b)."""

from __future__ import annotations

import logging
import re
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


def test_a_credential_shaped_file_name_is_masked_in_both_findings_as_it_is_in_docs(
    tmp_path, monkeypatch
):
    token = "ghp_" + "abcdefghijklmnopqrstuvwxyz0123456789"
    path = f"a/docs/requirements/{token}.md"
    report = cg_drift.DriftReport(1, None, None, [cg_drift.SourceDrift(path, "unsynced")])
    monkeypatch.setattr(dash_drift.drift, "check", lambda *a, **k: report)
    found = collect_drift(ScriptedGraph(), tmp_path)
    assert {f.area for f in found} == {"execution", "waiting"}
    for f in found:
        assert token not in repr(f)
        assert "[redacted]" in f.detail["files"]
        assert f.paths and all("[redacted]" in p for p in f.paths)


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


# ---------------------------------------------------------------- `paths` (guidance round, G1)

from dashboard import model  # noqa: E402


def report_of(*drifts):
    return cg_drift.DriftReport(len(drifts), None, None, list(drifts))


def run_with(monkeypatch, tmp_path, *drifts):
    monkeypatch.setattr(dash_drift.drift, "check", lambda *a, **k: report_of(*drifts))
    found = collect_drift(ScriptedGraph(), tmp_path)
    return execution(found), waiting(found)


def sd(path, state="unsynced", note=""):
    return cg_drift.SourceDrift(path, state, note=note)


def test_the_listing_cap_is_tied_to_the_validator_cap_in_source():
    src = Path(dash_drift.__file__).read_text(encoding="utf-8")
    assert re.search(r"^MAX_LISTED = MAX_PATHS$", src, re.M)
    assert dash_drift.MAX_LISTED == model.MAX_PATHS == 20


def test_doubled_spaces_pass_the_validator_but_are_not_whole_for_the_producer():
    name = "a/docs/reviews/a  b.md"
    assert model.is_whole_path(name)
    assert not dash_drift._whole(sd(name))


def test_twenty_five_files_give_twenty_paths_the_full_count_and_a_more_marker(
    monkeypatch, tmp_path
):
    names = [f"d/r{i:02d}.md" for i in range(25)]  # short enough that the 600 clip is idle
    (f,), _ = run_with(monkeypatch, tmp_path, *(sd(n) for n in names))
    assert f.paths == tuple(names[:20]) and f.detail["count"] == "25"
    assert f.detail["files"].endswith("; +5 more")


def test_paths_are_unaffected_by_the_700_character_clip_of_detail_files(
    monkeypatch, tmp_path
):
    names = [f"a/docs/reviews/{'n' * 20}-{'m' * 20}-{i:02d}.md" for i in range(20)]
    (f,), _ = run_with(monkeypatch, tmp_path, *(sd(n) for n in names))
    assert "+" in f.detail["files"] and len(f.detail["files"].split("; ")) < 20  # clipped
    assert f.paths == tuple(names)  # not clipped


@pytest.mark.parametrize(
    "name",
    ["a/docs/reviews/x (y).md", "a/docs/reviews/a;b.md", "a/docs/reviews/it's.md",
     "a/docs/reviews/$(touch X).md", "a/docs/reviews/-x.md", "a/docs/reviews/a b.md"],
)
def test_names_with_shell_looking_characters_are_whole(monkeypatch, tmp_path, name):
    (f,), (w,) = run_with(monkeypatch, tmp_path, sd(name))
    assert f.paths == (name,) and w.paths == (name,)


def test_a_leading_dash_name_is_whole_server_side(monkeypatch, tmp_path):
    (f,), _ = run_with(monkeypatch, tmp_path, sd("-x.md"))  # the page refuses it, not the server
    assert f.paths == ("-x.md",)


def _long():
    return "a/docs/reviews/" + "x" * 190 + ".md"  # 205 code points


@pytest.mark.parametrize(
    "name",
    ["a/docs/reviews/a  b.md", "a/docs/reviews/a\tb.md", "a/docs/reviews/a\nb.md", _long(),
     "a/docs/reviews/a\u202eb.md"],
    ids=["two-spaces", "tab", "newline", "201+", "bidi"],
)
def test_names_the_page_could_not_trust_are_absent(monkeypatch, tmp_path, name):
    (f,), (w,) = run_with(monkeypatch, tmp_path, sd(name))
    assert f.paths == () and w.paths == ()
    assert f.detail["count"] == "1"  # still counted and listed in the words


def test_exactly_200_code_points_is_whole(monkeypatch, tmp_path):
    name = "a/docs/reviews/" + "x" * 182 + ".md"
    assert len(name) == 200
    (f,), _ = run_with(monkeypatch, tmp_path, sd(name))
    assert f.paths == (name,)


@pytest.mark.parametrize(
    "char", ["\u00ad", "\ue000", "\ud800"], ids=["soft-hyphen", "private", "surrogate"]
)
def test_unprintable_characters_plain_lets_through_are_absent_and_do_not_raise(
    monkeypatch, tmp_path, char
):
    (f,), (w,) = run_with(monkeypatch, tmp_path, sd(f"a/docs/reviews/a{char}b.md"))
    assert f.paths == () and w.paths == ()


def test_a_parse_error_file_is_absent_in_both_findings(monkeypatch, tmp_path):
    bad = sd("a/docs/reviews/bad.md", "changed", note="does not parse: boom")
    good = sd("a/docs/reviews/good.md")
    (f,), (w,) = run_with(monkeypatch, tmp_path, bad, good)
    assert f.paths == ("a/docs/reviews/good.md",)
    assert w.paths == ("a/docs/reviews/good.md",)
    assert "bad.md (changed, parse-error)" in f.detail["files"]  # still in the words


def test_the_waiting_finding_carries_paths_from_the_sources_it_reads_only(monkeypatch, tmp_path):
    rev = "a/docs/reviews/r.md"
    (f,), (w,) = run_with(monkeypatch, tmp_path, sd("a/docs/BACKLOG.md"), sd(rev))
    assert set(f.paths) == {"a/docs/BACKLOG.md", rev}
    assert w.paths == (rev,)


def test_the_waiting_paths_are_capped_and_not_clipped(monkeypatch, tmp_path):
    names = [f"a/docs/reviews/{'n' * 20}-{'m' * 20}-{i:02d}.md" for i in range(25)]
    _, (w,) = run_with(monkeypatch, tmp_path, *(sd(n) for n in names))
    assert w.paths == tuple(names[:20]) and w.detail["count"] == "25"


def test_the_drift_fixture_is_what_the_real_check_produces_now():
    import gen_fixtures

    assert gen_fixtures.TARGET_DRIFT.read_text(encoding="utf-8") == gen_fixtures.render_drift()


def test_the_cap_applies_after_the_filter_so_unsafe_names_do_not_use_up_slots(
    monkeypatch, tmp_path
):
    bad = [sd(f"d/bad\t{i}.md") for i in range(5)]
    good = [f"d/g{i:02d}.md" for i in range(25)]
    (f,), _ = run_with(monkeypatch, tmp_path, *bad, *(sd(n) for n in good))
    assert f.paths == tuple(good[:20])
