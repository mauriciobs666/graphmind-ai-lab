"""C-1001 P3 C3, assembler half: a coverage `Run` merged into the graph rows (`ccg/assemble/rows.py`, docs/plans/connected-code-graph-p3.md §3.3).

A fresh run (its commit is the repository's built commit) becomes a `CoverageRun` node with status `merged` and `Test -RAN {runId}-> Symbol` edges; a
run at another commit becomes a `CoverageRun` node with status `stale`, listed and never merged. Contexts that match no `Test` and files that match
no symbol are counted on the node and in `dropped`, never dropped silently. The shipped DDL and loader tables carry the new label and edge group.
Every name is invented; the run values are built here, the reading is `test_coverage_importer.py`.
"""
from __future__ import annotations

import pytest

from ccg.assemble import rows as R
from ccg.store import loader as L
from importers.coveragepy import Run
from ccg.packrt import PackFacts
from test_assemble_rows import H, REPO, build, by, edges, file_rec, header, sym_rec
from test_assemble_tests import FILES, planted_test, planted_tests, sym, unit

BUILT = "a" * 40           # `header`'s default builtCommit
TP = "svc/tests/test_a.py"
SRC = "svc/src.py"


def key(name, classes=(), path=TP):
    return (path, tuple(classes), name)


def run(files, *, commit=BUILT, unparsed=0, repo=REPO, at="2026-11-02T09:30:00Z", tool="coverage.py 7.6.1", digest="d" * 64, roots=("svc",), processes=None, fixtures=None, state_coupled=None):
    return Run(repo, commit, at, tool, digest, {p: {n: frozenset(ts) for n, ts in lines.items()} for p, lines in files.items()}, unparsed, tuple(roots), processes, fixtures, state_coupled)


def world(*extra):
    """src.py: `plain` 1-10; `outer` 12-30 owning 12-14 and 25-30 (15 and 24 are its own blank lines, owned by no symbol) around `inner` 16-23. test_a.py: two tests and a helper."""
    return unit(
        sym("plain", "src", start=1, end=10),
        sym("outer", "src", kind="class", start=12, end=30, owned=[[12, 14], [25, 30]]),
        sym("inner", "src", parent="outer", start=16, end=23),
        sym("test_one", "t", start=1, end=9), sym("test_two", "t", start=11, end=19), sym("test_helper", "t", start=21, end=29),
        *extra)


def merge(tmp_path, runs, bundles=None, tests=(("test_one", "unit"), ("test_two", "unit")), **kw):
    return build(tmp_path, bundles=world() if bundles is None else bundles, facts=planted_tests(*tests), coverage=runs, **kw)


def ran(rows):
    syms = by(rows, "Symbol", "symbolId")
    return sorted((syms[e["s"]]["name"], syms[e["t"]]["name"], e.get("p", {}).get("runId")) for e in edges(rows, "Symbol", "RAN", "Symbol"))


def node(rows):
    (n,) = rows.nodes["CoverageRun"]
    return n


def test_a_fresh_run_is_merged_as_ran_edges_from_each_test_to_the_symbols_its_lines_executed(tmp_path):
    rows = merge(tmp_path, [run({SRC: {3: [key("test_one")], 4: [key("test_one"), key("test_two")], 13: [key("test_two")]}})])
    n = node(rows)
    assert n["status"] == "merged" and n["builtCommit"] == BUILT and n["commit"] == BUILT
    assert ran(rows) == [("test_one", "plain", n["runId"]), ("test_two", "outer", n["runId"]), ("test_two", "plain", n["runId"])]
    assert (n["repoId"], n["collectedAt"], n["tool"]) == (REPO, "2026-11-02T09:30:00Z", "coverage.py 7.6.1")


def test_a_line_is_owned_by_the_innermost_symbol_and_a_gap_in_owned_regions_is_not_the_outer_symbols(tmp_path):
    rows = merge(tmp_path, [run({SRC: {13: [key("test_one")], 20: [key("test_two")], 27: [key("test_two")]}})])
    assert [(t, s) for t, s, _ in ran(rows)] == [("test_one", "outer"), ("test_two", "inner"), ("test_two", "outer")]
    gap = merge(tmp_path, [run({SRC: {11: [key("test_one")], 15: [key("test_one")], 24: [key("test_one")], 31: [key("test_one")]}})])
    assert ran(gap) == [] and node(gap)["edges"] == 0                 # lines outside every symbol, and in a gap of `outer`'s own regions, map to nothing


def test_a_symbol_with_no_owned_regions_owns_its_span_and_the_deepest_one_wins_an_overlap(tmp_path):
    nested = unit(sym("whole", "src", start=1, end=30), sym("part", "src", parent="whole", start=10, end=20), sym("test_one", "t", start=1, end=9))
    rows = merge(tmp_path, [run({SRC: {5: [key("test_one")], 15: [key("test_one")]}})], bundles=nested)
    assert [(t, s) for t, s, _ in ran(rows)] == [("test_one", "part"), ("test_one", "whole")]


def test_a_class_nested_test_is_matched_by_its_enclosing_class_names(tmp_path):
    """Two classes each hold a `test_m`: the context's class names say which one ran."""
    def method(tag, cls, start):
        return sym_rec("test_m", "t", TP, parent=cls, start=start, end=start + 2) | {"id": H("sym", tag)}
    bundles = unit(sym("plain", "src", start=1, end=10), sym("TestA", "t", kind="class", start=1, end=9), method("tmA", "TestA", 2),
                   sym("TestB", "t", kind="class", start=11, end=19), method("tmB", "TestB", 12))
    facts = PackFacts([], [], [], [], [], [], [], tests=[planted_test("x") | {"anchorId": H("sym", t)} for t in ("tmA", "tmB")])
    rows = build(tmp_path, bundles=bundles, facts=facts, coverage=[run({SRC: {3: [key("test_m", ["TestB"])]}})])
    assert [(e["s"], e["t"]) for e in edges(rows, "Symbol", "RAN", "Symbol")] == [(H("sym", "tmB"), H("sym", "plain"))]
    rows = build(tmp_path, bundles=bundles, facts=facts, coverage=[run({SRC: {3: [key("test_m")]}})])
    assert edges(rows, "Symbol", "RAN", "Symbol") == [] and node(rows)["contextsUnmapped"] == 1      # two candidates, no class named: ambiguous


def test_a_context_that_matches_no_test_is_counted_on_the_run_and_in_dropped(tmp_path):
    rows = merge(tmp_path, [run({SRC: {3: [key("test_one"), key("test_ghost"), key("test_one", path="svc/tests/missing.py")]}}, unparsed=2)])
    n = node(rows)
    assert n["contextsMapped"] == 1 and n["contextsUnmapped"] == 4        # two keys that match no Test and two that were not node ids
    assert rows.dropped["coverage-context-unmapped"] == 4
    assert ran(rows) == [("test_one", "plain", n["runId"])]


def test_a_context_naming_a_function_that_is_not_a_test_is_unmapped(tmp_path):
    rows = merge(tmp_path, [run({SRC: {3: [key("test_helper")]}})])
    assert ran(rows) == [] and node(rows)["contextsUnmapped"] == 1


def test_a_file_with_no_symbol_is_counted_not_dropped_silently(tmp_path):
    rows = merge(tmp_path, [run({"svc/gone.py": {1: [key("test_one")]}, SRC: {3: [key("test_one")]}})])
    n = node(rows)
    assert n["filesUnmapped"] == 1 and rows.dropped["coverage-file-unmapped"] == 1 and n["edges"] == 1


def test_a_test_does_not_run_itself_or_another_test(tmp_path):
    rows = merge(tmp_path, [run({TP: {3: [key("test_one")], 13: [key("test_one")], 23: [key("test_one")]}})])
    assert [(t, s) for t, s, _ in ran(rows)] == [("test_one", "test_helper")]


def test_a_run_at_another_commit_is_listed_as_stale_and_merges_nothing(tmp_path):
    rows = merge(tmp_path, [run({SRC: {3: [key("test_one")]}}, commit="9" * 40)])
    n = node(rows)
    assert n["status"] == "stale" and n["commit"] == "9" * 40 and n["builtCommit"] == BUILT
    assert ran(rows) == [] and "edges" not in n and rows.dropped["coverage-run-stale"] == 1
    assert "coverage-context-unmapped" not in rows.dropped


def test_a_run_for_a_repository_the_snapshot_does_not_hold_is_stale_with_no_built_commit(tmp_path):
    rows = merge(tmp_path, [run({SRC: {3: [key("test_one")]}}, repo="elsewhere")])
    n = node(rows)
    assert n["status"] == "stale" and "builtCommit" not in n and ran(rows) == []


def test_a_fresh_and_a_stale_run_are_both_listed_and_only_the_fresh_one_merges(tmp_path):
    rows = merge(tmp_path, [run({SRC: {3: [key("test_one")]}}, commit="9" * 40, digest="1" * 64), run({SRC: {4: [key("test_two")]}}, digest="2" * 64)])
    status = {n["runId"]: n["status"] for n in rows.nodes["CoverageRun"]}
    assert sorted(status.values()) == ["merged", "stale"]
    (fresh,) = [i for i, s in status.items() if s == "merged"]
    assert ran(rows) == [("test_two", "plain", fresh)]


def test_two_fresh_runs_keep_their_own_edges_and_the_same_run_twice_is_one_node(tmp_path):
    a = run({SRC: {3: [key("test_one")]}}, digest="1" * 64)
    b = run({SRC: {3: [key("test_one")]}}, digest="2" * 64)
    rows = merge(tmp_path, [a, b, a])
    assert len(rows.nodes["CoverageRun"]) == 2 and len(ran(rows)) == 2 and len({r for _, _, r in ran(rows)}) == 2
    assert rows.dropped == {"duplicate-coverage-run": 1}             # the repeat is dropped as a run, not as a pile of repeated edges


def test_the_run_id_is_stable_and_depends_on_the_report_the_commit_and_the_collection_time(tmp_path):
    def rid(**kw):
        return node(merge(tmp_path, [run({SRC: {3: [key("test_one")]}}, **kw)]))["runId"]
    base = rid()
    assert base == rid() and len({base, rid(digest="e" * 64), rid(at="2026-11-03T09:30:00Z"), rid(tool="other 1"), rid(commit="9" * 40)}) == 5


def test_a_run_at_the_commit_of_a_stale_kept_unit_is_merged_because_the_graph_holds_that_commit(tmp_path):
    old = [[header("U1", "svc", "python", commit="5" * 40), *[file_rec(f, p) for f, p in FILES.items()], sym("plain", "src"), sym("test_one", "t")]]
    rows = build(tmp_path, bundles=old, facts=planted_tests("test_one"), stale={H("unit", "U1"): ("2026-11-02T01:02:03Z", "extract:timeout")},
                 coverage=[run({SRC: {3: [key("test_one")]}}, commit="5" * 40)])
    assert node(rows)["status"] == "merged" and len(ran(rows)) == 1


def test_no_coverage_adds_no_node_and_no_edge(tmp_path):
    rows = merge(tmp_path, [])
    assert "CoverageRun" not in rows.nodes and ("Symbol", "RAN", "Symbol") not in rows.edges


def test_the_new_label_and_edge_group_are_in_the_assembler_and_the_loader_tables():
    assert R.ID_PROP["CoverageRun"] == L.ID_PROP["CoverageRun"] == "runId"
    assert "CoverageRun" in R.NODE_ORDER and R.NODE_ORDER == L.NODE_ORDER
    assert ("Symbol", "RAN", "Symbol") in R.EDGE_GROUPS and set(R.EDGE_GROUPS) == set(L.EDGE_ORDER)


def test_the_loader_refuses_a_coverage_run_row_without_its_id():
    rows = R.GraphRows(nodes={"CoverageRun": [{"runId": ""}]}, snapshot={"snapshotId": "s", "systemId": "shop", "graphModelVersion": L.GRAPH_MODEL_VERSION})
    with pytest.raises(L.LoadError, match="runId"):
        L._preflight(rows, "shop")


def test_a_merged_run_node_carries_its_measured_roots_as_a_list(tmp_path):
    n = node(merge(tmp_path, [run({SRC: {3: [key("test_one")]}}, roots=("svc", "svc/lib"))]))
    assert n["measuredRoots"] == ["svc", "svc/lib"]


def test_a_stale_run_node_carries_its_measured_roots_too(tmp_path):
    n = node(merge(tmp_path, [run({SRC: {3: [key("test_one")]}}, commit="9" * 40, roots=("svc",))]))
    assert n["status"] == "stale" and n["measuredRoots"] == ["svc"]


def test_a_run_for_a_repository_the_snapshot_does_not_hold_carries_its_roots(tmp_path):
    assert node(merge(tmp_path, [run({SRC: {3: [key("test_one")]}}, repo="other", roots=("x",))]))["measuredRoots"] == ["x"]


COUNTS = {"processes": {"testsLaunching": 5, "testsUnmeasured": 2, "unattributedChildren": 1}, "fixtures": {"unattributedTests": 4}}
COUNT_FIELDS = ("processTests", "unmeasuredProcessTests", "unattributedFixtureTests")


@pytest.mark.parametrize("commit", [BUILT, "9" * 40], ids=["merged", "stale"])
def test_a_run_node_carries_the_run_counts_merged_or_stale(tmp_path, commit):
    n = node(merge(tmp_path, [run({SRC: {3: [key("test_one")]}}, commit=commit, **COUNTS)]))
    assert n["status"] == ("merged" if commit == BUILT else "stale")
    assert (n["processTests"], n["unmeasuredProcessTests"], n["unattributedFixtureTests"]) == (5, 2, 4)


@pytest.mark.parametrize("commit", [BUILT, "9" * 40], ids=["merged", "stale"])
def test_a_run_without_the_counts_has_no_count_properties_at_all(tmp_path, commit):
    n = node(merge(tmp_path, [run({SRC: {3: [key("test_one")]}}, commit=commit)]))
    assert not any(f in n for f in COUNT_FIELDS)


def test_a_zero_count_is_written_as_zero_not_left_out(tmp_path):
    n = node(merge(tmp_path, [run({SRC: {3: [key("test_one")]}}, processes={"testsLaunching": 0, "testsUnmeasured": 0}, fixtures={"unattributedTests": 0})]))
    assert (n["processTests"], n["unmeasuredProcessTests"], n["unattributedFixtureTests"]) == (0, 0, 0)


def test_each_count_group_is_independent_of_the_other(tmp_path):
    only_p = node(merge(tmp_path, [run({SRC: {3: [key("test_one")]}}, processes=COUNTS["processes"])]))
    assert (only_p["processTests"], only_p["unmeasuredProcessTests"]) == (5, 2) and "unattributedFixtureTests" not in only_p
    only_f = node(merge(tmp_path, [run({SRC: {3: [key("test_one")]}}, fixtures=COUNTS["fixtures"])]))
    assert only_f["unattributedFixtureTests"] == 4 and "processTests" not in only_f and "unmeasuredProcessTests" not in only_f


@pytest.mark.parametrize("commit", [BUILT, "9" * 40], ids=["merged", "stale"])
def test_a_run_node_carries_the_state_coupled_count_merged_or_stale(tmp_path, commit):
    n = node(merge(tmp_path, [run({SRC: {3: [key("test_one")]}}, commit=commit, state_coupled={"tests": 7})]))
    assert n["status"] == ("merged" if commit == BUILT else "stale") and n["stateCoupledTests"] == 7


@pytest.mark.parametrize("commit", [BUILT, "9" * 40], ids=["merged", "stale"])
def test_a_run_without_state_coupled_has_no_such_property_and_the_other_counts_are_unchanged(tmp_path, commit):
    n = node(merge(tmp_path, [run({SRC: {3: [key("test_one")]}}, commit=commit, **COUNTS)]))
    assert "stateCoupledTests" not in n and n["processTests"] == 5 and n["unattributedFixtureTests"] == 4


def test_a_state_coupled_zero_is_written_as_zero_and_touches_no_other_count(tmp_path):
    n = node(merge(tmp_path, [run({SRC: {3: [key("test_one")]}}, state_coupled={"tests": 0})]))
    assert n["stateCoupledTests"] == 0 and not any(f in n for f in COUNT_FIELDS)


def test_the_state_coupled_count_does_not_change_the_run_id(tmp_path):
    a = node(merge(tmp_path, [run({SRC: {3: [key("test_one")]}})]))
    b = node(merge(tmp_path, [run({SRC: {3: [key("test_one")]}}, state_coupled={"tests": 3})]))
    assert a["runId"] == b["runId"]


def test_the_run_id_does_not_include_the_roots(tmp_path):
    """Two runs that differ only in roots share the id tuple (the report hash differs per report): the second is a duplicate."""
    from ccg import ids
    rows = merge(tmp_path, [run({SRC: {3: [key("test_one")]}}, roots=("svc",)), run({SRC: {3: [key("test_one")]}}, roots=("svc/lib",))])
    (n,) = rows.nodes["CoverageRun"]
    assert n["runId"] == ids.tuple_id(["coverageRun", REPO, BUILT, "2026-11-02T09:30:00Z", "coverage.py 7.6.1", "d" * 64])
    assert rows.dropped["duplicate-coverage-run"] == 1 and n["measuredRoots"] == ["svc"]


# D-8: a patch preview reuses almost every bundle (built at the base commit); the repository head is the commit the side is built at, not the first header met.
PATCHED = "c" * 40


def reused_and_patched():
    """U1: a reused bundle at the base commit `BUILT`, with the symbols; U2: the one unit built at the scratch commit `PATCHED`."""
    return [*world(), [header("U2", "svc2", "python", commit=PATCHED)]]


def test_a_run_at_the_base_commit_is_stale_when_the_repository_head_is_the_patched_commit_though_most_units_are_reused_at_the_base(tmp_path):
    rows = merge(tmp_path, [run({SRC: {3: [key("test_one")]}})], bundles=reused_and_patched(), repo_heads={REPO: PATCHED})
    n = node(rows)
    assert n["status"] == "stale" and n["builtCommit"] == PATCHED and ran(rows) == []
    assert by(rows, "Repo", "repoId")[REPO]["headCommit"] == PATCHED


def test_a_run_at_the_base_commit_stays_merged_when_the_repository_head_is_the_base_commit(tmp_path):
    rows = merge(tmp_path, [run({SRC: {3: [key("test_one")]}})], bundles=reused_and_patched(), repo_heads={REPO: BUILT})
    assert node(rows)["status"] == "merged" and len(ran(rows)) == 1


def test_a_run_at_the_patched_commit_is_merged_on_the_side_whose_head_is_that_commit(tmp_path):
    rows = merge(tmp_path, [run({SRC: {3: [key("test_one")]}}, commit=PATCHED)], bundles=reused_and_patched(), repo_heads={REPO: PATCHED})
    assert node(rows)["status"] == "merged"


def test_a_repository_the_heads_do_not_name_keeps_the_first_fresh_header_as_its_head(tmp_path):
    rows = merge(tmp_path, [run({SRC: {3: [key("test_one")]}})], repo_heads={"other": PATCHED})
    assert node(rows)["status"] == "merged"


def test_a_run_of_a_repository_the_snapshot_holds_no_unit_of_stays_stale_though_the_heads_name_it(tmp_path):
    rows = merge(tmp_path, [run({SRC: {3: [key("test_one")]}}, repo="other", commit=PATCHED)], repo_heads={"other": PATCHED})
    assert node(rows)["status"] == "stale" and node(rows).get("builtCommit") is None and ran(rows) == []


def test_a_repository_whose_units_are_all_stale_kept_keeps_the_commit_they_were_built_at_so_a_run_at_the_local_head_is_stale(tmp_path):
    old = [[header("U1", "svc", "python", commit="5" * 40), *[file_rec(f, p) for f, p in FILES.items()], sym("plain", "src"), sym("test_one", "t")]]
    rows = build(tmp_path, bundles=old, facts=planted_tests("test_one"), stale={H("unit", "U1"): ("2026-11-02T01:02:03Z", "extract:timeout")},
                 coverage=[run({SRC: {3: [key("test_one")]}}, commit=PATCHED)], repo_heads={REPO: PATCHED})
    assert node(rows)["status"] == "stale" and by(rows, "Repo", "repoId")[REPO]["headCommit"] == "5" * 40
