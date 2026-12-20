"""T2 of ``docs/plans/connected-code-graph-p3-test-map-rework.md`` (D-2): runtime data is scoped to the roots each merged run measured.

The rule (``answer.runtime_data``, V21's statement of it), the reader's width-11 ``coverage_runs`` rows and the ``unmeasuredAnchors`` field, each on its own; the planted AC-14 world is
``tests/test_ac14_planted.py``.
"""
from __future__ import annotations

import copy

import pytest
from engine_answer_helpers import hexify
from test_answer import SA, c_entry, rejects, run_entry, t_entry, tm_doc
from tests_map_helpers import MapReader, run_node, world_g

from ccg import answer
from ccg.engine import tests_map as TM
from ccg.engine.reader import GraphDataError

#: the plan's own literal (§2.1 probe): the three package roots, and the five files of the C4 and C6 reports that lie outside them (all model-bench)
ROOTS = ["llm-gateway/src/llmgateway", "model-bench/modelbench", "falkor-chat/server/falkorchat"]
OUTSIDE = ["model-bench/scripts/consolidate_sweep_reports.py", "model-bench/scripts/import_decision_pack.py", "model-bench/scripts/refresh_golden.py",
           "model-bench/packs/nlq-structured-query/tools/exec.py", "model-bench/packs/tool-caller-shop-assistant/tools/sim.py"]
INSIDE = ["model-bench/modelbench/runner.py", "llm-gateway/src/llmgateway/config.py", "falkor-chat/server/falkorchat/deep/inner/mod.py"]


def run(status="merged", repo="graphmind-ai-lab", roots=ROOTS):
    r = {"status": status, "repoId": repo}
    return {**r, "measuredRoots": roots} if roots is not None else r


# ------------------------------------------------------------------------------------------------------ the rule

@pytest.mark.parametrize("path", INSIDE)
def test_a_file_under_a_root_of_a_merged_run_has_runtime_data_without_an_edge(path):
    assert answer.runtime_data([run()], "graphmind-ai-lab", path, False) is True


@pytest.mark.parametrize("path", OUTSIDE)
def test_the_five_model_bench_files_outside_the_roots_have_runtime_data_only_by_their_edge(path):
    assert answer.runtime_data([run()], "graphmind-ai-lab", path, False) is False
    assert answer.runtime_data([run()], "graphmind-ai-lab", path, True) is True


def test_a_root_is_a_prefix_on_a_slash_boundary_only():
    assert answer.runtime_data([run(roots=["model-bench/modelbench"])], "graphmind-ai-lab", "model-bench/modelbench-x/a.py", False) is False
    assert answer.runtime_data([run(roots=["model-bench/modelbench"])], "graphmind-ai-lab", "model-bench/modelbench/a.py", False) is True


def test_only_a_py_file_under_a_root_is_measured():
    assert answer.runtime_data([run(roots=["svc/pkg"])], "r", "svc/pkg/run.sh", False) is False and answer.runtime_data([run(roots=["svc/pkg"])], "graphmind-ai-lab", "svc/pkg/a.ts", False) is False


def test_runs_of_another_repository_and_stale_runs_measure_nothing_for_this_one():
    assert answer.runtime_data([run(repo="other")], "graphmind-ai-lab", INSIDE[0], False) is False
    assert answer.runtime_data([run(status="stale")], "graphmind-ai-lab", INSIDE[0], False) is False


def test_a_run_with_no_roots_is_unknown_scope_so_only_an_edge_gives_data():
    assert answer.runtime_data([run(roots=None)], "graphmind-ai-lab", INSIDE[0], False) is False
    assert answer.runtime_data([run(roots=None)], "graphmind-ai-lab", INSIDE[0], True) is True


def test_any_of_several_merged_runs_of_the_repository_may_cover_the_path():
    runs = [run(roots=["a/pkg"]), run(roots=["b/pkg"])]
    assert answer.runtime_data(runs, "graphmind-ai-lab", "b/pkg/x.py", False) is True


# ------------------------------------------------------------------------------------------------------ V21 states the same rule

def _doc(path, *, roots, state="static", edge=False, unmeasured=(), merged=True):
    """A test-map over the one anchor ``SA`` standing at ``path``; ``runtimeData`` and ``disagreement`` are what the rule gives (the callers mutate to break it)."""
    data = edge or (merged and roots is not None and answer.path_measured(roots, path))
    dis = "runtime-only" if state == "runtime" else "static-only" if state == "static" and data else None
    e = c_entry("fa", "svc/a.py", 10, role="anchor", state=state, runtime_data=data, disagreement=dis)
    e["path"] = path                                                                  # the symbol id does not hold the path: SA stands at ``path`` in this document
    tests = [t_entry("t_tool", evidence="runtime")] if edge else None
    doc = tm_doc(code=[e], tests=tests, runs=[run_entry("m1", status="merged" if merged else "stale", commit="a" * 40 if merged else "b" * 40, roots=roots)], unmeasured=list(unmeasured))
    doc["interpretation"]["request"]["anchors"][0]["path"] = path
    return doc


def test_v21_accepts_runtime_data_for_a_path_under_a_root_and_rejects_it_outside():
    answer.validate(_doc("svc/pkg/a.py", roots=["svc/pkg"]))
    rejects(_doc("svc/pkg/a.py", roots=["svc/pkg"]), lambda d: d["testMap"]["code"][0].update(runtimeData=False), "V21.*runtimeData")
    answer.validate(_doc("svc/other/a.py", roots=["svc/pkg"], unmeasured=[SA["symbolId"]]))
    rejects(_doc("svc/other/a.py", roots=["svc/pkg"], unmeasured=[SA["symbolId"]]), lambda d: d["testMap"]["code"][0].update(runtimeData=True), "V21.*runtimeData")


def test_v21_reads_the_slash_boundary_and_only_a_merged_run():
    answer.validate(_doc("svc/pkg2/a.py", roots=["svc/pkg"], unmeasured=[SA["symbolId"]]))
    answer.validate(_doc("svc/pkg/a.py", roots=["svc/pkg"], unmeasured=[SA["symbolId"]], merged=False))


def test_v21_accepts_runtime_data_by_the_edge_clause_outside_the_roots_and_a_runtime_only_disagreement():
    doc = _doc("svc/scripts/tool.py", roots=["svc/pkg"], state="runtime", edge=True)
    answer.validate(doc)
    assert doc["testMap"]["code"][0]["disagreement"] == "runtime-only" and "unmeasuredAnchors" not in doc["testMap"]
    rejects(doc, lambda d: d["testMap"].update(unmeasuredAnchors=[SA["symbolId"]]), "V21.*unmeasuredAnchors")


def test_v21_a_static_only_disagreement_needs_runtime_data():
    rejects(_doc("svc/pkg/a.py", roots=["svc/pkg"]), lambda d: d["testMap"]["code"][0].pop("disagreement"), "V21.*disagreement")
    bad = _doc("svc/other/a.py", roots=["svc/pkg"], unmeasured=[SA["symbolId"]])
    rejects(bad, lambda d: d["testMap"]["code"][0].update(disagreement="static-only"), "V21.*disagreement")


def test_v21_with_null_roots_gives_no_data_without_an_edge_and_data_with_one():
    answer.validate(_doc("svc/pkg/a.py", roots=None, unmeasured=[SA["symbolId"]]))
    rejects(_doc("svc/pkg/a.py", roots=None, unmeasured=[SA["symbolId"]]), lambda d: d["testMap"]["code"][0].update(runtimeData=True, disagreement="static-only"), "V21.*runtimeData")
    answer.validate(_doc("svc/pkg/a.py", roots=None, state="runtime", edge=True))


def test_v21_unmeasured_anchors_is_exact_for_a_test_map():
    covered = _doc("svc/pkg/a.py", roots=["svc/pkg"])
    rejects(covered, lambda d: d["testMap"].update(unmeasuredAnchors=[SA["symbolId"]]), "V21.*unmeasuredAnchors")
    outside = _doc("svc/x/a.py", roots=["svc/pkg"], unmeasured=[SA["symbolId"]])
    answer.validate(outside)
    rejects(outside, lambda d: d["testMap"].pop("unmeasuredAnchors"), "V21.*unmeasuredAnchors")
    rejects(outside, lambda d: d["testMap"].update(unmeasuredAnchors=[]), "V21|minItems|non-empty")
    rejects(outside, lambda d: d["testMap"].update(unmeasuredAnchors=["0" * 32]), "V21.*unmeasuredAnchors")
    rejects(outside, lambda d: d["testMap"].update(unmeasuredAnchors=[SA["symbolId"], SA["symbolId"]]), "V21|uniqueItems|non-unique")


def test_v21_unmeasured_anchors_for_tests_for_change_follows_the_roots_and_the_edge():
    doc = tm_doc("tests-for-change", runs=[run_entry("m1", roots=["svc/pkg"])], unmeasured=[SA["symbolId"]])
    doc["interpretation"]["request"]["anchors"][0]["path"] = "svc/x/a.py"
    answer.validate(doc)
    rejects(doc, lambda d: d["testMap"].pop("unmeasuredAnchors"), "V21.*unmeasuredAnchors")
    rejects(doc, lambda d: d["interpretation"]["request"]["anchors"][0].update(path="svc/pkg/a.py"), "V21.*unmeasuredAnchors")
    ran = tm_doc("tests-for-change", tests=[t_entry("t_run", evidence="runtime")], runs=[run_entry("m1", roots=["svc/pkg"])], unmeasured=[])
    ran["interpretation"]["request"]["anchors"][0]["path"] = "svc/x/a.py"
    answer.validate(ran)


# ------------------------------------------------------------------------------------------------------ the reader: width 11

def _runs_reader(rows):
    class R(MapReader):
        def _x_coverage_runs(self):
            return rows
    g, _ = hexify(world_g())
    return R(g)


GOOD = ("a" * 32, "repo-a", "a" * 40, "2026-11-01T10:00:00Z", "coverage.py 7.6", "merged", "a" * 40, ["svc/b", "svc/a"], 5, 2, 4, 3)


def test_read_runs_returns_the_roots_sorted_and_omits_them_when_unknown():
    runs = TM.read_runs(_runs_reader([GOOD, (*GOOD[:7], None, None, None, None, None)]))
    assert runs[0]["measuredRoots"] == ["svc/a", "svc/b"] and "measuredRoots" not in runs[1]


def test_read_runs_refuses_a_row_of_the_wrong_width_and_a_malformed_roots_value():
    for bad in (GOOD[:7], GOOD[:8], GOOD[:10], GOOD[:11], (*GOOD, 0), (*GOOD[:7], "svc/a", 5, 2, 4, 3), (*GOOD[:7], ["svc/a", 3], 5, 2, 4, 3)):
        with pytest.raises(GraphDataError):
            TM.read_runs(_runs_reader([bad]))


def test_the_builders_in_memory_reader_returns_the_stored_roots_through_the_answer():
    g = world_g()
    run_node(g, "r_extra", "repo-b", "a" * 40, roots=["svc/x"])
    reader = MapReader(hexify(g)[0])
    got = {r["repoId"]: r.get("measuredRoots") for r in TM.read_runs(reader)}
    assert got["repo-b"] == ["svc/x"] and got["repo-a"] == ["pkg"]


# ------------------------------------------------------------------------------------------------------ the run counts (tests-recall 2.4, U2c)

COUNT_NAMES = ("processTests", "unmeasuredProcessTests", "unattributedFixtureTests", "stateCoupledTests")


def test_read_runs_returns_the_four_counts_and_omits_each_that_is_unknown():
    (full,) = TM.read_runs(_runs_reader([GOOD]))
    assert [full[n] for n in COUNT_NAMES] == [5, 2, 4, 3]
    zero = TM.read_runs(_runs_reader([(*GOOD[:8], 0, 0, 0, 0)]))[0]
    assert [zero[n] for n in COUNT_NAMES] == [0, 0, 0, 0]                          # zero is a value, not unknown
    old = TM.read_runs(_runs_reader([(*GOOD[:8], None, None, None, None)]))[0]
    assert not any(n in old for n in COUNT_NAMES)                               # a graph built before: the entry omits all four
    for i, name in enumerate(COUNT_NAMES):                                      # each is judged on its own
        row = [*GOOD[:8], None, None, None, None]
        row[8 + i] = 7
        got = TM.read_runs(_runs_reader([tuple(row)]))[0]
        assert got[name] == 7 and not any(n in got for n in COUNT_NAMES if n != name)


@pytest.mark.parametrize("i", [8, 9, 10, 11])
@pytest.mark.parametrize("bad", [-1, "3", 1.5, True, [1]])
def test_read_runs_refuses_a_count_that_is_not_a_non_negative_integer(i, bad):
    row = list(GOOD)
    row[i] = bad
    with pytest.raises(GraphDataError):
        TM.read_runs(_runs_reader([tuple(row)]))


def test_the_builders_in_memory_reader_returns_the_stored_counts_through_the_answer():
    g = world_g()
    run_node(g, "r_cnt", "repo-b", "a" * 40, roots=["svc/x"], processTests=3, unmeasuredProcessTests=1, unattributedFixtureTests=0)
    got = {r["repoId"]: r for r in TM.read_runs(MapReader(hexify(g)[0]))}
    assert [got["repo-b"][n] for n in COUNT_NAMES[:3]] == [3, 1, 0] and "stateCoupledTests" not in got["repo-b"] and not any(n in got["repo-a"] for n in COUNT_NAMES)


@pytest.mark.parametrize("counts", [{}, {"processTests": 5, "unmeasuredProcessTests": 2, "unattributedFixtureTests": 4}, {"processTests": 0, "unmeasuredProcessTests": 0, "unattributedFixtureTests": 0},
                                     {"unattributedFixtureTests": 1}])
def test_a_run_entry_validates_with_any_subset_of_the_counts(counts):
    answer.validate(tm_doc("test-map", runs=[{**run_entry("m1"), **counts}]))


@pytest.mark.parametrize("name", COUNT_NAMES)
@pytest.mark.parametrize("bad", [-1, "3", 1.5, None, True])
def test_a_run_entry_count_that_is_not_a_non_negative_integer_is_rejected(name, bad):
    with pytest.raises(answer.AnswerError, match=r"testMap\.runs\[0\]"):
        answer.validate(tm_doc("test-map", runs=[{**run_entry("m1"), name: bad}]))


def test_a_run_entry_with_an_unknown_count_key_is_rejected():
    with pytest.raises(answer.AnswerError, match=r"testMap\.runs\[0\]"):
        answer.validate(tm_doc("test-map", runs=[{**run_entry("m1"), "processTest": 1}]))
