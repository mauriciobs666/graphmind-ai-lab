"""C-1001 P3 C3, importer half: `cpg/importers/coveragepy/` reads a coverage.py JSON report (`show_contexts`) plus its sidecar into a `Run`
(docs/plans/connected-code-graph-p3.md §3.3). Mapping lines to symbols and contexts to tests is the assembler's (`test_coverage_rows.py`).

Every fixture is a tiny synthetic file built in `tmp_path` with invented names.
"""
from __future__ import annotations

import json

import pytest

from importers import coveragepy as cov

COMMIT = "c" * 40
SIDECAR = {"repoId": "repo1", "commit": COMMIT, "collectedAt": "2026-11-02T09:30:00Z", "tool": "coverage.py 7.6.1 pytest-cov", "measuredRoots": ["svc"]}


def report(files=None, show_contexts=True):
    return {"meta": {"format": 3, "version": "7.6.1", "show_contexts": show_contexts},
            "files": files if files is not None else {
                "svc/src.py": {"executed_lines": [3, 4], "contexts": {"3": ["svc/tests/test_a.py::test_one|run", ""], "4": ["svc/tests/test_a.py::test_one|run"]}}}}


def write(tmp_path, rep=None, side=None, rep_text=None):
    r, s = tmp_path / "cov.json", tmp_path / "cov.sidecar.json"
    r.write_text(rep_text if rep_text is not None else json.dumps(report() if rep is None else rep))
    s.write_text(json.dumps(SIDECAR if side is None else side))
    return r, s


def read(tmp_path, **kw):
    r, s = write(tmp_path, **kw)
    return cov.read_run(r, s, repo_id="repo1")


def refused(tmp_path, code, **kw):
    r, s = write(tmp_path, **kw)
    with pytest.raises(cov.CoverageError) as e:
        cov.read_run(r, s, repo_id="repo1")
    assert e.value.code == code
    return e.value


def test_a_run_carries_the_sidecar_and_the_lines_each_test_context_executed(tmp_path):
    run = read(tmp_path)
    assert (run.repo_id, run.commit, run.collected_at, run.tool) == ("repo1", COMMIT, "2026-11-02T09:30:00Z", "coverage.py 7.6.1 pytest-cov")
    t = ("svc/tests/test_a.py", (), "test_one")
    assert run.files == {"svc/src.py": {3: frozenset({t}), 4: frozenset({t})}}
    assert run.unparsed == 0 and len(run.report_hash) == 64


def test_the_empty_context_is_no_test_and_is_not_counted_as_unmapped(tmp_path):
    run = read(tmp_path, rep=report({"svc/a.py": {"contexts": {"1": [""]}}}))
    assert run.files == {"svc/a.py": {}} and run.unparsed == 0


@pytest.mark.parametrize("ctx,expected", [
    ("t/test_a.py::test_x|run", ("t/test_a.py", (), "test_x")),
    ("t/test_a.py::test_x|setup", ("t/test_a.py", (), "test_x")),
    ("t/test_a.py::test_x|teardown", ("t/test_a.py", (), "test_x")),
    ("t/test_a.py::test_x[1-a b]|run", ("t/test_a.py", (), "test_x")),
    ("t/test_a.py::TestK::test_m|run", ("t/test_a.py", ("TestK",), "test_m")),
    ("t/test_a.py::Outer::Inner::test_m[x::y]|run", ("t/test_a.py", ("Outer", "Inner"), "test_m")),
    ("t/test_a.py::test_x", ("t/test_a.py", (), "test_x")),
])
def test_a_pytest_context_is_split_into_file_classes_and_test_name(ctx, expected):
    assert cov.parse_context(ctx) == expected


@pytest.mark.parametrize("ctx", ["", "some free text", "::test_x|run", "t.py::|run"])
def test_a_context_that_is_not_a_pytest_node_id_is_not_a_test_key(ctx):
    assert cov.parse_context(ctx) is None


def test_a_context_that_is_not_a_node_id_is_counted_as_unparsed_never_dropped_silently(tmp_path):
    rep = report({"svc/a.py": {"contexts": {"1": ["free text", "t/test_a.py::test_x|run"], "2": ["free text"]}}})
    run = read(tmp_path, rep=rep)
    assert run.unparsed == 1                       # one distinct context
    assert run.files["svc/a.py"] == {1: frozenset({("t/test_a.py", (), "test_x")})}


def test_a_report_without_contexts_is_refused(tmp_path):
    refused(tmp_path, "coverage-no-contexts", rep=report(show_contexts=False))


@pytest.mark.parametrize("text", ["not json", "[]", '{"files": {}}', '{"meta": {"show_contexts": true}}',
                                  '{"meta": {"show_contexts": true}, "files": {"svc/a.py": {"contexts": {"x": ["c"]}}}}',
                                  '{"meta": {"show_contexts": true}, "files": {"svc/a.py": {"contexts": {"1": "c"}}}}'])
def test_a_malformed_report_is_refused_with_a_value_free_message(tmp_path, text):
    e = refused(tmp_path, "coverage-report-invalid", rep_text=text)
    assert text not in str(e) and "not json" not in str(e)


@pytest.mark.parametrize("side", [
    {k: v for k, v in SIDECAR.items() if k != "commit"},
    {**SIDECAR, "commit": "abc"},
    {**SIDECAR, "collectedAt": "yesterday"},
    {**SIDECAR, "tool": ""},
    {**SIDECAR, "extra": 1},
    {**SIDECAR, "repoId": "other"},
])
def test_a_sidecar_that_is_incomplete_or_for_another_repository_is_refused(tmp_path, side):
    refused(tmp_path, "coverage-sidecar-invalid", side=side)


def test_a_missing_report_or_sidecar_is_refused_with_its_own_code(tmp_path):
    r, s = write(tmp_path)
    for rep, side, code in ((tmp_path / "nope.json", s, "coverage-report-unreadable"), (r, tmp_path / "nope.json", "coverage-sidecar-unreadable")):
        with pytest.raises(cov.CoverageError) as e:
            cov.read_run(rep, side, repo_id="repo1")
        assert e.value.code == code


@pytest.mark.parametrize("fmt", ["lcov", "cobertura", "xml", ""])
def test_another_format_is_refused_with_the_unsupported_code(tmp_path, fmt):
    r, s = write(tmp_path)
    with pytest.raises(cov.CoverageError) as e:
        cov.read_run(r, s, repo_id="repo1", fmt=fmt)
    assert e.value.code == "coverage-format-unsupported"


def test_the_report_hash_changes_with_the_report_and_not_with_the_sidecar(tmp_path):
    a = read(tmp_path)
    b = read(tmp_path, side={**SIDECAR, "collectedAt": "2026-11-03T09:30:00Z"})
    c = read(tmp_path, rep=report({"svc/other.py": {"contexts": {"1": ["t/test_a.py::test_x|run"]}}}))
    assert a.report_hash == b.report_hash != c.report_hash


# ---- measuredRoots (docs/plans/connected-code-graph-p3-test-map-rework.md section 2.1, T1) --------------------------------------------------

def test_a_run_carries_the_sidecars_measured_roots_normalised_and_sorted(tmp_path):
    files = {"b/x.py": {"contexts": {}}, "a/y.py": {"contexts": {}}}
    run = read(tmp_path, rep=report(files), side={**SIDECAR, "measuredRoots": ["b", "a"]})
    assert run.measured_roots == ("a", "b")


def test_a_sidecar_without_measured_roots_is_refused(tmp_path):
    e = refused(tmp_path, "coverage-sidecar-invalid", side={k: v for k, v in SIDECAR.items() if k != "measuredRoots"})
    assert "measuredRoots" in str(e)


@pytest.mark.parametrize("roots", [
    [], "svc", None, [1], [""], ["."], ["svc/"], ["svc//x"], ["./svc"], ["svc/./x"], ["../svc"], ["svc/.."], ["a/../svc"], ["/svc"], ["svc", "svc"],
])
def test_a_measured_roots_value_that_is_not_a_non_empty_list_of_distinct_normalised_directories_is_refused(tmp_path, roots):
    refused(tmp_path, "coverage-sidecar-invalid", side={**SIDECAR, "measuredRoots": roots})


@pytest.mark.parametrize("roots", [["other"], ["sv"], ["svc", "other"], ["svc/src.py"], ["svc/s"]])
def test_a_root_under_which_no_report_file_lies_is_refused_on_a_path_boundary(tmp_path, roots):
    # report lists only svc/src.py: "sv" and "svc/s" are string prefixes, not directories of it; a file is not a root's content
    e = refused(tmp_path, "coverage-sidecar-invalid", side={**SIDECAR, "measuredRoots": roots})
    assert all(r not in str(e) for r in roots if len(r) > 3)       # value-free


def test_a_root_is_satisfied_by_a_listed_file_that_has_no_executed_lines(tmp_path):
    rep = report({"svc/src.py": {"contexts": {}}})
    assert read(tmp_path, rep=rep).measured_roots == ("svc",)


PLAN_ROOTS = ["llm-gateway/src/llmgateway", "model-bench/modelbench", "falkor-chat/server/falkorchat"]
PLAN_OUTSIDE = ["model-bench/scripts/consolidate_sweep_reports.py", "model-bench/scripts/import_decision_pack.py", "model-bench/scripts/refresh_golden.py",
                "model-bench/packs/nlq-structured-query/tools/exec.py", "model-bench/packs/tool-caller-shop-assistant/tools/sim.py"]


def plan_files(drop_root=None):
    """The plan's own literal (section 2.1): 80 listed files, llm-gateway 21 + model-bench 28 + falkor-chat 31; 75 under the three package roots, 5 outside."""
    per = {PLAN_ROOTS[0]: 21, PLAN_ROOTS[1]: 28 - len(PLAN_OUTSIDE), PLAN_ROOTS[2]: 31}
    paths = [f"{root}/m{i}.py" for root, n in per.items() for i in range(n) if root != drop_root] + PLAN_OUTSIDE
    return {p: {"contexts": {"1": ["t/test_a.py::test_x|run"]}} for p in paths}


def test_the_plans_80_file_literal_is_accepted_with_its_three_package_roots_though_five_files_lie_outside_them(tmp_path):
    files = plan_files()
    assert len(files) == 80 and sum(1 for p in files if any(p.startswith(r + "/") for r in PLAN_ROOTS)) == 75
    run = read(tmp_path, rep=report(files), side={**SIDECAR, "measuredRoots": PLAN_ROOTS})
    assert run.measured_roots == tuple(sorted(PLAN_ROOTS)) and len(run.files) == 80


def test_the_plans_literal_without_one_roots_files_is_refused(tmp_path):
    refused(tmp_path, "coverage-sidecar-invalid", rep=report(plan_files(drop_root=PLAN_ROOTS[1])), side={**SIDECAR, "measuredRoots": PLAN_ROOTS})


@pytest.mark.parametrize("root", ["svc/", "svc//x", "./svc", "svc/./x", "svc/x/"])
def test_a_non_normalised_root_is_refused_even_when_a_report_file_literally_lies_under_it(tmp_path, root):
    """Without this the file-under-root check would refuse them by accident; the normalisation rule must hold on its own."""
    rep = report({f"{root}/m.py": {"contexts": {}}})
    refused(tmp_path, "coverage-sidecar-invalid", rep=rep, side={**SIDECAR, "measuredRoots": [root]})


def test_the_importer_owns_the_measured_suffixes_and_the_answer_validator_reads_that_same_value():
    """R7: ``docs/plans/connected-code-graph-p3.md`` puts the suffix list in the importer; ``ccg.answer`` (V21's root rule) re-exports it, one value, never a second literal."""
    from pathlib import Path

    from ccg import answer
    assert cov.MEASURED_SUFFIXES == (".py",)
    assert answer.MEASURED_SUFFIXES is cov.MEASURED_SUFFIXES
    assert "MEASURED_SUFFIXES = (" not in Path(answer.__file__).read_text()


# ---- run counts: sidecar `processes` and `fixtures` (docs/plans/connected-code-graph-p3-tests-recall.md 2.3, 2.4, U2c) ---------------------

PROCS = {"testsLaunching": 5, "testsUnmeasured": 2, "unattributedChildren": 1}


def test_a_sidecar_without_the_run_counts_loads_with_both_unknown(tmp_path):
    run = read(tmp_path)
    assert run.processes is None and run.fixtures is None


def test_a_sidecar_with_the_run_counts_carries_them_on_the_run(tmp_path):
    run = read(tmp_path, side={**SIDECAR, "processes": PROCS, "fixtures": {"unattributedTests": 4}})
    assert run.processes == PROCS and run.fixtures == {"unattributedTests": 4}


def test_the_counts_may_be_given_one_at_a_time_and_the_children_count_is_optional(tmp_path):
    a = read(tmp_path, side={**SIDECAR, "processes": {"testsLaunching": 3, "testsUnmeasured": 3}})
    assert a.processes == {"testsLaunching": 3, "testsUnmeasured": 3} and a.fixtures is None
    b = read(tmp_path, side={**SIDECAR, "fixtures": {"unattributedTests": 0}})
    assert b.processes is None and b.fixtures == {"unattributedTests": 0}


@pytest.mark.parametrize("processes", [
    None, [], 3, "x", {},
    {"testsLaunching": 1},                                                      # testsUnmeasured missing
    {"testsUnmeasured": 1},                                                     # testsLaunching missing
    {"testsLaunching": 1, "testsUnmeasured": 0, "extra": 1},                    # unknown inner key
    {"testsLaunching": -1, "testsUnmeasured": 0},
    {"testsLaunching": 1, "testsUnmeasured": -1},
    {"testsLaunching": 1, "testsUnmeasured": 0, "unattributedChildren": -1},
    {"testsLaunching": 1.0, "testsUnmeasured": 0},
    {"testsLaunching": "1", "testsUnmeasured": 0},
    {"testsLaunching": True, "testsUnmeasured": 0},
    {"testsLaunching": 2, "testsUnmeasured": 3},                                # more unmeasured than launching
])
def test_a_malformed_processes_value_is_refused_with_the_sidecar_code(tmp_path, processes):
    e = refused(tmp_path, "coverage-sidecar-invalid", side={**SIDECAR, "processes": processes})
    assert "processes" in str(e)


@pytest.mark.parametrize("fixtures", [None, [], 3, {}, {"unattributedTests": -1}, {"unattributedTests": 1.5}, {"unattributedTests": True},
                                      {"unattributedTests": "2"}, {"unattributedTests": 1, "extra": 0}])
def test_a_malformed_fixtures_value_is_refused_with_the_sidecar_code(tmp_path, fixtures):
    e = refused(tmp_path, "coverage-sidecar-invalid", side={**SIDECAR, "fixtures": fixtures})
    assert "fixtures" in str(e)


# ---- state-coupled count: sidecar `stateCoupled` (docs/plans/connected-code-graph-p3-tests-recall-state-coupled.md 2.2, S3a) ------------------

def test_a_sidecar_without_state_coupled_loads_with_it_unknown(tmp_path):
    assert read(tmp_path).state_coupled is None


def test_a_sidecar_with_state_coupled_carries_the_count_on_the_run(tmp_path):
    assert read(tmp_path, side={**SIDECAR, "stateCoupled": {"tests": 11}}).state_coupled == {"tests": 11}


def test_a_state_coupled_count_of_zero_is_carried_not_dropped(tmp_path):
    assert read(tmp_path, side={**SIDECAR, "stateCoupled": {"tests": 0}}).state_coupled == {"tests": 0}


def test_state_coupled_is_independent_of_the_other_count_groups(tmp_path):
    run = read(tmp_path, side={**SIDECAR, "processes": PROCS, "stateCoupled": {"tests": 2}})
    assert run.processes == PROCS and run.fixtures is None and run.state_coupled == {"tests": 2}


@pytest.mark.parametrize("value", [None, [], 3, "x", {}, {"tests": -1}, {"tests": 1.5}, {"tests": True}, {"tests": "2"}, {"tests": 1, "extra": 0}, {"count": 1}])
def test_a_malformed_state_coupled_value_is_refused_with_the_sidecar_code(tmp_path, value):
    e = refused(tmp_path, "coverage-sidecar-invalid", side={**SIDECAR, "stateCoupled": value})
    assert "stateCoupled" in str(e)


def test_an_unknown_top_level_sidecar_key_is_still_refused(tmp_path):
    refused(tmp_path, "coverage-sidecar-invalid", side={**SIDECAR, "processes": PROCS, "surprise": 1})


def test_testsunmeasured_equal_to_testslaunching_is_accepted(tmp_path):
    assert read(tmp_path, side={**SIDECAR, "processes": {"testsLaunching": 2, "testsUnmeasured": 2}}).processes["testsUnmeasured"] == 2
