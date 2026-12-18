"""C-1001 P3 C3, importer half: `cpg/importers/coveragepy/` reads a coverage.py JSON report (`show_contexts`) plus its sidecar into a `Run`
(docs/plans/connected-code-graph-p3.md §3.3). Mapping lines to symbols and contexts to tests is the assembler's (`test_coverage_rows.py`).

Every fixture is a tiny synthetic file built in `tmp_path` with invented names.
"""
from __future__ import annotations

import json

import pytest

from importers import coveragepy as cov

COMMIT = "c" * 40
SIDECAR = {"repoId": "repo1", "commit": COMMIT, "collectedAt": "2026-11-02T09:30:00Z", "tool": "coverage.py 7.6.1 pytest-cov"}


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
    run = read(tmp_path, rep=report({"a.py": {"contexts": {"1": [""]}}}))
    assert run.files == {"a.py": {}} and run.unparsed == 0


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
    rep = report({"a.py": {"contexts": {"1": ["free text", "t/test_a.py::test_x|run"], "2": ["free text"]}}})
    run = read(tmp_path, rep=rep)
    assert run.unparsed == 1                       # one distinct context
    assert run.files["a.py"] == {1: frozenset({("t/test_a.py", (), "test_x")})}


def test_a_report_without_contexts_is_refused(tmp_path):
    refused(tmp_path, "coverage-no-contexts", rep=report(show_contexts=False))


@pytest.mark.parametrize("text", ["not json", "[]", '{"files": {}}', '{"meta": {"show_contexts": true}}',
                                  '{"meta": {"show_contexts": true}, "files": {"a.py": {"contexts": {"x": ["c"]}}}}',
                                  '{"meta": {"show_contexts": true}, "files": {"a.py": {"contexts": {"1": "c"}}}}'])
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
