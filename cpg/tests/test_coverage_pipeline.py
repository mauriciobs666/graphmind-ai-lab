"""C-1001 P3 C3, wiring: the shared build path (`ccg/pipeline.py`) reads each repository's manifest `coverage` key through the importer and hands the
runs to `build_rows`; a repository with none adds no argument (docs/plans/connected-code-graph-p3.md §3.3).
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ccg import pipeline
from ccg.build import BuildContext
from ccg.manifest import Coverage, Manifest, Policy, Repo
from ccg.units import Unit

COMMIT = "c" * 40
SIDE = {"repoId": "repo1", "commit": COMMIT, "collectedAt": "2026-11-02T09:30:00Z", "tool": "coverage.py 7.6.1"}
REP = {"meta": {"show_contexts": True}, "files": {"a.py": {"contexts": {"1": ["t/test_a.py::test_x|run"]}}}}


def manifest(coverage):
    return Manifest("shop", (Repo("repo1", ".", Policy("local-only"), coverage=coverage),))


def checkout(tmp_path, report=REP, side=SIDE):
    root = tmp_path / "co"
    (root / ".cov").mkdir(parents=True)
    (root / ".cov" / "c.json").write_text(json.dumps(report))
    (root / ".cov" / "s.json").write_text(json.dumps(side))
    return {"repo1": root}


def test_a_repository_with_a_coverage_key_yields_its_run(tmp_path):
    (run,) = pipeline.read_coverage(manifest(Coverage(".cov/c.json", ".cov/s.json")), checkout(tmp_path))
    assert (run.repo_id, run.commit) == ("repo1", COMMIT) and run.files["a.py"][1] == frozenset({("t/test_a.py", (), "test_x")})


def test_a_repository_without_one_yields_none(tmp_path):
    assert pipeline.read_coverage(manifest(None), checkout(tmp_path)) == []


@pytest.mark.parametrize("bad", [dict(report={"meta": {}, "files": {}}), dict(side={**SIDE, "commit": "x"})])
def test_a_refused_input_stops_the_build_with_the_importers_code(tmp_path, bad):
    co = checkout(tmp_path, **bad)
    with pytest.raises(pipeline.RefreshError, match=r"coverage \(repo1\): coverage-(no-contexts|sidecar-invalid)"):
        pipeline.read_coverage(manifest(Coverage(".cov/c.json", ".cov/s.json")), co)


def test_a_missing_file_stops_the_build(tmp_path):
    with pytest.raises(pipeline.RefreshError, match="coverage-report-unreadable"):
        pipeline.read_coverage(manifest(Coverage(".cov/none.json", ".cov/s.json")), checkout(tmp_path))


def test_a_path_that_leaves_the_checkout_through_a_symlink_is_refused(tmp_path):
    co = checkout(tmp_path)
    (tmp_path / "outside.json").write_text(json.dumps(REP))
    (co["repo1"] / "link.json").symlink_to(tmp_path / "outside.json")
    with pytest.raises(pipeline.RefreshError, match="outside the checkout"):
        pipeline.read_coverage(manifest(Coverage("link.json", ".cov/s.json")), co)


def _assemble(tmp_path, monkeypatch, mf, co):
    seen = {}
    monkeypatch.setattr(pipeline.atrest, "hmac_key", lambda *a, **k: b"k")
    monkeypatch.setattr(pipeline, "run_packs", lambda bundles, packs: None)
    unit = Unit("u" * 32, "repo1", ".", "python")
    steps = pipeline.Steps(build_units=lambda *a, **k: SimpleNamespace(results=[], skipped_docs=0), binder=lambda *a, **k: None,
                           link=lambda *a, **k: SimpleNamespace(counts={}, bind_key_mismatch=[]),
                           build_rows=lambda bundles, links, facts, **kw: seen.update(kw) or SimpleNamespace(
                               unattested_units=[], dropped={}, snapshot={"snapshotId": "s"}))
    report = SimpleNamespace(system="shop")
    pipeline.assemble(report, mf, [unit], co, {"repo1": COMMIT}, BuildContext(), lambda u, r: ("fresh", [{"type": "header"}], COMMIT, None, None),
                      audit=tmp_path, failed_at="2026-11-02T00:00:00Z", packs=[], steps=steps)
    return seen


def test_assemble_passes_the_runs_to_build_rows(tmp_path, monkeypatch):
    seen = _assemble(tmp_path, monkeypatch, manifest(Coverage(".cov/c.json", ".cov/s.json")), checkout(tmp_path))
    assert [r.commit for r in seen["coverage"]] == [COMMIT]


def test_assemble_adds_no_coverage_argument_when_no_repository_names_one(tmp_path, monkeypatch):
    assert "coverage" not in _assemble(tmp_path, monkeypatch, manifest(None), checkout(tmp_path))
