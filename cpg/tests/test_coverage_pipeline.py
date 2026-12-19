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
SIDE = {"repoId": "repo1", "commit": COMMIT, "collectedAt": "2026-11-02T09:30:00Z", "tool": "coverage.py 7.6.1", "measuredRoots": ["svc"]}
REP = {"meta": {"show_contexts": True}, "files": {"svc/a.py": {"contexts": {"1": ["t/test_a.py::test_x|run"]}}}}


def manifest(coverage):
    return Manifest("shop", (Repo("repo1", ".", Policy("local-only"), coverage=coverage),))


def checkout(tmp_path, report=REP, side=SIDE):
    root = tmp_path / "co"
    (root / ".cov").mkdir(parents=True)
    (root / ".cov" / "c.json").write_text(json.dumps(report))
    (root / ".cov" / "s.json").write_text(json.dumps(side))
    return {"repo1": root}


def test_a_repository_with_a_coverage_key_yields_its_run(tmp_path):
    (run,) = pipeline.read_coverage(manifest((Coverage(".cov/c.json", ".cov/s.json"),)), checkout(tmp_path))
    assert (run.repo_id, run.commit) == ("repo1", COMMIT) and run.files["svc/a.py"][1] == frozenset({("t/test_a.py", (), "test_x")})


def test_a_repository_without_one_yields_no_run(tmp_path):
    assert pipeline.read_coverage(manifest(()), checkout(tmp_path)) == []


@pytest.mark.parametrize("bad", [dict(report={"meta": {}, "files": {}}), dict(side={**SIDE, "commit": "x"})])
def test_a_refused_input_stops_the_build_with_the_importers_code(tmp_path, bad):
    co = checkout(tmp_path, **bad)
    with pytest.raises(pipeline.RefreshError, match=r"coverage \(repo1\): coverage-(no-contexts|sidecar-invalid)"):
        pipeline.read_coverage(manifest((Coverage(".cov/c.json", ".cov/s.json"),)), co)


def test_a_missing_file_stops_the_build(tmp_path):
    with pytest.raises(pipeline.RefreshError, match="coverage-report-unreadable"):
        pipeline.read_coverage(manifest((Coverage(".cov/none.json", ".cov/s.json"),)), checkout(tmp_path))


def test_a_path_that_leaves_the_checkout_through_a_symlink_is_refused(tmp_path):
    co = checkout(tmp_path)
    (tmp_path / "outside.json").write_text(json.dumps(REP))
    (co["repo1"] / "link.json").symlink_to(tmp_path / "outside.json")
    with pytest.raises(pipeline.RefreshError, match="outside the checkout"):
        pipeline.read_coverage(manifest((Coverage("link.json", ".cov/s.json"),)), co)


def _assemble(tmp_path, monkeypatch, mf, co, heads=None, **kw):
    seen = {}
    monkeypatch.setattr(pipeline.atrest, "hmac_key", lambda *a, **k: b"k")
    monkeypatch.setattr(pipeline, "run_packs", lambda bundles, packs: None)
    unit = Unit("u" * 32, "repo1", ".", "python")
    steps = pipeline.Steps(build_units=lambda *a, **k: SimpleNamespace(results=[], skipped_docs=0), binder=lambda *a, **k: None,
                           link=lambda *a, **k: SimpleNamespace(counts={}, bind_key_mismatch=[]),
                           build_rows=lambda bundles, links, facts, **kw: seen.update(kw) or SimpleNamespace(
                               unattested_units=[], dropped={}, snapshot={"snapshotId": "s"}))
    report = SimpleNamespace(system="shop")
    pipeline.assemble(report, mf, [unit], co, heads or {"repo1": COMMIT}, BuildContext(), lambda u, r: ("fresh", [{"type": "header"}], COMMIT, None, None),
                      audit=tmp_path, failed_at="2026-11-02T00:00:00Z", packs=[], steps=steps, **kw)
    return seen


def test_assemble_passes_the_runs_to_build_rows(tmp_path, monkeypatch):
    seen = _assemble(tmp_path, monkeypatch, manifest((Coverage(".cov/c.json", ".cov/s.json"),)), checkout(tmp_path))
    assert [r.commit for r in seen["coverage"]] == [COMMIT]


def test_assemble_passes_the_commits_it_builds_at_as_the_repository_heads(tmp_path, monkeypatch):
    """D-8: a patch preview's head is the scratch commit, which almost no bundle header carries (they are reused at the base)."""
    scratch = "d" * 40                                             # differs from the commit the unit's bundle reports (COMMIT)
    seen = _assemble(tmp_path, monkeypatch, manifest((Coverage(".cov/c.json", ".cov/s.json"),)), checkout(tmp_path), heads={"repo1": scratch})
    assert seen["repo_heads"] == {"repo1": scratch}


def test_assemble_adds_no_coverage_argument_when_no_repository_names_one(tmp_path, monkeypatch):
    assert "coverage" not in _assemble(tmp_path, monkeypatch, manifest(()), checkout(tmp_path))


def second_entry(co, name="b", side=SIDE, report=REP):
    (co["repo1"] / ".cov" / f"{name}.json").write_text(json.dumps(report))
    (co["repo1"] / ".cov" / f"{name}.s.json").write_text(json.dumps(side))
    return Coverage(f".cov/{name}.json", f".cov/{name}.s.json")


def test_two_entries_of_one_repository_give_two_runs_in_entry_order(tmp_path):
    co = checkout(tmp_path)
    other = {"meta": {"show_contexts": True}, "files": {"pkg/b.py": {"contexts": {"1": ["t/test_b.py::test_y|run"]}}}}
    second = second_entry(co, side={**SIDE, "measuredRoots": ["pkg"]}, report=other)
    runs = pipeline.read_coverage(manifest((Coverage(".cov/c.json", ".cov/s.json"), second)), co)
    assert [r.measured_roots for r in runs] == [("svc",), ("pkg",)]
    assert [sorted(r.files) for r in runs] == [["svc/a.py"], ["pkg/b.py"]]


def test_the_second_entry_is_checked_too_a_link_out_of_the_checkout_is_refused(tmp_path):
    co = checkout(tmp_path)
    (tmp_path / "outside.json").write_text(json.dumps(REP))
    (co["repo1"] / "link.json").symlink_to(tmp_path / "outside.json")
    with pytest.raises(pipeline.RefreshError, match=r"coverage \(repo1\): 'link.json' is outside the checkout"):
        pipeline.read_coverage(manifest((Coverage(".cov/c.json", ".cov/s.json"), Coverage("link.json", ".cov/s.json"))), co)


def test_the_second_entrys_refused_input_names_the_importers_code(tmp_path):
    co = checkout(tmp_path)
    bad = second_entry(co, side={**SIDE, "measuredRoots": ["nowhere"]})
    with pytest.raises(pipeline.RefreshError, match=r"coverage \(repo1\): coverage-sidecar-invalid"):
        pipeline.read_coverage(manifest((Coverage(".cov/c.json", ".cov/s.json"), bad)), co)


def test_assemble_passes_both_runs_of_a_two_entry_repository_to_build_rows(tmp_path, monkeypatch):
    co = checkout(tmp_path)
    other = {"meta": {"show_contexts": True}, "files": {"pkg/b.py": {"contexts": {"1": ["t/test_b.py::test_y|run"]}}}}
    second = second_entry(co, side={**SIDE, "measuredRoots": ["pkg"]}, report=other)
    seen = _assemble(tmp_path, monkeypatch, manifest((Coverage(".cov/c.json", ".cov/s.json"), second)), co)
    assert len(seen["coverage"]) == 2


@pytest.mark.parametrize("which", ["report", "sidecar"])
@pytest.mark.parametrize("position", [0, 1])
def test_each_file_of_each_entry_is_escape_checked(tmp_path, which, position):
    co = checkout(tmp_path)
    (tmp_path / "outside.json").write_text(json.dumps(REP if which == "report" else SIDE))
    (co["repo1"] / "link.json").symlink_to(tmp_path / "outside.json")
    good = Coverage(".cov/c.json", ".cov/s.json")
    bad = Coverage("link.json", ".cov/s.json") if which == "report" else Coverage(".cov/c.json", "link.json")
    entries = (bad, good) if position == 0 else (good, bad)
    with pytest.raises(pipeline.RefreshError, match="'link.json' is outside the checkout"):
        pipeline.read_coverage(manifest(entries), co)



# ---------------------------------------------------------------------------------------------- T4: E1 through build_preview, and the refusal before any build
# docs/plans/connected-code-graph-p3-test-map-rework.md §2.4. A coverage file lives in the LIVE checkout; a patch preview's head side is a bare scratch
# repository, so the input is checked (and read) at the live path, before the scratch repository exists.

from test_overlay_preview import ExpStore, Spy, kw as preview_kw, raw_diff, two_commits  # noqa: E402
from test_refresh import SYSTEM, World  # noqa: E402

from ccg import overlay  # noqa: E402

COV_REPO = "r2"


@pytest.fixture
def cov_world(tmp_path):
    """Three repositories; ``r2`` names a coverage entry whose two files sit untracked in its live checkout (as a coverage run leaves them)."""
    w = World(tmp_path, repos=("r1", "r2", "r3"))
    text = w.manifest.read_text().replace("{repoId: r2, path: r2, policy: {egress: local-only}}",
                                          "{repoId: r2, path: r2, policy: {egress: local-only}, coverage: {report: .cov/c.json, sidecar: .cov/s.json}}")
    assert "coverage:" in text
    w.manifest.write_text(text)
    cov = w.repo(COV_REPO) / ".cov"
    cov.mkdir()
    (cov / "c.json").write_text(json.dumps(REP))
    (cov / "s.json").write_text(json.dumps({**SIDE, "repoId": COV_REPO}))
    return w


def patch_preview(w, spy=None, **extra):
    c0, c1, c2 = two_commits(w, live=False)
    return overlay.build_preview(SYSTEM, overlay.Change(COV_REPO, c1, patch=raw_diff(w.repo(COV_REPO), c1, c2)), build=spy or Spy(), **{**preview_kw(w), **extra})


def test_E1_a_patch_preview_of_a_coverage_configured_manifest_builds_when_its_files_are_in_the_live_checkout(cov_world):
    """E1 (patch case): before T4 this raised ``RefreshError 'coverage (r2): coverage-sidecar-unreadable'``, because the head side's coverage was read from the bare scratch
    repository. The ``head=`` case is the named control (it built before T4 too)."""
    c0, c1, c2 = two_commits(cov_world, live=False)
    control = overlay.build_preview(SYSTEM, overlay.Change(COV_REPO, c1, head=c2), build=Spy(), **preview_kw(cov_world))
    assert control.overlay_id
    patched = overlay.build_preview(SYSTEM, overlay.Change(COV_REPO, c1, patch=raw_diff(cov_world.repo(COV_REPO), c1, c2)), build=Spy(), **preview_kw(cov_world))
    assert patched.overlay_id == control.overlay_id


def test_a_patched_repositorys_head_run_is_stale_while_the_base_run_of_the_same_file_is_merged(cov_world):
    c0, c1, c2 = two_commits(cov_world, live=False)
    (cov_world.repo(COV_REPO) / ".cov" / "s.json").write_text(json.dumps({**SIDE, "repoId": COV_REPO, "commit": c1}))     # measured at the base
    res = overlay.build_preview(SYSTEM, overlay.Change(COV_REPO, c1, patch=raw_diff(cov_world.repo(COV_REPO), c1, c2)), build=Spy(), **preview_kw(cov_world))
    assert [r["status"] for r in res.base.rows.nodes["CoverageRun"]] == ["merged"]
    assert [r["status"] for r in res.head.rows.nodes["CoverageRun"]] == ["stale"]


@pytest.mark.parametrize("gone", [".cov/c.json", ".cov/s.json"])
def test_a_missing_coverage_file_refuses_a_patch_preview_before_a_scratch_repository_or_a_build(cov_world, monkeypatch, gone):
    (cov_world.repo(COV_REPO) / gone).unlink()
    scratch = []
    monkeypatch.setattr(overlay, "scratch_commit", lambda *a, **k: scratch.append(a) or pytest.fail("scratch_commit ran"))
    spy, store = Spy(), ExpStore()
    with pytest.raises(pipeline.CoverageInputError, match=rf"\(r2\).*{gone.replace('.', r'[.]')}"):
        patch_preview(cov_world, spy, store=store)
    assert scratch == [] and spy.seen == [] and store.calls == []
    assert not (cov_world.work / "previews").exists() or list((cov_world.work / "previews").iterdir()) == []      # no scratch area, no build area


def test_a_missing_coverage_file_refuses_a_head_preview_too(cov_world):
    c0, c1, c2 = two_commits(cov_world, live=False)
    (cov_world.repo(COV_REPO) / ".cov" / "c.json").unlink()
    spy = Spy()
    with pytest.raises(pipeline.CoverageInputError, match=r"\(r2\)"):
        overlay.build_preview(SYSTEM, overlay.Change(COV_REPO, c1, head=c2), build=spy, **preview_kw(cov_world))
    assert spy.seen == []


def test_a_malformed_change_is_still_refused_as_a_preview_error_first(cov_world):
    (cov_world.repo(COV_REPO) / ".cov" / "c.json").unlink()
    with pytest.raises(overlay.PreviewError):
        overlay.build_preview(SYSTEM, overlay.Change("nowhere", "HEAD", head="HEAD"), build=Spy(), **preview_kw(cov_world))


def test_a_coverage_input_error_is_a_refresh_error_naming_repository_and_path(tmp_path):
    with pytest.raises(pipeline.RefreshError) as ex:
        pipeline.check_coverage_files(manifest((Coverage(".cov/none.json", ".cov/s.json"),)), checkout(tmp_path))
    assert isinstance(ex.value, pipeline.CoverageInputError) and "repo1" in str(ex.value) and ".cov/none.json" in str(ex.value)


def test_check_coverage_files_accepts_files_that_are_there(tmp_path):
    pipeline.check_coverage_files(manifest((Coverage(".cov/c.json", ".cov/s.json"),)), checkout(tmp_path))
    pipeline.check_coverage_files(manifest(()), {})                                    # no coverage key: nothing to check, no checkout needed


@pytest.mark.parametrize("which", ["report", "sidecar"])
@pytest.mark.parametrize("position", [0, 1])
def test_check_coverage_files_checks_each_file_of_each_entry_for_presence(tmp_path, which, position):
    co = checkout(tmp_path)
    good = Coverage(".cov/c.json", ".cov/s.json")
    bad = Coverage("none.json", ".cov/s.json") if which == "report" else Coverage(".cov/c.json", "none.json")
    with pytest.raises(pipeline.CoverageInputError, match="'none.json'"):
        pipeline.check_coverage_files(manifest((bad, good) if position == 0 else (good, bad)), co)


def test_check_coverage_files_refuses_a_directory(tmp_path):
    co = checkout(tmp_path)
    (co["repo1"] / ".cov" / "dir.json").mkdir()
    with pytest.raises(pipeline.CoverageInputError, match="'.cov/dir.json'"):
        pipeline.check_coverage_files(manifest((Coverage(".cov/dir.json", ".cov/s.json"),)), co)


@pytest.mark.parametrize("which", ["report", "sidecar"])
@pytest.mark.parametrize("position", [0, 1])
def test_check_coverage_files_refuses_a_link_out_of_the_checkout_through_the_one_helper(tmp_path, which, position):
    co = checkout(tmp_path)
    (tmp_path / "outside.json").write_text(json.dumps(REP if which == "report" else SIDE))
    (co["repo1"] / "link.json").symlink_to(tmp_path / "outside.json")
    good = Coverage(".cov/c.json", ".cov/s.json")
    bad = Coverage("link.json", ".cov/s.json") if which == "report" else Coverage(".cov/c.json", "link.json")
    with pytest.raises(pipeline.CoverageInputError, match="'link.json' is outside the checkout"):
        pipeline.check_coverage_files(manifest((bad, good) if position == 0 else (good, bad)), co)


def test_check_coverage_files_checks_the_checkout_it_is_given_not_another(tmp_path):
    """A wrong root is a silent plumbing error: the files exist under ``co`` but not under ``elsewhere``."""
    co = checkout(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    mf = manifest((Coverage(".cov/c.json", ".cov/s.json"),))
    pipeline.check_coverage_files(mf, co)
    with pytest.raises(pipeline.CoverageInputError, match=r"\(repo1\)"):
        pipeline.check_coverage_files(mf, {"repo1": elsewhere})


def test_check_coverage_files_refuses_a_sidecar_that_does_not_parse(tmp_path):
    co = checkout(tmp_path)
    (co["repo1"] / ".cov" / "s.json").write_text("{not json")
    with pytest.raises(pipeline.CoverageInputError, match=r"\(repo1\).*coverage-sidecar-invalid"):
        pipeline.check_coverage_files(manifest((Coverage(".cov/c.json", ".cov/s.json"),)), co)


def test_assemble_reads_coverage_from_coverage_roots_not_from_the_build_checkouts(tmp_path, monkeypatch):
    live = checkout(tmp_path)                                                           # holds the files
    scratch = {"repo1": tmp_path / "bare"}                                              # holds none (a scratch repository)
    scratch["repo1"].mkdir()
    mf = manifest((Coverage(".cov/c.json", ".cov/s.json"),))
    seen = _assemble(tmp_path, monkeypatch, mf, scratch, coverage_roots=live)
    assert [r.commit for r in seen["coverage"]] == [COMMIT]
    with pytest.raises(pipeline.RefreshError, match="coverage-sidecar-unreadable"):
        _assemble(tmp_path, monkeypatch, mf, live, coverage_roots=scratch)


def test_a_refresh_with_a_missing_coverage_file_stops_before_the_sweep(cov_world, monkeypatch):
    from ccg import refresh as RF
    from test_refresh import make_target
    (cov_world.repo(COV_REPO) / ".cov" / "s.json").unlink()
    swept = []
    monkeypatch.setattr(RF.atrest, "sweep_stale_tmp", lambda *a, **k: swept.append(a) or [])
    target, _ = make_target()
    with pytest.raises(pipeline.CoverageInputError, match=r"\(r2\).*s[.]json"):
        RF.refresh(SYSTEM, **cov_world.kw(target))
    assert swept == [] and not target.store.calls


def test_the_client_surfaces_a_coverage_input_error_as_preview_failed_with_its_message(tmp_path):
    from test_preview_lifecycle import make
    from clients.common import PreviewFailed
    c, store, _ = make(tmp_path)

    def refuse(*a, **k):
        raise pipeline.CoverageInputError("coverage (r2): '.cov/c.json' is not a file in the checkout")
    c._preview_builder = refuse
    with pytest.raises(PreviewFailed, match=r"coverage \(r2\): '.cov/c.json' is not a file"):
        c.preview_create({"repo": "r2", "base": "b0", "head": "h"})


def test_a_plain_refresh_error_stays_value_free_at_the_client(tmp_path):
    from test_preview_lifecycle import make
    from clients.common import PreviewFailed
    c, store, _ = make(tmp_path)

    def boom(*a, **k):
        raise pipeline.RefreshError("a path: /secret/place")
    c._preview_builder = boom
    with pytest.raises(PreviewFailed) as ex:
        c.preview_create({"repo": "r2", "base": "b0", "head": "h"})
    assert "/secret/place" not in str(ex.value)


# ---------------------------------------------------------------------------------------------- R3: the refusals the build would hit come before the build

def test_check_coverage_files_refuses_a_report_that_is_not_json(tmp_path):
    co = checkout(tmp_path)
    (co["repo1"] / ".cov" / "c.json").write_text("{not json")
    with pytest.raises(pipeline.CoverageInputError, match=r"\(repo1\).*coverage-report-invalid"):
        pipeline.check_coverage_files(manifest((Coverage(".cov/c.json", ".cov/s.json"),)), co)


def test_check_coverage_files_refuses_a_measured_root_with_no_report_file_under_it(tmp_path):
    co = checkout(tmp_path, side={**SIDE, "measuredRoots": ["svc", "nowhere"]})
    with pytest.raises(pipeline.CoverageInputError, match=r"\(repo1\).*coverage-sidecar-invalid.*measuredRoots"):
        pipeline.check_coverage_files(manifest((Coverage(".cov/c.json", ".cov/s.json"),)), co)


@pytest.mark.parametrize("bad", ["report", "root"])
def test_a_patch_preview_with_an_unreadable_coverage_pair_is_refused_before_the_scratch_repository_or_a_build(cov_world, monkeypatch, bad):
    cov = cov_world.repo(COV_REPO) / ".cov"
    if bad == "report":
        (cov / "c.json").write_text("{not json")
    else:
        (cov / "s.json").write_text(json.dumps({**SIDE, "repoId": COV_REPO, "measuredRoots": ["svc", "nowhere"]}))
    monkeypatch.setattr(overlay, "scratch_commit", lambda *a, **k: pytest.fail("scratch_commit ran"))
    spy, store = Spy(), ExpStore()
    with pytest.raises(pipeline.CoverageInputError, match=r"\(r2\)"):
        patch_preview(cov_world, spy, store=store)
    assert spy.seen == [] and store.calls == []
