"""The preview build under the AC-8 witness (C-1001 P3, ``sandbox/ac8/build_witness.py --preview``).

``preview_witness`` runs ``ccg.overlay.build_preview`` (what ``Client.preview_create`` calls) over a change staged in the harness's scratch repositories, with a recording store, and
reports what the assertions (``assertions.pre_i``) judge: that the build handed units to ``ccg.build.build_units``, which units changed, the interval, and whether real credentials were
forbidden. Real git repositories and real host-unit builds in ``tmp_path`` (``test_overlay_preview.World``); the sandboxed Joern build is the harness run's. No Docker, no store."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest
from ac8_helpers import AC8
from test_overlay_preview import SYSTEM, Spy, World, REPOS  # noqa: F401
from test_refresh import git

from ccg import build as B
from ccg import overlay

sys.path.insert(0, str(AC8))
import build_witness as BW  # noqa: E402
import window as W  # noqa: E402


@pytest.fixture
def world(tmp_path):
    return World(tmp_path, repos=REPOS)


def run(world, **kw):
    base, head = BW.stage_change(world.repo("r2"))
    return BW.preview_witness(world.manifest, world.root, world.work.parent / "pw", world.keys, world.audit, overlay.Change("r2", base, head=head), **kw)


# ---------------------------------------------------------------------------------------------- the change


def test_stage_change_commits_a_second_commit_that_edits_one_tracked_source_file(world):
    repo = world.repo("r2")
    c0 = git(repo, "rev-parse", "HEAD")
    base, head = BW.stage_change(repo)
    assert base == c0 and head == git(repo, "rev-parse", "HEAD") and head != base
    changed = git(repo, "diff", "--name-only", base, head).split()
    assert len(changed) == 1 and changed[0].endswith((".py", ".sh"))
    assert git(repo, "diff", "--numstat", base, head).split()[:2] == ["1", "0"]


def test_stage_change_is_deterministic_in_what_it_writes(world, tmp_path):
    (tmp_path / "o").mkdir()
    other = World(tmp_path / "o", repos=REPOS)
    a, b = BW.stage_change(world.repo("r2")), BW.stage_change(other.repo("r2"))
    assert git(world.repo("r2"), "diff", a[0], a[1]) == git(other.repo("r2"), "diff", b[0], b[1])


def test_stage_change_prefers_a_source_file_a_unit_builds_from_over_the_first_tracked_file(tmp_path):
    repo = tmp_path / "r"
    repo.mkdir()
    (repo / "a.md").write_text("# notes\n")
    (repo / "z.py").write_text("x = 1\n")
    BW.git(repo, "init", "-q", "-b", "main")
    BW.git(repo, "add", "-A")
    BW.git(repo, "commit", "-q", "-m", "x")
    base, head = BW.stage_change(repo)
    assert git(repo, "diff", "--name-only", base, head).split() == ["z.py"]


def test_stage_change_refuses_a_repository_with_nothing_tracked(tmp_path):
    repo = tmp_path / "empty"
    repo.mkdir()
    BW.git(repo, "init", "-q", "-b", "main")
    BW.git(repo, "commit", "-q", "--allow-empty", "-m", "x")
    with pytest.raises(ValueError, match="no tracked file"):
        BW.stage_change(repo)


# ---------------------------------------------------------------------------------------------- the witnessed build


def test_the_preview_build_reaches_build_units_and_the_witness_names_the_units_it_handed_over(world):
    spy = Spy()
    doc = run(world, build=spy)
    assert doc["ok"] is True and doc["error"] is None
    entered = {u for batch in doc["enteredBuildUnits"] for u in batch}
    assert entered and set(spy.ids()) <= entered                        # every unit the (stub) per-unit build saw was handed to build_units first
    assert len(doc["enteredBuildUnits"]) == 2                           # one call per side: the base, then the head
    assert len(doc["overlay"]) == 32 and doc["changed"]                  # the change touched a unit


def test_the_witness_reports_both_overlay_keys_the_preview_loaded(world):
    doc = run(world, build=Spy())
    assert doc["loaded"] == sorted(f"ccg_{SYSTEM}__ov_{doc['overlay']}{suffix}" for suffix in ("", "-base"))


def test_the_interval_is_rfc3339_in_milliseconds_and_ordered(world):
    doc = run(world, build=Spy())
    t0, t1 = W.parse_ts(doc["start"]), W.parse_ts(doc["end"])
    assert t0 is not None and t1 is not None and t0 <= t1
    assert doc["start"].endswith("Z") and len(doc["start"].split(".")[1]) == 4


def test_credentials_forbidden_is_read_from_the_environment_not_assumed(world, monkeypatch):
    monkeypatch.setenv("CCG_FORBID_REAL_CREDENTIALS", "1")
    assert run(world, build=Spy())["credentialsForbidden"] is True
    monkeypatch.delenv("CCG_FORBID_REAL_CREDENTIALS")
    assert run(world, build=Spy())["credentialsForbidden"] is False


def test_a_failing_preview_build_is_reported_not_raised_and_keeps_what_was_entered(world):
    def boom(unit, repo, commit, system, ctx):
        raise RuntimeError("the build failed")

    doc = run(world, build=boom)
    assert doc["ok"] is False and doc["error"] and doc["enteredBuildUnits"]


def test_the_witness_builds_through_the_same_function_the_refresh_witness_runs(world):
    """The recorder delegates to ``ccg.build.build_units`` itself: its outcome is what that function returns, so a unit it built shows in the stub build's calls."""
    spy = Spy()
    run(world, build=spy)
    assert spy.seen and BW.build_units is B.build_units


def test_the_preview_work_root_is_private_and_named_as_the_atrest_rule_wants(world):
    run(world, build=Spy())
    pw = world.work.parent / "pw"
    assert [p.name for p in pw.iterdir()] == [".ccg-work"] and (pw / ".ccg-work").stat().st_mode & 0o777 == 0o700


# ---------------------------------------------------------------------------------------------- the command


def _witness_cmd(*args):
    return [sys.executable, "-I", str(AC8 / "build_witness.py"), *args]


def test_preview_is_an_option_of_the_witness_command_and_documented():
    cp = subprocess.run(_witness_cmd("--help"), capture_output=True, text=True)
    assert cp.returncode == 0 and "--preview" in cp.stdout


def test_main_prints_one_json_line_and_exits_by_both_stages(monkeypatch, capsys, tmp_path):
    ok = {"units": 2, "ok": 2, "failed": []}
    prev = {"ok": True, "error": None, "overlay": "a" * 32}
    args = ["--manifest", str(tmp_path / "m.yaml"), "--repos-src", str(tmp_path), "--work", str(tmp_path / "w")]
    monkeypatch.setattr(BW, "refresh_stage", lambda *a, **k: dict(ok))
    monkeypatch.setattr(BW, "preview_stage", lambda *a, **k: dict(prev))
    assert BW.main(args) == 0 and json.loads(capsys.readouterr().out.splitlines()[-1]) == ok            # no --preview: no preview member, the preview stage is not run
    assert BW.main([*args, "--preview"]) == 0 and json.loads(capsys.readouterr().out.splitlines()[-1]) == {**ok, "preview": prev}
    monkeypatch.setattr(BW, "preview_stage", lambda *a, **k: {**prev, "ok": False, "error": "boom"})
    assert BW.main([*args, "--preview"]) == 1 and json.loads(capsys.readouterr().out.splitlines()[-1])["preview"]["ok"] is False
    monkeypatch.setattr(BW, "preview_stage", lambda *a, **k: dict(prev))
    monkeypatch.setattr(BW, "refresh_stage", lambda *a, **k: {"units": 2, "ok": 1, "failed": [{"unit": "u", "reason": "x"}]})
    assert BW.main([*args, "--preview"]) == 1                                                            # a failed refresh-stage unit fails the run even when the preview built
    monkeypatch.setattr(BW, "refresh_stage", lambda *a, **k: {"units": 0, "ok": 0, "failed": []})
    assert BW.main(args) == 1                                                                            # nothing built is not a pass
