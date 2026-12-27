"""``ccg.projects``: which system a directory belongs to (GAL-F0080 U3, ``docs/plans/dev-environment-switch.md`` §3.6; AC-8, AC-11).

    cd cpg && .venv/bin/python -m pytest tests/test_projects.py
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from project_helpers import ALPHA, BETA, install, two_systems
from test_manifest import good, write

from ccg import projects
from ccg.projects import ProjectsError
from clients import common

CPG = Path(projects.__file__).resolve().parent.parent


@pytest.fixture
def world(tmp_path, monkeypatch):
    return install(monkeypatch, two_systems(tmp_path))


def name_for(directory):
    found = projects.find(directory)
    return found.system if found else None


# ------------------------------------------------------------------------------------------------ the lookup

def test_each_root_answers_its_own_system_and_a_third_folder_none(world):
    assert name_for(world.first_dir) == ALPHA
    assert name_for(world.second_dir) == BETA
    assert name_for(world.neither) is None


def test_the_found_system_carries_its_own_manifest_and_root(world):
    found = projects.find(world.second_dir)
    assert (found.manifest, found.root) == world.second


def test_a_subdirectory_belongs_to_the_project_it_is_in(world):
    assert name_for(world.first_dir / "src" / "deep") == ALPHA
    assert name_for(world.second_dir / "src" / "deep") == BETA


def test_a_folder_beside_the_systems_repositories_but_inside_its_root_is_no_project_of_it(world):
    """The second system's root holds one repository, ``app``; a neighbour ccg does not read has no graph."""
    neighbour = world.second[1] / "other"
    neighbour.mkdir()
    assert name_for(neighbour) is None and name_for(world.second[1]) is None


def test_a_sibling_whose_name_starts_with_the_roots_name_is_not_inside_it(world):
    """This repository's own worktree case: ``graphmind-ai-lab-dev-env`` beside ``graphmind-ai-lab``."""
    sibling = Path(f"{world.first_dir}-dev-env")
    sibling.mkdir()
    assert name_for(sibling) is None


def test_a_symlinked_path_is_judged_by_where_it_leads(world, tmp_path):
    inward, outward = tmp_path / "link-in", world.first_dir / "link-out"
    inward.symlink_to(world.second_dir / "src")
    outward.symlink_to(world.neither)
    assert name_for(inward) == BETA and name_for(inward / "deep") == BETA
    assert name_for(outward) is None


def test_a_root_reached_through_a_symlink_still_owns_its_real_folder(world, tmp_path, monkeypatch):
    alias = tmp_path / "alias-root"
    alias.symlink_to(world.first_dir)
    monkeypatch.setattr(projects, "sources", lambda env=None: ((world.first[0], alias),))
    assert name_for(world.first_dir / "src") == ALPHA and name_for(alias) == ALPHA


def test_dot_dot_is_resolved_before_the_folder_is_judged(world):
    assert name_for(f"{world.first_dir}/../neither") is None


@pytest.mark.parametrize("order", [1, -1])
def test_a_system_nested_in_another_wins_for_its_own_folder(world, tmp_path, monkeypatch, order):
    doc = good()
    doc["system"] = "inner"
    (tmp_path / "m3").mkdir()
    inner = (write(tmp_path / "m3", doc), world.first_dir / "src")
    monkeypatch.setattr(projects, "sources", lambda env=None: (world.first, inner)[::order])
    assert name_for(world.first_dir / "src" / "deep") == "inner" and name_for(world.first_dir) == ALPHA


@pytest.mark.parametrize("bad", ["", "  ", None, 7, "a\0b"])
def test_a_value_that_is_no_path_is_an_error_never_the_current_directory(world, monkeypatch, bad):
    monkeypatch.chdir(world.first_dir)
    with pytest.raises(ProjectsError):
        projects.find(bad)


def test_two_systems_of_one_name_or_of_one_folder_are_refused_not_picked_from(world, tmp_path, monkeypatch):
    monkeypatch.setattr(projects, "sources", lambda env=None: (world.first, (world.first[0], world.neither)))
    with pytest.raises(ProjectsError, match=ALPHA):
        projects.known()
    monkeypatch.setattr(projects, "sources", lambda env=None: (world.first, (world.second[0], world.first_dir.parent)))
    (world.first_dir.parent / "app").symlink_to(world.first_dir)
    with pytest.raises(ProjectsError, match="more than one"):
        projects.find(world.first_dir)


def test_an_unusable_manifest_is_an_error_never_no_project(tmp_path, monkeypatch):
    broken = tmp_path / "system.yaml"
    for text in (None, "system: [", "schemaVersion: 1\n"):
        if text is not None:
            broken.write_text(text)
        monkeypatch.setattr(projects, "sources", lambda env=None: ((broken, tmp_path),))
        with pytest.raises(ProjectsError, match="system.yaml"):
            projects.find(tmp_path)


# ------------------------------------------------------------------------------------------------ today's one system

def test_today_the_one_known_system_is_this_repository_from_the_default_manifest():
    (only,) = projects.known({})
    assert (only.system, only.manifest, only.root) == ("graphmind-ai-lab", CPG / "ccg" / "system.yaml", CPG.parent)
    assert projects.find(CPG, {}).system == "graphmind-ai-lab"


def test_the_manifest_and_root_are_the_ones_the_clients_use(tmp_path, world):
    """One rule in two modules (``clients`` imports ``ccg``, never the reverse): unset, set, and set but empty."""
    for env in ({}, {"CCG_MANIFEST": str(world.second[0])}, {"CCG_REPO_ROOT": str(world.second[1])}):
        assert projects.default_sources(env) == ((common.manifest_path(env), common.repo_root_path(env)),)
    for env in ({"CCG_MANIFEST": ""}, {"CCG_REPO_ROOT": " "}, {"CCG_REPO_ROOT": str(tmp_path / "nope")}):
        with pytest.raises(common.BadRequest):
            common.manifest_path(env), common.repo_root_path(env)
        with pytest.raises(ProjectsError):
            projects.default_sources(env)


# ------------------------------------------------------------------------------------------------ the command

def run(capsys, *argv):
    code = projects.main(list(argv))
    out, err = capsys.readouterr()
    return code, out, err


def line(system, source):
    return f"system={system}\tmanifest={source[0]}\troot={source[1]}\n"


def test_for_prints_the_one_line_of_the_system_and_exits_0(world, capsys):
    assert run(capsys, "--for", str(world.second_dir / "src")) == (0, line(BETA, world.second), "")
    assert run(capsys, "--for", str(world.first_dir)) == (0, line(ALPHA, world.first), "")


def test_for_a_folder_of_no_system_prints_none_and_exits_3(world, capsys):
    assert run(capsys, "--for", str(world.neither)) == (3, "none\n", "")


def test_all_prints_one_line_per_known_system(world, capsys):
    assert run(capsys, "--all") == (0, line(ALPHA, world.first) + line(BETA, world.second), "")


def test_an_error_exits_1_with_nothing_on_stdout(world, capsys, monkeypatch):
    code, out, err = run(capsys, "--for", "")
    assert code == 1 and out == "" and err.startswith("ccg.projects: ")
    monkeypatch.setattr(projects, "sources", lambda env=None: ((world.neither / "none.yaml", world.neither),))
    code, out, err = run(capsys, "--all")
    assert code == 1 and out == "" and "none.yaml" in err


@pytest.mark.parametrize("argv", [[], ["--all", "--for", "/x"], ["--for"], ["/x"]])
def test_a_wrong_command_line_exits_2(argv, capsys):
    with pytest.raises(SystemExit) as e:
        projects.main(argv)
    assert e.value.code == 2


def test_a_path_the_line_format_cannot_carry_is_refused(world, tmp_path, monkeypatch):
    odd = tmp_path / "two\nlines"
    odd.mkdir()
    monkeypatch.setattr(projects, "sources", lambda env=None: ((world.first[0], odd),))
    with pytest.raises(ProjectsError, match="control character"):
        projects.known()


def test_the_documented_call_works_from_a_foreign_project_and_runs_nothing_of_it(tmp_path):
    """As ``dev-env`` and the hook call it: ``python -I -m ccg.projects`` with that project as working directory. The planted modules would run with a plain ``-m``."""
    for planted in ("yaml.py", "ccg.py", "json.py"):
        (tmp_path / planted).write_text(f"open({str(tmp_path / 'ran')!r}, 'w').write('x')\n")
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path)}
    r = subprocess.run([sys.executable, "-I", "-m", "ccg.projects", "--for", "."], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    assert (r.returncode, r.stdout, r.stderr) == (3, "none\n", "")
    r = subprocess.run([sys.executable, "-I", "-m", "ccg.projects", "--for", str(CPG)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    assert (r.returncode, r.stdout) == (0, line("graphmind-ai-lab", (CPG / "ccg" / "system.yaml", CPG.parent)))
    assert not (tmp_path / "ran").exists()
