"""The check of the broker's own code against the last commit (docs/plans/simple-hosted-key.md §3.6), on small repositories of its own. What a real broker
does with it is in ``test_broker_entry_code.py``."""
from __future__ import annotations

import importlib.util
import marshal
import os
import py_compile
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

from ccg.broker import codecheck

ROOT = Path(__file__).resolve().parents[2]
BROKER = "cpg/ccg/broker"
#: the list of §3.6, written by hand; the folder's own files are found by looking
OTHERS = ["cpg/ccg/__init__.py", "cpg/ccg/gitsafe.py", "cpg/ccg/globs.py", "cpg/ccg/manifest.py", "cpg/ccg/sysname.py",
          "cpg/ccg/schemas/egress-v1.schema.json", "cpg/ccg/schemas/system-manifest-v1.schema.json", "cpg/infra/ccg-broker.sh"]
RESTART = "run `cpg/infra/ccg-broker.sh restart`; an agent may do this."


def git(repo, *args):
    env = {"PATH": "/usr/bin:/bin", "HOME": str(repo), "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-C", str(repo), *args], env=env, check=True, capture_output=True)


def commit(repo):
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "x")


@pytest.fixture(params=["sha1", "sha256"])
def repo(tmp_path, request):
    folder = tmp_path / "r"
    for name in [*OTHERS, f"{BROKER}/__init__.py", f"{BROKER}/server.py", f"{BROKER}/sub/deep.py", f"{BROKER}/notes.txt", "cpg/ccg/front/a.py",
                 "cpg/tests/t.py", "docs/a.md", "cpg/ccg/schemas/answer-v1.schema.json"]:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(f"# {name}\n")
    git(folder.parent, "init", "-q", f"--object-format={request.param}", str(folder))
    commit(folder)
    return folder


def test_committed_code_is_not_changed_and_gives_no_cause(repo):
    assert codecheck.changed_files(repo) == [] and codecheck.pause_cause(repo) is None


@pytest.mark.parametrize("name", [*OTHERS, f"{BROKER}/server.py", f"{BROKER}/sub/deep.py"])
def test_a_changed_or_a_deleted_file_of_the_list_counts_until_it_is_committed(repo, name):
    path = repo / name
    path.write_text(path.read_text() + "#\n")
    assert codecheck.changed_files(repo) == [name]
    git(repo, "add", "-A")
    assert codecheck.changed_files(repo) == [name]  # staged is not committed
    git(repo, "commit", "-q", "-m", "x")
    assert codecheck.changed_files(repo) == []
    path.unlink()
    assert codecheck.changed_files(repo) == [name]


def test_a_new_file_in_the_folder_counts_also_in_a_subfolder_and_when_git_ignores_it(repo):
    (repo / ".gitignore").write_text("ignored.py\n")
    commit(repo)
    (repo / BROKER / "new").mkdir()
    for name in ("ignored.py", "zero.py", "new/x.py"):
        (repo / BROKER / name).touch()
    assert codecheck.changed_files(repo) == [f"{BROKER}/{n}" for n in ("ignored.py", "new/x.py", "zero.py")]


def test_a_file_moved_out_of_the_folder_and_a_file_replaced_by_a_link_or_a_folder_count(repo):
    server = repo / BROKER / "server.py"
    shutil.move(server, repo / "server.py")
    assert codecheck.changed_files(repo) == [f"{BROKER}/server.py"]
    server.symlink_to(repo / "server.py")
    assert codecheck.changed_files(repo) == [f"{BROKER}/server.py"]
    commit(repo)
    assert codecheck.changed_files(repo) == [f"{BROKER}/server.py"]  # a committed link is no code of the commit either
    server.unlink()
    server.write_text(str(repo / "server.py"))
    assert codecheck.changed_files(repo) == [f"{BROKER}/server.py"]  # nor a file with the text of that link
    server.unlink()
    server.mkdir()
    assert codecheck.changed_files(repo) == [f"{BROKER}/server.py"]
    server.rmdir()
    os.mkfifo(server)
    assert codecheck.changed_files(repo) == [f"{BROKER}/server.py"]  # and it is not waited for


@pytest.mark.parametrize("name", ["cpg/ccg/front/a.py", "cpg/ccg/front/new.py", "cpg/tests/t.py", "docs/a.md", f"{BROKER}/notes.txt",
                                  "cpg/ccg/schemas/answer-v1.schema.json", "cpg/ccg/new.py"])
def test_everything_else_does_not_count(repo, name):
    (repo / name).write_text("other\n")
    assert codecheck.changed_files(repo) == []


def test_the_last_commit_counts_and_not_the_index_nor_a_setting_that_hides_a_change(repo):
    name = f"{BROKER}/server.py"
    git(repo, "update-index", "--assume-unchanged", name)
    git(repo, "config", "core.autocrlf", "input")
    (repo / ".gitattributes").write_text("*.py text eol=lf\n")
    (repo / name).write_bytes((repo / name).read_bytes().replace(b"\n", b"\r\n"))
    assert codecheck.changed_files(repo) == [name]


def test_the_cause_for_uncommitted_changes_is_the_plans_text_and_the_log_names_the_files(repo):
    (repo / BROKER / "server.py").write_text("x")
    (repo / "cpg/ccg/globs.py").unlink()
    log = []
    assert codecheck.pause_cause(repo, log=log.append) == ("hosted use is paused: the broker's code has uncommitted changes. Commit them, then " + RESTART)
    assert log == [f"changed since the last commit: {BROKER}/server.py, cpg/ccg/globs.py"]


@pytest.mark.parametrize("break_it, word", [
    (lambda r: shutil.rmtree(r / ".git"), "not a git repository"),
    (lambda r: (r / ".git/HEAD").write_text("ref: refs/heads/none\n"), "HEAD"),
    (lambda r: (r / ".git/objects/info/alternates").write_text("/x\n"), "alternates"),
])
def test_when_git_cannot_answer_the_cause_says_so_and_what_git_said(repo, break_it, word):
    break_it(repo)
    cause = codecheck.pause_cause(repo)
    assert cause.startswith("hosted use is paused: git cannot say whether the broker's code has uncommitted changes (") and word in cause
    assert cause.endswith("Once it can, " + RESTART) and len(cause) <= 300 and cause.isprintable()


def test_a_missing_git_and_a_slow_git_are_causes_too(repo, monkeypatch):
    monkeypatch.setattr(codecheck.gitsafe, "git", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError(2, "No such file or directory", "git")))
    assert "git cannot say" in codecheck.pause_cause(repo) and "No such file" in codecheck.pause_cause(repo)
    seen = []

    def slow(*args, timeout, **kw):
        seen.append(timeout)
        raise codecheck.gitsafe.GitTimeout("git ls-tree timed out\nafter a while " + "x" * 500)

    monkeypatch.setattr(codecheck.gitsafe, "git", slow)
    cause = codecheck.pause_cause(repo, timeout=3)
    assert "timed out after a while" in cause and len(cause) <= 300 and seen == [3]


def test_a_loaded_file_outside_the_list_pauses_too(repo):
    listed = [str(repo / n) for n in (f"{BROKER}/server.py", "cpg/ccg/globs.py")]
    assert codecheck.pause_cause(repo, loaded=listed) is None
    for extra in ("cpg/ccg/front/a.py", f"{BROKER}/addr.cpython-314-x86_64-linux-gnu.so"):
        cause = codecheck.pause_cause(repo, loaded=[*listed, str(repo / extra)])
        assert cause.startswith("hosted use is paused: the broker loaded ") and extra in cause and "codecheck.py" in cause and len(cause) <= 300
    assert "/elsewhere/ccg/globs.py" in codecheck.pause_cause(repo, loaded=["/elsewhere/ccg/globs.py"])


def ran(repo, *names):
    """What a process records: each file's own code."""
    return {str(repo / n): marshal.dumps(compile((repo / n).read_bytes(), "<another name>", "exec", dont_inherit=True)) for n in names}


def test_code_that_ran_is_compared_with_the_text_and_a_wrong_compiled_file_goes_away(repo):
    names = [f"{BROKER}/server.py", "cpg/ccg/globs.py"]
    for name in names:
        (repo / name).write_text("def f(x):\n    return x in {1, 2.0, 'a'}, -0.0, lambda: f\n")
    commit(repo)
    good, log = ran(repo, *names), []
    files = [str(repo / n) for n in names]
    assert codecheck.pause_cause(repo, loaded=files, ran=good, log=log.append) is None and not log
    caches = [Path(py_compile.compile(f)) for f in files]
    for other in ("def f(x):\n    return x in {1, 2.0, 'b'}, -0.0, lambda: f\n", "def f(x):\n    return x in {1, 2.0, 'a'}, 0.0, lambda: f\n", ""):
        bad = {**good, files[1]: marshal.dumps(compile(other, "x", "exec"))}
        assert codecheck.pause_cause(repo, loaded=files, ran=bad, log=log.append) == codecheck.CLEAN_AGAIN
        assert log.pop() == "the code that was loaded is not that of the last commit: cpg/ccg/globs.py" and not log
        assert caches[0].exists() and not caches[1].exists()  # or the next start would use it again
    # a module that was loaded and not recorded is not taken on trust
    assert codecheck.pause_cause(repo, loaded=files, ran={files[0]: good[files[0]]}) == codecheck.CLEAN_AGAIN
    # an uncommitted change is told as that
    (repo / names[1]).write_text("this is no Python (")
    assert codecheck.pause_cause(repo, loaded=files, ran=good) == codecheck.CHANGED


def test_a_compiled_file_that_cannot_be_removed_is_named(repo):
    """Else every start would pause, and nobody would know why."""
    file = repo / "cpg/ccg/globs.py"
    cache = Path(importlib.util.cache_from_source(str(file)))
    cache.mkdir(parents=True)
    log = []
    assert codecheck.pause_cause(repo, loaded=[str(file)], ran={}, log=log.append) == codecheck.CLEAN_AGAIN
    assert log[0].startswith(f"remove {cache} by hand (") and len(log) == 2


def test_a_module_of_the_repository_that_is_not_ccgs_counts_as_loaded_and_the_environments_do_not(tmp_path, monkeypatch):
    root = tmp_path / "r"
    monkeypatch.setattr(codecheck, "ROOT", root)
    for name in ("cpg/lib.py", "cpg/.venv/lib/x.py", "elsewhere/y.py", "cpg/.venvs.py"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).touch()
    (tmp_path / "out.py").symlink_to(root / "elsewhere/y.py")
    (tmp_path / "same").symlink_to(root)  # the environment, reached through a link
    monkeypatch.setitem(sys.modules, "zz_other_path", types.SimpleNamespace(__file__=str(tmp_path / "same/cpg/.venv/lib/x.py")))
    (tmp_path / "far.py").touch(), (root / "cpg/link.py").symlink_to(tmp_path / "far.py")
    monkeypatch.setitem(sys.modules, "zz_link_out", types.SimpleNamespace(__file__=str(root / "cpg/link.py")))
    here = {"a": "cpg/lib.py", "b": "cpg/.venv/lib/x.py", "c": "cpg/.venvs.py"}
    for name, file in here.items():
        monkeypatch.setitem(sys.modules, f"zz_{name}", types.SimpleNamespace(__file__=str(root / file)))
    monkeypatch.setitem(sys.modules, "zz_link", types.SimpleNamespace(__file__=str(tmp_path / "out.py")))
    monkeypatch.setitem(sys.modules, "zz_none", None)
    found = [f for f in codecheck.loaded_files() if "zz" not in f and str(tmp_path) in f]
    assert sorted(found) == sorted([str(root / "cpg/lib.py"), str(root / "cpg/.venvs.py"), str(tmp_path / "out.py"), str(root / "cpg/link.py")])


def test_the_modules_that_count_as_loaded_are_all_of_ccg():
    import ccg
    found = codecheck.loaded_files()
    assert ccg.__file__ in found and codecheck.__file__ in found and os.__file__ not in found


def test_the_production_root_and_list(monkeypatch):
    assert codecheck.ROOT == ROOT and sorted(codecheck.OTHERS) == sorted(OTHERS) and codecheck.FOLDER == BROKER
    assert all((ROOT / name).is_file() for name in OTHERS)
