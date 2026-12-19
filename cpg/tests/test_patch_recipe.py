"""``clients/ccg-patch.sh`` (P3 D4a): the patch of the operator's working state against HEAD, built in a temporary index.

Every repository is a ``tmp_path`` repository; the script is run as a subprocess and its output is fed to the real
``ccg.change.parse_diff`` and ``ccg.gitscratch.scratch_commit``.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

from ccg import change, gitscratch

SCRIPT = Path(os.environ.get("CCG_PATCH_SCRIPT") or Path(__file__).resolve().parent.parent / "clients" / "ccg-patch.sh")  # override: reproduce against a copy
GIT = shutil.which("git")
ENV = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
       "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null"}
for _k in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
    ENV.pop(_k, None)


def git(repo: Path, *args: str, stdin: bytes | None = None) -> str:
    return subprocess.run([GIT, "-C", str(repo), *args], input=stdin, env=ENV, check=True, capture_output=True).stdout.decode()


def run(repo: Path, out: Path, *, env=None, extra=()):
    return subprocess.run(["bash", str(SCRIPT), "--repo", str(repo), "--out", str(out), *extra], env=env or ENV, capture_output=True, text=True)


def make_repo(path: Path) -> Path:
    path.mkdir()
    git(path, "init", "-q", "-b", "main")
    (path / ".gitignore").write_text("*.log\n")
    (path / "a.txt").write_text("one\ntwo\n")
    (path / "b.txt").write_text("keep\n")
    git(path, "add", "-A")
    git(path, "commit", "-q", "-m", "init")
    return path


@pytest.fixture
def repo(tmp_path):
    return make_repo(tmp_path / "r")


@pytest.fixture
def dirty(repo):
    (repo / "a.txt").write_text("one\nTWO\nthree\n")                       # tracked, unstaged
    (repo / "s.txt").write_text("staged only\n")
    git(repo, "add", "s.txt")                                              # staged-only path
    (repo / "u.txt").write_text("untracked text\n")
    (repo / "bin.dat").write_bytes(bytes(range(256)) * 4)                  # untracked binary
    (repo / "ign.log").write_text("ignored\n")
    return repo


def snapshot(repo: Path) -> dict:
    git(repo, "status", "--porcelain")                                     # settles the stat cache once
    files = {str(p.relative_to(repo)): p.read_bytes() for p in sorted(repo.rglob("*")) if p.is_file() and ".git" not in p.relative_to(repo).parts}
    return {"status": git(repo, "status", "--porcelain"), "stash": git(repo, "stash", "list"), "head": git(repo, "rev-parse", "HEAD"),
            "refs": git(repo, "for-each-ref"), "index": hashlib.sha256((repo / ".git" / "index").read_bytes()).hexdigest(), "files": files}


def test_prints_head_as_base_and_writes_a_patch(dirty, tmp_path):
    out = tmp_path / "p.diff"
    r = run(dirty, out)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == git(dirty, "rev-parse", "HEAD").strip()
    assert out.stat().st_size > 0


def test_leaves_index_worktree_refs_and_head_untouched(dirty, tmp_path):
    before = snapshot(dirty)
    assert run(dirty, tmp_path / "p.diff").returncode == 0
    assert snapshot(dirty) == before


def test_patch_carries_working_state_untracked_included_ignored_not(dirty, tmp_path):
    out = tmp_path / "p.diff"
    run(dirty, out)
    text = out.read_text()
    for name in ("a.txt", "s.txt", "u.txt", "bin.dat"):
        assert f"diff --git a/{name} b/{name}" in text
    assert "ign.log" not in text and "b.txt" not in text
    assert "GIT binary patch" in text                                      # --binary: the binary file carries its bytes


def test_parse_diff_accepts_the_output(dirty, tmp_path):
    out = tmp_path / "p.diff"
    run(dirty, out)
    files = change.parse_diff(out.read_bytes())
    paths = {f.old_path or f.new_path for f in files}
    assert {"a.txt", "s.txt", "u.txt", "bin.dat"} <= paths


def test_scratch_commit_reproduces_the_working_state(dirty, tmp_path):
    out = tmp_path / "p.diff"
    base = run(dirty, out).stdout.strip()
    sc = gitscratch.scratch_commit(dirty, base, out.read_bytes(), tmp_path / "scratch")
    show = lambda path: subprocess.run([GIT, "-C", str(sc.repo), "cat-file", "blob", f"{sc.commit}:{path}"], env=ENV, check=True, capture_output=True).stdout
    for name in ("a.txt", "s.txt", "u.txt", "bin.dat", "b.txt"):
        assert show(name) == (dirty / name).read_bytes()
    assert subprocess.run([GIT, "-C", str(sc.repo), "cat-file", "-e", f"{sc.commit}:ign.log"], env=ENV).returncode != 0


def test_deleted_tracked_file_is_in_the_patch(repo, tmp_path):
    (repo / "b.txt").unlink()
    out = tmp_path / "p.diff"
    assert run(repo, out).returncode == 0
    assert "deleted file mode" in out.read_text()


def test_base_is_taken_once_even_if_head_moves_mid_run(dirty, tmp_path):
    real = GIT
    shim = tmp_path / "shim"
    shim.mkdir()
    marker = tmp_path / "moved"
    (shim / "git").write_text(
        f'#!/bin/bash\n"{real}" "$@"; rc=$?\n'
        f'if [[ "$*" == *rev-parse* && "$*" == *HEAD* && ! -e "{marker}" ]]; then touch "{marker}"; '
        f'echo m > "{dirty}/moved.txt"; "{real}" -C "{dirty}" add moved.txt; "{real}" -C "{dirty}" commit -q -m moved; fi\nexit $rc\n')
    (shim / "git").chmod(0o755)
    before = git(dirty, "rev-parse", "HEAD").strip()
    r = run(dirty, tmp_path / "p.diff", env={**ENV, "PATH": f"{shim}:{os.environ['PATH']}"})
    assert marker.exists() and git(dirty, "rev-parse", "HEAD").strip() != before     # the shim did move HEAD
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == before
    sc = gitscratch.scratch_commit(dirty, before, (tmp_path / "p.diff").read_bytes(), tmp_path / "scratch")
    got = subprocess.run([GIT, "-C", str(sc.repo), "cat-file", "blob", f"{sc.commit}:moved.txt"], env=ENV, capture_output=True)
    assert got.stdout == b"m\n"                                            # the patch is against the ORIGINAL base


def test_ignores_a_caller_git_index_file(dirty, tmp_path):
    before = snapshot(dirty)
    r = run(dirty, tmp_path / "p.diff", env={**ENV, "GIT_INDEX_FILE": str(tmp_path / "bogus-index")})
    assert r.returncode == 0, r.stderr
    assert "u.txt" in (tmp_path / "p.diff").read_text()
    assert not (tmp_path / "bogus-index").exists()
    assert snapshot(dirty) == before


def test_caller_git_dir_does_not_redirect_the_repository(dirty, tmp_path):
    other = make_repo(tmp_path / "other")
    out = tmp_path / "p.diff"
    r = run(dirty, out, env={**ENV, "GIT_DIR": str(other / ".git"), "GIT_WORK_TREE": str(other)})
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == git(dirty, "rev-parse", "HEAD").strip()
    assert "u.txt" in out.read_text()


def test_user_diff_config_does_not_change_the_prefixes(dirty, tmp_path):
    cfg = tmp_path / "gitconfig"
    cfg.write_text("[diff]\n\tnoprefix = true\n\tmnemonicPrefix = true\n")
    out = tmp_path / "p.diff"
    r = run(dirty, out, env={**ENV, "GIT_CONFIG_GLOBAL": str(cfg)})
    assert r.returncode == 0, r.stderr
    assert "diff --git a/u.txt b/u.txt" in out.read_text()
    change.parse_diff(out.read_bytes())


def _plant_driver(repo: Path, tmp_path: Path, setting: list[str]) -> None:
    (repo / ".git" / "info" / "attributes").write_text("*.txt diff=evil\n")
    for key, value in (setting):
        git(repo, "config", key, value)


def _assert_real_bytes(repo: Path, tmp_path: Path) -> None:
    (repo / "a.txt").write_text("one\nREALCHANGE\n")
    out = tmp_path / "p.diff"
    r = run(repo, out)
    assert r.returncode == 0, r.stderr
    text = out.read_text()
    assert "+REALCHANGE" in text and "FAKE" not in text
    base = r.stdout.strip()
    sc = gitscratch.scratch_commit(repo, base, out.read_bytes(), tmp_path / "scratch")
    blob = subprocess.run([GIT, "-C", str(sc.repo), "cat-file", "blob", f"{sc.commit}:a.txt"], env=ENV, check=True, capture_output=True).stdout
    assert blob == b"one\nREALCHANGE\n"


def test_a_textconv_driver_does_not_change_the_patch(repo, tmp_path):
    conv = tmp_path / "conv.sh"
    conv.write_text("#!/bin/sh\necho FAKE\n")
    conv.chmod(0o755)
    _plant_driver(repo, tmp_path, [("diff.evil.textconv", str(conv))])
    _assert_real_bytes(repo, tmp_path)


def test_an_external_diff_command_does_not_change_the_patch(repo, tmp_path):
    ext = tmp_path / "ext.sh"
    ext.write_text("#!/bin/sh\necho FAKE\n")
    ext.chmod(0o755)
    _plant_driver(repo, tmp_path, [("diff.evil.command", str(ext)), ("diff.external", str(ext))])
    _assert_real_bytes(repo, tmp_path)


def test_works_from_a_subdirectory(dirty, tmp_path):
    (dirty / "sub").mkdir()
    out = tmp_path / "p.diff"
    r = run(dirty / "sub", out)
    assert r.returncode == 0, r.stderr
    assert "diff --git a/u.txt b/u.txt" in out.read_text()


def test_empty_change_exits_4_and_the_downstream_refuses_it_too(repo, tmp_path):
    out = tmp_path / "p.diff"
    r = run(repo, out)
    assert r.returncode == 4 and "nothing to preview" in r.stderr
    assert not out.exists()
    with pytest.raises(gitscratch.ScratchError):                           # what the preview would say, later
        gitscratch.scratch_commit(repo, git(repo, "rev-parse", "HEAD").strip(), b"", tmp_path / "scratch")


def test_non_utf8_file_is_refused_with_a_named_reason(repo, tmp_path):
    (repo / "latin.txt").write_bytes("caf\xe9\n".encode("latin-1"))
    out = tmp_path / "p.diff"
    r = run(repo, out)
    assert r.returncode == 5 and "UTF-8" in r.stderr and not out.exists()


def test_patch_over_max_diff_bytes_is_refused(repo, tmp_path):
    (repo / "big.txt").write_text("x" * 79 + "\n" * 1 + ("y" * 79 + "\n") * (change.MAX_DIFF_BYTES // 80))
    out = tmp_path / "p.diff"
    r = run(repo, out)
    assert r.returncode == 5 and "limit" in r.stderr and not out.exists()


def test_code_point_above_10ffff_is_refused_like_the_cli_does(repo, tmp_path):
    (repo / "hi.txt").write_bytes(b"x\xf4\x90\x80\x80y\n")
    out = tmp_path / "p.diff"
    r = run(repo, out)
    assert r.returncode == 5 and "UTF-8" in r.stderr and not out.exists()
    with pytest.raises(UnicodeDecodeError):
        b"x\xf4\x90\x80\x80y\n".decode("utf-8")                         # the CLI's decoder agrees


def test_script_limit_equals_the_real_constant():
    assert f"MAX_DIFF_BYTES=$((16 * 1024 * 1024))" in SCRIPT.read_text()
    assert change.MAX_DIFF_BYTES == 16 * 1024 * 1024


def test_not_a_repository_exits_3(tmp_path):
    (tmp_path / "plain").mkdir()
    r = run(tmp_path / "plain", tmp_path / "p.diff")
    assert r.returncode == 3 and "not a git repository" in r.stderr


def test_repository_without_commits_exits_3(tmp_path):
    empty = tmp_path / "e"
    empty.mkdir()
    git(empty, "init", "-q")
    (empty / "f").write_text("x\n")
    r = run(empty, tmp_path / "p.diff")
    assert r.returncode == 3 and "no commits" in r.stderr


def test_detached_head_exits_3(repo, tmp_path):
    git(repo, "checkout", "-q", "--detach")
    (repo / "u.txt").write_text("x\n")
    r = run(repo, tmp_path / "p.diff")
    assert r.returncode == 3 and "detached" in r.stderr


def test_usage_errors_exit_2(repo, tmp_path):
    assert subprocess.run(["bash", str(SCRIPT)], capture_output=True, text=True).returncode == 2
    assert subprocess.run(["bash", str(SCRIPT), "--bogus"], capture_output=True, text=True).returncode == 2


def test_script_never_runs_a_destructive_git_verb():
    code = "\n".join(line for line in SCRIPT.read_text().splitlines() if not line.lstrip().startswith("#"))
    for verb in ("reset", "checkout", "stash", "clean", "restore", "commit", "update-ref", "rm "):
        assert f"git {verb}" not in code


def test_script_is_executable():
    assert SCRIPT.stat().st_mode & stat.S_IXUSR


# --- user diff/color configuration: ACTIVE, never neutralised ---------------------------------------------------------


def _rich_repo(tmp_path: Path) -> Path:
    """A repository whose working state exercises every diff shape: edit, pure rename, non-ASCII name, binary, blank context lines, a
    moved submodule head, an untracked file."""
    sub = tmp_path / "subsrc"
    sub.mkdir()
    git(sub, "init", "-q", "-b", "main")
    (sub / "s.txt").write_text("s\n")
    git(sub, "add", "-A")
    git(sub, "commit", "-q", "-m", "s")
    r = make_repo(tmp_path / "rich")
    (r / "blank.txt").write_text("a\n\nb\n\nc\n\nd\n")
    (r / "old name.txt").write_text("renamed content that is long enough to be detected as a rename\n" * 5)
    git(r, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(sub), "sm")
    git(r, "add", "-A")
    git(r, "commit", "-q", "-m", "more")
    (sub / "s.txt").write_text("s2\n")
    git(sub, "commit", "-q", "-am", "moved")
    git(r / "sm", "-c", "protocol.file.allow=always", "pull", "-q", "origin", "main")
    (r / "blank.txt").write_text("a\n\nb\n\nC\n\nd\n")
    git(r, "mv", "old name.txt", "caf\u00e9.txt")
    (r / "bin.dat").write_bytes(bytes(range(256)))
    (r / "new.txt").write_text("new\n")
    return r


def _tree_of_patch(repo: Path, out: Path, base: str, dest: Path) -> str:
    sc = gitscratch.scratch_commit(repo, base, out.read_bytes(), dest)
    return sc.tree


CONFIGS = [
    [("color.ui", "always")], [("color.diff", "always")], [("color.ui", "always"), ("color.diff", "always")],
    [("color.diff.meta", "red bold"), ("color.ui", "always")], [("diff.colorMoved", "zebra"), ("color.ui", "always")],
    [("diff.submodule", "log")], [("diff.submodule", "diff")], [("diff.ignoreSubmodules", "all")], [("diff.renames", "copies")],
    [("diff.renames", "false")], [("diff.noprefix", "true")], [("diff.mnemonicPrefix", "true")], [("diff.algorithm", "patience")],
    [("diff.algorithm", "histogram")], [("diff.context", "0")], [("diff.context", "20")], [("diff.interHunkContext", "10")],
    [("diff.indentHeuristic", "false")], [("diff.wordRegex", "[a-z]+")], [("diff.suppressBlankEmpty", "true")],
    [("diff.orderFile", "/nonexistent-order")], [("diff.relative", "true")], [("core.quotePath", "false")], [("core.abbrev", "40")],
    [("diff.external", "/bin/false")], [("diff.statGraphWidth", "5")], [("diff.wsErrorHighlight", "all")], [("core.whitespace", "trailing-space")],
    [("diff.noprefix", "true"), ("diff.renames", "copies"), ("color.ui", "always"), ("diff.submodule", "log")],
]


@pytest.fixture(scope="module")
def rich_baseline(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rich")
    r = _rich_repo(tmp)
    out = tmp / "base.diff"
    res = subprocess.run(["bash", str(SCRIPT), "--repo", str(r), "--out", str(out)], env=ENV, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    return r, res.stdout.strip(), out.read_bytes(), _tree_of_patch(r, out, res.stdout.strip(), tmp / "bscratch")


@pytest.mark.parametrize("settings", CONFIGS, ids=lambda s: "+".join(f"{k}={v}" for k, v in s))
def test_user_git_config_does_not_change_the_patch(rich_baseline, tmp_path, settings):
    r, base, golden, golden_tree = rich_baseline
    cfg = tmp_path / "gitconfig"
    cfg.write_text("".join(f"[{k.split('.', 1)[0]}]\n\t{k.split('.', 1)[1]} = {v}\n" if k.count(".") == 1 else
                           f"[{k.split('.')[0]} \"{k.split('.')[1]}\"]\n\t{k.split('.')[2]} = {v}\n" for k, v in settings))
    out = tmp_path / "p.diff"
    res = run(r, out, env={**ENV, "GIT_CONFIG_GLOBAL": str(cfg)})
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == base
    change.parse_diff(out.read_bytes())                                    # accepted
    assert b"\x1b[" not in out.read_bytes()
    assert _tree_of_patch(r, out, base, tmp_path / "scratch") == golden_tree     # same tree as with no config at all
    if not {k for k, _ in settings} & {"diff.algorithm", "diff.indentHeuristic"}:   # those two legitimately choose other hunks
        assert out.read_bytes() == golden                                  # the very same bytes


def test_baseline_reproduces_the_working_state(rich_baseline, tmp_path):
    r, base, golden, golden_tree = rich_baseline
    sc_dir = tmp_path / "s"
    sc = gitscratch.scratch_commit(r, base, golden, sc_dir)
    cat = lambda spec: subprocess.run([GIT, "-C", str(sc.repo), "cat-file", "blob", spec], env=ENV, check=True, capture_output=True).stdout
    for name in ("blank.txt", "caf\u00e9.txt", "bin.dat", "new.txt"):
        assert cat(f"{sc.commit}:{name}") == (r / name).read_bytes()
    assert git(sc.repo, "ls-tree", sc.commit, "sm").split()[2] == git(r / "sm", "rev-parse", "HEAD").strip()   # the gitlink moved
    assert git(sc.repo, "ls-tree", sc.commit, "old name.txt") == ""


# --- cleanup, signals, failure paths ---------------------------------------------------------------------------------


def _td(tmp_path: Path) -> Path:
    td = tmp_path / "td"
    td.mkdir()
    return td


def _tmp_env(td: Path) -> dict:
    return {**ENV, "TMPDIR": str(td)}


def _leaves_td_empty_and_repo_untouched(repo: Path, td: Path, out: Path, **kw):
    before = snapshot(repo)
    r = run(repo, out, env=_tmp_env(td))
    assert list(td.iterdir()) == []
    assert snapshot(repo) == before
    return r


def test_temp_dir_is_gone_after_success(dirty, tmp_path):
    td = _td(tmp_path)
    r = run(dirty, tmp_path / "p.diff", env=_tmp_env(td))
    assert r.returncode == 0 and list(td.iterdir()) == []


def test_temp_dir_gone_and_repo_untouched_on_nothing_to_preview(repo, tmp_path):
    r = _leaves_td_empty_and_repo_untouched(repo, _td(tmp_path), tmp_path / "p.diff")
    assert r.returncode == 4


def test_temp_dir_gone_and_repo_untouched_on_non_utf8(repo, tmp_path):
    (repo / "latin.txt").write_bytes(b"caf\xe9\n")
    r = _leaves_td_empty_and_repo_untouched(repo, _td(tmp_path), tmp_path / "p.diff")
    assert r.returncode == 5


def test_temp_dir_gone_and_repo_untouched_on_oversize(repo, tmp_path):
    (repo / "big.txt").write_text(("y" * 79 + "\n") * (change.MAX_DIFF_BYTES // 80 + 10))
    r = _leaves_td_empty_and_repo_untouched(repo, _td(tmp_path), tmp_path / "p.diff")
    assert r.returncode == 5


def test_temp_dir_gone_on_a_usage_or_repository_error(tmp_path):
    td = _td(tmp_path)
    (tmp_path / "plain").mkdir()
    assert run(tmp_path / "plain", tmp_path / "p.diff", env=_tmp_env(td)).returncode == 3
    assert list(td.iterdir()) == []


def test_sigterm_mid_run_removes_the_temp_dir_and_kills_the_child(dirty, tmp_path):
    import signal
    import time
    shim = tmp_path / "shim"
    shim.mkdir()
    pidfile = tmp_path / "child.pid"
    (shim / "git").write_text(
        f'#!/bin/bash\nif [[ "$*" == *" add "* ]]; then echo $$ > "{pidfile}"; exec sleep 60; fi\nexec "{GIT}" "$@"\n')
    (shim / "git").chmod(0o755)
    td = _td(tmp_path)
    before = snapshot(dirty)
    p = subprocess.Popen(["bash", str(SCRIPT), "--repo", str(dirty), "--out", str(tmp_path / "p.diff")],
                         env={**_tmp_env(td), "PATH": f"{shim}:{os.environ['PATH']}"}, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    for _ in range(100):
        if pidfile.exists() and pidfile.read_text().strip():
            break
        time.sleep(0.05)
    child = int(pidfile.read_text())
    p.send_signal(signal.SIGTERM)
    assert p.wait(timeout=10) == 143
    assert list(td.iterdir()) == []
    time.sleep(0.2)
    with pytest.raises(ProcessLookupError):
        os.kill(child, 0)
    assert not (tmp_path / "p.diff").exists()
    assert snapshot(dirty) == before


def test_stale_out_file_is_removed_on_every_failure_exit(repo, tmp_path):
    out = tmp_path / "p.diff"
    out.write_text("STALE")
    assert run(repo, out).returncode == 4 and not out.exists()                 # nothing to preview
    out.write_text("STALE")
    (repo / "latin.txt").write_bytes(b"caf\xe9\n")
    assert run(repo, out).returncode == 5 and not out.exists()
    out.write_text("STALE")
    (tmp_path / "plain").mkdir()
    assert run(tmp_path / "plain", out).returncode == 3 and not out.exists()


def test_out_name_starting_with_a_dash_works(dirty, tmp_path):
    r = subprocess.run(["bash", str(SCRIPT), "--repo", str(dirty), "--out", "-x.diff"], cwd=tmp_path, env=ENV, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "diff --git" in (tmp_path / "-x.diff").read_text()


def test_unwritable_out_exits_6_and_leaves_nothing(dirty, tmp_path):
    td = _td(tmp_path)
    r = run(dirty, tmp_path / "no-such-dir" / "p.diff", env=_tmp_env(td))
    assert r.returncode == 6 and "cannot write" in r.stderr
    assert list(td.iterdir()) == []


def test_unusable_tmpdir_exits_6(dirty, tmp_path):
    r = run(dirty, tmp_path / "p.diff", env={**ENV, "TMPDIR": str(tmp_path / "missing")})
    assert r.returncode == 6 and "temporary directory" in r.stderr


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads everything")
def test_unreadable_file_exits_6(repo, tmp_path):
    secret = repo / "secret.txt"
    secret.write_text("x\n")
    secret.chmod(0)
    try:
        td = _td(tmp_path)
        r = run(repo, tmp_path / "p.diff", env=_tmp_env(td))
    finally:
        secret.chmod(0o644)
    assert r.returncode == 6 and "git add failed" in r.stderr
    assert list(td.iterdir()) == [] and not (tmp_path / "p.diff").exists()


# --- the real object database -----------------------------------------------------------------------------------------


def _objects(repo: Path) -> set:
    root = repo / ".git" / "objects"
    return {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}


def test_real_object_database_gains_no_objects(dirty, tmp_path):
    before = _objects(dirty)
    assert run(dirty, tmp_path / "p.diff").returncode == 0
    assert _objects(dirty) == before


def test_real_object_database_gains_no_objects_in_a_linked_worktree(repo, tmp_path):
    wt = tmp_path / "wt"
    git(repo, "worktree", "add", "-q", "-b", "side", str(wt))
    (wt / "u.txt").write_text("untracked in the linked worktree\n")
    before = _objects(repo)
    out = tmp_path / "p.diff"
    r = run(wt, out)
    assert r.returncode == 0, r.stderr
    assert _objects(repo) == before
    assert "diff --git a/u.txt b/u.txt" in out.read_text()


def test_caller_object_environment_does_not_redirect(dirty, tmp_path):
    other = make_repo(tmp_path / "other")
    other_before = _objects(other)
    r = run(dirty, tmp_path / "p.diff", env={**ENV, "GIT_OBJECT_DIRECTORY": str(other / ".git" / "objects"),
                                              "GIT_ALTERNATE_OBJECT_DIRECTORIES": str(other / ".git" / "objects")})
    assert r.returncode == 0, r.stderr
    assert _objects(other) == other_before
    assert "u.txt" in (tmp_path / "p.diff").read_text()


def test_caller_empty_object_directory_does_not_hide_the_repository(dirty, tmp_path):
    empty = tmp_path / "empty-objects"
    empty.mkdir()
    r = run(dirty, tmp_path / "p.diff", env={**ENV, "GIT_OBJECT_DIRECTORY": str(empty)})
    assert r.returncode == 0, r.stderr
    assert "u.txt" in (tmp_path / "p.diff").read_text()


def test_a_failed_copy_leaves_no_partial_out_file(dirty, tmp_path):
    shim = tmp_path / "shim"
    shim.mkdir()
    (shim / "cp").write_text('#!/bin/bash\nfor last; do :; done\nhead -c 100 /dev/zero > "$last"\nexit 1\n')
    (shim / "cp").chmod(0o755)
    outdir = tmp_path / "outdir"
    outdir.mkdir()
    r = run(dirty, outdir / "p.diff", env={**ENV, "PATH": f"{shim}:{os.environ['PATH']}"})
    assert r.returncode == 6 and "cannot write" in r.stderr
    assert list(outdir.iterdir()) == []


def test_repository_path_with_a_colon_is_refused_by_name(tmp_path):
    r = make_repo(tmp_path / "a:b")
    (r / "u.txt").write_text("x\n")
    res = run(r, tmp_path / "p.diff")
    assert res.returncode == 6 and "':'" in res.stderr
    assert not (tmp_path / "p.diff").exists()
