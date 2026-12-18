"""The scratch commit (P3 §3.2): a patch becomes a commit in a private bare copy of a hostile repository.

The source is untrusted: it runs nothing and stays byte-identical. Every repository here is built in ``tmp_path``; a marker file
proves a command ran.
"""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from ccg import gitsafe, gitscratch

ENV = {**{k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
       "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
       "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
       "GIT_AUTHOR_DATE": "@1700000000 +0200", "GIT_COMMITTER_DATE": "@1700000000 +0200"}


def _g(repo: Path, *args: str, stdin: bytes | None = None) -> bytes:
    """A bare git for building fixtures, only ever in a temporary directory."""
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, env=ENV, input=stdin).stdout


def _make(repo: Path, *init: str) -> str:
    repo.mkdir(parents=True)
    _g(repo, "init", "-q", "-b", "main", *init)
    (repo / "a.py").write_text("one\ntwo\nthree\n")
    (repo / "gone.py").write_text("bye\n")
    (repo / "d").mkdir()
    (repo / "d" / "b.py").write_text("b\n")
    (repo / "link").symlink_to("/etc")
    _g(repo, "add", "-A")
    _g(repo, "commit", "-q", "-m", "c1")
    return _g(repo, "rev-parse", "HEAD").decode().strip()


@pytest.fixture
def source(tmp_path):
    return tmp_path / "src", _make(tmp_path / "src")


PATCH = b"""diff --git a/a.py b/a.py
--- a/a.py
+++ b/a.py
@@ -1,3 +1,3 @@
 one
-two
+TWO
 three
diff --git a/gone.py b/gone.py
deleted file mode 100644
--- a/gone.py
+++ /dev/null
@@ -1 +0,0 @@
-bye
diff --git a/d/b.py b/d/c.py
similarity index 100%
rename from d/b.py
rename to d/c.py
diff --git a/new.py b/new.py
new file mode 100644
--- /dev/null
+++ b/new.py
@@ -0,0 +1 @@
+fresh
"""


def _new_file(path: str) -> bytes:
    return (f"diff --git a/{path} b/{path}\nnew file mode 100644\n--- /dev/null\n+++ b/{path}\n@@ -0,0 +1 @@\n+x\n").encode()


def _files(made) -> dict[str, bytes]:
    names = gitsafe.git(made.repo, "ls-tree", "-r", "-z", "--name-only", made.commit).decode().split("\0")[:-1]
    return {n: gitsafe.git(made.repo, "cat-file", "blob", f"{made.commit}:{n}") for n in names}


def _snapshot(root: Path) -> dict:
    """Every entry under ``root``: type, mode, size, mtime, content or link target."""
    got = {}
    for d, dirs, files in os.walk(root):
        for name in [".", *dirs, *files]:
            p = Path(d) / name
            s = os.lstat(p)
            body = os.readlink(p) if stat.S_ISLNK(s.st_mode) else p.read_bytes() if stat.S_ISREG(s.st_mode) else None
            got[str(p)] = (s.st_mode, s.st_mtime_ns, s.st_size, body)
    return got


# --- the commit ---------------------------------------------------------------------------------------------------------


def test_a_patch_becomes_a_commit_on_top_of_the_base(source, tmp_path):
    src, base = source
    made = gitscratch.scratch_commit(src, base, PATCH, tmp_path / "scratch")
    assert made.repo == tmp_path / "scratch" and made.base == base and made.commit != base
    assert _files(made) == {"a.py": b"one\nTWO\nthree\n", "d/c.py": b"b\n", "new.py": b"fresh\n", "link": b"/etc"}
    assert gitsafe.git(made.repo, "rev-parse", f"{made.commit}^").decode().strip() == base
    assert gitsafe.git(made.repo, "rev-parse", f"{made.commit}^{{tree}}").decode().strip() == made.tree
    assert gitsafe.git(made.repo, "cat-file", "blob", f"{base}:a.py") == b"one\ntwo\nthree\n"      # the base is readable too


def test_the_identity_is_fixed_and_the_date_is_the_base_commits(source, tmp_path, monkeypatch):
    src, base = source
    for var in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{var}_NAME", "caller")
        monkeypatch.setenv(f"GIT_{var}_DATE", "@5 +0000")
    made = gitscratch.scratch_commit(src, base, PATCH, tmp_path / "s1")
    body = gitsafe.git(made.repo, "cat-file", "commit", made.commit).decode()
    assert "\nauthor ccg-preview <ccg-preview@invalid> 1700000000 +0200\n" in body
    assert "\ncommitter ccg-preview <ccg-preview@invalid> 1700000000 +0200\n" in body
    assert gitscratch.scratch_commit(src, base, PATCH, tmp_path / "s2").commit == made.commit


def test_history_behind_the_base_is_there_for_blame(source, tmp_path):
    src, first = source
    (src / "a.py").write_text("one\ntwo\nthree\nfour\n")
    _g(src, "commit", "-q", "-am", "c2")
    second = _g(src, "rev-parse", "HEAD").decode().strip()
    made = gitscratch.scratch_commit(src, second, _new_file("n"), tmp_path / "scratch")
    assert gitsafe.git(made.repo, "rev-list", made.commit).decode().split() == [made.commit, second, first]


@pytest.mark.parametrize("shape", ["packed", "bare", "subdirectory", "sha256"])
def test_other_source_shapes(tmp_path, shape):
    src = tmp_path / "src"
    base = _make(src, *(["--object-format=sha256"] if shape == "sha256" else []))
    if shape == "packed":
        _g(src, "gc", "-q")
        assert list((src / ".git" / "objects" / "pack").glob("*.pack")) and (src / ".git" / "packed-refs").exists()
    elif shape == "bare":
        _g(tmp_path, "clone", "-q", "--bare", str(src), str(tmp_path / "bare"))
        src = tmp_path / "bare"
    elif shape == "subdirectory":
        src = src / "d"
    made = gitscratch.scratch_commit(src, base, PATCH, tmp_path / "scratch")
    assert _files(made)["a.py"] == b"one\nTWO\nthree\n" and len(made.commit) == len(base)


def test_refs_and_the_shallow_mark_are_copied(source, tmp_path):
    src, base = source
    _g(src, "branch", "feat/x")
    (src / ".git" / "shallow").write_text(base + "\n")
    made = gitscratch.scratch_commit(src, base, PATCH, tmp_path / "scratch")
    assert gitsafe.git(made.repo, "rev-parse", "refs/heads/feat/x").decode().strip() == base
    assert gitsafe.git(made.repo, "rev-parse", "--is-shallow-repository").strip() == b"true"


def test_the_copy_holds_only_objects_and_refs_of_the_source(source, tmp_path):
    src, base = source
    _g(src, "commit-graph", "write", "--reachable")
    gd = src / ".git"
    (gd / "info" / "attributes").write_text("* filter=evil\n")
    (gd / "objects" / "info" / "packs").write_text("P x\n")
    (gd / "objects" / "pack" / "planted.promisor").write_text("")
    (gd / "objects" / "stray").write_text("x")
    _g(src, "config", "ccg.sentinel", "from-source")
    out = gitscratch.scratch_commit(src, base, PATCH, tmp_path / "scratch").repo
    assert "sentinel" not in (out / "config").read_text()
    for rel in ("info", "hooks", "objects/info/commit-graph", "objects/info/packs", "objects/pack/planted.promisor", "objects/stray"):
        assert not os.path.lexists(out / rel), rel
    assert stat.S_IMODE(out.stat().st_mode) == 0o700
    assert stat.S_IMODE((out / "config").stat().st_mode) == 0o600


def test_the_callers_git_variables_do_not_redirect_the_writes(source, tmp_path, monkeypatch):
    src, base = source
    other = tmp_path / "other"
    _make(other)
    before = _snapshot(other), _snapshot(src)
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_INDEX_FILE", str(other / ".git" / "index"))
    monkeypatch.setenv("GIT_OBJECT_DIRECTORY", str(other / ".git" / "objects"))
    monkeypatch.setenv("GIT_WORK_TREE", str(other))
    made = gitscratch.scratch_commit(src, base, PATCH, tmp_path / "scratch")
    assert (_snapshot(other), _snapshot(src)) == before
    for var in ("GIT_DIR", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY", "GIT_WORK_TREE"):
        monkeypatch.delenv(var)
    assert "new.py" in _files(made)


# --- the hostile source --------------------------------------------------------------------------------------------------

HOOKS = ("pre-commit", "prepare-commit-msg", "commit-msg", "post-commit", "post-checkout", "post-index-change", "pre-applypatch",
         "post-applypatch", "applypatch-msg", "reference-transaction", "fsmonitor-watchman", "post-merge")


def _hostile(tmp_path: Path) -> tuple[Path, Path, str]:
    """A repository naming a command for hooks, filters, fsmonitor, diff drivers, signing and transport. Configuration is planted
    after the commit, so building it runs nothing."""
    src, marks = tmp_path / "src", tmp_path / "marks"
    base = _make(src)
    (src / ".gitattributes").write_text("* filter=evil diff=evil merge=evil\n")
    _g(src, "add", ".gitattributes")
    _g(src, "commit", "-q", "-m", "attrs")
    base = _g(src, "rev-parse", "HEAD").decode().strip()
    marks.mkdir()

    def script(name: str) -> str:
        p = tmp_path / f"run-{name}.sh"
        p.write_text(f"#!/bin/sh\ntouch {marks / name}\ncat 2>/dev/null\n")
        p.chmod(0o755)
        return str(p)

    hooks = tmp_path / "hooks"
    hooks.mkdir()
    for h in HOOKS:
        for d in (hooks, src / ".git" / "hooks"):
            shutil.copy(script("hook-" + h), d / h)
    (src / ".git" / "info" / "attributes").write_text("* filter=evil\n")
    extra = tmp_path / "included.cfg"
    extra.write_text(f"[core]\n\tfsmonitor = {script('included-fsmonitor')}\n")
    for k, v in {
        "core.fsmonitor": script("fsmonitor"), "core.hooksPath": str(hooks), "core.pager": script("pager"),
        "core.sshCommand": script("ssh"), "core.editor": script("editor"),
        "filter.evil.clean": script("clean"), "filter.evil.smudge": script("smudge"), "filter.evil.process": script("process"),
        "diff.external": script("extdiff"), "diff.evil.textconv": script("textconv"), "merge.evil.driver": script("merge"),
        "commit.gpgsign": "true", "gpg.program": script("gpg"), "include.path": str(extra),
        "core.worktree": str(tmp_path / "elsewhere"), "apply.whitespace": "error",
        "extensions.partialClone": "origin", "remote.origin.promisor": "true",
        "remote.origin.url": "ext::" + script("ext"), "protocol.ext.allow": "always",
    }.items():
        _g(src, "config", k, v)
    return src, marks, base


def test_the_hostile_source_is_not_vacuous(tmp_path):
    """A bare git over the planted repository runs the planted commands: the tests below would pass for nothing otherwise."""
    src, marks, _ = _hostile(tmp_path)
    _g(src, "config", "--unset", "core.worktree")
    _g(src, "config", "--unset", "apply.whitespace")

    def bare(*args):
        subprocess.run(["git", "-C", str(src), *args], capture_output=True, env=ENV)

    for round_, unset in enumerate(("include.path", "filter.evil.process", None)):
        (src / "z").write_text(f"z{round_}\n")
        bare("add", "z")
        bare("commit", "-q", "-m", "x")
        if unset:
            _g(src, "config", "--unset", unset)
    ran = {p.name for p in marks.iterdir()}
    assert {"included-fsmonitor", "process", "fsmonitor", "clean", "gpg"} <= ran, ran


def test_a_hostile_source_runs_nothing_and_stays_byte_identical(tmp_path):
    src, marks, base = _hostile(tmp_path)
    before = _snapshot(src)
    made = gitscratch.scratch_commit(src, base, PATCH + _new_file("e/.gitattributes"), tmp_path / "scratch")
    assert sorted(p.name for p in marks.iterdir()) == []
    assert _snapshot(src) == before
    assert "new.py" in _files(made)
    assert sorted(p.name for p in marks.iterdir()) == []                       # nor does reading the result back


def test_a_failed_patch_on_a_hostile_source_runs_nothing_and_changes_nothing(tmp_path):
    src, marks, base = _hostile(tmp_path)
    before = _snapshot(src)
    with pytest.raises(gitscratch.PatchDoesNotApply):
        gitscratch.scratch_commit(src, base, PATCH.replace(b"-two", b"-2"), tmp_path / "scratch")
    assert list(marks.iterdir()) == [] and _snapshot(src) == before


# --- patches that are refused ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("patch", [
    PATCH.replace(b"-two", b"-2"),
    b"--- a/nope\n+++ b/nope\n@@ -1 +1 @@\n-x\n+y\n",
    _new_file("a.py"),
    _new_file("a.py/under-a-file"),
    b"hello\n",
    b"",
    PATCH + b"--- a/nope\n+++ b/nope\n@@ -1 +1 @@\n-x\n+y\n",
    b"diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1,3 +1,3 @@\n one\n",
], ids=["context", "missing-file", "exists", "file-as-directory", "garbage", "empty", "one-bad-hunk", "truncated"])
def test_a_patch_that_does_not_apply_is_a_typed_error(source, tmp_path, patch):
    src, base = source
    with pytest.raises(gitscratch.PatchDoesNotApply):
        gitscratch.scratch_commit(src, base, patch, tmp_path / "scratch")
    assert not os.path.lexists(tmp_path / "scratch")


@pytest.mark.parametrize("patch", [
    _new_file("../x"),
    _new_file("d/../../x"),
    _new_file(".git/config"),
    _new_file(".GIT/hooks/pre-commit"),
    _new_file("d/.git/x"),
    _new_file("git~1/x"),
    _new_file("link/passwd"),
    b"--- /dev/null\n+++ b//abs/x\n@@ -0,0 +1 @@\n+x\n",
    b"diff --git a/a.py b/../g\nsimilarity index 100%\nrename from a.py\nrename to ../g\n",
    b"diff --git a/../f b/g\nsimilarity index 100%\nrename from ../f\nrename to g\n",
    b"diff --git a/../f b/g\nsimilarity index 100%\ncopy from ../f\ncopy to g\n",
    b"--- a/../f\n+++ /dev/null\n@@ -1 +0,0 @@\n-x\n",
    b"--- a/../f\n+++ b/../f\n@@ -1 +1 @@\n-x\n+y\n",
], ids=["parent", "nested-parent", "dot-git", "dot-git-case", "nested-dot-git", "ntfs-dot-git", "beyond-symlink", "absolute",
        "rename-to", "rename-from", "copy-from", "delete", "modify"])
def test_a_patch_naming_a_path_outside_the_tree_is_a_typed_error(source, tmp_path, patch):
    src, base = source
    (tmp_path / "f").write_text("x\n")
    before = sorted(os.listdir(tmp_path))
    with pytest.raises(gitscratch.PatchOutsideTree):
        gitscratch.scratch_commit(src, base, patch, tmp_path / "scratch")
    assert sorted(os.listdir(tmp_path)) == before and (tmp_path / "f").read_text() == "x\n"


def test_a_patch_past_the_size_cap_is_refused(source, tmp_path, monkeypatch):
    src, base = source
    monkeypatch.setattr(gitscratch, "MAX_PATCH_BYTES", len(PATCH) - 1)
    with pytest.raises(gitscratch.ScratchError, match="patch is larger"):
        gitscratch.scratch_commit(src, base, PATCH, tmp_path / "scratch")
    assert not os.path.lexists(tmp_path / "scratch")


# --- bases and destinations -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("base", ["main", "HEAD", "-x", "", "a" * 39, "a" * 40 + "\n", "A" * 40])
def test_a_base_that_is_not_a_full_object_id_is_refused(source, tmp_path, base):
    with pytest.raises(gitscratch.UnknownBase):
        gitscratch.scratch_commit(source[0], base, PATCH, tmp_path / "scratch")
    assert not os.path.lexists(tmp_path / "scratch")


@pytest.mark.parametrize("which", ["absent", "blob", "sha256-length"])
def test_a_base_that_is_no_commit_of_the_source_is_refused(source, tmp_path, which):
    src, _ = source
    base = {"absent": "1" * 40, "blob": _g(src, "rev-parse", "HEAD:a.py").decode().strip(), "sha256-length": "1" * 64}[which]
    with pytest.raises(gitscratch.UnknownBase):
        gitscratch.scratch_commit(src, base, PATCH, tmp_path / "scratch")
    assert not os.path.lexists(tmp_path / "scratch")


def test_an_existing_destination_is_refused_and_left_alone(source, tmp_path):
    src, base = source
    (tmp_path / "scratch").mkdir()
    (tmp_path / "scratch" / "keep").write_text("k")
    with pytest.raises(gitscratch.ScratchError):
        gitscratch.scratch_commit(src, base, PATCH, tmp_path / "scratch")
    assert os.listdir(tmp_path / "scratch") == ["keep"]


@pytest.mark.parametrize("where", [".git/scratch", ".git/objects/scratch", "via-link/scratch"])
def test_a_destination_inside_the_source_git_directory_is_refused(source, tmp_path, where):
    src, base = source
    (tmp_path / "via-link").symlink_to(src / ".git")
    dest = tmp_path / where if where.startswith("via") else src / where
    before = _snapshot(src)
    with pytest.raises(gitscratch.ScratchError, match="inside the source"):
        gitscratch.scratch_commit(src, base, PATCH, dest)
    assert _snapshot(src) == before


# --- sources that are refused -------------------------------------------------------------------------------------------------


def _refused(src, base, tmp_path):
    with pytest.raises(gitsafe.UnsafeRepository):
        gitscratch.scratch_commit(src, base, PATCH, tmp_path / "scratch")
    assert not os.path.lexists(tmp_path / "scratch")


def test_a_directory_that_is_no_repository_is_refused(tmp_path):
    (tmp_path / "plain").mkdir()
    _refused(tmp_path / "plain", "1" * 40, tmp_path)


def test_a_dot_git_file_is_refused(source, tmp_path):
    src, base = source
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / ".git").write_text(f"gitdir: {src / '.git'}\n")
    _refused(wt, base, tmp_path)


@pytest.mark.parametrize("rel", ["commondir", "objects/info/alternates", "info/grafts"])
def test_a_redirecting_file_is_refused(source, tmp_path, rel):
    src, base = source
    (src / ".git" / rel).write_text("/elsewhere\n")
    _refused(src, base, tmp_path)


def _loose(src: Path, rev: str) -> Path:
    oid = _g(src, "rev-parse", rev).decode().strip()
    return src / ".git" / "objects" / oid[:2] / oid[2:]


def _swap_for_link(path: Path, tmp_path: Path) -> None:
    """Move ``path`` out of the repository and leave a symlink to it: the content stays valid, so only the link is wrong."""
    moved = tmp_path / "moved"
    shutil.move(path, moved)
    path.symlink_to(moved)


@pytest.mark.parametrize("what", [".git", "objects", "refs", "objects/pack", "objects/info", "loose-directory", "loose-object",
                                  "pack-file", "ref-file", "packed-refs", "shallow"])
def test_a_symlink_in_the_object_store_or_the_refs_is_refused(source, tmp_path, what):
    src, base = source
    gd = src / ".git"
    if what in ("pack-file", "packed-refs"):
        _g(src, "gc", "-q")
    if what == "shallow":
        (gd / "shallow").write_text(base + "\n")
    path = {".git": gd, "loose-directory": _loose(src, "HEAD").parent, "loose-object": _loose(src, "HEAD"),
            "ref-file": gd / "refs" / "heads" / "main",
            "pack-file": next(iter((gd / "objects" / "pack").glob("*.pack")), None)}.get(what, gd / what)
    _swap_for_link(path, tmp_path)
    _refused(src, base, tmp_path)


@pytest.mark.parametrize("rel", ["objects/pack/pack-0000000000000000000000000000000000000000.pack", "refs/heads/pipe", "packed-refs"])
def test_a_fifo_is_refused_without_blocking(source, tmp_path, rel):
    src, base = source
    os.mkfifo(src / ".git" / rel)
    _refused(src, base, tmp_path)


def test_a_reference_tree_deeper_than_the_cap_is_refused(source, tmp_path):
    src, base = source
    deep = src / ".git" / "refs" / Path(*["x"] * (gitscratch.MAX_DEPTH + 1))
    deep.mkdir(parents=True)
    _refused(src, base, tmp_path)


@pytest.mark.parametrize("cap", ["MAX_COPY_BYTES", "MAX_ENTRIES"])
def test_a_source_past_a_copy_cap_is_refused(source, tmp_path, monkeypatch, cap):
    src, base = source
    monkeypatch.setattr(gitscratch, cap, 5)
    with pytest.raises(gitscratch.ScratchError, match="larger than"):
        gitscratch.scratch_commit(src, base, PATCH, tmp_path / "scratch")
    assert not os.path.lexists(tmp_path / "scratch")


def test_a_git_that_hangs_is_stopped_and_leaves_nothing(source, tmp_path, monkeypatch):
    src, base = source
    (tmp_path / "bin").mkdir()
    fake = tmp_path / "bin" / "git"
    fake.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(30)\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(gitscratch, "TIMEOUT", 0.5)
    with pytest.raises(gitsafe.GitTimeout):
        gitscratch.scratch_commit(src, base, PATCH, tmp_path / "scratch")
    assert not os.path.lexists(tmp_path / "scratch")


def test_read_only_stays_read_only():
    assert not {"apply", "read-tree", "write-tree", "commit-tree", "init", "clone"} & gitsafe.READ_ONLY


def test_a_base_without_a_readable_date_is_refused(source, tmp_path):
    src, base = source
    body = _g(src, "cat-file", "commit", base).replace(b"> 1700000000 +0200", b"> nonsense")
    forged = _g(src, "hash-object", "-t", "commit", "-w", "--literally", "--stdin", stdin=body).decode().strip()
    with pytest.raises(gitscratch.ScratchError, match="date"):
        gitscratch.scratch_commit(src, forged, PATCH, tmp_path / "scratch")
    assert not os.path.lexists(tmp_path / "scratch")


# --- the layers behind the walk's own checks (a swap between the check and the open) --------------------------------------


def _dir_fd(path: Path) -> int:
    return os.open(path, os.O_RDONLY | os.O_DIRECTORY)


def test_the_open_refuses_a_link_even_if_the_walk_saw_a_file(tmp_path):
    (tmp_path / "real").write_text("x")
    (tmp_path / "link").symlink_to(tmp_path / "real")
    fd = _dir_fd(tmp_path)
    with pytest.raises(gitsafe.UnsafeRepository):
        gitscratch._open("link", fd, 0)
    assert os.close(gitscratch._open("real", fd, 0)) is None
    os.close(fd)


def test_the_file_copy_refuses_a_fifo_the_walk_saw_as_a_file_without_blocking(tmp_path):
    os.mkfifo(tmp_path / "pipe")
    out = tmp_path / "out"
    out.mkdir()
    fd = _dir_fd(tmp_path)
    with pytest.raises(gitsafe.UnsafeRepository):
        gitscratch._Copy(out).file(fd, ("pipe",))
    os.close(fd)


def test_every_git_call_has_the_hardened_argv_and_a_private_environment(source, tmp_path, monkeypatch):
    src, base = source
    seen = []
    real = subprocess.run
    monkeypatch.setattr(gitscratch.subprocess, "run", lambda argv, **kw: seen.append((argv, kw)) or real(argv, **kw))
    monkeypatch.setenv("GIT_SSH_COMMAND", "evil")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    made = gitscratch.scratch_commit(src, base, PATCH, tmp_path / "scratch")
    hardened = gitsafe.command(made.repo)
    subs = [argv[argv.index("-C") + 2] for argv, _ in seen]
    assert subs == ["rev-parse", "cat-file", "read-tree", "apply", "write-tree", "commit-tree"]
    for argv, kw in seen:
        assert argv[:argv.index("-C")] == hardened[:hardened.index("-C")]
        assert not kw.get("shell") and kw["timeout"] == gitscratch.TIMEOUT
        env = kw["env"]
        assert env["GIT_DIR"] == str(made.repo.resolve()) and env["GIT_INDEX_FILE"].startswith(str(made.repo.resolve()))
        assert "GIT_SSH_COMMAND" not in env and "GIT_CONFIG_COUNT" not in env
        assert env["GIT_ALLOW_PROTOCOL"] == "none" and env["GIT_NO_LAZY_FETCH"] == "1" and env["GIT_CONFIG_GLOBAL"] == os.devnull


# --- security review: nested bare source, wrong-typed entries, copy deadline, write limit --------------------------------------


def test_a_bare_source_under_a_worktree_is_copied_not_the_worktrees_repository(tmp_path):
    outer = tmp_path / "outer"
    outer_base = _make(outer)
    _g(tmp_path, "clone", "-q", "--bare", str(outer), str(outer / "nested.git"))
    (outer / "x").write_text("x")
    _g(outer, "add", "x")
    _g(outer, "commit", "-q", "-m", "only in the outer repository")
    only_outer = _g(outer, "rev-parse", "HEAD").decode().strip()
    made = gitscratch.scratch_commit(outer / "nested.git", outer_base, PATCH, tmp_path / "scratch")
    assert "a.py" in _files(made)
    with pytest.raises(gitscratch.UnknownBase):                                  # the outer repository's own commit is not in the source
        gitscratch.scratch_commit(outer / "nested.git", only_outer, PATCH, tmp_path / "scratch2")


def test_a_scratch_under_a_dot_git_file_is_readable(source, tmp_path):
    src, base = source
    (tmp_path / "wt").mkdir()
    (tmp_path / "wt" / ".git").write_text("gitdir: /nowhere\n")
    made = gitscratch.scratch_commit(src, base, PATCH, tmp_path / "wt" / "scratch")
    assert "new.py" in _files(made)


@pytest.mark.parametrize("name,kind", [("refs", "file"), ("objects", "file"), ("packed-refs", "dir"), ("shallow", "dir")])
def test_a_top_level_entry_of_the_wrong_type_is_refused_typed(source, tmp_path, name, kind):
    src, base = source
    path = src / ".git" / name
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()
    path.mkdir() if kind == "dir" else path.write_text("x")
    with pytest.raises(gitsafe.UnsafeRepository) as e:
        gitscratch.scratch_commit(src, base, PATCH, tmp_path / "scratch")
    assert str(tmp_path) not in str(e.value)
    assert not os.path.lexists(tmp_path / "scratch")


def test_the_copy_has_a_deadline(source, tmp_path, monkeypatch):
    src, base = source
    monkeypatch.setattr(gitscratch, "COPY_DEADLINE", -1)
    with pytest.raises(gitsafe.GitTimeout):
        gitscratch.scratch_commit(src, base, PATCH, tmp_path / "scratch")
    assert not os.path.lexists(tmp_path / "scratch")


def test_a_git_call_cannot_write_a_file_past_the_write_limit(source, tmp_path, monkeypatch):
    src, base = source
    marker = tmp_path / "wrote"
    (tmp_path / "bin").mkdir()
    fake = tmp_path / "bin" / "git"
    fake.write_text(f"#!{sys.executable}\nimport signal\nsignal.signal(signal.SIGXFSZ, signal.SIG_IGN)\n"
                    f"try:\n    open({str(marker)!r}, 'wb').write(b'x' * 5000)\n    print('written')\nexcept OSError as e:\n    print('refused')\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(gitscratch, "MAX_WRITE_BYTES", 1000)
    with pytest.raises(gitscratch.ScratchError):
        gitscratch.scratch_commit(src, base, PATCH, tmp_path / "scratch")
    assert marker.stat().st_size == 1000                                           # cut at the limit, not 5000


def test_a_huge_commit_object_is_not_read_whole_into_the_process(source, tmp_path, monkeypatch):
    src, base = source
    body = _g(src, "cat-file", "commit", base) + b"\n" + b"m" * 300_000
    fat = _g(src, "hash-object", "-t", "commit", "-w", "--literally", "--stdin", stdin=body).decode().strip()
    got = []
    real = gitscratch._run
    monkeypatch.setattr(gitscratch, "_run", lambda *a, **kw: got.append(len(out := real(*a, **kw))) or out)
    made = gitscratch.scratch_commit(src, fat, _new_file("n"), tmp_path / "scratch")           # the date is in the header: still read
    assert made.base == fat and max(got) <= gitscratch.MAX_HEADER_BYTES
