"""The only git write path: a patch turned into a commit in a private copy of a hostile repository (P3 plan §3.2).

``scratch_commit(source, base, patch, dest)`` runs **no git in ``source``**. It copies the source's loose objects, packs and
refs as files into ``dest``, a new bare repository whose configuration is written here, then runs ``read-tree``,
``apply --cached``, ``write-tree`` and ``commit-tree`` there with a private index, a fixed identity and the base commit's
date, under ``gitsafe``'s environment and ``-c`` overrides. Nothing is checked out, so no filter or hook runs.

Never copied: the source's configuration, hooks, ``info/``, ``objects/info/`` (alternates, commit-graph) and index. The
source is refused (``gitsafe.UnsafeRepository``) if ``gitsafe.check_repository`` refuses it (``.git`` file, ``commondir``,
alternates, grafts), or if its object store or refs hold a symlink or a file that is not a regular one. Files are opened
relative to directory descriptors without following links, so a swap during the copy is refused too. Hard links are
copied: a local ``git clone`` makes them.

Errors are value-free and typed; ``gitsafe.GitError`` is their base.
"""
from __future__ import annotations

import os
import re
import resource
import shutil
import stat
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from ccg import gitsafe

TIMEOUT = 300                          # seconds, per git call
MAX_PATCH_BYTES = 32 * 1024 * 1024
MAX_COPY_BYTES = 8 * 1024 ** 3
MAX_ENTRIES = 1_000_000                # directory entries walked in objects/ and refs/
MAX_DEPTH = 32
COPY_DEADLINE = 600                    # seconds for the whole copy
MAX_HEADER_BYTES = 64 * 1024           # of a base commit object read for its date
MAX_WRITE_BYTES = 1024 ** 3            # per file a git call writes (RLIMIT_FSIZE)

IDENTITY = ("ccg-preview", "ccg-preview@invalid")
_OID = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_LOOSE_DIR = re.compile(r"[0-9a-f]{2}")
_LOOSE = re.compile(r"[0-9a-f]{38}|[0-9a-f]{62}")
_PACK = re.compile(r"pack-(?:[0-9a-f]{40}|[0-9a-f]{64})\.(?:pack|idx)")
_DATE = re.compile(rb"^committer [^\n]*> (\d+ [+-]\d{4})$", re.MULTILINE)
_OUTSIDE = re.compile(r"^error: (?:invalid path '|.*beyond a symbolic link)", re.MULTILINE)
_ABSENT = re.compile(r"^error: (.*): does not exist in index$", re.MULTILINE)


class ScratchError(gitsafe.GitError):
    """The scratch commit was not made."""


class PatchDoesNotApply(ScratchError):
    """The patch is not one that applies to the base tree."""


class PatchOutsideTree(ScratchError):
    """The patch names a path that is not inside the tree."""


class UnknownBase(ScratchError):
    """``base`` is not the full object id of a commit of the source."""


@dataclass(frozen=True)
class ScratchCommit:
    repo: Path          # the bare scratch repository; the caller removes it
    base: str
    commit: str
    tree: str


def scratch_commit(source, base: str, patch: bytes, dest) -> ScratchCommit:
    """``patch`` applied to commit ``base`` of ``source`` and committed in a new bare repository at ``dest``, which must not
    exist. On any failure ``dest`` is removed."""
    if not _OID.fullmatch(base):
        raise UnknownBase("the base is not a full object id")
    if len(patch) > MAX_PATCH_BYTES:
        raise ScratchError(f"the patch is larger than {MAX_PATCH_BYTES} bytes")
    gitsafe.check_repository(source)
    git_dir = gitsafe.git_dir(source)
    if git_dir is None:
        raise gitsafe.UnsafeRepository("the source is not a git repository")
    dest = Path(dest)
    real, real_git = Path(os.path.realpath(dest)), Path(os.path.realpath(git_dir))
    if real == real_git or real_git in real.parents:
        raise ScratchError("the destination is inside the source git directory")
    try:
        os.mkdir(dest, 0o700)
    except OSError as e:
        raise ScratchError("the destination cannot be created (it must not exist)") from e
    try:
        _init(dest, sha256=len(base) == 64)
        _copy_store(git_dir, dest)
        return _commit(dest, base, patch)
    except BaseException:
        shutil.rmtree(dest, ignore_errors=True)
        raise


# --- the copy -----------------------------------------------------------------------------------------------------------


def _write_new(path: Path, data: bytes) -> None:
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
        f.write(data)


def _init(dest: Path, *, sha256: bool) -> None:
    """A bare repository written by hand: ``git init`` would copy a template's hooks."""
    config = (f"[core]\n\trepositoryformatversion = {int(sha256)}\n\tbare = true\n\tlogallrefupdates = false\n"
              "\tprotectHFS = true\n\tprotectNTFS = true\n")
    if sha256:
        config += "[extensions]\n\tobjectformat = sha256\n"
    _write_new(dest / "config", config.encode())
    _write_new(dest / "HEAD", b"ref: refs/heads/ccg-scratch\n")
    for name in ("objects", "refs"):
        os.mkdir(dest / name, 0o700)


def _wanted(parts: tuple[str, ...]) -> bool:
    """Every ref; of the objects, loose objects and packs with their indexes only."""
    if parts[0] != "objects":
        return True
    if len(parts) != 3:
        return False
    _, directory, name = parts
    if directory == "pack":
        return bool(_PACK.fullmatch(name))
    return bool(_LOOSE_DIR.fullmatch(directory) and _LOOSE.fullmatch(name))


class _Copy:
    def __init__(self, dest: Path) -> None:
        self.dest, self.entries, self.bytes = dest, 0, 0
        self.until = time.monotonic() + COPY_DEADLINE

    def tick(self) -> None:
        if time.monotonic() > self.until:
            raise gitsafe.GitTimeout(f"the copy of the source ran past {COPY_DEADLINE} s")

    def walk(self, parent: int, parts: tuple[str, ...]) -> None:
        """Copy the entry ``parts[-1]`` of the directory ``parent``; a missing one is nothing to copy."""
        try:
            mode = os.stat(parts[-1], dir_fd=parent, follow_symlinks=False).st_mode
        except FileNotFoundError:
            return
        if stat.S_ISREG(mode):
            if _wanted(parts):
                self.file(parent, parts)
            return
        if not stat.S_ISDIR(mode):
            raise gitsafe.UnsafeRepository("the object store or the refs hold a symlink or a special file")
        if len(parts) > MAX_DEPTH:
            raise gitsafe.UnsafeRepository("the object store or the refs are nested too deeply")
        fd = _open(parts[-1], parent, os.O_DIRECTORY)
        try:
            for name in os.listdir(fd):
                self.entries += 1
                self.tick()
                if self.entries > MAX_ENTRIES:
                    raise ScratchError(f"the source is larger than {MAX_ENTRIES} entries")
                self.walk(fd, (*parts, name))
        finally:
            os.close(fd)

    def file(self, parent: int, parts: tuple[str, ...]) -> None:
        fd = _open(parts[-1], parent, os.O_NONBLOCK)                      # a FIFO swapped in does not block the open
        with os.fdopen(fd, "rb") as source:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise gitsafe.UnsafeRepository("the object store or the refs hold a special file")
            out = self.dest.joinpath(*parts)
            out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with os.fdopen(os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as sink:
                while chunk := source.read(1 << 20):
                    self.tick()
                    self.bytes += len(chunk)
                    if self.bytes > MAX_COPY_BYTES:
                        raise ScratchError(f"the source is larger than {MAX_COPY_BYTES} bytes")
                    sink.write(chunk)


def _open(name, parent: int | None, flags: int) -> int:
    try:
        return os.open(name, os.O_RDONLY | os.O_NOFOLLOW | flags, dir_fd=parent)
    except OSError as e:
        raise gitsafe.UnsafeRepository("a file of the object store or the refs cannot be opened without following a link") from e


def _copy_store(git_dir: Path, dest: Path) -> None:
    copy = _Copy(dest)
    fd = _open(git_dir, None, os.O_DIRECTORY)
    try:
        for name, want in (("packed-refs", stat.S_ISREG), ("shallow", stat.S_ISREG), ("refs", stat.S_ISDIR), ("objects", stat.S_ISDIR)):
            try:                                                           # refs before the objects they name
                mode = os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode
            except FileNotFoundError:
                continue
            if not want(mode) and not stat.S_ISLNK(mode):
                raise gitsafe.UnsafeRepository("an entry of the git directory is not of the type git writes it as")
            copy.walk(fd, (name,))
    finally:
        os.close(fd)


# --- the commit ---------------------------------------------------------------------------------------------------------


def _run(repo: Path, env: dict, *args: str, stdin: bytes = b"", read: int = -1) -> bytes:
    def limit() -> None:
        resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_WRITE_BYTES, MAX_WRITE_BYTES))

    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        try:
            done = subprocess.run(gitsafe.command(repo, *args), input=stdin, stdout=out, stderr=err, env=env, timeout=TIMEOUT,
                                  check=False, shell=False, preexec_fn=limit)
        except subprocess.TimeoutExpired as e:
            raise gitsafe.GitTimeout(f"git {args[0]} timed out after {TIMEOUT} s") from e
        out.seek(0)
        err.seek(0)
        if done.returncode:
            raise subprocess.CalledProcessError(done.returncode, done.args, out.read(), err.read(65536))
        return out.read(read)


def _commit(repo: Path, base: str, patch: bytes) -> ScratchCommit:
    env = gitsafe.environment()                                           # no ``GIT_*`` of the caller
    env.update(GIT_DIR=str(repo.resolve()), GIT_INDEX_FILE=str(repo.resolve() / "ccg-index"), LC_ALL="C")

    def run(*args: str, stdin: bytes = b"", read: int = -1) -> bytes:
        try:
            return _run(repo, env, *args, stdin=stdin, read=read)
        except subprocess.CalledProcessError as e:
            raise ScratchError(f"git {args[0]} failed on the scratch copy") from e

    try:
        full = run("rev-parse", "--verify", "--end-of-options", base + "^{commit}").decode().strip()
    except ScratchError as e:
        raise UnknownBase("the base is not a commit of the source") from e
    header = run("cat-file", "commit", full, read=MAX_HEADER_BYTES).split(b"\n\n", 1)[0]
    date = _DATE.search(header)
    if date is None:
        raise ScratchError("the base commit has no readable committer date")
    for who in ("AUTHOR", "COMMITTER"):
        env.update({f"GIT_{who}_NAME": IDENTITY[0], f"GIT_{who}_EMAIL": IDENTITY[1], f"GIT_{who}_DATE": "@" + date[1].decode()})

    run("read-tree", full)
    try:
        _run(repo, env, "apply", "--cached", "--whitespace=nowarn", "-", stdin=patch)
    except subprocess.CalledProcessError as e:
        raise _refusal(e.stderr.decode("utf-8", "replace")) from e
    tree = run("write-tree").decode().strip()
    commit = run("commit-tree", tree, "-p", full, "-m", "ccg preview").decode().strip()
    os.unlink(repo / "ccg-index")
    return ScratchCommit(repo, full, commit, tree)


def _refusal(stderr: str) -> ScratchError:
    """The typed error of a failed ``apply``. A rename, copy or delete *from* a path outside the tree only reads as absent."""
    outside = bool(_OUTSIDE.search(stderr)) or any(
        path.startswith("/") or {"..", ".git"} & set(path.lower().split("/")) for path in _ABSENT.findall(stderr))
    if outside:
        return PatchOutsideTree("the patch names a path outside the tree")
    return PatchDoesNotApply("the patch does not apply to the base")
