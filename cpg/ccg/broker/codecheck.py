"""Whether the broker's own code is the code of the last commit (``docs/plans/simple-hosted-key.md`` §3.6). While it is not,
hosted use is paused: a line added for a test could otherwise write the owner's key to the log.

What counts: every ``.py`` file in this folder and the files of `OTHERS`. Their bytes are compared with ``git ls-tree HEAD``, so
neither the index nor a setting that converts or hides a change matters. The broker asks this about itself once, after it
loaded all its modules. Found changed, it stays paused until it is started again; what it asks later only words the remedy.
"""
from __future__ import annotations

import hashlib
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Callable, Iterable

from ccg import gitsafe

ROOT = Path(__file__).resolve().parents[3]
FOLDER = "cpg/ccg/broker"
#: the other ``ccg`` modules that the broker and its entry point load, the script, and what limits a manifest
OTHERS = ("cpg/ccg/__init__.py", "cpg/ccg/gitsafe.py", "cpg/ccg/globs.py", "cpg/ccg/manifest.py", "cpg/ccg/sysname.py",
          "cpg/ccg/schemas/egress-v1.schema.json", "cpg/ccg/schemas/system-manifest-v1.schema.json", "cpg/infra/ccg-broker.sh")
GIT_LIMIT_S = 3.0

_THEN = "run `cpg/infra/ccg-broker.sh restart`; an agent may do this."
CHANGED = f"hosted use is paused: the broker's code has uncommitted changes. Commit them, then {_THEN}"
CLEAN_AGAIN = f"hosted use is paused since the broker was started. Its code has no uncommitted changes now: {_THEN}"


def committed(root: "str | os.PathLike[str]", paths: Iterable[str], timeout: float = GIT_LIMIT_S) -> dict[str, str]:
    """``{path: object id}`` of the regular files at and below ``paths`` in the last commit. Raises what `gitsafe.git` raises."""
    found = {}
    for entry in gitsafe.git(root, "ls-tree", "-r", "-z", "HEAD", paths=paths, timeout=timeout).split(b"\0")[:-1]:
        about, _, name = entry.partition(b"\t")
        mode, _, object_id = about.decode("ascii").split(" ")
        found[os.fsdecode(name)] = object_id if mode.startswith("100") else ""
    return found


def is_content_of(path: "str | os.PathLike[str]", object_id: str) -> bool:
    """Whether ``path`` is a regular file, not a link, with exactly the bytes of that git object."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
        with os.fdopen(fd, "rb") as file:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return False
            data = file.read()
    except OSError:
        return False
    digest = hashlib.sha256 if len(object_id) == 64 else hashlib.sha1
    return digest(b"blob %d\0" % len(data) + data).hexdigest() == object_id


def _python_files(root: Path) -> set[str]:
    return {os.path.relpath(os.path.join(folder, name), root)
            for folder, folders, names in os.walk(root / FOLDER) for name in [*folders, *names] if name.endswith(".py")}


def changed_files(root: "str | os.PathLike[str]" = ROOT, timeout: float = GIT_LIMIT_S) -> list[str]:
    """The files of the list that are changed, new or deleted since the last commit. Raises what `gitsafe.git` raises."""
    root = Path(root)
    then = committed(root, (FOLDER, *OTHERS), timeout)
    counted = {name for name in then if name.endswith(".py")} | _python_files(root) | set(OTHERS)
    return sorted(name for name in counted if not is_content_of(root / name, then.get(name, "")))


def loaded_files() -> list[str]:
    """Where this process's ``ccg`` modules come from."""
    return [module.__file__ for name, module in list(sys.modules.items())
            if name.split(".")[0] == "ccg" and getattr(module, "__file__", None)]


def _not_listed(root: Path, loaded: Iterable[str]) -> "str | None":
    for file in loaded:
        name = os.path.relpath(os.path.realpath(file), os.path.realpath(root))
        if name not in OTHERS and not (name.startswith(FOLDER + "/") and name.endswith(".py")):
            return file if name.startswith("..") else name
    return None


def _what_git_said(exc: Exception) -> str:
    said = exc.stderr.decode("utf-8", "replace") if isinstance(exc, subprocess.CalledProcessError) else str(exc)
    return clean(said, 110)


def clean(text: str, limit: int) -> str:
    """One printable line of at most ``limit`` characters."""
    line = "".join(c if c.isprintable() else "?" for c in " ".join(text.split()))
    return line if len(line) <= limit else line[:limit - 3] + "..."


def pause_cause(root: "str | os.PathLike[str]" = ROOT, *, loaded: Iterable[str] = (), timeout: float = GIT_LIMIT_S,
                log: Callable[[str], None] = lambda _message: None) -> "str | None":
    """Why hosted use is paused, with the remedy, in at most 300 characters; None when the code is that of the last commit.
    ``loaded`` are the files of the asking process's ``ccg`` modules: one that the check does not cover is a cause as well."""
    if other := _not_listed(Path(root), loaded):
        return (f"hosted use is paused: the broker loaded {clean(other, 100)}, which is not among the files that "
                "`cpg/ccg/broker/codecheck.py` compares with the last commit.")
    try:
        changed = changed_files(root, timeout)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return ("hosted use is paused: git cannot say whether the broker's code has uncommitted changes "
                f"({_what_git_said(exc)}). Once it can, {_THEN}")
    if changed:
        log(f"changed since the last commit: {clean(', '.join(changed), 1000)}")
        return CHANGED
    return None
