"""Last change of each document: its newest commit date, or its file time while uncommitted
(plan `docs/plans/dashboard4.md` 2.5).

Six read-only git calls per cycle (`rev-parse` twice, `config`, `log`, `ls-files`, `diff-index`)
over the documents' directories, never one per file. They ask: is this a full repository whose
top level is the root (`rev-parse`); what is the newest commit date of every path (`log`); which
documents are modified or untracked (`ls-files -m -o`, dated by file time, since a
commit-only rule would call active uncommitted work stale). Every call is an argv list with no
shell, `--literal-pathspecs` and a `--` before the pathspecs, under an environment built from
scratch (never `os.environ`), stdin closed, its own process group, one deadline for the six and
a cap on what is read.

A document with any untrustworthy commit date reads "not recorded" (strict: an older good
date is never substituted).
A fact that cannot be trusted is `None` ("not recorded"), never a guess: no `.git` entry, a
shallow clone, a root nested in another repository, an unparsable or naive date, a stamp before
2000 or more than 3600 s after `wall()`. A stamp is rejected, not clamped to "now" (root
`REVIEW.md`). A failure becomes a closed `ReasonClass` on the result; nothing raises into the
check. The second (and only other) module that imports `subprocess`; it never writes: the five
verbs are `rev-parse`, `config`, `log`, `ls-files` and `diff-index`,
pinned by `tests/test_gitdates.py`.
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import signal
import stat
import subprocess
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from dashboard.config import DEFAULT_PATH
from dashboard.model import ReasonClass

LOG = logging.getLogger("dashboard.gitdates")

ALLOWED_VERBS = frozenset({"rev-parse", "log", "ls-files", "diff-index", "config"})
MAX_OUTPUT = 4 * 1024 * 1024  # stdout bytes read from one call; more is a failure
MAX_BUDGET_S = 5.0
MAX_FUTURE_S = 3600.0  # a stamp further ahead of `wall()` is not recorded
EARLIEST = datetime(2000, 1, 1, tzinfo=UTC)
# git settings forced on every call: no quoting of non-ASCII names, no fsmonitor hook, no
# signature verification (it would run gpg).
_FORCED_CONFIG = (
    "core.quotePath=false",
    "core.fsmonitor=false",
    "log.showSignature=false",
    "core.excludesFile=/dev/null",  # the user-level ignore file must not hide a document
)


@dataclass(frozen=True)
class GitDates:
    """`changed[path]` is a timezone-aware UTC datetime, or `None` for "not recorded"."""

    changed: Mapping[str, datetime | None]
    failure: ReasonClass | None = None  # set when git could not be used (a notice is owed)
    notes: tuple[str, ...] = field(default=())  # why dates are quietly absent (log only)


class _Failure(Exception):
    def __init__(self, reason: ReasonClass, raw: str = "") -> None:
        super().__init__(reason)
        self.reason: ReasonClass = reason
        self.raw = raw


def git_env(path: str = DEFAULT_PATH, home: str | None = None) -> dict[str, str]:
    """From scratch: every `GIT_*`, `LD_*`, `PAGER` and proxy variable of the parent is absent."""
    return {
        "PATH": path,
        "HOME": home if home is not None else os.path.expanduser("~"),
        "LC_ALL": "C",
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
    }


def build_argv(
    git: str,
    verb: str,
    *args: str,
    pathspecs: Sequence[str] = (),
    extra_config: Sequence[str] = (),
) -> list[str]:
    """The one place an argv is made; a verb outside `ALLOWED_VERBS` is a programming error.

    `config` is allowed only as a read (`--get-regexp`)."""
    if verb not in ALLOWED_VERBS:
        raise ValueError(f"git verb not allowed: {verb}")
    if verb == "config" and args[:3] != ("-z", "--name-only", "--get-regexp"):
        raise ValueError("git config is only allowed as a name listing")
    argv = [git, "--no-pager", "--no-optional-locks", "--no-replace-objects", "--literal-pathspecs"]
    for setting in (*_FORCED_CONFIG, *extra_config):
        argv += ["-c", setting]
    argv += [verb, *args]
    if verb != "config":  # `git config` takes no pathspecs, and a trailing `--` breaks it
        argv += ["--", *pathspecs]
    return argv


def filter_overrides(names: bytes) -> list[str] | None:
    """`-c` settings that disable every configured filter driver, from `git config -z
    --name-only` output; `None` when a name cannot be neutralised safely (not recorded).

    A repository's `filter.<name>.clean|smudge|process` is a program git runs when it compares a
    file's content (`ls-files -m` on a touched file), so each one is emptied before any call
    that could reach it. A driver name may contain dots; the variable is the last component."""
    drivers: set[str] = set()
    for key in names.decode("utf-8", errors="replace").split("\0"):
        if not key:
            continue
        driver, _, _var = key.removeprefix("filter.").rpartition(".")
        if not key.startswith("filter.") or not driver or "=" in driver or "\n" in driver:
            return None  # a name `-c` cannot carry: do not run git over it
        drivers.add(driver)
    out: list[str] = []
    for driver in sorted(drivers):
        out += [f"filter.{driver}.{v}=" for v in ("clean", "smudge", "process")]
        out.append(f"filter.{driver}.required=false")
    return out


def _run(
    argv: list[str],
    env: Mapping[str, str],
    cwd: Path,
    deadline: float,
    ok_codes: Sequence[int] = (0,),
) -> bytes:
    try:
        proc = subprocess.Popen(  # noqa: S603 - argv list, no shell, fixed verbs
            argv,
            env=dict(env),
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as exc:
        raise _Failure("unexpected", f"cannot start {argv[0]}: {exc!r}") from None
    chunks: list[bytes] = []
    state = {"total": 0, "over": False}

    def pump() -> None:
        assert proc.stdout is not None
        try:
            while chunk := proc.stdout.read1(65536):
                state["total"] += len(chunk)
                if state["total"] > MAX_OUTPUT:
                    state["over"] = True
                    return
                chunks.append(chunk)
        except (OSError, ValueError):
            pass

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    try:
        reader.join(max(0.0, deadline - time.monotonic()))
        if reader.is_alive():
            raise _Failure("timeout", "git timed out")
        if state["over"]:
            raise _Failure("unexpected", "git output over the cap")
        try:
            code = proc.wait(max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            raise _Failure("timeout", "git did not exit") from None
        if code not in ok_codes:
            raise _Failure("unexpected", f"git exited {code}")
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)  # the call is done or abandoned: the group goes
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait()
        if proc.stdout is not None:
            proc.stdout.close()
    return b"".join(chunks)


def _in_bounds(stamp: datetime, now: float) -> bool:
    return EARLIEST <= stamp <= datetime.fromtimestamp(now + MAX_FUTURE_S, UTC)


def _commit_stamp(text: str, now: float) -> datetime | None:
    try:
        stamp = datetime.fromisoformat(text.strip())
    except ValueError:
        return None
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        return None
    stamp = stamp.astimezone(UTC)
    return stamp if _in_bounds(stamp, now) else None


def _file_stamp(path: Path, now: float) -> tuple[bool, datetime | None]:
    """(file exists, stamp or None when out of bounds)."""
    try:
        st = path.lstat()
    except OSError:
        return False, None
    if not stat.S_ISREG(st.st_mode) and not stat.S_ISLNK(st.st_mode):
        return False, None
    mtime = st.st_mtime
    if not math.isfinite(mtime) or not math.isfinite(now):
        return True, None
    try:
        stamp = datetime.fromtimestamp(mtime, UTC)
    except (OverflowError, OSError, ValueError):
        return True, None
    return True, stamp if _in_bounds(stamp, now) else None


def _parse_log(out: bytes, now: float) -> dict[str, datetime | None]:
    """Newest committer date per path over every commit listed (log order is not date order).

    One untrustworthy date (future, naive, before 2000) makes the path "not recorded": an older
    good one is never substituted for it."""
    newest: dict[str, datetime | None] = {}
    text = out.decode("utf-8", errors="replace")
    for block in text.split("\0")[1:]:
        date_line, _, names = block.partition("\n")
        stamp = _commit_stamp(date_line, now)
        for name in names.split("\n"):
            if not name:
                continue
            if name not in newest:
                newest[name] = stamp
            elif newest[name] is None or stamp is None:
                newest[name] = None
            else:
                newest[name] = max(newest[name], stamp)
    return newest


def _dirs_of(paths: Iterable[str]) -> list[str]:
    return sorted({PurePosixPath(p).parent.as_posix() for p in paths})


def last_changes(
    root: Path,
    doc_paths: Iterable[str],
    git: str = "git",
    wall: Callable[[], float] = time.time,
    timeout_s: float = 10.0,
    *,
    path: str = DEFAULT_PATH,
    home: str | None = None,
) -> GitDates:
    """Last change of each repo-relative document path; never raises."""
    paths = sorted(set(doc_paths))
    missing: dict[str, datetime | None] = dict.fromkeys(paths)
    if not paths:
        return GitDates(missing)
    root = Path(root)
    try:
        return _last_changes(root, paths, git, wall, timeout_s, path, home)
    except _Failure as failure:
        LOG.warning("git read failed (%s): %s", failure.reason, failure.raw[-1000:])
        return GitDates(missing, failure.reason)
    except Exception:  # noqa: BLE001 - a read never raises into the check
        LOG.exception("git read crashed")
        return GitDates(missing, "unexpected")


def _last_changes(
    root: Path,
    paths: list[str],
    git: str,
    wall: Callable[[], float],
    timeout_s: float,
    path: str,
    home: str | None,
) -> GitDates:
    missing: dict[str, datetime | None] = dict.fromkeys(paths)
    if not os.path.lexists(root / ".git"):  # a file (a worktree) or a directory
        return GitDates(missing, notes=("no .git at the root",))
    exe = shutil.which(git, path=path)
    if exe is None:
        raise _Failure("invalid-config", f"no {git!r} on PATH={path}")
    env = git_env(path, home)
    deadline = time.monotonic() + min(MAX_BUDGET_S, max(0.1, timeout_s / 2))
    now = wall()
    try:
        datetime.fromtimestamp(now + MAX_FUTURE_S, UTC)
    except (OverflowError, OSError, ValueError, TypeError):
        return GitDates(missing, notes=("the clock is not a usable time",))  # NaN, inf, huge
    dirs = _dirs_of(paths)

    head = _run(
        build_argv(exe, "rev-parse", "--is-shallow-repository", "--show-toplevel"),
        env,
        root,
        deadline,
    ).decode("utf-8", errors="replace")
    lines = head.split("\n")
    if lines[0].strip() != "false":
        return GitDates(missing, notes=("shallow repository",))
    toplevel = lines[1].strip() if len(lines) > 1 else ""
    if not toplevel or Path(toplevel).resolve() != root.resolve():
        return GitDates(missing, notes=("root is not the repository top level",))

    unborn = _run(
        build_argv(exe, "rev-parse", "--verify", "--quiet", "HEAD"), env, root, deadline, (0, 1)
    )
    if not unborn.strip():  # exit 1 and no output: a repository with no commit yet
        return GitDates(missing, notes=("no commit yet",))
    names = _run(
        build_argv(exe, "config", "-z", "--name-only", "--get-regexp", r"^filter\."),
        env,
        root,
        deadline,
        (0, 1),  # 1: no filter configured
    )
    drivers = filter_overrides(names)
    if drivers is None:
        return GitDates(missing, notes=("a filter driver name cannot be neutralised",))

    committed = _parse_log(
        _run(
            build_argv(
                exe,
                "log",
                "--no-renames",
                "--no-ext-diff",
                "--format=%x00%cI",
                "--name-only",
                pathspecs=dirs,
                extra_config=drivers,
            ),
            env,
            root,
            deadline,
        ),
        now,
    )
    dirty_out = _run(
        build_argv(
            exe,
            "ls-files",
            "-z",
            "-m",
            "-o",
            "--exclude-standard",
            pathspecs=dirs,
            extra_config=drivers,
        ),
        env,
        root,
        deadline,
    )
    staged_out = _run(
        build_argv(
            exe,
            "diff-index",
            "--cached",
            "--name-only",
            "-z",
            "HEAD",
            pathspecs=dirs,
            extra_config=drivers,
        ),
        env,
        root,
        deadline,
    )
    dirty = {
        n
        for out in (dirty_out, staged_out)
        for n in out.decode("utf-8", errors="replace").split("\0")
        if n
    }

    result: dict[str, datetime | None] = {}
    for rel in paths:
        stamp = committed.get(rel)
        if rel in dirty:
            exists, mtime = _file_stamp(root / rel, now)
            if exists:
                # a bad file time makes the whole document "not recorded", never the older date
                stamp = None if mtime is None else max(filter(None, (stamp, mtime)))
        result[rel] = stamp
    return GitDates(result)
