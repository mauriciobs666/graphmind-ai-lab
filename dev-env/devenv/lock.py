"""The lock that `start` and `stop` share, so that they never overlap."""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import time
from collections.abc import Callable
from pathlib import Path

from devenv.folder import private_folder


UNNAMED = "another dev-env"


class Busy(RuntimeError):
    """Another `dev-env` still held the lock at the limit; nothing was done."""

    def __init__(self, waited: dict):
        super().__init__(f"another dev-env ({waited['for'][-1]}) is still running after "
                         f"{waited['seconds']:.0f} s")
        self.waited = waited


class Lock:
    """`with Lock(path, "start", limit_s, say) as lock`. The kernel drops it with its holder.

    The file says who holds it, for the one that waits. `waited` is None, or
    {"for": ["stop", ...], "seconds": s}: the commands waited for, in order.
    No child inherits it: the descriptor is closed when another program is executed.
    """

    def __init__(self, path: Path, command: str, limit_s: float,
                 say: Callable[[str], None] = lambda text: None):
        self.path, self.command, self.limit_s, self.say = path, command, limit_s, say
        self.waited: dict | None = None
        self._fd = -1

    def __enter__(self) -> Lock:
        private_folder(self.path.parent)
        self._fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
        began = time.monotonic()
        while True:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                elapsed = time.monotonic() - began
                self._waiting(elapsed)
            if elapsed >= self.limit_s:
                os.close(self._fd)
                raise Busy(self.waited)
            time.sleep(0.1)
        if self.waited:
            self.waited["seconds"] = round(time.monotonic() - began, 1)
        self._write(json.dumps({"command": self.command, "pid": os.getpid()}))
        return self

    def __exit__(self, *_) -> None:
        self._write("")
        os.close(self._fd)

    def _waiting(self, seconds: float) -> None:
        holder = self._holder()
        if self.waited is None:
            self.waited = {"for": [holder], "seconds": seconds}
            self.say(f"waiting for {_article(holder)} that is still running "
                     f"(at most {self.limit_s:.0f} s)")
        self.waited["seconds"] = round(seconds, 1)
        if holder not in (self.waited["for"][-1], UNNAMED):  # unnamed: the moment between two of them
            if self.waited["for"][-1] == UNNAMED:  # it had not written its name yet
                self.waited["for"].pop()
            self.waited["for"].append(holder)

    def _holder(self) -> str:
        try:
            command = json.loads(os.pread(self._fd, 200, 0))["command"]
        except (ValueError, KeyError, TypeError):
            command = None
        return command if command in ("start", "stop") else UNNAMED

    def _write(self, text: str) -> None:
        with contextlib.suppress(OSError):  # a full disk: who holds it is then not told, and it holds
            os.ftruncate(self._fd, 0)
            os.pwrite(self._fd, text.encode(), 0)


def _article(holder: str) -> str:
    return {"start": "another start", "stop": "a stop"}.get(holder, holder)


def is_held(path: Path) -> bool:
    """Whether somebody holds a lock on the file, read from the kernel's list. Trying the lock
    instead would hold it for a moment, and a `flock -n` launch in that moment would give up."""
    try:
        found = os.stat(path)
        rows = Path("/proc/locks").read_text().splitlines()
    except OSError:
        return False
    device = f"{os.major(found.st_dev):02x}:{os.minor(found.st_dev):02x}:{found.st_ino}"
    return any(row.split()[1] == "FLOCK" and row.split()[5] == device
               for row in rows if "->" not in row)


def holder(path: Path) -> dict | None:
    """Who holds the lock now, without taking it: {"command": "start" | "stop" | None, "pid"}, both
    None when it has not said so yet. None: nobody."""
    if not is_held(path):
        return None
    try:
        said = json.loads(path.read_text())
        command, pid = said["command"], said["pid"]
    except (OSError, ValueError, KeyError, TypeError):
        return {"command": None, "pid": None}
    return {"command": command if command in ("start", "stop") else None,
            "pid": pid if isinstance(pid, int) else None}


def holders(path: Path) -> list[int]:
    """The processes that took a lock on the file and hold it now, from the kernel's list."""
    try:
        found = os.stat(path)
        rows = [r.split() for r in Path("/proc/locks").read_text().splitlines() if "->" not in r]
    except OSError:
        return []
    device = f"{os.major(found.st_dev):02x}:{os.minor(found.st_dev):02x}:{found.st_ino}"
    return [int(r[4]) for r in rows if r[1] == "FLOCK" and r[5] == device]
