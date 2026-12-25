"""The shutdown mark (plan 3.5): the id of a main database that was told to shut down and may still do
so. `stop` writes it just before it says so, and removes it when the outcome is known; `start` finds
it after a `stop` that could not wait for the end, or was killed."""

from __future__ import annotations

import os
import time

from devenv import identity, probe
from devenv.clock import Clock
from devenv.config import DATABASE, Config
from devenv.folder import private_folder

PINGS = 3        # answered one after the other, and the shutdown that came before them is not coming
APART_S = 1


def write(cfg: Config, container: str) -> None:
    path = cfg.shutdown_mark_file
    private_folder(path.parent)
    new = path.with_name(f"{path.name}.new")
    if os.path.lexists(new):
        os.unlink(new)
    with open(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600), "w") as f:
        f.write(container)
    os.replace(new, path)  # never half an id


def read(cfg: Config) -> str | None:
    try:
        return cfg.shutdown_mark_file.read_text(errors="replace").strip()
    except FileNotFoundError:
        return None


def remove(cfg: Config) -> None:
    cfg.shutdown_mark_file.unlink(missing_ok=True)


MAY_STILL = "an earlier stop may still complete: the database was told to shut down and has not"


def settle(cfg: Config, find, limit_s: float) -> str | None:
    """Before `start` believes the main database: waits until a shutdown that is still on its way has
    come or is known not to. Why it is not ready, or None. `find`: the look of `start`."""
    container = read(cfg)
    if container is None:
        return None
    limit, answered = Clock(limit_s), 0
    while True:
        found = find(DATABASE)
        if found.kind == identity.UNKNOWN:
            return found.what
        if not found.container or found.container.id != container:  # it has gone, or it never was this one
            remove(cfg)
            return None
        if answered == PINGS:  # by the same container: it has just been looked at again
            remove(cfg)
            return None
        if not limit.left():
            return MAY_STILL
        pong = found.kind == identity.OURS and probe.redis(cfg.db_port, "PING", timeout_s=limit.left(10)) == "+PONG"
        answered = answered + 1 if pong else 0
        time.sleep(limit.left(APART_S if pong else cfg.poll_s))
