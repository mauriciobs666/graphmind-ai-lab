"""Making both falkor-chat servers refuse new work, and waiting until they have finished what they
have (plan 3.5, step 4). The other side is `falkor-chat/server/falkorchat/inflight.py`."""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass

from devenv import broker, identity, probe
from devenv.clock import Clock
from devenv.config import BROKER, Config
from devenv.folder import private_folder

KINDS = {"requests": ("request", "requests"), "mcpJobs": ("background job", "background jobs"),
         "sweep": ("workflow sweep", "workflow sweeps")}

QUIET_S = 5          # a server that answers now and then is asked again within this


class DrainFile:
    """While it exists the servers refuse new work. Only the holder of the lock may touch it."""

    def __init__(self, cfg: Config):
        self.path = cfg.drain_file

    def create(self) -> None:
        private_folder(self.path.parent)
        if os.path.lexists(self.path):  # left behind; a link in its place could point nowhere
            os.unlink(self.path)
        os.close(os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600))

    def remove(self) -> str | None:
        """What to tell the owner when it is still there."""
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass
        except OSError as exc:
            return (f"the drain file {self.path} could not be removed ({exc.strerror}): the servers refuse "
                    "new work until `dev-env start` clears it")
        return None


@dataclass(frozen=True)
class Reply:
    """What a server says of its work on /health."""

    counts: Mapping[str, int]
    draining: bool

    @property
    def unfinished(self) -> str:
        """For the owner, or "" when there is nothing."""
        return ", ".join(f"{n} {KINDS.get(kind, (kind, kind))[n != 1]}" for kind, n in self.counts.items() if n)


def read(body: bytes) -> Reply | None:
    """None: it does not say, which is never "nothing"."""
    try:
        said = json.loads(body)
        counts, draining = said["inFlight"], said["draining"]
        sound = KINDS.keys() <= counts.keys() and all(type(n) is int and n >= 0 for n in counts.values())
    except (ValueError, LookupError, TypeError, AttributeError):
        return None
    return Reply(counts, draining is True) if sound else None


@dataclass(frozen=True)
class Drained:
    confirmed: bool      # one reply said both: it refuses new work, and nothing is unfinished
    seen: str = ""       # otherwise, for the owner: what was seen last


def wait(cfg: Config, env: Mapping[str, str], servers: Mapping[str, identity.Process | None]) -> dict[str, Drained]:
    """Reads all of them at the same time, for `cfg.drain_wait_s` together. The drain file exists. The broker
    can be one of them; it knows nothing of the file and goes on taking calls."""
    clock, found = Clock(cfg.drain_wait_s), {}

    def one(name: str, process: identity.Process | None) -> None:
        found[name] = (_until_no_calls(cfg, env, clock) if name == BROKER
                       else _until_finished(cfg, env, name, process.pid, clock))
    # Daemon threads: Ctrl-C ends the command, and each read ends with the clock.
    threads = [threading.Thread(target=one, args=item, daemon=True) for item in servers.items()]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return {name: found.get(name, Drained(False, "it could not be read")) for name in servers}


def calls(n: int) -> str:
    return f"{n} open call{'' if n == 1 else 's'}"


def _until_no_calls(cfg: Config, env: Mapping[str, str], clock: Clock) -> Drained:
    seen = ""
    while clock.left():
        now = broker.look(cfg, env, clock.left(cfg.command_limit_s))
        if now.kind in (broker.DOWN, broker.NOT_YET):
            return Drained(False, "it ended by itself meanwhile")
        if now.kind == broker.ELSEWHERE:
            return Drained(False, f"{now.what}is left alone")
        if now.kind == broker.RUNNING and now.reply.calls == 0:
            return Drained(True)
        if clock.left() or not seen:  # the last question is cut off by the end
            some = now.kind == broker.RUNNING and now.reply.calls
            seen = calls(some) if some else now.what or CANNOT_SAY
        time.sleep(clock.left(cfg.drain_pause_s))
    return Drained(False, seen)


CANNOT_SAY = "it cannot say how many calls are open"


def _until_finished(cfg: Config, env: Mapping[str, str], name: str, pid: int, clock: Clock) -> Drained:
    """One read at a time, which may last until the end: a server is silent for 30 s behind a search
    whose model does not answer, and more questions would only queue behind it."""
    seen, silent = "", time.monotonic()
    while clock.left():
        now = identity.find(cfg, name, env)
        if now.kind != identity.OURS or now.process.pid != pid:
            return Drained(False, "it ended by itself meanwhile")
        answer = probe.http_get(cfg.port(name), "/health", clock.left())
        if not answer:  # the last read is cut off by the end, which says nothing about the server
            time.sleep(clock.left(cfg.drain_pause_s))
            continue
        reply, silent = read(answer[1]), time.monotonic()
        if answer[0] not in (200, 503):  # 503: its database does not answer, and it counts all the same
            seen = f"it answers HTTP {answer[0]}"
        elif not reply:
            seen = "its reply does not say what is unfinished"
        elif not reply.draining:
            seen = "it does not refuse new work"
        elif reply.unfinished:
            seen = f"still unfinished: {reply.unfinished}"
        else:
            return Drained(True)
        time.sleep(clock.left(cfg.drain_pause_s))
    quiet = time.monotonic() - silent
    if not seen or quiet > QUIET_S:
        seen = f"{seen}, then no answer for {quiet:.0f} s" if seen else "no answer"
    return Drained(False, seen)
