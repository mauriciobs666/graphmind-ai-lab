"""Ending the main database (plan 3.5, step 8): save, then `SHUTDOWN SAVE`, and only what is printed counts.

The exit statuses of `docker wait`, `redis-cli` and `docker exec` are no evidence: each can be 0 after a
failure (docs/reviews/dev-environment-switch-evidence/README.md). `docker stop` and `docker kill` are never
used: they end the database after a time limit even when its last save failed.
"""

from __future__ import annotations

import re
import subprocess
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from devenv import identity, mark, tools
from devenv.clock import Clock
from devenv.config import DATABASE, Config
from devenv.status import moment
from devenv.text import shown

STOPPED = "stopped"              # after a save that is proven
UNCONFIRMED = "unconfirmed"      # stopped, and whether it had saved is not known
KEPT = "kept"                    # left running
PENDING = "pending"              # told to shut down, and may still do it

BUSY = "ERR Background save already in progress"


@dataclass(frozen=True)
class Outcome:
    kind: str
    text: str                    # for the owner, to follow "Main database: "


class Ending:
    """`container`: the full id, the only handle used. `in_use()`: why it has to go on, or "", asked
    again at the last moment. `tell`: hears the outcome also when a signal cuts the wait short."""

    def __init__(self, cfg: Config, env: Mapping[str, str], container: str, in_use: Callable[[], str]):
        self.cfg, self.env, self.id, self.in_use = cfg, env, container, in_use
        self.saved_at = 0.0

    def run(self, tell: Callable[[Outcome], None]) -> None:
        trouble = self._save()
        if trouble:
            return tell(self._kept(f"left running, because {trouble}"))
        used = self.in_use()
        if used:
            return tell(self._kept(f"saved at {moment(self.saved_at)} and left running, because {used}"))
        self._shut_down(tell)

    def _kept(self, text: str) -> Outcome:
        """Not told to shut down. It can have crashed all the same, which reads like a failed save."""
        if self._there() is not False:
            return Outcome(KEPT, text)
        last = f". It was last saved at {moment(self.saved_at)}" if self.saved_at else ""
        return Outcome(UNCONFIRMED, f"it ended by itself, so its last save is not confirmed{last}")

    # The first save

    def _redis(self, limit_s: float, *words: str) -> str:
        """What redis-cli printed. An unknown reply is for the caller to refuse."""
        p = self._docker("exec", self.id, "redis-cli", *words)
        try:
            return p.communicate(timeout=max(0.01, limit_s))[0].strip()
        finally:
            _end(p)

    def _save(self) -> str:
        """Why nothing proves that its data is saved, or ""."""
        cfg, told = self.cfg, ""
        try:
            told = self._redis(cfg.command_limit_s, "CONFIG", "GET", "dir")
            if told.splitlines() != ["dir", identity.DATA_DIR]:
                return f"it does not say that it saves to its volume: {shown(told, 200) or 'no reply'}"
            limit = Clock(cfg.save_wait_s)
            while True:
                told = self._redis(limit.left(), "SAVE")
                if told == "OK":
                    self.saved_at = time.time()
                    return ""
                if told != BUSY or not limit.left():
                    return f"its save failed: {shown(told, 200) or 'no reply'}"
                time.sleep(limit.left(cfg.poll_s))
        except subprocess.TimeoutExpired as exc:
            if told == BUSY:  # the limit came during a repeat: this is still the reason
                return f"its save failed: {told}"
            return f"its save was not confirmed: no reply within {exc.timeout:.0f} s"
        except OSError as exc:
            return f"it cannot be asked to save: {exc.strerror}"

    # The shutdown

    def _shut_down(self, tell: Callable[[Outcome], None]) -> None:
        cfg, waiter, sender, outcome, sent = self.cfg, None, None, None, False
        mark.write(cfg, self.id)
        try:
            waiter = self._docker("wait", self.id)
            self._attached(waiter)
            sent, limit = True, Clock(cfg.shutdown_wait_s)
            try:
                sender = self._docker("exec", self.id, "redis-cli", "SHUTDOWN", "SAVE")
            except OSError:
                sent = False
                raise
            outcome = self._watch(waiter, sender, limit)
        finally:  # also when a signal ends the wait: the shutdown cannot be withdrawn
            said = _end(waiter)
            _end(sender)
            if not outcome and sent:
                outcome = self._last_look(said)
            if not outcome or outcome.kind != PENDING:
                mark.remove(cfg)
            tell(outcome or Outcome(KEPT, f"saved at {moment(self.saved_at)} and left running"))

    def _docker(self, *args: str) -> subprocess.Popen:
        return tools.docker([self.cfg.docker, *args], self.env)

    def _attached(self, waiter: subprocess.Popen) -> None:
        """Gives the waiter a moment to reach Docker, so that it does not come too late and a good stop
        goes unconfirmed. Only a help: nothing is concluded from it."""
        limit = Clock(1)
        while limit.left() and waiter.poll() is None \
                and not any(f.startswith("socket:") for f in identity._open_files(str(waiter.pid))):
            time.sleep(0.02)
        time.sleep(0.2)

    def _watch(self, waiter: subprocess.Popen, sender: subprocess.Popen, limit: Clock) -> Outcome | None:
        """None at the limit: no number and no refusal."""
        waited = answered = None
        while limit.left():
            if waited is None and waiter.poll() is not None:
                waited = _output(waiter)
            if answered is None and sender.poll() is not None:
                answered = _output(sender)
            ended = waited is not None and self._ended(waited)
            if ended:
                return ended
            refused = answered and re.search(r"(?m)^(?:\(error\) )?(ERR .*)$", answered)
            if refused and self._there(limit.left()):
                return Outcome(KEPT, f"left running, because it refused to shut down: {shown(refused[1], 200)}. "
                                     f"It was last saved at {moment(self.saved_at)}")
            time.sleep(limit.left(min(self.cfg.poll_s, 0.2)))
        return None

    def _ended(self, waited: str) -> Outcome | None:
        """From what the waiter printed, else from the container's absence, which alone proves no save."""
        last = f"its last save is not confirmed. It was last saved at {moment(self.saved_at)}"
        number = re.fullmatch(r"\s*(\d+)\s*", waited)
        if number and int(number[1]) == 0:
            return Outcome(STOPPED, "stopped; every write that it had confirmed is saved")
        if number:
            return Outcome(UNCONFIRMED, f"stopped (exit code {number[1]}), but {last}")
        return Outcome(UNCONFIRMED, f"stopped, but {last}") if self._there() is False else None

    def _last_look(self, waited: str) -> Outcome:
        return self._ended(waited) or Outcome(
            PENDING, f"it had not stopped after {self.cfg.shutdown_wait_s:.0f} s; the shutdown was sent and cannot be "
                     f"withdrawn, so it may still stop by itself, saving first. It was last saved at "
                     f"{moment(self.saved_at)}")

    def _there(self, limit_s: float = float("inf")) -> bool | None:
        """None: Docker does not say."""
        try:
            found = identity.containers(self.cfg, self.env, limit_s)
        except identity.DockerError:
            return None
        return any(c.id == self.id and c.status in ("running", "paused") for c in found)


def _output(p: subprocess.Popen) -> str:
    """Of one that has ended; what it printed can be read once."""
    return p.communicate()[0] or ""


def _end(p: subprocess.Popen | None) -> str:
    """Ends one of our own two processes, never the container; what it had printed and nobody has read."""
    if p is None or p.stdout.closed:
        return ""
    tools.end(p)
    return _output(p)


def look(listed: identity.Finding, find: Callable[[str], identity.Finding]) -> tuple[identity.Finding, str]:
    """The main database compared again with what the list found: (the finding, why it is left alone)."""
    now = find(DATABASE)
    if now.kind == identity.UNKNOWN:
        return now, f"it cannot be told whether it runs: {now.what}"
    if now.kind != identity.OURS:
        return now, now.what
    if listed.kind != identity.OURS or now.container.id != listed.container.id:
        return now, "left running, because another container has taken its place since the list"
    return now, ""
