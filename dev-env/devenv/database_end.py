"""Ending the main database (plan 3.5, step 8): save, then `SHUTDOWN SAVE`, and only what is printed counts.

The exit statuses of `docker wait`, `redis-cli` and `docker exec` are no evidence: each can be 0 after a
failure (docs/reviews/dev-environment-switch-evidence/README.md). `docker stop` and `docker kill` are never
used: they end the database after a time limit even when its last save failed.
"""

from __future__ import annotations

import contextlib
import re
import subprocess
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from devenv import identity, mark, tools
from devenv.clock import Clock
from devenv.config import DATABASE, Config
from devenv.status import moment
from devenv.text import quoted, shown

STOPPED = "stopped"              # after a save that is proven
UNCONFIRMED = "unconfirmed"      # stopped, and whether it had saved is not known
KEPT = "kept"                    # left running
UNTOUCHED = "untouched"          # left as it is, unsaved, and `start` could not use it either
PENDING = "pending"              # told to shut down, and may still do it

BUSY = "ERR Background save already in progress"
# Printed by `docker exec` in place of the program's words: that was never started. "No such exec instance"
# is the exception: it did run, and the container went away with it.
NOT_SENT = re.compile(r"(?m)^(?:Error response from daemon(?!: No such exec)|OCI runtime exec failed|"
                      r"(?:Cannot|failed to) connect to the (?:Docker daemon|docker API))\b.*")


@dataclass(frozen=True)
class Outcome:
    kind: str
    text: str                    # for the owner, to follow "Main database: "


class Ending:
    """`container`: only its id is used as a handle. `in_use()`: why it has to go on, or "", asked
    again at the last moment. `tell`: hears the outcome also when a signal cuts the wait short."""

    def __init__(self, cfg: Config, env: Mapping[str, str], container: identity.Container, in_use: Callable[[], str]):
        self.cfg, self.env, self.id, self.in_use = cfg, env, container.id, in_use
        self.run_, self.policy = container.run, container.policy
        self.saved_at = 0.0
        self.sent_at = 0.0       # monotonic
        self.answered = ""       # by the program that sends the shutdown

    def run(self, tell: Callable[[Outcome], None]) -> None:
        trouble = self._save()
        if trouble:
            return tell(self._kept(f"left running, because {trouble}"))
        used = self.in_use()
        if used:
            return tell(self._kept(f"saved at {moment(self.saved_at)} and left running, because {used}"))
        if self.policy:  # it would come back
            try:
                identity.docker(self.cfg, self.env, self.cfg.command_limit_s, "update", "--restart=no", self.id)
            except identity.DockerError:
                pass  # the last look decides
        self._shut_down(tell)

    def _changed(self) -> str:
        """Why the run that would be ended is not the one that was saved, or would come back; or ""."""
        try:
            now = next((c for c in identity.containers(self.cfg, self.env) if c.id == self.id), None)
        except identity.DockerError as exc:
            return f"it cannot be told whether it is still the same run: {exc}"
        if now is None or now.status != "running":  # `_kept` finds that out: a waiter would print its old code
            return "it does not run as it did"
        if now.run != self.run_:
            return "it was started again since"
        return f"its restart policy {quoted(now.policy)} could not be taken off" if now.policy else ""

    def _kept(self, text: str) -> Outcome:
        """Not told to shut down. It can have crashed all the same, which reads like a failed save."""
        if self._there() is not False:
            return Outcome(KEPT, text)
        last = f". It was last saved at {moment(self.saved_at)}" if self.saved_at else ""
        return self._unconfirmed(f"it ended by itself, so its last save is not confirmed{last}")

    def _unconfirmed(self, text: str) -> Outcome:
        """With the way to its log, if its container is still there."""
        with contextlib.suppress(identity.DockerError):
            if any(c.id == self.id for c in identity.containers(self.cfg, self.env)):
                text += f"; its log: docker logs {self.id[:12]}"
        return Outcome(UNCONFIRMED, text)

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
        try:
            mark.write(cfg, self.id)
        except OSError as exc:  # a full disk: a `start` meanwhile could not know of the shutdown
            return tell(self._kept(f"saved at {moment(self.saved_at)} and left running, because "
                                   f"{cfg.shutdown_mark_file} cannot be written: {exc.strerror}"))
        try:
            waiter = self._docker("wait", self.id)
            self._attached(waiter)
            changed = self._changed()
            if changed:
                outcome = self._kept(f"saved at {moment(self.saved_at)} and left running, because {changed}")
                return
            sent, limit, self.sent_at = True, Clock(cfg.shutdown_wait_s), time.monotonic()
            try:
                sender = self._docker("exec", self.id, "redis-cli", "SHUTDOWN", "SAVE")
            except OSError:
                sent = False
                raise
            outcome = self._watch(waiter, sender, limit)
        finally:  # also when a signal ends the wait: the shutdown cannot be withdrawn
            said = _end(waiter)
            self.answered = self.answered or _end(sender)
            if not outcome and sent:
                outcome = self._ended(said) or self._not_sent() or self._pending()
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
        waited = None
        while limit.left():
            if waited is None and waiter.poll() is not None:
                waited = _output(waiter)
            if sender.poll() is not None and not sender.stdout.closed:
                self.answered = _output(sender)
            ended = waited is not None and self._ended(waited)
            if ended:
                return ended
            if NOT_SENT.search(self.answered) and self._there(limit.left()):
                return self._not_sent()
            refused = re.search(r"(?m)^(?:\(error\) )?(ERR .*)$", self.answered)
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
            return self._unconfirmed(f"stopped (exit code {number[1]}), but {last}")
        return self._unconfirmed(f"stopped, but {last}") if self._there() is False else None

    def _not_sent(self) -> Outcome | None:
        """Docker itself did not carry the command to the database."""
        why = NOT_SENT.search(self.answered)
        return why and self._kept(f"saved at {moment(self.saved_at)} and left running, because Docker did not send it "
                                  f"the shutdown: {shown(why[0], 200)}")

    def _pending(self) -> Outcome:
        waited = min(time.monotonic() - self.sent_at, self.cfg.shutdown_wait_s)  # less when a signal ended it
        return Outcome(
            PENDING, f"it had not stopped after {waited:.0f} s; the shutdown was sent and cannot be "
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
    """The main database compared again with what the list found: (the finding, why it is left alone). Another
    run of it is not left: the one of the list has gone down, and the owner agreed to a stop."""
    now = find(DATABASE)
    if now.kind == identity.UNKNOWN:
        return now, f"it cannot be told whether it runs: {now.what}"
    if now.kind != identity.OURS:
        return now, now.what
    if listed.kind == identity.UNKNOWN:
        return now, "left running, because the list could not tell which container it was"
    if listed.kind != identity.OURS:
        return now, "left running, because another container has taken its place since the list"
    return now, ""
