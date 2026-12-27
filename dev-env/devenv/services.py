"""Bringing each service up (plan 3.2). Every function here runs under the lock of `lock.py`.

A service is looked at before anything else: ours and up, it is left as it is; something else on
its port, it is named and nothing is sent to it; only when nothing is there is it launched.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from devenv import broker, ccg, identity, image, last_end, launch, mark, outside, probe, tools, units
from devenv.clock import LOOK_S, Clock
from devenv.config import (
    AGENTS, BROKER, BY_NAME, CCG, DASHBOARD, DATABASE, MAIN, SERVICES, Config,
)
from devenv.lock import is_held
from devenv.text import quoted, shown

REFUSES_WRITES = "refuses writes: its last save failed"
LAUNCHED = "launched now"
RUNNING = "already running"
STARTING = "already starting"    # by an earlier start, by hand, or a restart after a failure


@dataclass
class Result:
    """What became of one service. `to_dict` is its entry in the `--json` result."""

    name: str
    address: str | None
    ready: bool | None = False       # None: not available yet, which is no failure
    outcome: str | None = None       # LAUNCHED | RUNNING | STARTING; None: nothing was launched
    reason: str | None = None        # why it is not ready
    log: str | None = None
    log_tail: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    pid: int | None = None
    container: str | None = None
    unit: str | None = None
    graphs: dict[str, str] | None = None  # ccg: system -> present | empty | unknown
    # Not in `to_dict`: they become notes of their own.
    cannot_drain: str | None = None
    next: str | None = None          # LATER | AGAIN; None: waiting does not make it ready

    def to_dict(self) -> dict:
        return {
            "name": self.name, "title": BY_NAME[self.name].title, "ready": self.ready,
            "outcome": self.outcome, "address": self.address, "reason": self.reason,
            "log": self.log, "logTail": self.log_tail, "notes": self.notes, "pid": self.pid,
            "container": self.container, "unit": self.unit,
        } | ({"graphs": self.graphs} if self.name == CCG else {})

    def tidy(self) -> None:
        """Names, settings and messages of other programs are part of these texts."""
        self.reason = self.reason and shown(self.reason)
        self.notes = [shown(n, 1500) for n in self.notes]
        self.cannot_drain = self.cannot_drain and shown(self.cannot_drain)


NO_MANAGER = ("there is no user manager, so it shares the control group of the program that started it, and can "
              "end with it")
SILENT_MANAGER = "the user manager does not answer, so nothing is launched"
NOT_YET = "not available yet"
LATER = "later"      # it is on its way, and comes up without anybody doing more
AGAIN = "again"      # the next `start` launches it


class NotReady(Exception):
    """The reason, for the owner. `next`: LATER or AGAIN when it only took too long."""

    def __init__(self, reason: str, next: str | None = None):
        super().__init__(reason)
        self.next = next


class Ended(NotReady):
    """What was waited for is gone, and nothing took its place."""


def start(cfg: Config, environ: Mapping[str, str], clock: Clock, only: str | None = None,
          done: Callable[[Result], None] = lambda result: None) -> list[Result]:
    """Brings the services up in order, until `clock` ends; `done` hears of each one as it is
    settled."""
    starter = Starter(cfg, environ, clock, Clock(clock.left(cfg.first_wait_s)))
    if only:
        names = [only]
        if BY_NAME[only].needs_database:
            starter.look_at_database()
    else:
        names = [s.name for s in SERVICES]
    results: dict[str, Result] = {}

    def settle(name: str) -> None:
        results[name] = starter.settle(name)
        done(results[name])

    for name in (n for n in (DATABASE, AGENTS) if n in names):
        settle(name)
    # Daemon threads: Ctrl-C ends the command, and each wait has its own limit.
    threads = [threading.Thread(target=settle, args=(n,), daemon=True)
               for n in names if n not in (DATABASE, AGENTS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return [results[n] for n in names]


class Starter:
    """`clock` ends the whole start and `first` the share of its first two services; `status`, which
    only looks, has neither."""

    def __init__(self, cfg: Config, environ: Mapping[str, str], clock: Clock | None = None,
                 first: Clock | None = None):
        self.cfg, self.environ = cfg, environ
        self.env = launch.kept_environment(environ)
        self.clock = clock or Clock(float("inf"))
        self.first = first or self.clock
        self.database_ready = self.database_late = False
        self.no_image: dict[str, image.Missing] = {}  # so that one failed download is not tried for each database

    def _left(self, name: str, limit: float = float("inf")) -> float:
        return (self.first if name in (DATABASE, AGENTS) else self.clock).left(limit)

    def _need_time(self, name: str) -> None:
        if self._left(name) < 1:
            raise NotReady("not launched, no time left", AGAIN)

    def settle(self, name: str) -> Result:
        """One service, whatever happens: a failure is its reason, and never another's."""
        result = Result(name, self.cfg.address(name))
        try:
            if name != BROKER:  # which may not be there at all
                self._need_time(name)
            if BY_NAME[name].needs_database and not self.database_ready:
                raise NotReady("skipped: the main database is not ready", AGAIN if self.database_late else None)
            {DATABASE: self._database, AGENTS: self._server, MAIN: self._server, CCG: self._ccg,
             DASHBOARD: self._server, BROKER: self._broker}[name](result)
        except NotReady as exc:
            result.reason, result.next = str(exc), exc.next
        except launch.TooSlow as exc:
            result.reason, result.next = str(exc), AGAIN
        except identity.DockerError as exc:
            result.reason = f"Docker does not answer: {exc}"
        except tools.NoAnswer as exc:
            result.reason = str(exc)
        except OSError as exc:
            result.reason = f"{exc.strerror or type(exc).__name__}: {exc.filename or name}"
        except Exception as exc:  # noqa: BLE001 - one service's trouble must not hide the others
            result.reason = f"internal error ({type(exc).__name__}: {exc})"
        if name == DATABASE:
            self.database_ready, self.database_late = result.ready is True, result.next is not None
        result.tidy()
        return result

    def _find(self, name: str) -> identity.Finding:
        return identity.find(self.cfg, name, self.env, max(LOOK_S, self._left(name)))

    def look(self, name: str) -> identity.Finding:
        """Twice before "something else": a process that ends while it is read looks like one."""
        found = self._find(name)
        if found.kind in (identity.OTHER, identity.UNMANAGED):
            time.sleep(self.cfg.poll_s)
            found = self._find(name)
        return found

    def _ours_or_absent(self, name: str) -> identity.Finding:
        found = self.look(name)
        if found.kind not in (identity.OURS, identity.ABSENT):
            raise NotReady(found.what)
        return found

    # The main database

    def look_at_database(self) -> None:
        """For `--only`: whether it is up, without starting it."""
        try:
            self._settle_the_mark()
        except NotReady as exc:
            self.database_late = exc.next is not None
            return
        found = self.look(DATABASE)
        self.database_ready = found.kind == identity.OURS and not self.database_trouble(5)

    def _database(self, result: Result) -> None:
        self._settle_the_mark()
        self._clear_the_name(result)
        found, end = self.look(DATABASE), None
        if found.ended:
            end = last_end.read(self.cfg, self.env, found.ended)
            result.notes.append(f"its last run {'was ' if end.saved else ''}{end}")
        if found.kind not in (identity.OURS, identity.ABSENT):
            raise NotReady(found.what)
        result.outcome = RUNNING if found.kind == identity.OURS else None
        result.log = str(self.cfg.log_file(DATABASE))
        limit = Clock(self._left(DATABASE, self.cfg.ready_wait_s))
        since = 0
        if found.kind == identity.ABSENT:
            self._need_image(result)
            port = self._console_port(result)
            self._need_time(DATABASE)
            what = launch.database(self.cfg, self.environ, port)
            since = launch.open_log(what.log, f"start launches {result.name}")
            result.outcome = LAUNCHED
            late = None
            try:
                ended = launch.as_child(what, limit.left())
                failed = ended.returncode and f"its start script failed (exit status {ended.returncode})"
            except launch.TooSlow as exc:
                failed, late = str(exc), AGAIN
            if end and not end.saved:
                result.notes[0] = f"its last run {end.text}; {self._its_log(found.ended)}"
            if failed and self.look(DATABASE).kind != identity.OURS:
                result.log_tail = launch.last_lines(what.log, since)
                raise NotReady(failed, late)
        policy = found.container and self._no_policy(found.container)
        if policy:
            result.notes.append(policy)
        while True:
            found = self.look(DATABASE)
            if found.kind != identity.OURS:
                result.log_tail = launch.last_lines(self.cfg.log_file(DATABASE), since) if since else []
                raise NotReady(found.what or f"container {self.cfg.db_container} ended while it was starting")
            result.container = found.container.id
            result.notes = [n for n in result.notes if n not in found.notes] + list(found.notes)
            trouble = self.database_trouble(max(0.5, limit.left(10)))
            if not trouble:
                result.ready = True
                return
            if trouble == REFUSES_WRITES:
                raise NotReady(trouble)
            if not limit.left():
                raise NotReady(f"still starting: {trouble}", LATER)
            time.sleep(self.cfg.poll_s)

    def _its_log(self, ended: identity.Container) -> str:
        """After its container was to be replaced, which keeps its log in a file."""
        file = last_end.kept_file(self.cfg, ended)
        if file.exists():
            return f"its log: {file}"
        still = self._find(DATABASE)
        return "its log could not be kept" if still.kind != identity.UNKNOWN and not still.ended \
            else f"its log: docker logs {ended.id[:12]}"

    def _no_policy(self, c: identity.Container) -> str | None:
        """A restart policy would bring it back after a `stop`."""
        if not c.policy:
            return None
        try:
            identity.docker(self.cfg, self.env, self._left(DATABASE), "update", "--restart=no", c.id)
        except identity.DockerError as exc:
            return f"its restart policy {quoted(c.policy)} could not be taken off: {exc}"
        return f"its restart policy {quoted(c.policy)} was taken off: it would have come back after a stop"

    def _settle_the_mark(self) -> None:
        """A database that an earlier stop told to shut down could answer once more and then go."""
        trouble = mark.settle(self.cfg, self._find, self._left(DATABASE, self.cfg.ready_wait_s))
        if trouble:
            raise NotReady(trouble, AGAIN if trouble == mark.MAY_STILL else None)

    def database_trouble(self, timeout_s: float) -> str | None:
        pong = probe.redis(self.cfg.db_port, "PING", timeout_s=timeout_s)
        if pong.startswith("-MISCONF"):
            return REFUSES_WRITES
        if pong != "+PONG":
            return f"PING got {pong!r}" if pong else "no answer to PING"
        graphs = probe.redis(self.cfg.db_port, "GRAPH.LIST", timeout_s=timeout_s)
        return None if graphs.startswith("*") else f"GRAPH.LIST got {graphs!r}"

    def _clear_the_name(self, result: Result) -> None:
        """A container that has just stopped keeps its name for a moment. One that was only created is
        either about to run, or what an interrupted launch left: that never ran and holds nothing."""
        limit, seen = Clock(0), None
        while True:
            found = self._find(DATABASE)
            c = found.container
            leftover = found.kind == identity.LEFTOVER
            going = c and c.name == self.cfg.db_container and c.status == "removing"
            if found.ended and found.ended.auto_remove:  # Docker is about to remove it
                c, going = found.ended, True
            if found.kind == identity.UNKNOWN:
                raise NotReady(found.what)
            if not leftover and not going:
                return
            if (c.id, c.status) != seen:
                seen = (c.id, c.status)
                limit = Clock(self._left(DATABASE, self.cfg.created_wait_s if leftover else 15))
            if not limit.left():
                break
            time.sleep(self.cfg.poll_s)
        if not leftover:
            return
        self._need_time(DATABASE)
        try:  # by its id and without --force: one that runs by now is left alone
            identity.docker(self.cfg, self.env, self._left(DATABASE), "rm", c.id)
        except identity.DockerError as exc:
            if self._find(DATABASE).kind == identity.LEFTOVER:
                raise NotReady(f"{found.what}, and it could not be removed: {exc}") from None
        else:
            result.notes.append(f"{found.what}: removed; its data is in the volume and was not touched")

    def _need_image(self, result: Result) -> None:
        """Before the start script, whose own download would end with this command."""
        needed = launch.image(self.cfg, result.name)
        if not needed:
            return
        try:
            if needed in self.no_image:
                raise self.no_image[needed]
            image.fetch(self.cfg, self.environ, needed, lambda: self._left(result.name))
        except image.Missing as exc:
            if not exc.later:
                self.no_image[needed] = exc
            result.log = str(self.cfg.log_file(launch.IMAGE_PULL))
            result.log_tail = launch.last_lines(Path(result.log))
            raise NotReady(str(exc), AGAIN if exc.later else None) from None

    def _console_port(self, result: Result) -> int:
        """The first console port, else the second, tried once: Docker refuses the whole container
        when one of its ports is taken."""
        first, second = self.cfg.db_web_port, self.cfg.db_web_port_2
        held = self._holder(first)
        if not held:
            return first
        also = self._holder(second)
        if also:
            raise NotReady(f"both ports for its web console are taken: {first} by {held}, "
                           f"{second} by {also}")
        result.notes.append(f"its web console is on port {second}: {held} holds port {first}")
        return second

    def _holder(self, port: int) -> str | None:
        for c in identity.containers(self.cfg, self.env, self._left(DATABASE)):
            if c.running and any(p == port for _, _, p in c.ports):
                return f"container {c.name}"
        return identity.port_holder(port)

    # ccg's database

    def _ccg(self, result: Result) -> None:
        found = self._ours_or_absent(CCG)
        if found.kind == identity.ABSENT:
            self._need_image(result)
        before = found.container.id if found.container else None
        result.outcome = RUNNING if before else None
        what = launch.ccg_up(self.cfg, self.environ)
        result.log = str(what.log)
        # Asked also when it runs: this is what gives lost limits back. It leaves a sound one alone.
        since = launch.open_log(what.log, f"start asks {result.name}")
        try:
            ended = launch.as_child(what, self._left(CCG, self.cfg.ready_wait_s))
        except launch.TooSlow:
            result.log_tail = launch.last_lines(what.log, since)
            raise
        if ended.returncode:
            result.log_tail = launch.last_lines(what.log, since)
            raise NotReady(f"its start script failed (exit status {ended.returncode})")
        found = self.look(CCG)
        if found.kind != identity.OURS:  # before `ready`, which sends it passwords
            raise NotReady(found.what or f"container {self.cfg.ccg_container} ended")
        result.container = found.container.id
        if result.container != before:
            result.outcome = LAUNCHED
        ready = launch.as_child(launch.ccg_ready(self.cfg, self.environ),
                                self._left(CCG, self.cfg.ready_wait_s), log=False)
        result.graphs, trouble = ccg.graphs(ready)
        if trouble:
            raise NotReady(trouble)
        result.ready = True

    # The servers and the dashboard

    def _server(self, result: Result) -> None:
        name = result.name
        unit = self.cfg.unit(name)
        refused = 0
        while True:
            state = self._state(name)
            if state.ending:
                self._until_ended(name)
                continue
            found = self._ours_or_absent(name)
            if found.kind == identity.OURS:
                pid = found.process.pid
                result.outcome = RUNNING
                result.unit = unit if units.holds(state, unit, pid) else None
                return self._wait(result, lambda: identity.process(pid) is not None)
            if state is units.SILENT:
                raise NotReady(SILENT_MANAGER)
            if state.coming_up:
                result.outcome, result.unit = STARTING, unit
                return self._wait(result, self._unit_alive(name))
            if self._lock_held(name):
                result.outcome = STARTING
                if self._came_up(result, lambda: self._lock_held(name)):
                    return
                continue
            other = identity.coming_up_by_hand(self.cfg, name)
            if other:
                result.outcome = STARTING
                result.notes = [f"started by hand, {other}: it runs outside a unit"]
                if self._came_up(result, lambda: identity.coming_up_by_hand(self.cfg, name) is not None):
                    return
                continue

            self._need_time(name)
            what = launch.server(self.cfg, name, self.environ)
            result.log = str(what.log)
            since, began = launch.open_log(what.log, f"start launches {name}"), time.time()
            child = None
            if not units.has_manager(self.env):
                result.notes = [NO_MANAGER]
                child = launch.detached(launch.without_a_unit(self.cfg, what))
            else:
                asked = launch.in_unit(self.cfg, what, self._left(name, 60))
                if asked.returncode:
                    # Refused because the name is still loaded is no failure: look again.
                    refused += 1
                    if refused == 5:
                        said = asked.stderr.strip().splitlines() or [f"exit status {asked.returncode}"]
                        raise NotReady(f"systemd-run refused it: {said[-1]}")
                    time.sleep(self.cfg.poll_s)
                    continue
                result.unit = unit
            result.outcome = LAUNCHED
            alive = (lambda child=child: child.poll() is None) if child else self._unit_alive(name)
            try:
                return self._wait(result, alive, since, began)
            except Ended:
                statuses = [str(child.returncode)] if child else [e.status for e in self._ends(name, began)]
                if statuses[-1:] != [str(launch.LOCK_HELD)]:
                    raise
                # Somebody took its lock between the look and the launch: that one is waited for.
                self._forget(result)

    def _came_up(self, result: Result, alive: Callable[[], bool]) -> bool:
        """Waits for one that somebody else is starting. False: it ended without having come up."""
        try:
            self._wait(result, alive)
        except Ended:
            self._forget(result)
            return False
        return True

    def _forget(self, result: Result) -> None:
        result.unit, result.outcome, result.log_tail, result.notes = None, None, [], []

    def _state(self, name: str) -> units.State:
        return units.state(self.cfg, self.env, self.cfg.unit(name), max(LOOK_S, self._left(name)))

    def _unit_alive(self, name: str) -> Callable[[], bool]:
        def alive() -> bool:
            state = self._state(name)
            return state.alive or state is units.SILENT
        return alive

    def _until_ended(self, name: str) -> None:
        limit = Clock(self._left(name, self.cfg.stop_wait_s + 15))
        while self._state(name).ending:
            if not limit.left():
                raise NotReady("its earlier run has not ended yet", AGAIN)
            time.sleep(self.cfg.poll_s)

    def _lock_held(self, name: str) -> bool:
        return is_held(self.cfg.fallback_lock_file(name))

    def _wait(self, result: Result, alive: Callable[[], bool], since: int = 0, began: float = 0) -> None:
        """Until it answers, ends, or its limit has passed. `since` and `began` belong to a launch
        of this call; without them the log is not quoted as if it were about this start."""
        name, log = result.name, self.cfg.log_file(result.name)
        limit = Clock(self._left(name, self.cfg.ready_wait_s))
        trouble = "no answer yet"
        while True:
            was_alive = alive()  # before the look: one that comes up in between is seen by it
            found = self._ours_or_absent(name)
            if found.kind == identity.OURS:
                result.pid = found.process.pid
                if result.unit and not units.holds(self._state(name), result.unit, result.pid):
                    result.unit = None  # somebody else's has taken the port meanwhile
                answer = probe.http_get(self.cfg.port(name), "/healthz" if name == DASHBOARD else "/health",
                                        max(1, limit.left()))
                if answer and answer[0] == 200:
                    self._accepts_work(answer[1], found.process)
                    if name != DASHBOARD:
                        result.cannot_drain = cannot_drain(self.cfg, found.process, answer[1])
                    if not result.unit:
                        result.notes = [*result.notes, *outside.note(self.cfg, name, self.environ, found.process)]
                    result.ready = True
                    return
                trouble = f"it answers HTTP {answer[0]}" if answer else "it does not answer"
            elif not was_alive:
                result.pid = None
                result.log_tail = launch.last_lines(log, since) if since else []
                how = self._how_it_ended(name, began)
                if not how and result.unit:  # systemd could not even run the command
                    how = f"; its reason may be in: journalctl --user -u {result.unit}"
                raise Ended(f"it ended{how}")
            if not limit.left():
                result.log_tail = launch.last_lines(log, since) if since else []
                raise NotReady(f"still starting: {trouble}", LATER) if alive() else NotReady(trouble)
            time.sleep(self.cfg.poll_s)

    def _how_it_ended(self, name: str, began: float) -> str:
        ends = self._ends(name, began)
        if not ends:
            return ""
        return ends[-1].how + (f", after {len(ends)} attempts" if len(ends) > 1 else "")

    def _ends(self, name: str, began: float) -> list[units.End]:
        """Those of the launch at `began`; none when it was not launched now."""
        return [e for e in units.read_ends(self.cfg.ends_file(self.cfg.unit(name))) if e.at >= began > 0]

    def _accepts_work(self, body: bytes, process: identity.Process) -> None:
        watched = drain_watched(body, process)
        if watched:
            raise NotReady(refuses(watched))

    # ccg's broker

    def _broker(self, result: Result) -> None:
        seen = broker.look(self.cfg, self.environ, max(LOOK_S, self._left(BROKER, self.cfg.command_limit_s)))
        if seen.kind == broker.NOT_YET:
            result.ready, result.reason = None, NOT_YET
            return
        if seen.kind == broker.ELSEWHERE:
            raise NotReady(f"{seen.what}was left alone")
        reply, result.outcome = seen.reply, RUNNING
        if not (reply and reply.answers):
            result.outcome = None
            reply = self._start_broker(result, launches=seen.kind == broker.DOWN)
        result.address, result.pid = reply.address, seen.process and seen.process.pid
        result.notes += broker.notes(reply)
        ours, others = broker.brokers(self.cfg, reply.address)
        if others:
            raise NotReady(f"{broker.elsewhere(others)}was left alone")
        if len(ours) == 1:
            result.pid = ours[0].pid
        if reply.reason == broker.STILL_STARTING:
            raise NotReady("still starting: it does not answer yet", LATER)
        if reply.code:
            raise NotReady(f"its start says {quoted(reply.reason)}", AGAIN if reply.reason == broker.BUSY else None)
        if not reply.answers:
            raise NotReady("it runs, and does not answer")
        if not ours:
            raise NotReady(f"it runs, and {broker.WHOSE}")
        result.ready = True

    def _start_broker(self, result: Result, launches: bool) -> broker.Reply:
        """Asked again while the broker is only slow: its entry point never launches a second one."""
        self._need_time(BROKER)
        if self._state(BROKER) is units.SILENT:
            raise NotReady(SILENT_MANAGER)
        clock = Clock(self._left(BROKER, self.cfg.broker_start_wait_s))
        while True:
            reply = broker.ask(self.cfg, self.environ, "start",
                               max(LOOK_S, self._left(BROKER, self.cfg.broker_call_wait_s)))
            slow = reply.reason == broker.STILL_STARTING
            if reply.state == "started" or launches and (slow or reply.code == 0):
                result.outcome = LAUNCHED
            elif slow or reply.code == 0:
                result.outcome = STARTING if slow else RUNNING
            if not slow or clock.left() < broker.ONE_START_S:
                break
            time.sleep(self.cfg.poll_s)
        if result.outcome == LAUNCHED and not units.has_manager(self.env):
            result.notes.append(NO_MANAGER)
        return reply


def drain_watched(body: bytes, process: identity.Process) -> str | None:
    """The drain file because of which a server says that it refuses new work; None: it does not,
    or it is the dashboard or a server without a drain."""
    try:
        draining = json.loads(body)["draining"]
    except (ValueError, KeyError, TypeError):
        return None
    return process.environ.get("FALKORCHAT_DRAIN_FILE", "an unknown file") if draining is True else None


def cannot_drain(cfg: Config, process: identity.Process, body: bytes | None) -> str | None:
    """Why `stop` can neither make this server refuse new work nor read what is unfinished, or None.
    `body` is its reply on /health; None: none that tells its state. An odd one says nothing either."""
    watched = process.environ.get("FALKORCHAT_DRAIN_FILE")
    if not watched:
        return "it was started with no drain file"
    if os.path.realpath(watched) != os.path.realpath(cfg.drain_file):
        return f"it watches another drain file, {watched}"
    argv = " ".join(process.argv)
    given = re.search(r" --workers[ =](\d+)", argv)
    workers = given[1] if given else process.environ.get("WEB_CONCURRENCY", "1")
    if workers != "1":
        return f"it was started with {workers} workers, and each counts only its own work"
    if body is not None:
        try:
            told = json.loads(body)
        except ValueError:
            told = None
        if isinstance(told, dict) and not {"inFlight", "draining"} <= told.keys():
            return "it was started before it could count its work"
    return None


def refuses(watched: str) -> str:
    return f"refuses new work: it watches the drain file {watched}"


def remove_leftover_drain(cfg: Config) -> str | None:
    """The first act of `start` under the lock: no stop is running now, so a drain file that is
    there was left behind, and both servers refuse work because of it."""
    path: Path = cfg.drain_file
    if not os.path.lexists(path):
        return None
    try:
        os.unlink(path)
    except OSError as exc:
        return (f"the leftover drain file {path} could not be removed ({exc.strerror}): the servers "
                "refuse new work")
    return f"removed the drain file {path} that an interrupted stop left behind"
