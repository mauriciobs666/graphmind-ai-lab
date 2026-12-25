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

from devenv import identity, launch, probe, units
from devenv.config import (
    AGENTS, BROKER, BY_NAME, CCG, DASHBOARD, DATABASE, MAIN, SERVICES, Config,
)
from devenv.lock import is_held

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

    def to_dict(self) -> dict:
        return {
            "name": self.name, "title": BY_NAME[self.name].title, "ready": self.ready,
            "outcome": self.outcome, "address": self.address, "reason": self.reason,
            "log": self.log, "logTail": self.log_tail, "notes": self.notes, "pid": self.pid,
            "container": self.container, "unit": self.unit,
        } | ({"graphs": self.graphs} if self.name == CCG else {})


class NotReady(Exception):
    """The reason, for the owner."""


def start(cfg: Config, environ: Mapping[str, str], only: str | None = None,
          done: Callable[[Result], None] = lambda result: None) -> list[Result]:
    """Brings the services up in order; `done` hears of each one as it is settled."""
    starter = Starter(cfg, environ)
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
    def __init__(self, cfg: Config, environ: Mapping[str, str]):
        self.cfg, self.environ = cfg, environ
        self.env = launch.kept_environment(environ)
        self.database_ready = False

    def settle(self, name: str) -> Result:
        """One service, whatever happens: a failure is its reason, and never another's."""
        result = Result(name, self.cfg.address(name))
        try:
            if BY_NAME[name].needs_database and not self.database_ready:
                raise NotReady("skipped: the main database is not ready")
            {DATABASE: self._database, AGENTS: self._server, MAIN: self._server, CCG: self._ccg,
             DASHBOARD: self._server, BROKER: self._broker}[name](result)
        except NotReady as exc:
            result.reason = str(exc)
        except launch.TooSlow as exc:
            result.reason = str(exc)
        except OSError as exc:
            result.reason = f"{exc.strerror or type(exc).__name__}: {exc.filename or name}"
        except Exception as exc:  # noqa: BLE001 - one service's trouble must not hide the others
            result.reason = f"internal error ({type(exc).__name__}: {exc})"
        if name == DATABASE:
            self.database_ready = result.ready is True
        return result

    def look(self, name: str) -> identity.Finding:
        """Twice before "something else": a process that ends while it is read looks like one."""
        found = identity.find(self.cfg, name, self.env)
        if found.kind in (identity.OTHER, identity.UNMANAGED):
            time.sleep(self.cfg.poll_s)
            found = identity.find(self.cfg, name, self.env)
        return found

    def _ours_or_absent(self, name: str) -> identity.Finding:
        found = self.look(name)
        if found.kind not in (identity.OURS, identity.ABSENT):
            raise NotReady(found.what)
        return found

    # The main database

    def look_at_database(self) -> None:
        """For `--only`: whether it is up, without starting it."""
        found = self.look(DATABASE)
        self.database_ready = found.kind == identity.OURS and not self._database_trouble(5)

    def _database(self, result: Result) -> None:
        # U5: the shutdown mark of plan 3.5 ("A start while the shutdown may still complete") is
        # looked at here, before one PONG is believed.
        self._wait_for_removal()
        found = self._ours_or_absent(DATABASE)
        result.outcome = RUNNING if found.kind == identity.OURS else None
        result.log = str(self.cfg.log_file(DATABASE))
        deadline = time.monotonic() + self.cfg.ready_wait_s
        since = 0
        if found.kind == identity.ABSENT:
            port = self._console_port(result)
            what = launch.database(self.cfg, self.environ, port)
            since = launch.open_log(what.log, f"start launches {result.name}")
            result.outcome = LAUNCHED
            ended = launch.as_child(what, self.cfg.ready_wait_s)
            if ended.returncode and self.look(DATABASE).kind != identity.OURS:
                result.log_tail = launch.last_lines(what.log, since)
                raise NotReady(f"its start script failed (exit status {ended.returncode})")
        while True:
            found = self.look(DATABASE)
            if found.kind != identity.OURS:
                result.log_tail = launch.last_lines(self.cfg.log_file(DATABASE), since) if since else []
                raise NotReady(found.what or f"container {self.cfg.db_container} ended while it was starting")
            result.container = found.container.id
            result.notes = [n for n in result.notes if n not in found.notes] + list(found.notes)
            trouble = self._database_trouble(min(10, max(0.5, deadline - time.monotonic())))
            if not trouble:
                result.ready = True
                return
            if time.monotonic() >= deadline:
                raise NotReady(f"still starting: {trouble}")
            time.sleep(self.cfg.poll_s)

    def _database_trouble(self, timeout_s: float) -> str | None:
        pong = probe.redis(self.cfg.db_port, "PING", timeout_s=timeout_s)
        if pong != "+PONG":
            return f"PING got {pong!r}" if pong else "no answer to PING"
        graphs = probe.redis(self.cfg.db_port, "GRAPH.LIST", timeout_s=timeout_s)
        return None if graphs.startswith("*") else f"GRAPH.LIST got {graphs!r}"

    def _wait_for_removal(self) -> None:
        """A container that has just stopped keeps its name for a moment."""
        end = time.monotonic() + 15
        while time.monotonic() < end:
            c = identity.find(self.cfg, DATABASE, self.env).container
            if c is None or c.name != self.cfg.db_container or c.status != "removing":
                return
            time.sleep(self.cfg.poll_s)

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
        for c in identity.containers(self.cfg, self.env):
            if c.running and any(p == port for _, _, p in c.ports):
                return f"container {c.name}"
        return identity.port_holder(port)

    # ccg's database

    def _ccg(self, result: Result) -> None:
        found = self._ours_or_absent(CCG)
        before = found.container.id if found.container else None
        result.outcome = RUNNING if before else None
        what = launch.ccg_up(self.cfg, self.environ)
        result.log = str(what.log)
        # Asked also when it runs: this is what gives lost limits back. It leaves a sound one alone.
        since = launch.open_log(what.log, f"start asks {result.name}")
        ended = launch.as_child(what, self.cfg.ready_wait_s)
        if ended.returncode:
            result.log_tail = launch.last_lines(what.log, since)
            raise NotReady(f"its start script failed (exit status {ended.returncode})")
        found = self.look(CCG)
        if found.kind != identity.OURS:  # before `ready`, which sends it passwords
            raise NotReady(found.what or f"container {self.cfg.ccg_container} ended")
        result.container = found.container.id
        if result.container != before:
            result.outcome = LAUNCHED
        ready = launch.as_child(launch.ccg_ready(self.cfg, self.environ), self.cfg.ready_wait_s, log=False)
        lines = re.findall(r"^system=(\S+) graph=(\w+)(?: reason=(\S+))?$", ready.stdout, re.MULTILINE)
        result.graphs = {system: graph for system, graph, _ in lines}
        if ready.returncode:
            reasons = [f"{system}: {reason}" for system, _, reason in lines if reason]
            said = [ln[:300] for ln in ready.stderr.strip().splitlines()[-3:]]
            raise NotReady("ccg cannot read it: " + "; ".join([*reasons, *said] or
                                                               [f"exit status {ready.returncode}"]))
        result.ready = True

    # The servers and the dashboard

    def _server(self, result: Result) -> None:
        name = result.name
        unit = self.cfg.unit(name)
        manager = units.manager_answers(self.cfg, self.env)
        launch_errors = 0
        while True:
            state = units.state(self.cfg, self.env, unit) if manager else units.GONE
            if state.ending:
                self._until_ended(unit)
                continue
            found = self._ours_or_absent(name)
            if found.kind == identity.OURS:
                pid = found.process.pid
                result.outcome = RUNNING
                result.unit = unit if state.coming_up else None
                return self._wait(result, lambda: identity.process(pid) is not None)
            if state.coming_up:
                result.outcome, result.unit = STARTING, unit
                return self._wait(result, self._unit_alive(unit))
            if name == AGENTS and self._agents_lock_held():
                result.outcome = STARTING
                return self._wait(result, self._agents_lock_held)

            what = launch.server(self.cfg, name, self.environ)
            result.log = str(what.log)
            since, began = launch.open_log(what.log, f"start launches {name}"), time.time()
            if not manager:
                result.outcome = LAUNCHED
                result.notes.append("no user manager answers, so it shares the control group of the "
                                    "program that started it, and can end with it")
                child = launch.detached(what)
                return self._wait(result, lambda: child.poll() is None, since, began)
            asked = launch.in_unit(self.cfg, what)
            if asked.returncode == 0:
                result.outcome, result.unit = LAUNCHED, unit
                return self._wait(result, self._unit_alive(unit), since, began)
            # Refused because the name is still loaded is no failure: the state is read again.
            launch_errors += 1
            if launch_errors == 5:
                said = asked.stderr.strip().splitlines() or [f"exit status {asked.returncode}"]
                raise NotReady(f"systemd-run refused it: {said[-1][:300]}")
            time.sleep(self.cfg.poll_s)

    def _unit_alive(self, unit: str) -> Callable[[], bool]:
        return lambda: units.state(self.cfg, self.env, unit).alive

    def _until_ended(self, unit: str) -> None:
        end = time.monotonic() + self.cfg.stop_wait_s + 15
        while units.state(self.cfg, self.env, unit).ending:
            if time.monotonic() >= end:
                raise NotReady("its earlier run has not ended yet")
            time.sleep(self.cfg.poll_s)

    def _agents_lock_held(self) -> bool:
        return is_held(self.cfg.agents_lock_file)

    def _wait(self, result: Result, alive: Callable[[], bool], since: int = 0, began: float = 0) -> None:
        """Until it answers, ends, or its limit has passed. `since` and `began` belong to a launch
        of this call; without them the log is not quoted as if it were about this start."""
        name, log = result.name, self.cfg.log_file(result.name)
        port = {AGENTS: self.cfg.agents_port, MAIN: self.cfg.main_port,
                DASHBOARD: self.cfg.dashboard_port}[name]
        deadline = time.monotonic() + self.cfg.ready_wait_s
        trouble = "no answer yet"
        while True:
            was_alive = alive()  # before the look: one that comes up in between is seen by it
            found = self._ours_or_absent(name)
            if found.kind == identity.OURS:
                result.pid = found.process.pid
                left = max(1, deadline - time.monotonic())
                answer = probe.http_get(port, "/healthz" if name == DASHBOARD else "/health", left)
                if answer and answer[0] == 200:
                    self._accepts_work(answer[1], found.process)
                    result.ready = True
                    return
                trouble = f"it answers HTTP {answer[0]}" if answer else "it does not answer"
            elif not was_alive:
                result.pid = None
                result.log_tail = launch.last_lines(log, since) if since else []
                how = self._how_it_ended(name, began)
                if not how and result.unit:  # systemd could not even run the command
                    how = f"; its reason may be in: journalctl --user -u {result.unit}"
                raise NotReady(f"it ended{how}")
            if time.monotonic() >= deadline:
                result.log_tail = launch.last_lines(log, since) if since else []
                raise NotReady(f"still starting: {trouble}" if alive() else trouble)
            time.sleep(self.cfg.poll_s)

    def _how_it_ended(self, name: str, began: float) -> str:
        ends = [e for e in units.read_ends(self.cfg.ends_file(self.cfg.unit(name))) if e.at >= began > 0]
        if not ends:
            return ""
        last = ends[-1]
        how = {"exited": f" with exit status {last.status}", "killed": f" by signal {last.status}",
               "dumped": f" by signal {last.status}"}.get(last.code, f" ({last.result})")
        return how + (f", after {len(ends)} attempts" if len(ends) > 1 else "")

    def _accepts_work(self, body: bytes, process: identity.Process) -> None:
        try:
            draining = json.loads(body)["draining"]
        except (ValueError, KeyError, TypeError):
            return  # the dashboard, or a server without a drain
        if draining is True:
            watched = process.environ.get("FALKORCHAT_DRAIN_FILE", "an unknown file")
            raise NotReady(f"refuses new work: it watches the drain file {watched}")

    # ccg's broker: U8 of the plan

    def _broker(self, result: Result) -> None:
        result.ready, result.reason = None, "not available yet"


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
