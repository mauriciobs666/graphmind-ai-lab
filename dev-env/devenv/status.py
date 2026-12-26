"""`dev-env status`: what runs, what does not and how it ended (plan 3.1, 3.2).

It only reads. It takes no lock, launches no service and changes no file; to a service it sends a
question only after `identity` has found it to be ours.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field

from devenv import broker, ccg, identity, last_end, launch, lock, outside, probe, services, units
from devenv.config import AGENTS, BROKER, CCG, DASHBOARD, DATABASE, MAIN, SERVICES, Config
from devenv.text import quoted

RUNNING = "running"
STARTING = "starting"
STOPPING = "stopping"
RESTARTING = "restarting after a failure"
NOT_RUNNING = "not running"
GAVE_UP = "gave up"
BY_FORCE = "ended by force"
ELSE = "something else"          # holds its name or its port; nothing was sent to it
UNMANAGED = "not managed"        # this repository's, started by hand with other settings
UNKNOWN = "unknown"              # Docker or systemd does not answer
NOT_YET = services.NOT_YET

CCG_LIMIT_S = 30


@dataclass
class Seen(services.Result):
    """One service as it is now. `to_dict` is `start`'s entry with `state` and `lastEnd` in place of
    `outcome`."""

    state: str = NOT_RUNNING
    last_end: units.End | None = None

    def to_dict(self) -> dict:
        d = super().to_dict()
        del d["outcome"]
        return {"name": d.pop("name"), "title": d.pop("title"), "state": self.state} | d | {
            "lastEnd": end_dict(self.last_end)}


@dataclass
class Status:
    running: dict | None = None      # the start or stop that runs now (lock.holder)
    drain: dict | None = None        # {"path", "leftover"}
    services: list[Seen] = field(default_factory=list)
    rebuilds: list[dict] = field(default_factory=list)  # ccg.rebuild_state of each system
    lookup_error: str | None = None  # why `rebuilds` is empty although ccg may serve systems


def end_dict(end: units.End | None) -> dict | None:
    return end and {"at": end.at, "result": end.result, "code": end.code, "status": end.status}


def moment(at: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(at))


def look(cfg: Config, environ: Mapping[str, str]) -> Status:
    found = Status()
    found.running, found.drain = running_and_drain(cfg)
    looker = Looker(cfg, environ, found)
    seen: dict[str, Seen] = {}

    def settle(name: str) -> None:
        seen[name] = looker.one(name)

    def rebuilds() -> None:
        try:
            found.rebuilds = [ccg.rebuild_state(cfg, environ, s.name) for s in ccg.systems(cfg, environ)]
        except ccg.LookupFailed as exc:
            found.lookup_error = str(exc)
    threads = [threading.Thread(target=settle, args=(s.name,), daemon=True) for s in SERVICES]
    threads.append(threading.Thread(target=rebuilds, daemon=True))
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    found.services = [seen[s.name] for s in SERVICES]
    return found


def running_and_drain(cfg: Config) -> tuple[dict | None, dict | None]:
    """A drain file is a leftover only when nobody holds the lock. The file is looked at before and
    after, because a stop that ends in between takes both away."""
    there = os.path.lexists(cfg.drain_file)
    running = lock.holder(cfg.lock_file)
    if not there or not os.path.lexists(cfg.drain_file):
        return running, None
    return running, {"path": str(cfg.drain_file), "leftover": running is None}


class Looker:
    def __init__(self, cfg: Config, environ: Mapping[str, str], now: Status):
        self.cfg, self.environ, self.now = cfg, environ, now
        self.env = launch.kept_environment(environ)
        self.starter = services.Starter(cfg, environ)

    def one(self, name: str) -> Seen:
        seen = Seen(name, self.cfg.address(name))
        try:
            {DATABASE: self._database, CCG: self._ccg, AGENTS: self._server, MAIN: self._server,
             DASHBOARD: self._server, BROKER: self._broker}[name](seen)
        except (services.NotReady, launch.TooSlow) as exc:
            seen.reason = str(exc)
        except Exception as exc:  # noqa: BLE001 - one service's trouble must not hide the others
            seen.state, seen.reason = UNKNOWN, f"internal error ({type(exc).__name__}: {exc})"
        seen.tidy()
        return seen

    def _find(self, seen: Seen) -> identity.Finding | None:
        """The finding when the service is ours and runs; otherwise `seen` says what is there."""
        found = self.starter.look(seen.name)
        self._say(seen, found)
        return found if found.kind == identity.OURS else None

    def _say(self, seen: Seen, found: identity.Finding) -> None:
        if found.kind == identity.OURS:
            seen.state = RUNNING
            return
        seen.state = {identity.OTHER: ELSE, identity.UNMANAGED: UNMANAGED, identity.UNKNOWN: UNKNOWN,
                      identity.ABSENT: NOT_RUNNING, identity.LEFTOVER: NOT_RUNNING}[found.kind]
        seen.reason = found.what or None

    def _log(self, seen: Seen, tail: bool = False) -> None:
        path = self.cfg.log_file(seen.name)
        if path.exists():
            seen.log = str(path)
            seen.log_tail = launch.last_lines(path) if tail else []

    def _database(self, seen: Seen) -> None:
        self._log(seen)
        found = self.starter.look(DATABASE)
        self._say(seen, found)
        if found.ended:
            end = str(last_end.read(self.cfg, self.env, found.ended))
            seen.reason = f"{found.what}; its last run: {end}" if found.what else end
        elif found.kind == identity.ABSENT:
            seen.reason = last_end.UNKNOWN
        elif found.kind == identity.OURS:
            c = found.container
            seen.container, seen.notes = c.id, [*found.notes, *self._settings(c)]
            seen.reason = self.starter.database_trouble(self.cfg.status_wait_s)
            seen.ready = seen.reason is None

    def _settings(self, c: identity.Container) -> list[str]:
        """What the next start puts right."""
        notes = []
        if c.policy:
            notes.append(f"it has the restart policy {quoted(c.policy)}, and would come back after a stop: the next "
                         "`dev-env start` takes it off")
        lacks = [text for lacking, text in ((not c.save_rule, "it does not save by itself every 5 minutes"),
                                            (c.auto_remove, "its log goes with it when it ends (--rm)")) if lacking]
        if lacks:
            notes.append(f"it was started before its settings changed: {', and '.join(lacks)}. The next start "
                         "after a stop puts that right")
        return notes

    def _ccg(self, seen: Seen) -> None:
        self._log(seen)
        found = self._find(seen)
        if found:
            seen.container = found.container.id
            try:
                done = launch.as_child(launch.ccg_graphs(self.cfg, self.environ), CCG_LIMIT_S, log=False)
            except OSError as exc:  # a checkout without ccg's Python environment
                seen.reason = f"ccg cannot be asked: {exc.strerror}: {exc.filename}"
                return
            seen.graphs, seen.reason = ccg.graphs(done)
            seen.ready = seen.reason is None

    def _broker(self, seen: Seen) -> None:
        found = broker.look(self.cfg, self.environ, self.cfg.command_limit_s)
        seen.state = {broker.RUNNING: RUNNING, broker.DOWN: NOT_RUNNING, broker.COMING: STARTING,
                      broker.ELSEWHERE: ELSE, broker.NOT_YET: NOT_YET, broker.UNKNOWN: UNKNOWN}[found.kind]
        seen.ready = None if found.kind == broker.NOT_YET else \
            found.kind == broker.RUNNING and found.reply.answers
        seen.reason = f"{found.what}is left alone" if found.kind == broker.ELSEWHERE else found.what or None
        seen.pid = found.process and found.process.pid
        if found.reply:
            seen.address, seen.notes = found.reply.address, broker.notes(found.reply)

    def _server(self, seen: Seen) -> None:
        name = seen.name
        self._log(seen)
        unit = self.cfg.unit(name)
        state = units.state(self.cfg, self.env, unit)
        seen.unit = unit if state.alive else None
        ends = units.read_ends(self.cfg.ends_file(unit))
        seen.last_end = ends[-1] if ends else None
        found = self._find(seen)
        if found:
            seen.pid = found.process.pid
            held = units.holds(state, unit, seen.pid)
            seen.unit = unit if held else None
            seen.notes = [] if held else outside.note(self.cfg, name, self.environ, found.process)
            if state.ending and held:
                seen.state = STOPPING
            else:
                self._answers(seen, found.process)
        elif seen.state == NOT_RUNNING:
            self._silent(seen, state)

    def _answers(self, seen: Seen, process: identity.Process) -> None:
        limit = self.cfg.status_wait_s
        answer = probe.http_get(self.cfg.port(seen.name), "/healthz" if seen.name == DASHBOARD else "/health", limit)
        if not answer:
            seen.reason = f"no answer within {limit:g} s: busy or stuck"
        elif answer[0] != 200:
            seen.reason = f"it answers HTTP {answer[0]}"
        else:
            watched = services.drain_watched(answer[1], process)
            if seen.name != DASHBOARD:
                seen.cannot_drain = services.cannot_drain(self.cfg, process, answer[1])
            seen.reason = watched and self._refuses(watched)
            seen.ready = not watched

    def _refuses(self, watched: str) -> str:
        if os.path.realpath(watched) != os.path.realpath(self.cfg.drain_file):
            return services.refuses(watched)
        # As it is at this moment, which may be later than the first look.
        running, drain = running_and_drain(self.cfg)
        if drain and drain["leftover"]:
            return "refuses new work, because of the leftover drain file"
        if (running or {}).get("command") == "stop":
            return "refuses new work: a stop is running"
        return "refuses new work for the moment"

    def _silent(self, seen: Seen, state: units.State) -> None:
        """Ours, and nothing listens on its port."""
        end = seen.last_end
        by_hand = None if state.alive else identity.coming_up_by_hand(self.cfg, seen.name)
        if state is units.SILENT:
            seen.state = UNKNOWN
            seen.reason = "nothing listens on its port, and systemd does not answer: it may be starting"
        elif state.ending:
            seen.state = STOPPING
        elif state.restarting:
            seen.state = RESTARTING
            seen.reason = f"it ended{end.how}" if end else None
            self._log(seen, tail=True)
        elif state.coming_up:
            seen.state, seen.reason = STARTING, "nothing listens on its port yet"
        elif lock.is_held(self.cfg.fallback_lock_file(seen.name)):
            seen.state, seen.reason = STARTING, "started outside its unit; nothing listens on its port yet"
        elif by_hand:
            seen.state, seen.reason = STARTING, f"started by hand, {by_hand}; nothing listens on its port yet"
        elif end and end.result == "timeout":
            seen.state, seen.reason = BY_FORCE, f"its last run in its unit was ended by force at {moment(end.at)}"
        elif end and end.result != "success":
            seen.state = GAVE_UP
            seen.reason = f"its last run in its unit failed at {moment(end.at)}{end.how}"
            self._log(seen, tail=True)
