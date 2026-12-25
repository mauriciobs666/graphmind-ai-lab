"""`dev-env stop` (plan 3.5): what is open and unfinished, the question, and the drain.

`run` is called under the lock. It stops nothing yet: `shut_down` is where the next unit begins.
"""

from __future__ import annotations

import os
import select
import signal
import sys
import termios
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from devenv import ccg, connections, drain, identity, launch, lock, probe, services, sessions, status, tools, units
from devenv.config import AGENTS, BY_NAME, CCG, DASHBOARD, DATABASE, MAIN, Config
from devenv.notes import RECONNECT
from devenv.text import shown

EXIT_STOPPED, EXIT_FAILED, EXIT_NOT_CONFIRMED = 0, 1, 3
STOPPED_HERE = (DASHBOARD, MAIN, AGENTS, CCG, DATABASE)  # the broker: U8 of the plan
DATABASE_LIMIT_S = 15
NAMED = 5                    # documents and runs of one server that are named

CYPHER_LABEL, CLIENT_LABEL = "cypher-mcp", "cypher-mcp.client-pid"  # cypher-mcp/docker-run.sh


# What is there

@dataclass
class Seen:
    """One service as the list found it."""

    name: str
    finding: identity.Finding
    state: units.State = units.GONE              # of its own unit
    starting: str | None = None                  # not up yet, or not known to be down: why
    by_hand: identity.Process | None = None      # what somebody is starting outside our units
    cannot_drain: str | None = None
    reply: drain.Reply | None = None
    silent: bool = False                         # up, and no answer in time

    @property
    def title(self) -> str:
        return BY_NAME[self.name].title

    @property
    def ours(self) -> bool:
        return self.finding.kind == identity.OURS


@dataclass(frozen=True)
class Line:
    text: str
    asks: bool = True    # whether it is a reason to ask


@dataclass
class Found:
    services: dict[str, Seen] = field(default_factory=dict)
    sessions: list[sessions.Session] = field(default_factory=list)
    parts: dict[str, list[Line]] = field(default_factory=dict)  # heading -> lines, in order

    @property
    def asks(self) -> bool:
        return any(ln.asks for lines in self.parts.values() for ln in lines)

    def text(self) -> str:
        shows = []
        for heading, lines in self.parts.items():
            shows.append(f"{heading}:{'' if lines else ' none'}")
            shows += [f"  {'!' if ln.asks else ' '} {shown(ln.text, 1500)}" for ln in lines]
        return "\n".join(shows)


SESSIONS = "Agent sessions open on this machine (sessions in other tools may not be seen)"
WORK = "Work in progress"
CONNECTED = "Connected to the main database"
SERVICES = "Services"


def look(cfg: Config, environ: Mapping[str, str]) -> Found:
    """Everything that a stop would cut off. What cannot be read is a line too, and a reason to ask."""
    return _Look(cfg, environ).all()


class _Look:
    def __init__(self, cfg: Config, environ: Mapping[str, str]):
        self.cfg, self.environ = cfg, environ
        self.env = launch.kept_environment(environ)
        self.starter = services.Starter(cfg, environ)
        self.found = Found(parts={SESSIONS: [], WORK: [], CONNECTED: [], SERVICES: []})
        self.sessions_line: list[Line] = []
        self.rebuilds: list[tuple[str, str, list[int]]] = []   # system, state, who holds its lock
        self.rebuilds_unknown: str | None = None
        self.containers: list[identity.Container] | None = None
        self.docker_trouble = ""

    def all(self) -> Found:
        parts: dict[str, Callable[[], None]] = {
            name: (lambda name=name: self._service(name)) for name in STOPPED_HERE}
        parts |= {"the agent sessions": self._sessions, "ccg's rebuilds": self._rebuilds,
                  "Docker's containers": self._containers}
        for name, error in _at_once(parts).items():
            if name in BY_NAME:
                self.found.services[name] = Seen(name, identity.Finding(identity.UNKNOWN, error))
            else:
                self._say(SERVICES, f"{name} cannot be read: {error}")
        self.found.services = {n: self.found.services[n] for n in STOPPED_HERE}
        for step in (self._show_sessions, self._show_services, self._show_work, self._show_rebuilds,
                     self._show_connected):
            step()
        return self.found

    def _say(self, part: str, text: str, asks: bool = True) -> None:
        self.found.parts[part].append(Line(text, asks))

    # Reading, each in a thread of its own

    def _sessions(self) -> None:
        try:
            self.found.sessions = sessions.open_sessions(self.cfg, self.environ, self.cfg.command_limit_s)
        except tools.NoAnswer as exc:
            self.sessions_line = [Line(f"they cannot be listed: {exc}")]

    def _rebuilds(self) -> None:
        try:
            for system in ccg.systems(self.cfg, self.environ):
                state = ccg.rebuild_state(self.cfg, self.environ, system.name)["state"]
                self.rebuilds.append((system.name, state, lock.holders(self.cfg.ccg_lock_file(system.name))))
        except ccg.LookupFailed as exc:
            self.rebuilds_unknown = str(exc)

    def _containers(self) -> None:
        try:
            self.containers = identity.containers(self.cfg, self.env)
        except identity.DockerError as exc:
            self.docker_trouble = str(exc)

    def _service(self, name: str) -> None:
        cfg = self.cfg
        if name in (DATABASE, CCG):
            self.found.services[name] = Seen(name, self.starter.look(name))
            return
        state = units.state(cfg, self.env, cfg.unit(name))
        seen = Seen(name, self.starter.look(name), state)
        if not seen.ours:
            self._not_up(seen)
        elif name != DASHBOARD:
            answer = probe.http_get(cfg.port(name), "/health", cfg.status_wait_s)
            body = answer[1] if answer else None
            seen.silent = answer is None
            seen.reply = drain.read(body) if answer else None
            seen.cannot_drain = services.cannot_drain(cfg, seen.finding.process, body)
        self.found.services[name] = seen

    def _not_up(self, seen: Seen) -> None:
        state = seen.state
        seen.by_hand = identity.coming_up_by_hand(self.cfg, seen.name)
        if state is units.SILENT:
            seen.starting = "systemd does not answer, so it may be starting"
        elif state.restarting:
            seen.starting = "it failed and waits for its automatic restart"
        elif state.coming_up:
            seen.starting = "it is still starting"
        elif seen.by_hand:
            seen.starting = f"it is being started by hand, {seen.by_hand}, which is left alone"
        elif lock.is_held(self.cfg.fallback_lock_file(seen.name)):
            seen.starting = "it is still starting, outside a unit"

    # Showing

    def _show_sessions(self) -> None:
        lines = self.found.parts[SESSIONS]
        for s in self.found.sessions:
            since = f", open since {status.moment(s.since)}" if s.since else ""
            lines.append(Line(f"{s.project}: {s.state}{since}{f', process {s.pid}' if s.pid else ''}"
                              f"{' (the one that runs this command)' if s.own else ''}", not s.own))
        lines += self.sessions_line

    def _show_services(self) -> None:
        up = [s.title for s in self.found.services.values() if s.ours]
        self._say(SERVICES, f"running, and would be stopped: {', '.join(up) or 'none'}", False)
        for s in self.found.services.values():
            if s.finding.kind == identity.UNKNOWN:
                self._say(SERVICES, f"{s.title}: {s.finding.what}")
            elif not s.ours and s.finding.what:
                self._say(SERVICES, f"{s.title}: {s.finding.what}: left alone", False)
            if s.starting:
                self._say(SERVICES, f"{s.title}: {s.starting}")

    def _show_work(self) -> None:
        for name, workspace in ((AGENTS, self.cfg.agents_workspace), (MAIN, self.cfg.main_workspace)):
            s = self.found.services[name]
            named = self.named(workspace)
            unfinished = _unfinished(s)
            if unfinished:
                self._say(WORK, f"{s.title}: {unfinished}{f'; {named}' if named else ''}")
            elif named:
                self._say(WORK, f"{s.title}: left from an earlier cut, and nothing works on it now: {named}", False)

    def named(self, workspace: str) -> str:
        return names(self.cfg, workspace) if self.found.services[DATABASE].ours else ""

    def _show_rebuilds(self) -> None:
        if self.rebuilds_unknown:
            self._say(WORK, f"it cannot be told whether a ccg rebuild runs: {self.rebuilds_unknown}")
        for system, state, holders in self.rebuilds:
            if state == "unknown":
                self._say(WORK, f"it cannot be told whether a rebuild of ccg's graph of {system} runs")
            elif state == "running":
                by = next((s for s in (sessions.owner(p, self.found.sessions) for p in holders) if s), None)
                self._say(WORK, f"a rebuild of ccg's graph of {system}"
                                + (f", in the agent session of {by.project} (process {by.pid})" if by else "")
                                + ": it is not waited for, and is lost with the graph")

    def _show_connected(self) -> None:
        database = self.found.services[DATABASE]
        cypher = [c for c in self.containers or () if c.running and c.labels.get(CYPHER_LABEL) == "1"]
        for c in cypher:
            self._cypher(c)
        if self.containers is None:
            self._say(CONNECTED, f"the containers cannot be listed, Docker does not answer: {self.docker_trouble}")
        if not database.ours or self.containers is None:
            return
        try:
            seen = connections.look(self.cfg, self.env, database.finding.container, self.containers, DATABASE_LIMIT_S)
        except tools.NoAnswer as exc:
            self._say(CONNECTED, f"it cannot be told which programs use it: {exc}")
            return
        for pid, name in sorted(seen.pids.items()):
            if not self._managed(pid):
                by = sessions.owner(pid, self.found.sessions)
                self._say(CONNECTED, described(self.cfg, pid, name)
                          + (f", started by the agent session of {by.project}" if by else ""))
        for c in seen.containers:
            if c not in cypher:
                project = c.labels.get(identity.COMPOSE_LABEL)
                self._say(CONNECTED, f"container {c.name}" + (f" of the Compose project {project}" if project else ""))
        for text in seen.others:
            self._say(CONNECTED, text)

    def _managed(self, pid: int) -> bool:
        """This command itself, or part of a service that `dev-env` manages."""
        ours = {s.finding.process.pid for s in self.found.services.values() if s.ours and s.finding.process}
        return pid == os.getpid() or bool(ours & {pid, *sessions.ancestors(pid)}) \
            or identity._in_our_unit(self.cfg, pid)

    def _cypher(self, c: identity.Container) -> None:
        """A container of the `cypher` MCP server. One of a listed session, or of the dashboard, is no
        reason to ask by itself."""
        who = f"container {c.name} (cypher MCP server)"
        said = c.labels.get(CLIENT_LABEL, "")
        if not said:
            return self._say(CONNECTED, f"{who}: whose it is cannot be told, it was started before it carried that")
        pid = int(said) if said.isascii() and said.isdigit() else 0
        client = identity.process(pid) if pid else None
        # The number alone could belong to another program by now.
        if not client or client.uid != os.getuid() or f"{CLIENT_LABEL}={said}" not in client.argv:
            return self._say(CONNECTED, f"{who}: the program that started it has ended")
        by = sessions.owner(pid, self.found.sessions)
        if by:
            return self._say(CONNECTED, f"{who} of the agent session of {by.project} (process {by.pid})", False)
        dashboard = self.found.services[DASHBOARD]
        if dashboard.ours and dashboard.finding.process.pid in sessions.ancestors(pid):
            return self._say(CONNECTED, f"{who} of the dashboard", False)
        self._say(CONNECTED, f"{who} of no listed agent session, started by {described(self.cfg, pid, 'docker')}")


def _at_once(parts: Mapping[str, Callable[[], None]]) -> dict[str, str]:
    """Runs all of them; the failures by name. Each one's own questions have limits."""
    failed = {}

    def one(name: str, read: Callable[[], None]) -> None:
        try:
            read()
        except Exception as exc:  # noqa: BLE001 - it must not be missing without a word
            failed[name] = f"internal error ({type(exc).__name__}: {exc})"
    threads = [threading.Thread(target=one, args=item, daemon=True) for item in parts.items()]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return failed


def _unfinished(s: Seen) -> str:
    """Why a stop may cut something off on this server, or ""."""
    if not s.ours or s.name not in (AGENTS, MAIN):
        return ""
    if s.cannot_drain:
        return f"it cannot stop accepting work or say what is unfinished: {s.cannot_drain}"
    if s.silent:
        return "busy or stuck, it cannot say what is unfinished"
    if not s.reply:
        return "its reply does not say what is unfinished"
    return s.reply.unfinished


def names(cfg: Config, workspace: str) -> str:
    """The documents and runs of a workspace that the database holds as unfinished. The database does
    not know whether anybody still works on them: only a server's counts say that."""
    asked = (("documents being processed",
              "MATCH (d:Document) WHERE d.status = 'processing' RETURN d.title, d.documentId"),
             ("workflow runs",
              "MATCH (r:WorkflowRun) WHERE r.status = 'running' RETURN r.defKey, r.runId"))
    told = []
    try:
        with connections.Database(cfg.db_port, DATABASE_LIMIT_S) as db:
            for what, query in asked:
                reply = db.ask("GRAPH.RO_QUERY", f"ws:{workspace}", f"{query} LIMIT {NAMED + 1}", "TIMEOUT", "5000")
                rows = [f"{shown(row[0] or 'untitled', 60)} ({shown(row[1], 40)})" for row in reply[1]]
                if rows:
                    told.append(f"{what}: {', '.join(rows[:NAMED])}{' and more' if len(rows) > NAMED else ''}")
    except (tools.NoAnswer, LookupError, TypeError):
        pass  # the names are a help; what is unfinished was said by the server
    return "; ".join(told)


INTERPRETERS = ("python", "node", "bash", "sh", "ruby", "perl")


def described(cfg: Config, pid: int, name: str) -> str:
    """A program for the owner. Of its arguments only the script or module is told: others may be secret."""
    p = identity.process(pid)
    if not p or not p.argv:
        return f"{shown(name, 80)} (process {pid})"
    kind, what = identity.classify(cfg, MAIN, p)
    if kind == identity.UNMANAGED:
        return what.removesuffix(",")
    if kind == identity.OURS:
        return f"a falkor-chat server of this repository, process {pid}, that is none of the services"
    program = os.path.basename(p.argv[0])
    if program.rstrip("0123456789.") in INTERPRETERS:
        words = [a for a in p.argv[1:4] if a != "-m"]
        script = next((a for a in words if not a.startswith("-")), "")
        if script and "-c" not in p.argv[1:3]:
            program += f" {os.path.basename(script)}"
    return f"{program} (process {pid}, in {p.cwd})"


# The question

class NoTerminal(Exception):
    pass


def ask(question: str, limit_s: float) -> str | None:
    """None: yes. Otherwise why it counts as a no. NoTerminal when nobody can be asked."""
    try:
        if not os.isatty(0) or not os.isatty(1) or os.tcgetpgrp(0) != os.getpgrp():
            raise NoTerminal  # the last: in the background, where reading would suspend it with the lock
        termios.tcflush(0, termios.TCIFLUSH)  # nothing typed before the question answers it
        print(question, end=" ", flush=True)
        if not select.select([0], [], [], limit_s)[0]:
            print(flush=True)
            return f"no answer within {limit_s:.0f} s"
        answer = os.read(0, 1000)
    except (OSError, termios.error):  # not our terminal, or it has gone
        raise NoTerminal from None
    if not answer.endswith(b"\n"):
        print(flush=True)
    return None if answer.strip().lower() in (b"y", b"yes") else "declined"


SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


def hold_signals() -> None:
    """The first signal ends the command through its cleanup, and a second one cannot cut that short.
    It cannot be suspended either: both servers would go on refusing work."""
    def first(number: int, _) -> None:
        for each in SIGNALS:
            signal.signal(each, signal.SIG_IGN)
        if number == signal.SIGINT:
            raise KeyboardInterrupt
        sys.exit(128 + number)
    for number in SIGNALS:
        if signal.getsignal(number) != signal.SIG_IGN:  # as under nohup
            signal.signal(number, first)
    signal.signal(signal.SIGTSTP, signal.SIG_IGN)


# The stop

@dataclass
class Stopping:
    """What `shut_down` gets. The drain file exists, and `run` removes it afterwards."""

    cfg: Config
    environ: Mapping[str, str]
    found: Found                 # the services to stop, as they were found before the question
    cut: dict[str, str]          # server -> what is unfinished or was not confirmed: cut off by a stop
    put: Callable[[str], None]   # a line of the report
    say: Callable[[str], None]   # a line about the command itself
    kept: bool = True            # whether the servers go on; decides what is reported at the end


def shut_down(now: Stopping) -> int:
    """Steps 6 to 9 of the plan: the services, the two databases and the report. Not built yet."""
    now.say("the question and the wait are over, but stopping itself is not built yet: nothing was stopped")
    return EXIT_FAILED


def run(cfg: Config, environ: Mapping[str, str], yes: bool, put: Callable[[str], None],
        say: Callable[[str], None]) -> int:
    file = drain.DrainFile(cfg)
    leftover, refused_since, now = os.path.lexists(file.path), None, None
    try:
        try:
            found = look(cfg, environ)
            put(found.text())
            if found.asks and not _agreed(cfg, yes, "Stop all the same? What is marked with ! is cut off or "
                                          "loses the environment.", say):
                return EXIT_NOT_CONFIRMED
            now = Stopping(cfg, environ, found, _cannot_say(found), put, say)
            refused_since = time.monotonic()
            file.create()
            unsure = _drain(now)
            if unsure:
                put("\n".join(["Not finished, or not confirmed to be:", *(f"  ! {shown(ln, 1500)}" for ln in unsure)]))
                if not _agreed(cfg, yes, "Stop now and cut that off?", say):
                    return EXIT_NOT_CONFIRMED
            return shut_down(now)
        finally:
            trouble = file.remove()
    finally:  # once more: a signal could end the lines above before the first of them
        trouble = file.remove()
        if trouble:
            say(trouble)
        elif refused_since and now.kept:
            say(f"everything keeps running. For {time.monotonic() - refused_since:.0f} s both servers refused new "
                f"work with an error. A program that called one in that time may have to connect again; in an "
                f"agent session, type {RECONNECT}")
        elif leftover and refused_since is None:
            say(f"removed the drain file {file.path} that an earlier, interrupted stop left behind")


def _agreed(cfg: Config, yes: bool, question: str, say: Callable[[str], None]) -> bool:
    if yes:
        return True
    try:
        why = ask(f"{question} [y/N] (no answer within {cfg.answer_wait_s:.0f} s means no)", cfg.answer_wait_s)
    except NoTerminal:
        say("nothing was stopped: this needs a yes, and there is no terminal to ask in. An agent shows the owner "
            f"the list above and, only after the owner agrees, runs: {cfg.repo}/dev-env/dev-env stop --yes")
        return False
    if why:
        say(f"nothing was stopped: {why}")
    return not why


def _cannot_say(found: Found) -> dict[str, str]:
    """The servers that the drain cannot read. They were in the first question."""
    return {s.name: s.cannot_drain for s in found.services.values() if s.ours and s.cannot_drain}


def _drain(now: Stopping) -> Sequence[str]:
    """Waits for the servers that can drain; a line for each that did not confirm, also in `now.cut`."""
    cfg, found = now.cfg, now.found
    servers = {name: s.finding.process for name in (AGENTS, MAIN)
               if (s := found.services[name]).ours and not s.cannot_drain}
    if servers:
        now.put("The servers refuse new work now. Waiting until nothing is unfinished, "
                f"at most {cfg.drain_wait_s:.0f} s.")
    unsure = {name: r.seen for name, r in drain.wait(cfg, launch.kept_environment(now.environ), servers).items()
              if not r.confirmed}
    now.cut |= unsure
    lines = []
    for name, seen in unsure.items():
        workspace = cfg.agents_workspace if name == AGENTS else cfg.main_workspace
        named = names(cfg, workspace) if found.services[DATABASE].ours else ""
        lines.append(f"{BY_NAME[name].title}: it did not confirm that nothing is unfinished: {seen}"
                     + (f"; {named}" if named else ""))
    return lines
