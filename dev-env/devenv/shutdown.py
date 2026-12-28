"""Stopping everything after the question and the drain (plan 3.5, steps 6 to 9), and the report.

`stop.run` calls `shut_down` under the lock, with the drain file present, and removes that file afterwards.
"""

from __future__ import annotations

import os
import threading
import time

from devenv import ccg, database_end, ending, identity, image, last_end, launch, notes, sessions, tools
from devenv.config import AGENTS, BROKER, BY_NAME, CCG, DASHBOARD, DATABASE, MAIN
from devenv.clock import Clock
from devenv.database_end import KEPT, PENDING, STOPPED, UNCONFIRMED, UNTOUCHED, Outcome
from devenv.services import Starter
from devenv.text import quoted, shown

EXIT_STOPPED, EXIT_FAILED = 0, 1
SERVERS = (DASHBOARD, MAIN, AGENTS)  # one that is left keeps the main database; the broker does not use it
BACK = "`dev-env start` brings everything back"


def shut_down(now) -> int:
    """`now`: stop.Stopping."""
    return _ShutDown(now).run()


class _ShutDown:
    def __init__(self, now):
        self.now, self.cfg, self.listed = now, now.cfg, now.found.services
        self.env = launch.kept_environment(now.environ)
        self.starter = Starter(now.cfg, now.environ)
        self.servers: dict[str, ending.Ended] = {}
        self.broker = ending.Ended(BY_NAME[BROKER].title)
        self.rebuilds: list[ending.Ended] = []
        self.ccg = ending.Ended(BY_NAME[CCG].title)
        self.sandboxes = ""                      # why those of an ended rebuild are not known to be gone
        self.clients, self.clients_unknown = now.found.clients, ""
        self.database: Outcome | None = None
        self.replaced = False                    # the one of the first list has ended, and another one came

    def run(self) -> int:
        self.now.kept = False
        try:
            self._servers()
            self._ccg()
            self._database()
        except BaseException:
            self.now.say(f"it ended before everything was stopped; {BACK}")
            raise
        self._report()
        left = [*self.servers.values(), self.broker, self.ccg, *(r for r in self.rebuilds if r.failed)]
        whole = not any(e.left or e.unwritable for e in left) and not self.replaced and not self.sandboxes \
            and self.database.kind == STOPPED
        return EXIT_STOPPED if whole else EXIT_FAILED

    # Step 6

    def _servers(self) -> None:
        self.now.put("Stopping the dashboard, the two servers and ccg's broker.")

        def end(name: str) -> None:
            title = BY_NAME[name].title
            try:
                self.servers[name] = ending.Server(self.cfg, self.starter, name, title, self.listed[name].finding).end()
            except Exception as exc:  # noqa: BLE001 - it must hold back the database
                self.servers[name] = ending.Ended(title, True, left=f"internal error ({type(exc).__name__}: {exc})")

        def end_broker() -> None:
            try:
                self.broker = ending.end_broker(self.cfg, self.now.environ, self.listed[BROKER].broker, self.broker.title)
            except Exception as exc:  # noqa: BLE001 - its end is not proven
                self.broker.left = f"internal error ({type(exc).__name__}: {exc})"
        threads = [threading.Thread(target=end, args=(n,), daemon=True) for n in SERVERS]
        threads.append(threading.Thread(target=end_broker, daemon=True))
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for name in SERVERS:
            self._tell(self.servers[name])
        self._tell(self.broker)
        if self.broker.was_there:  # its own answer says what was cut off, if it has ended
            self.now.cut.pop(BROKER, None)

    def _tell(self, e: ending.Ended) -> None:
        said = f"not stopped: {e.left}" if e.left else "stopped" if e.was_there else "was not running"
        self._line(f"{e.title}: {'; '.join([said, *e.texts])}")

    def _line(self, text: str) -> None:
        self.now.put(f"  {shown(text, 1500)}")

    # Step 7, and before it the rebuilds that would fill the graph

    def _ccg(self) -> None:
        for system in ending.rebuilt_systems(self.cfg, self.now.found.systems):
            self._rebuild(ending.end_rebuild(self.cfg, self.env, system, self._session))
        for result in ending.end_other_rebuilds(self.cfg):  # whatever those files say, the processes are the proof
            self._rebuild(result)
        if any(r.stopped for r in self.rebuilds):
            self._sandboxes()
        self.ccg = ending.end_ccg(self.cfg, self.now.environ, self.starter.look, self.listed[CCG].finding,
                                  self.ccg.title)
        self._tell(self.ccg)

    def _rebuild(self, result: ending.Ended) -> None:
        if result.was_there or result.left:
            self.rebuilds.append(result)
            self._tell(result)

    def _sandboxes(self) -> None:
        """Those of a rebuild go with it, but Docker goes on with one whose client was ended by force."""
        limit = Clock(self.cfg.sandbox_wait_s)
        while True:
            found = self._containers()
            # One that cannot be read could be one of them.
            names = [quoted(c.name) for c in [*notes.running_sandboxes(found or ()),
                                              *(c for c in found or () if c.unreadable)]]
            if found is not None and not names:
                return
            if not limit.left():
                break
            time.sleep(limit.left(self.cfg.poll_s))
        self.sandboxes = f"not proven to be gone: {', '.join(names)}" if names else \
            "not known to be gone: Docker does not answer"
        self._line(f"Sandboxes of the rebuild: {self.sandboxes}")

    def _session(self, pid: int) -> str:
        by = sessions.owner(pid, self.now.found.sessions)
        return by.project if by else ""

    # Step 8

    def _database(self) -> None:
        listed, first = self.listed[DATABASE].finding, self.now.first.services[DATABASE].finding
        found, alone = database_end.look(listed, self.starter.look)
        if found.kind == identity.OURS and not alone:
            database_end.Ending(self.cfg, self.env, found.container, self._in_use).run(self._database_is)
        elif found.kind == identity.UNKNOWN or found.kind == identity.OURS:
            self._database_is(Outcome(KEPT, alone))
        elif identity.left_running(self.cfg, found):
            self._database_is(Outcome(UNTOUCHED, f"left as it is, and not saved: {alone}"))
        else:
            self._database_is(self._was_down(found, (listed.kind, first.kind), f"; {alone}: left alone" if alone else ""))
        listed_run = next((f.container.run for f in (first, listed) if f.kind == identity.OURS), None)
        last = found.ended or found.container
        self.replaced = bool(listed_run and last) and last.run != listed_run
        if self.replaced:  # a crash, and somebody has started it again
            self._line(f"The main database of the first list {last_end.MISSING}; another run had taken its place")

    def _was_down(self, found: identity.Finding, listed: tuple[str, str], left: str) -> Outcome:
        """It does not run, and this stop has not ended it: only the log of its ended container proves a save."""
        end = last_end.read(self.cfg, self.env, found.ended) if found.ended else None
        if identity.OURS in listed:
            what = "it ended before it was told to"
        elif identity.UNKNOWN in listed:
            what = "it does not run, and it could not be told whether it did"
        else:
            what, self.clients = "was not running" if end else "not running", []
        return Outcome(STOPPED if end and end.saved else UNCONFIRMED, f"{what}; {end or last_end.UNKNOWN}{left}")

    def _database_is(self, outcome: Outcome) -> None:
        self.database = outcome
        self._line(f"{BY_NAME[DATABASE].title}: {outcome.text}")

    def _in_use(self) -> str:
        """Who would lose it although `stop` leaves him running: a server that has not ended, or one that
        comes up by hand, also since a moment ago; and any other falkor-chat server that nobody has agreed
        to cut off, because it was not in the list."""
        try:
            self.clients = self.now.clients_now()  # only to name them, and before the look that decides
        except tools.NoAnswer as exc:
            self.clients_unknown = str(exc)
        if self.ccg.unwritable:  # a full disk would fail its own save too
            return self.ccg.unwritable
        for name in SERVERS:
            result = self.servers[name]
            if result.left:
                return f"{result.title} was not stopped"
            by_hand = ending.started_by_hand(self.cfg, name) or ending.orphan(self.cfg, name)
            found = self.starter.look(name)
            if found.kind == identity.OURS:
                by_hand = f"process {found.process.pid} has come up"
            if by_hand:
                result.left = by_hand
                self._tell(result)
                return f"{result.title} is coming up again"
        for p in identity.chat_servers(self.cfg):  # a start script becomes its server, or starts it
            if not self.now.listed(p.pid):
                return f"{identity.chat_server(p)}, was started after the list; it was left alone"
        return ""

    # Step 9

    def _report(self) -> None:
        now, put = self.now, self.now.put
        for name, seen in now.cut.items():
            if now.cut_off(name):  # also when it has ended by itself since, or was started again
                self._line(f"{BY_NAME[name].title}: what it had not finished was cut off ({seen})")
        if self.ccg.stopped:
            for system in now.found.systems or [""]:
                minutes = ccg.minutes(self.cfg, system) if system else ccg.USUAL_MINUTES
                self._line(f"ccg's graph{f' of {system}' if system else ''} is gone; a rebuild takes about {minutes} "
                           f"minutes; {ccg.WHEN_BUSY}: dev-env start --rebuild-ccg{f' {system}' if system else ''}")
        put("Ports:")
        containers = self._containers()
        for port in (self.cfg.db_port, self.cfg.main_port, self.cfg.agents_port):
            self._line(f"{port}: {self._holder(port, containers)}")
        still = self._still_running(containers)
        put(f"Still running, and not touched:{'' if still else ' nothing that dev-env knows of'}")
        for text in still:
            self._line(text)
        if self.servers[AGENTS].stopped:
            put(f"Open agent sessions have lost their connections. After the next start, type {notes.RECONNECT} in "
                "them.")
        if self.database and self.database.kind in (KEPT, PENDING):
            put(f"{BACK}.")

    def _containers(self) -> list[identity.Container] | None:
        try:
            return identity.containers(self.cfg, self.env)
        except identity.DockerError:
            return None

    def _holder(self, port: int, containers: list[identity.Container] | None) -> str:
        for c in containers or ():
            if c.running and any(p == port for _, _, p in c.ports):
                return f"taken by container {quoted(c.name)}"
        holder = identity.port_holder(port)
        return f"taken by {holder}" if holder else "free"

    def _still_running(self, containers: list[identity.Container] | None) -> list[str]:
        found = []
        model = notes.model_server(self.cfg, self.now.environ)
        if model["answers"]:
            found.append(f"the local model server at {model['address']}")
        servers = {p.pid: p for p in identity.chat_servers(self.cfg)}
        found += [identity.chat_server(p) for p in servers.values()
                  if not servers.keys() & {*sessions.ancestors(p.pid)}]
        download = image.running(self.cfg, self.env, self.cfg.systemctl_limit_s)
        if download is not False:
            found.append(f"the download of the databases' image, in {self.cfg.unit(launch.IMAGE_PULL)}" if download else
                         "whether the databases' image is being downloaded is not known: systemd does not answer")
        if containers is None:
            found.append("containers: Docker does not answer, so they are not known")
        running = {c.id: c for c in containers or () if c.running}
        found += [f"ccg's sandbox {quoted(c.name)}: it ends by itself, and can use up to 4 GB until then"
                  for c in notes.running_sandboxes(running.values())]
        cypher = sorted(quoted(c.name) for c in running.values() if c.labels.get("cypher-mcp") == "1")
        if cypher:
            found.append(f"cypher MCP servers of agent sessions: {', '.join(cypher)}")
        tank = sorted(quoted(c.name) for c in running.values()
                      if c.labels.get(identity.COMPOSE_LABEL) == identity.TANK_PROJECT)
        if tank:
            found.append(f"the tank agent's stack: {', '.join(tank)}")
        if self.database and self.database.kind in (STOPPED, UNCONFIRMED):
            if self.clients_unknown:
                found.append(f"who has lost the main database could not be read again ({self.clients_unknown}); "
                             "from the list:")
            for client in self.clients:
                if client.pid not in servers and (client.pid is None or os.path.exists(f"/proc/{client.pid}")) \
                        and (client.container is None or client.container in running):
                    found.append(f"{client.text}: it has lost the main database")
        return found
