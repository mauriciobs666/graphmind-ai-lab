"""Which programs are connected to the main database (plan 3.5, step 2).

Two sources, and each misses some. `ss` shows the sockets of this machine: programs on it, containers
that come through the published port, and Docker's own proxy. `CLIENT LIST` shows what the database
sees: a container's own address, or the bridge gateway's for all that came through this machine. A
container on another Docker network is seen at the gateway's address too, and has no socket here: what
is in the second source and not in the first is that.
"""

from __future__ import annotations

import re
import socket
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from devenv import tools
from devenv.clock import Clock
from devenv.config import Config
from devenv.identity import Container
from devenv.text import quoted, shown

HOST = "127.0.0.1"
INSIDE = 6379        # the database's port in its container
PROXY = "/docker.service"


class Database:
    """One connection to a database that `identity` has found to be ours. `limit_s` covers all that
    is asked on it. No question changes anything."""

    def __init__(self, port: int, limit_s: float):
        self.port, self.clock, self.rest = port, Clock(limit_s), b""

    def __enter__(self) -> Database:
        try:
            self.socket = socket.create_connection((HOST, self.port), timeout=max(0.01, self.clock.left()))
        except OSError as exc:
            raise tools.NoAnswer(f"the main database: {exc.strerror or 'no connection in time'}") from None
        return self

    def __exit__(self, *_) -> None:
        self.socket.close()

    def ask(self, *words: str):
        """Its reply: text, a number, None or a list of these. An error is NoAnswer."""
        sent = [w.encode() for w in words]
        try:
            self.socket.settimeout(max(0.01, self.clock.left()))
            self.socket.sendall(b"*%d\r\n" % len(sent) + b"".join(b"$%d\r\n%s\r\n" % (len(w), w) for w in sent))
            return self._reply()
        except TimeoutError:
            raise tools.NoAnswer("the main database did not answer in time") from None
        except OSError as exc:
            raise tools.NoAnswer(f"the main database: {exc.strerror}") from None
        except ValueError:
            raise tools.NoAnswer("the main database gave an unknown reply") from None

    def _more(self) -> None:
        left = self.clock.left()
        if not left:
            raise TimeoutError
        self.socket.settimeout(left)
        got = self.socket.recv(65536)
        if not got:
            raise tools.NoAnswer("the main database ended the connection")
        self.rest += got

    def _reply(self):
        while b"\r\n" not in self.rest:
            self._more()
        line, self.rest = self.rest.split(b"\r\n", 1)
        kind, text = line[:1], line[1:].decode(errors="replace")
        if kind == b"+":
            return text
        if kind == b"-":
            raise tools.NoAnswer(f"the main database: {shown(text, 200)}")
        if kind not in (b":", b"$", b"*"):
            raise ValueError
        number = int(text)
        if kind == b":":
            return number
        if number < 0:
            return None
        if kind == b"*":
            return [self._reply() for _ in range(number)]
        while len(self.rest) < number + 2:
            self._more()
        found, self.rest = self.rest[:number], self.rest[number + 2:]
        return found.decode(errors="replace")


@dataclass
class Connected:
    pids: dict[int, str] = field(default_factory=dict)          # programs on this machine: id -> name
    containers: list[Container] = field(default_factory=list)
    others: list[str] = field(default_factory=list)             # for the owner, one line each


def look(cfg: Config, env: Mapping[str, str], database: Container, containers: Sequence[Container],
         limit_s: float) -> Connected:
    """Those of this moment, or NoAnswer. Our own connection is among them, as our own process."""
    clock = Clock(limit_s)
    with Database(cfg.db_port, limit_s) as db:
        first = db.ask("CLIENT", "LIST")
        printed = tools.run(question(cfg.ss, cfg.db_port, database), env, min(clock.left(), cfg.command_limit_s))
        second = db.ask("CLIENT", "LIST")
    return connected(cfg.db_port, database, containers, printed, first, second)


def question(ss: str, port: int, database: Container) -> list[str]:
    direct = "".join(f" or dst {a}:{INSIDE}" for a in database.networks.values() if a)
    return [ss, "-Htnpe", "state", "established", f"( sport = :{port} or dport = :{port}{direct} )"]


Address = tuple[str, int]


@dataclass(frozen=True)
class _Row:
    here: Address
    there: Address
    pids: Mapping[int, str]
    cgroup: str


def connected(port: int, database: Container, containers: Sequence[Container], printed: str, first: str,
              second: str) -> Connected:
    """`printed` by `ss`, between the two CLIENT LISTs."""
    try:
        rows = [_row(ln) for ln in printed.splitlines() if ln.strip()]
        before, after = _clients(first), _clients(second)
    except (ValueError, IndexError, KeyError):
        raise tools.NoAnswer("the list of connections is not in the known form") from None
    by_id = {c.id: c for c in containers}
    by_address = {a: c for c in containers for a in c.networks.values() if a}
    pids: dict[int, str] = {}
    seen: dict[str, Container] = {}
    others: dict[str, None] = {}   # in order, each once

    def at(address: str) -> None:
        if address in by_address:
            seen[by_address[address].id] = by_address[address]
        else:
            others[f"a program at {address}"] = None

    clients = [r for r in rows if _is_client(r, rows, port, database)]
    own_ends = {r.here for r in clients}
    for r in clients:
        inside = re.search(r"/docker-([0-9a-f]{64})\.scope", r.cgroup)
        if inside and inside[1] in by_id:
            seen[inside[1]] = by_id[inside[1]]
        elif inside:
            others[f"container {inside[1][:12]}"] = None
        elif r.pids:
            pids |= r.pids
        elif not r.cgroup.endswith(PROXY):
            others[f"a program of another user (control group {quoted(r.cgroup, 200)})"] = None
    published = _published(database, port)
    for r in rows:  # the published port's own end; a client on this machine has been seen above
        if r.here[1] == port and (r.here[0] in published or "0.0.0.0" in published) and r.there not in own_ends:
            at(r.there[0])
    sockets = {r.here for r in rows}
    for number, client in (before | after).items():
        if client in sockets:
            continue
        if client[0] in by_address:
            at(client[0])
        elif before.get(number) != after.get(number):
            continue  # not there all the time while `ss` was asked: it may have had a socket
        elif client[0] in ("127.0.0.1", "::1") or client[0].startswith("/"):  # the last: a socket file
            others["a program inside the database's own container (its web console, or a command run there)"] = None
        else:
            others[_hidden(client[0], database, containers)] = None
    return Connected(pids, sorted(seen.values(), key=lambda c: c.name), list(others))


def _hidden(address: str, database: Container, containers: Sequence[Container]) -> str:
    may_be = [quoted(c.name) for c in containers if any(c.networks.values())
              and not set(c.networks) & set(database.networks)]
    return (f"a program that reaches it through {address} and has no socket on this machine, most likely a "
            f"container on another Docker network" + (f" (one of: {', '.join(sorted(may_be))})" if may_be else ""))


def _published(database: Container, port: int) -> set[str]:
    return {a for inside, a, p in database.ports if inside == f"{INSIDE}/tcp" and p == port}


def _is_client(r: _Row, rows: Sequence[_Row], port: int, database: Container) -> bool:
    """Whether this end belongs to who connected. The port alone is not enough: a program may use
    another machine's database, or another container's, on the same one."""
    address, there = r.there
    if there == INSIDE and address in database.networks.values():
        return True
    return there == port and (address in _published(database, port) or address == r.here[0]
                              or any((o.here, o.there) == (r.there, r.here) for o in rows))


def _row(line: str) -> _Row:
    here, there, *rest = line.split(None, 4)[2:]
    rest = rest[0] if rest else ""
    pids = {int(pid): name for name, pid in re.findall(r'\("([^"]*)",pid=(\d+),fd=\d+\)', rest)}
    group = re.search(r"\bcgroup:(\S+)", rest)
    return _Row(_address(here), _address(there), pids, group[1] if group else "")


def _address(text: str) -> Address:
    host, _, port = text.rpartition(":")
    return host.strip("[]").removeprefix("::ffff:"), int(port)


def _clients(printed: str) -> dict[str, Address]:
    """The database's id of each connection -> where it comes from."""
    found = {}
    for line in printed.splitlines():
        values = dict(word.split("=", 1) for word in line.split() if "=" in word)
        found[values["id"]] = _address(values["addr"])
    return found
