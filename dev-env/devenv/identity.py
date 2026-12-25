"""Telling this repository's services from others (plan 3.3).

`find(cfg, service, env)` reads and sends nothing: containers come from `docker inspect`, the
process on a port from the kernel's tables. A service is ours only when all its signs match; a
name or a port alone never decides. Callers talk to a service only after `ours`.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from devenv.config import AGENTS, CCG, DASHBOARD, DATABASE, MAIN, Config

DATA_DIR = "/var/lib/falkordb/data"
COMPOSE_LABEL = "com.docker.compose.project"
TANK_PROJECT = "falkor-chat"
CCG_LABEL = "ccg-falkordb"
CCG_THROWAWAY_LABEL = "ccg-falkordb.throwaway"

OURS = "ours"
ABSENT = "absent"          # nothing holds the name or the port
UNMANAGED = "unmanaged"    # this repository's, started by hand with other settings: never stopped
OTHER = "other"            # something else: named, and nothing is ever sent to it
UNKNOWN = "unknown"        # Docker did not answer, so nothing can be said


class DockerError(RuntimeError):
    pass


@dataclass(frozen=True)
class Container:
    id: str                          # the full id; the only handle used after the signs were read
    name: str
    status: str
    labels: Mapping[str, str]
    volumes: Mapping[str, str]       # mount point -> volume name
    ports: tuple[tuple[str, str, int], ...]  # (container port, host address, host port)

    @property
    def running(self) -> bool:
        return self.status in ("running", "paused", "restarting", "removing")

    def publishes(self, port: int, inside: str = "6379/tcp") -> bool:
        """On 127.0.0.1, where we look for it: another address does not answer there."""
        return any(p == port and c == inside and a in ("127.0.0.1", "0.0.0.0")
                   for c, a, p in self.ports)


@dataclass(frozen=True)
class Process:
    pid: int
    uid: int
    argv: tuple[str, ...]
    environ: Mapping[str, str]
    cwd: str

    def __str__(self) -> str:
        return f"process {self.pid} ({os.path.basename(self.argv[0]) if self.argv else '?'})"


@dataclass(frozen=True)
class Finding:
    kind: str
    what: str = ""                   # for the owner: what it is, when it is not ours
    container: Container | None = None
    process: Process | None = None
    notes: tuple[str, ...] = ()


def find(cfg: Config, service: str, env: Mapping[str, str]) -> Finding:
    if service in (DATABASE, CCG):
        try:
            found = containers(cfg, env)
        except DockerError as exc:
            return Finding(UNKNOWN, f"Docker does not answer: {exc}")
        return (_database if service == DATABASE else _ccg)(cfg, found)
    return _on_port(cfg, service)


# Containers

def containers(cfg: Config, env: Mapping[str, str]) -> list[Container]:
    ids = _docker(cfg, env, "ps", "-a", "-q", "--no-trunc").split()
    if not ids:
        return []
    # One that ends in between makes the call fail and is missing from its answer, which is right.
    answer = _docker(cfg, env, "inspect", "--type", "container", *ids, may_fail=True)
    try:
        return [_container(c) for c in json.loads(answer)]
    except (ValueError, KeyError, TypeError) as exc:
        raise DockerError(f"unexpected answer to docker inspect ({type(exc).__name__})") from None


def _docker(cfg: Config, env: Mapping[str, str], *args: str, may_fail: bool = False) -> str:
    try:
        p = subprocess.run([cfg.docker, *args], env=dict(env), stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=20)
    except FileNotFoundError:
        raise DockerError("the docker command is not on the PATH") from None
    except subprocess.TimeoutExpired:
        raise DockerError("no answer within 20 s") from None
    if p.returncode and not may_fail:
        raise DockerError((p.stderr.strip().splitlines() or ["no reason given"])[-1][:200])
    return p.stdout


def _container(c: dict) -> Container:
    return Container(
        id=c["Id"], name=c["Name"].lstrip("/"), status=c["State"]["Status"],
        labels=c["Config"]["Labels"] or {},
        volumes={m["Destination"]: m["Name"] for m in c["Mounts"] if m["Type"] == "volume"},
        ports=tuple((inside, b["HostIp"], int(b["HostPort"]))
                    for inside, bound in (c["NetworkSettings"]["Ports"] or {}).items()
                    for b in bound or ()),
    )


def _called(c: Container) -> str:
    if c.labels.get(COMPOSE_LABEL) == TANK_PROJECT:
        return f"the tank agent's stack (container {c.name})"
    return f"container {c.name}"


def _database(cfg: Config, found: list[Container]) -> Finding:
    named = next((c for c in found if c.name == cfg.db_container), None)
    sharing = [c for c in found if c.running and c is not named and cfg.db_volume in c.volumes.values()]
    if named:
        wrong = []
        if named.labels.get(COMPOSE_LABEL) == TANK_PROJECT:
            wrong.append("it belongs to the tank agent's stack")
        if named.volumes.get(DATA_DIR) != cfg.db_volume:
            wrong.append(f"it does not keep its data in the volume {cfg.db_volume}")
        if named.status != "running":
            wrong.append(f"it is {named.status}")
        elif not named.publishes(cfg.db_port):
            wrong.append(f"it does not publish port {cfg.db_port}")
        if wrong:
            return Finding(OTHER, f"{_called(named)} has the name, but {' and '.join(wrong)}",
                           container=named)
        notes = []
        if any(a == "0.0.0.0" for inside, a, _ in named.ports if inside == "6379/tcp"):
            notes.append("published on all interfaces, so the network can reach it: it was started "
                         "before that was closed")
        notes += [f"{_called(c)} uses the same volume, which can damage the data" for c in sharing]
        return Finding(OURS, container=named, notes=tuple(notes))
    if sharing:
        return Finding(OTHER, f"{_called(sharing[0])} is using the volume {cfg.db_volume}",
                       container=sharing[0])
    return _held(cfg.db_port, found) or Finding(ABSENT)


def _ccg(cfg: Config, found: list[Container]) -> Finding:
    named = next((c for c in found if c.name == cfg.ccg_container), None)
    if named is None:
        return _held(cfg.ccg_port, found) or Finding(ABSENT)
    if named.labels.get(CCG_LABEL) != "1" or CCG_THROWAWAY_LABEL in named.labels:
        return Finding(OTHER, f"{_called(named)} has the name, but not ccg's label", container=named)
    if named.status != "running":
        return _held(cfg.ccg_port, found) or Finding(ABSENT)  # `up` replaces a stopped one of its own
    if not named.publishes(cfg.ccg_port):
        return Finding(OTHER, f"{_called(named)} has the name, but does not publish port {cfg.ccg_port}",
                       container=named)
    return Finding(OURS, container=named)


def _held(port: int, found: list[Container]) -> Finding | None:
    for c in found:
        if c.running and any(p == port for _, _, p in c.ports):
            return Finding(OTHER, f"{_called(c)} holds port {port}", container=c)
    holder = port_holder(port)
    return Finding(OTHER, f"{holder} holds port {port}") if holder else None


# Processes

@dataclass(frozen=True)
class Listener:
    uid: int
    pids: tuple[int, ...]            # empty: another user's process, which we cannot look into


def listeners(port: int, bind: str = "127.0.0.1") -> list[Listener]:
    """The sockets that listen on the port at an address that `bind` would collide with."""
    inodes = {}
    for table, any_address in (("tcp", "0" * 8), ("tcp6", "0" * 32)):
        try:
            rows = Path(f"/proc/net/{table}").read_text().splitlines()[1:]
        except OSError:
            continue
        for row in rows:
            fields = row.split()
            address, _, hexport = fields[1].rpartition(":")
            if fields[3] != "0A" or int(hexport, 16) != port:
                continue
            ipv4 = table == "tcp" or address.startswith("0" * 16 + "FFFF0000")
            if address == any_address or (ipv4 and (bind == "0.0.0.0" or address[-8:] == _hex(bind))):
                inodes[fields[9]] = int(fields[7])
    pids: dict[str, list[int]] = {inode: [] for inode in inodes}
    if inodes:
        for pid in filter(str.isdigit, os.listdir("/proc")):
            for link in _open_files(pid):
                m = re.fullmatch(r"socket:\[(\d+)\]", link)
                if m and m[1] in pids and int(pid) not in pids[m[1]]:
                    pids[m[1]].append(int(pid))
    return [Listener(uid, tuple(sorted(pids[inode]))) for inode, uid in inodes.items()]


def _open_files(pid: str) -> list[str]:
    """Empty for a process that has ended or is another user's. A file it closes while we look is
    passed over, and does not hide the others."""
    found = []
    try:
        for fd in os.listdir(f"/proc/{pid}/fd"):
            try:
                found.append(os.readlink(f"/proc/{pid}/fd/{fd}"))
            except FileNotFoundError:
                continue
    except OSError:
        pass
    return found


def _hex(ipv4: str) -> str:
    return "".join(f"{int(n):02X}" for n in reversed(ipv4.split(".")))


def process(pid: int) -> Process | None:
    """What /proc says of it, or None when it has ended or is not readable."""
    try:
        d = Path(f"/proc/{pid}")
        environ = {}
        for item in (d / "environ").read_bytes().split(b"\0"):
            name, sep, value = item.partition(b"=")
            if sep:
                environ[os.fsdecode(name)] = os.fsdecode(value)
        return Process(
            pid=pid, uid=d.stat().st_uid, environ=environ, cwd=os.readlink(d / "cwd"),
            argv=tuple(os.fsdecode(a) for a in (d / "cmdline").read_bytes().split(b"\0")[:-1]))
    except OSError:
        return None


def _parent(pid: int) -> int:
    try:
        return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
    except OSError:
        return 0


def _top(pids: tuple[int, ...]) -> list[int]:
    """Without those that descend from another one: with --reload, parent and child listen."""
    def descends(pid: int) -> bool:
        while (pid := _parent(pid)) > 1:
            if pid in pids:
                return True
        return False
    return [p for p in pids if not descends(p)]


def port_holder(port: int, bind: str = "127.0.0.1") -> str | None:
    """For the owner: who listens on the port, or None when nobody does."""
    found = listeners(port, bind)
    if not found:
        return None
    pids = _top(tuple(p for ln in found for p in ln.pids))
    if not pids:
        return "a process of another user"
    known = process(pids[0])
    return str(known) if known else f"process {pids[0]}"


def _on_port(cfg: Config, service: str) -> Finding:
    port = {AGENTS: cfg.agents_port, MAIN: cfg.main_port, DASHBOARD: cfg.dashboard_port}[service]
    bind = cfg.dashboard_bind if service == DASHBOARD else "127.0.0.1"
    found = listeners(port, bind)
    if not found:
        return Finding(ABSENT)
    pids = _top(tuple({p for ln in found for p in ln.pids}))
    known = process(pids[0]) if len(pids) == 1 and all(ln.pids for ln in found) else None
    if known is None:
        # Also when it ended while we looked: the caller looks again or reports it.
        if not listeners(port, bind):
            return Finding(ABSENT)
        return Finding(OTHER, f"{port_holder(port, bind) or 'something'} holds port {port}")
    kind, what = classify(cfg, service, known)
    return Finding(kind, f"{what} holds port {port}" if what else "", process=known)


def classify(cfg: Config, service: str, p: Process) -> tuple[str, str]:
    """The signs of a process that listens on the service's port: (kind, what it is)."""
    venv = cfg.dashboard_venv if service == DASHBOARD else cfg.server_venv
    if p.uid != os.getuid() or not p.argv or not _runs_from(venv, p):
        return OTHER, str(p)
    if service == DASHBOARD:
        module = any(p.argv[i:i + 2] == ("-m", "dashboard") for i in range(1, len(p.argv)))
        return (OURS, "") if module else (OTHER, str(p))
    if "falkorchat.app:app" not in p.argv[1:]:
        return OTHER, str(p)
    workspace = p.environ.get("FALKORCHAT_WS_ID")
    if "FALKORCHAT_STOREFRONT_ENABLED" in p.environ:
        return UNMANAGED, f"a storefront demo of this repository, {p},"
    expected = cfg.agents_workspace if service == AGENTS else cfg.main_workspace
    if workspace != expected:
        return UNMANAGED, (f"a falkor-chat server of this repository for the workspace "
                           f"{workspace or 'it chose by default'}, {p},")
    return OURS, ""


def _runs_from(venv: Path, p: Process) -> bool:
    """The program is the venv's own python. Its folder is compared with links resolved, and the
    program itself is not: every venv's python is a link to the system's."""
    program = os.path.join(p.cwd, p.argv[0])
    return "/" in p.argv[0] and (
        os.path.realpath(os.path.dirname(program)) == os.path.realpath(venv / "bin"))
