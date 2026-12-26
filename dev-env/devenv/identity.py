"""Telling this repository's services from others (plan 3.3).

`find(cfg, service, env)` reads and sends nothing: containers come from `docker inspect`, the
process on a port from the kernel's tables. A service is ours only when all its signs match; a
name or a port alone never decides. Callers talk to a service only after `ours`.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
from collections.abc import Iterator, Mapping, MutableMapping
from dataclasses import dataclass, field, replace
from pathlib import Path

from devenv import units
from devenv.clock import Clock
from devenv.config import (
    ACCEPTED_DOCKER, AGENTS, CCG, DASHBOARD, DATABASE, MAIN, Config, kept_environment,
)
from devenv.text import quoted, shown

DATA_DIR = "/var/lib/falkordb/data"
COMPOSE_LABEL = "com.docker.compose.project"
TANK_PROJECT = "falkor-chat"
SAVE_RULE = "--save 300 1"    # of falkor-chat/scripts/start_falkordb.sh
CCG_LABEL = "ccg-falkordb"
CCG_THROWAWAY_LABEL = "ccg-falkordb.throwaway"

OURS = "ours"
ABSENT = "absent"          # nothing holds the name or the port
UNMANAGED = "unmanaged"    # this repository's, started by hand with other settings: never stopped
LEFTOVER = "leftover"      # the main database's container, created and never run: a launch cut short
OTHER = "other"            # something else: named, and nothing is ever sent to it
UNKNOWN = "unknown"        # Docker did not answer, so nothing can be said


class DockerError(RuntimeError):
    """No answer, or none that can be relied on: never the same as "nothing there"."""


class DockerMissing(DockerError):
    pass


@dataclass(frozen=True)
class Container:
    id: str                          # the full id; the only handle used after the signs were read
    name: str
    status: str
    labels: Mapping[str, str]
    volumes: Mapping[str, str]       # mount point -> volume name
    ports: tuple[tuple[str, str, int], ...]  # (container port, host address, host port)
    wanted_ports: tuple[tuple[str, str, int], ...] = ()  # those it was created with, running or not
    networks: Mapping[str, str] = field(default_factory=dict)  # Docker network -> its address there, or ""
    started: str = ""                # Docker's own words, compared and handed back only
    finished: str = ""
    code: int | None = None          # its exit code
    policy: str = ""                 # its restart policy, if it has one
    auto_remove: bool = False
    save_rule: bool = False          # whether it was created to save every 5 minutes when changed
    unreadable: bool = False         # only its id and name are known, and that it is not ours

    @property
    def running(self) -> bool:
        return self.status in ("running", "paused", "restarting", "removing")

    @property
    def run(self) -> tuple[str, str]:
        """One run of it: a new start can keep the id."""
        return self.id, self.started

    def publishes(self, port: int, inside: str = "6379/tcp") -> bool:
        """On 127.0.0.1, where we look for it: another address does not answer there."""
        return _published(self.ports, port, inside)


def _published(ports: tuple, port: int, inside: str) -> bool:
    return any(p == port and c == inside and a in ("127.0.0.1", "0.0.0.0") for c, a, p in ports)


@dataclass(frozen=True)
class Process:
    pid: int
    uid: int
    argv: tuple[str, ...]
    environ: Mapping[str, str]
    cwd: str

    def __str__(self) -> str:
        return f"process {self.pid} ({quoted(os.path.basename(self.argv[0]), 80) if self.argv else '?'})"


@dataclass(frozen=True)
class Finding:
    kind: str
    what: str = ""                   # for the owner: what it is, when it is not ours
    container: Container | None = None
    process: Process | None = None
    ended: Container | None = None   # the main database's own, which has run and ended; it holds nothing
    notes: tuple[str, ...] = ()


def find(cfg: Config, service: str, env: Mapping[str, str], limit_s: float = math.inf) -> Finding:
    """`limit_s`: for Docker's answers together, beside the limit of each one in the `Config`."""
    if service in (DATABASE, CCG):
        try:
            found = containers(cfg, env, limit_s)
        except DockerError as exc:
            return Finding(UNKNOWN, f"Docker does not answer: {exc}")
        return (_database if service == DATABASE else _ccg)(cfg, found)
    return _on_port(cfg, service)


# Containers

def containers(cfg: Config, env: Mapping[str, str], limit_s: float = math.inf) -> list[Container]:
    """All of them, or DockerError: a list with a gap would be read as "nothing there"."""
    clock = Clock(limit_s)
    listing = ("ps", "-a", "-q", "--no-trunc")
    ids = docker(cfg, env, clock.left(), *listing).stdout.split()
    if not ids:
        return []
    # One that ends in between makes this call fail, and so does a daemon that has gone: then too it
    # prints a list, an empty one. Only a second listing tells the two apart.
    done = docker(cfg, env, clock.left(), "inspect", "--type", "container", *ids, may_fail=True)
    try:
        found = [_read(cfg, c) for c in json.loads(done.stdout)]
    except (ValueError, KeyError, TypeError) as exc:
        raise DockerError(f"unexpected answer to docker inspect ({type(exc).__name__})") from None
    missing = set(ids) - {c.id for c in found}
    if missing and missing & set(docker(cfg, env, clock.left(), *listing).stdout.split()):
        raise DockerError(f"it lists a container and does not describe it: {_last_line(done)}")
    return found


def docker(cfg: Config, env: Mapping[str, str], limit_s: float, *args: str,
           may_fail: bool = False) -> subprocess.CompletedProcess:
    limit_s = min(limit_s, cfg.command_limit_s)
    try:
        p = subprocess.run([cfg.docker, *args], env=dict(env), stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=limit_s)
    except FileNotFoundError:
        raise DockerMissing("the docker command is not on the PATH") from None
    except subprocess.TimeoutExpired:
        raise DockerError(f"no answer within {limit_s:.0f} s") from None
    if p.returncode and not may_fail:
        raise DockerError(_last_line(p))
    return p


def has_image(cfg: Config, env: Mapping[str, str], limit_s: float, image: str) -> bool:
    """DockerError when it cannot be told."""
    try:
        docker(cfg, env, limit_s, "image", "inspect", image)
    except DockerError as exc:
        if "No such image" in str(exc):
            return False
        raise
    return True


def _last_line(done: subprocess.CompletedProcess) -> str:
    return shown((done.stderr.strip().splitlines() or ["no reason given"])[-1], 200)


def docker_refusal(cfg: Config, environ: MutableMapping[str, str]) -> str | None:
    """Why nothing may be done: Docker's commands would act on another machine, or it cannot be told
    where. None: on this one, which is then written into `environ` for all that follows, or there is no
    docker command to act with. No daemon is asked."""
    environ.pop(ACCEPTED_DOCKER, None)
    try:
        endpoint = docker(cfg, kept_environment(environ), math.inf, "context", "inspect", "--format",
                          "{{.Endpoints.docker.Host}}").stdout.strip()
    except DockerMissing:
        return None
    except DockerError as exc:
        return f"it cannot be told which machine Docker's commands go to: {exc}"
    if endpoint.startswith("unix://"):
        environ[ACCEPTED_DOCKER] = endpoint
        return None
    return f"Docker's commands go to {shown(endpoint, 200) or 'an unknown place'}, not to this machine"


def _read(cfg: Config, c: dict) -> Container:
    """One that is surely not ours does not hide the others when it cannot be read."""
    try:
        return _container(c)
    except (ValueError, KeyError, TypeError, AttributeError):
        name, text = str(c["Name"]).lstrip("/"), json.dumps(c)
        if name in (cfg.db_container, cfg.ccg_container) or cfg.db_volume in text:
            raise
        return Container(c["Id"], name, "unknown", {}, {}, (), unreadable=True)


def _container(c: dict) -> Container:
    return Container(
        id=c["Id"], name=c["Name"].lstrip("/"), status=c["State"]["Status"],
        labels=c["Config"]["Labels"] or {},
        volumes={m["Destination"]: m["Name"] for m in c["Mounts"] if m["Type"] == "volume"},
        ports=_ports(c["NetworkSettings"]["Ports"]), wanted_ports=_ports(c["HostConfig"]["PortBindings"]),
        started=c["State"].get("StartedAt", ""), finished=c["State"].get("FinishedAt", ""),
        code=c["State"].get("ExitCode"), auto_remove=bool(c["HostConfig"].get("AutoRemove")),
        policy=_policy(c["HostConfig"].get("RestartPolicy") or {}),
        save_rule=any(e.startswith("REDIS_ARGS=") and SAVE_RULE in e for e in c["Config"].get("Env") or ()),
        networks={name: n["IPAddress"] or "" for name, n in (c["NetworkSettings"].get("Networks") or {}).items()},
    )


def _policy(policy: dict) -> str:
    return "" if policy.get("Name") in (None, "", "no") else policy["Name"]


def _ports(bindings: dict | None) -> tuple[tuple[str, str, int], ...]:
    """Port 0: not known, as when Docker chooses it, also out of a range ("31990-31995")."""
    return tuple((inside, b["HostIp"], int(b["HostPort"]) if b["HostPort"].isdigit() else 0)
                 for inside, bound in (bindings or {}).items() for b in bound or ())


def _called(c: Container) -> str:
    if c.labels.get(COMPOSE_LABEL) == TANK_PROJECT:
        return f"the tank agent's stack (container {quoted(c.name)})"
    return f"container {quoted(c.name)}"


def _database(cfg: Config, found: list[Container]) -> Finding:
    named = next((c for c in found if c.name == cfg.db_container), None)
    sharing = [c for c in found if c.running and c is not named and cfg.db_volume in c.volumes.values()]
    if named:
        wrong, ended = [], named.status in ("exited", "dead")
        if named.labels.get(COMPOSE_LABEL) == TANK_PROJECT:
            wrong.append("it belongs to the tank agent's stack")
        if named.volumes.get(DATA_DIR) != cfg.db_volume:
            wrong.append(f"it does not keep its data in the volume {cfg.db_volume}")
        if named.status == "created":
            if not _published(named.wanted_ports, cfg.db_port, "6379/tcp"):
                wrong.append(f"it was not created for port {cfg.db_port}")
        elif named.status != "running" and (wrong or not ended):
            wrong.append(f"it is {named.status}")
        elif not ended and not named.publishes(cfg.db_port):
            wrong.append(f"it does not publish port {cfg.db_port}")
        if wrong:
            return Finding(OTHER, f"{_called(named)} has the name, but {' and '.join(wrong)}",
                           container=named)
        if ended:  # the next start replaces it
            return replace(_shares(cfg, sharing[0]) if sharing else
                           _held(cfg.db_port, found) or Finding(ABSENT), ended=named)
        if sharing and named.status == "created":
            return _shares(cfg, sharing[0])
        if named.status == "created":
            return _held(cfg.db_port, found) or Finding(
                LEFTOVER, f"{_called(named)} was created and never ran", container=named)
        notes = []
        if any(a == "0.0.0.0" for inside, a, _ in named.ports if inside == "6379/tcp"):
            notes.append("published on all interfaces, so the network can reach it: it was started "
                         "before that was closed")
        notes += [f"{_called(c)} uses the same volume, which can damage the data" for c in sharing]
        return Finding(OURS, container=named, notes=tuple(notes))
    if sharing:
        return _shares(cfg, sharing[0])
    return _held(cfg.db_port, found) or Finding(ABSENT)


def _shares(cfg: Config, c: Container) -> Finding:
    return Finding(OTHER, f"{_called(c)} is using the volume {cfg.db_volume}", container=c)


def _ccg(cfg: Config, found: list[Container]) -> Finding:
    named = next((c for c in found if c.name == cfg.ccg_container), None)
    if named is None:
        return _held(cfg.ccg_port, found) or Finding(ABSENT)
    if named.labels.get(CCG_LABEL) != "1" or CCG_THROWAWAY_LABEL in named.labels:
        return Finding(OTHER, f"{_called(named)} has the name, but not ccg's label", container=named)
    if named.status != "running" and named.running:
        return Finding(OTHER, f"{_called(named)} is {named.status}", container=named)
    if named.status != "running":
        return _held(cfg.ccg_port, found) or Finding(ABSENT)  # `up` replaces a stopped one of its own
    if not named.publishes(cfg.ccg_port):
        return Finding(OTHER, f"{_called(named)} has the name, but does not publish port {cfg.ccg_port}",
                       container=named)
    return Finding(OURS, container=named)


def left_running(cfg: Config, found: Finding) -> bool:
    """Whether what was found is no service of ours as it stands, and still the main database's data in
    use, or ccg's own container: paused, on another port, or under another name."""
    c = found.container
    if found.kind != OTHER or not c or not c.running or c.status == "removing":
        return False
    return cfg.db_volume in c.volumes.values() or (
        c.name == cfg.ccg_container and c.labels.get(CCG_LABEL) == "1" and CCG_THROWAWAY_LABEL not in c.labels)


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
    port = cfg.port(service)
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


def orphan(cfg: Config, service: str) -> Process | None:
    """What listens on the service's port with the service's own program and no other sign of it."""
    bind = cfg.dashboard_bind if service == DASHBOARD else "127.0.0.1"
    for pid in _top(tuple({p for ln in listeners(cfg.port(service), bind) for p in ln.pids})):
        p = process(pid)
        if p and p.uid == os.getuid() and p.argv and _runs_from(_venv(cfg, service), p) \
                and classify(cfg, service, p)[0] == OTHER:
            return p
    return None


def _venv(cfg: Config, service: str) -> Path:
    return cfg.dashboard_venv if service == DASHBOARD else cfg.server_venv


def classify(cfg: Config, service: str, p: Process) -> tuple[str, str]:
    """The signs of a process that listens on the service's port: (kind, what it is)."""
    if p.uid != os.getuid() or not p.argv or not _runs_from(_venv(cfg, service), p):
        return OTHER, str(p)
    if service == DASHBOARD:
        module = any(p.argv[i:i + 2] == ("-m", "dashboard") for i in range(1, len(p.argv)))
        return (OURS, "") if module else (OTHER, str(p))
    if "falkorchat.app:app" not in p.argv[1:]:
        return OTHER, str(p)
    workspace = p.environ.get("FALKORCHAT_WS_ID")
    if "FALKORCHAT_STOREFRONT_ENABLED" in p.environ:
        return UNMANAGED, f"a storefront demo of this repository, {p},"
    if workspace != _workspace(cfg, service):
        return UNMANAGED, (f"a falkor-chat server of this repository for the workspace "
                           f"{quoted(workspace) if workspace else 'it chose by default'}, {p},")
    return OURS, ""


def _runs_from(venv: Path, p: Process) -> bool:
    """The program is the venv's own python. Its folder is compared with links resolved, and the
    program itself is not: every venv's python is a link to the system's."""
    program = os.path.join(p.cwd, p.argv[0])
    return "/" in p.argv[0] and (
        os.path.realpath(os.path.dirname(program)) == os.path.realpath(venv / "bin"))


# Started by hand, and not listening yet

# What each start script chooses by itself: (script, workspace, port).
SCRIPTS = {
    MAIN: ("falkor-chat/scripts/start_server.sh", "acme", 8000),
    AGENTS: ("falkor-chat/scripts/start_agent_team.sh", "agent-team", 8200),
    DASHBOARD: ("dashboard/run.sh", None, 8300),
}
CHAT_SCRIPTS = ("start_server.sh", "start_agent_team.sh", "start_demo.sh")


def coming_up_by_hand(cfg: Config, service: str) -> Process | None:
    """A process of ours outside our units that is about to become this service: its start script, or
    its server before it listens. One for another port or workspace is none."""
    return next((p for p in processes() if (_is_script(cfg, service, p) or _is_server(cfg, service, p))
                 and not in_our_unit(cfg, p.pid)), None)


def chat_servers(cfg: Config) -> list[Process]:
    """Every falkor-chat server of this repository outside our units, whatever its port and workspace, a
    storefront demo included, and every start script of one."""
    return [p for p in processes() if not in_our_unit(cfg, p.pid) and (
        any(_runs_script(cfg, f"falkor-chat/scripts/{s}", p) for s in CHAT_SCRIPTS)
        or _runs_from(cfg.server_venv, p) and "falkorchat.app:app" in p.argv[1:])]


def chat_server(p: Process) -> str:
    """For the owner."""
    what = "a falkor-chat server"
    if "falkorchat.app:app" not in p.argv:
        what = "a start script of a falkor-chat server"
    elif "FALKORCHAT_STOREFRONT_ENABLED" in p.environ:
        what = "a storefront demo"
    return f"{what} of this repository, {p}"


def processes() -> Iterator[Process]:
    """This user's, but for those that have ended."""
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            if os.stat(f"/proc/{pid}").st_uid != os.getuid():
                continue
        except OSError:
            continue
        p = process(int(pid))
        if p and p.argv:
            yield p


def _runs_script(cfg: Config, script: str, p: Process) -> bool:
    shell = os.path.basename(p.argv[0]) in ("bash", "sh")
    words = [a for a in p.argv[1:] if not a.startswith("-")] if shell else list(p.argv)
    return bool(words) and "-c" not in p.argv[1:2] \
        and os.path.realpath(os.path.join(p.cwd, words[0])) == os.path.realpath(f"{cfg.repo}/{script}")


def _is_script(cfg: Config, service: str, p: Process) -> bool:
    script, workspace, port = SCRIPTS[service]
    if not _runs_script(cfg, script, p):
        return False
    env = p.environ
    if service == DASHBOARD:
        return env.get("DASHBOARD_PORT", str(port)) == str(cfg.dashboard_port)
    if service == AGENTS:
        port = env.get("AGENT_TEAM_PORT", port)
    return "FALKORCHAT_STOREFRONT_ENABLED" not in env \
        and env.get("FALKORCHAT_WS_ID", workspace) == _workspace(cfg, service) \
        and _port_in(env.get("UVICORN_ARGS", ""), port) == str(cfg.port(service))


def _is_server(cfg: Config, service: str, p: Process) -> bool:
    if classify(cfg, service, p)[0] != OURS:
        return False
    if service == DASHBOARD:
        return p.environ.get("DASHBOARD_PORT", "8300") == str(cfg.dashboard_port)
    return _port_in(" ".join(p.argv), 8000) == str(cfg.port(service))


def _port_in(arguments: str, default: object) -> str:
    return (re.findall(r"--port[ =](\d+)", arguments) or [str(default)])[-1]


def _workspace(cfg: Config, service: str) -> str:
    return cfg.agents_workspace if service == AGENTS else cfg.main_workspace


def in_our_unit(cfg: Config, pid: int) -> bool:
    return units.unit_of(pid).startswith(cfg.unit_prefix)
