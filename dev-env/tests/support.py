"""What the suites share: a sandbox with its own names, ports, home and state directory.

A `StubTree` is a small stand-in repository whose start scripts launch stub services; the
`sandbox/` suite points the same `Config` at this repository's real scripts instead.
"""

from __future__ import annotations

import atexit
import contextlib
import fcntl
import json
import os
import pty
import random
import select
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import termios
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path[:0] = [p for p in (str(HERE.parent), str(HERE)) if p not in sys.path]

import guard  # noqa: E402
from devenv.config import Config  # noqa: E402

RUNNER = HERE / "run-dev-env"
FAKES = HERE / "fakes"
FIXTURE = HERE / "fixtures/inspect.json"
CLEAN = {"PATH": "/usr/local/bin:/usr/bin:/bin"}
SCRATCH = os.environ.get("DEVENV_TEST_TMP") or tempfile.gettempdir()


def free_ports(count: int) -> list[int]:
    """Below the range that the kernel gives out by itself (32768 and up), so that a container or
    a connection of somebody else does not take one before the test uses it."""
    ports: list[int] = []
    while len(ports) < count:
        port = random.randrange(20000, 32000)
        if port in ports or port in guard.LIVE_PORTS:
            continue
        with socket.socket() as s, contextlib.suppress(OSError):
            s.bind(("0.0.0.0", port))
            ports.append(port)
    return ports


def until(check, limit: float = 20, every: float = 0.05):
    """The first true value of `check()`, or its last value when `limit` seconds have passed."""
    end = time.monotonic() + limit
    while not (value := check()) and time.monotonic() < end:
        time.sleep(every)
    return value


def port_open(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket() as s:
        s.settimeout(2)
        return s.connect_ex((host, port)) == 0


def containers() -> dict[str, dict]:
    """Fresh copies of the two live containers as `docker inspect` printed them, by name."""
    return {c["Name"].lstrip("/"): c for c in json.loads(FIXTURE.read_text())}


def alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


_open: list[Sandbox] = []


def _interrupt(*_):
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, signal.SIG_IGN)  # a second one must not cut the cleanup short
    raise KeyboardInterrupt  # unittest ends at once and runs no cleanup of its own


def _close_open() -> None:
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, signal.SIG_IGN)
    for box in list(_open):
        try:
            box.close()
        except Exception as exc:  # noqa: BLE001 - the other sandboxes still have to go
            print(f"CLEANUP FAILED for {box.prefix}: {exc}", file=sys.stderr)


atexit.register(_close_open)
for _sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
    signal.signal(_sig, _interrupt)


class Terminal:
    """A program whose controlling terminal is a pseudo-terminal that the test types into."""

    def __init__(self, argv: list[str], env: dict, output_elsewhere: bool = False):
        self.fd, theirs = pty.openpty()
        self.text = ""

        def own_terminal():
            fcntl.ioctl(0, termios.TIOCSCTTY, 0)
            signal.signal(signal.SIGQUIT, signal.SIG_DFL)  # ignored when the tests run in the background
        self.process = subprocess.Popen(argv, env=env, stdin=theirs, start_new_session=True,
                                        stdout=subprocess.DEVNULL if output_elsewhere else theirs,
                                        stderr=theirs, preexec_fn=own_terminal)
        os.close(theirs)

    def _read(self, limit: float) -> bool:
        if not select.select([self.fd], [], [], limit)[0]:
            return False
        try:
            got = os.read(self.fd, 65536)
        except OSError:  # the other end is closed
            got = b""
        self.text += got.decode(errors="replace").replace("\r\n", "\n")
        return bool(got)

    def until(self, words: str, limit: float = 150) -> str:
        """All that was shown up to these words."""
        end = time.monotonic() + limit
        while words not in self.text:
            if not self._read(max(0, end - time.monotonic())):
                raise AssertionError(f"{words!r} was not shown (exit {self.process.poll()}): {self.text}")
        return self.text

    def type(self, text: str) -> None:
        os.write(self.fd, text.encode())

    def ended(self, limit: float = 150) -> tuple[int, str]:
        end = time.monotonic() + limit
        while self._read(max(0, end - time.monotonic())):
            pass
        return self.process.wait(max(1, end - time.monotonic())), self.text

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1


class Sandbox:
    """Unique names, spare ports and a temporary home; removes what it made, also after a failure."""

    def __init__(self, repo: str | None = None, **overrides):
        self.token = f"{os.getpid()}-{os.urandom(3).hex()}"
        self.prefix = f"{guard.PREFIX}{self.token}-"
        _open.append(self)
        self.processes: list[subprocess.Popen] = []
        self.terminals: list[Terminal] = []
        self.tmp = Path(tempfile.mkdtemp(prefix=self.prefix, dir=SCRATCH))
        self.home = self.tmp / "home"
        (self.home / ".config/opencode").mkdir(parents=True)
        (db, web, web2, agents, main, ccg, dash, self.dead_port) = free_ports(8)
        self.write_models(f"http://127.0.0.1:{self.dead_port}")
        values = dict(
            repo=repo or str(self.tmp / "tree"), state_dir=str(self.tmp / "state"),
            db_container=f"{self.prefix}db", db_volume=f"{self.prefix}data", db_port=db,
            db_web_port=web, db_web_port_2=web2,
            agents_workspace="agent-team", agents_port=agents,
            main_workspace="acme", main_port=main,
            ccg_container=f"{self.prefix}ccg", ccg_port=ccg,
            dashboard_bind="127.0.0.1", dashboard_port=dash, unit_prefix=self.prefix,
            ccg_config_dir=str(self.tmp / "ccg"), ccg_credentials_dir=str(self.tmp / "ccg/keys"),
            ccg_work_root=str(self.tmp / "work"),
            lock_wait_s=60, ready_wait_s=60, stop_wait_s=5, status_wait_s=12, poll_s=0.1,
        )
        self.cfg = Config.from_dict(values | overrides)

    def write_models(self, url: str) -> None:
        """No launch can reach this machine's paid model: every provider is a closed local port."""
        (self.home / ".config/opencode/opencode.local.json").write_text(json.dumps({"provider": {
            name: {"npm": "@ai-sdk/openai-compatible", "options": {"baseURL": url, "apiKey": "none"}}
            for name in ("lmstudio", "anthropic")}}))

    def change(self, **values) -> None:
        self.cfg = Config.from_dict(self.cfg.to_dict() | values)

    def claude(self, shell: str) -> None:
        """The stand-in for Claude Code; `$here` is its folder."""
        path = (self.tmp / "tree/bin" if (self.tmp / "tree/bin").is_dir() else self.tmp) / "claude"
        path.write_text(f'#!/bin/bash\nhere="$(dirname "$0")"\n{shell}\n')
        path.chmod(0o755)
        self.change(claude=str(path))

    def environ(self, **more) -> dict[str, str]:
        return CLEAN | {"HOME": str(self.home), "USER": os.environ.get("USER", "nobody"),
                        "XDG_RUNTIME_DIR": f"/run/user/{os.getuid()}"} | more

    def write_config(self) -> Path:
        path = self.tmp / "config.json"
        path.write_text(json.dumps(self.cfg.to_dict()))
        return path

    def dev_env(self, *args: str, wait: bool = True, env: dict | None = None):
        path = self.write_config()
        p = subprocess.Popen([str(RUNNER), str(path), *args], env=env or self.environ(),
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             start_new_session=True)
        if not wait:
            self.processes.append(p)
            return p
        out, err = p.communicate(timeout=300)
        return subprocess.CompletedProcess(args, p.returncode, out, err)

    def start(self, *args: str, env: dict | None = None) -> tuple[int, dict]:
        """`start --json`: the exit code and the result, its services by name."""
        done = self.dev_env("start", "--json", *args, env=env)
        try:
            return done.returncode, by_name(json.loads(done.stdout))
        except ValueError:
            raise AssertionError(f"no JSON (exit {done.returncode}): {done.stdout}{done.stderr}") from None

    def status(self, env: dict | None = None) -> tuple[int, dict]:
        """`status --json`, as `start` above."""
        done = self.dev_env("status", "--json", env=env)
        try:
            return done.returncode, by_name(json.loads(done.stdout))
        except ValueError:
            raise AssertionError(f"no JSON (exit {done.returncode}): {done.stdout}{done.stderr}") from None

    def terminal(self, *args: str, env: dict | None = None, **kw) -> Terminal:
        """The command in a terminal of its own, for its questions."""
        t = Terminal([str(RUNNER), str(self.write_config()), *args], env or self.environ(), **kw)
        self.processes.append(t.process)
        self.terminals.append(t)
        return t

    def spawn(self, argv, **kw) -> subprocess.Popen:
        kw = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL, "env": CLEAN} | kw
        p = subprocess.Popen([str(a) for a in argv], start_new_session=True, **kw)
        self.processes.append(p)
        return p

    def systemctl(self, *args: str) -> str:
        return subprocess.run(["/usr/bin/systemctl", "--user", *args], capture_output=True,
                              text=True, timeout=60).stdout

    def units(self) -> list[str]:
        """The units of this sandbox that systemd has loaded."""
        out = self.systemctl("list-units", "--all", "--plain", "--no-legend", f"{self.prefix}*")
        return [ln.split()[0] for ln in out.splitlines() if ln.strip()]

    def close(self) -> None:
        for p in self.processes:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)  # our own child, not yet reaped
            p.wait()
            for stream in (p.stdout, p.stderr):
                if stream:
                    stream.close()
        for t in self.terminals:
            t.close()
        for unit in self.units():
            self.systemctl("kill", "--signal=SIGKILL", unit)
            self.systemctl("stop", unit)
        # Stub or real services that were launched without a unit: found by our unique home.
        def none_left():
            pids = sandbox_processes(self.tmp)
            for pid in pids:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)
            return not pids
        gone = until(lambda: none_left() and none_left())  # one may be born during a scan
        left = self.units()
        shutil.rmtree(self.tmp, ignore_errors=True)
        assert gone, f"processes left behind: {sandbox_processes(self.tmp)}"
        assert not left, f"units left behind: {left}"
        if self in _open:
            _open.remove(self)


def by_name(result: dict) -> dict:
    return result | {"services": {s["name"]: s for s in result["services"]}}


def sandbox_processes(tmp: Path) -> list[int]:
    """Processes of ours that name the sandbox's unique directory in their command or environment."""
    found = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) == os.getpid():
            continue
        try:
            text = (d / "cmdline").read_bytes() + b"\0" + (d / "environ").read_bytes()
        except OSError:
            continue
        if os.fsencode(str(tmp)) in text and alive(int(d.name)):
            found.append(int(d.name))
    return found


SAVED_LOG = [["2026-12-25T10:00:00.1Z", f"1:M 25 Dec 2026 10:00:00.100 {line}"] for line in (
    "* User requested shutdown...", "* DB saved on disk", "# Redis is now ready to exit, bye bye...")]


class StubTree(Sandbox):
    """A sandbox whose repository is a stand-in with stub services, docker and databases."""

    def __init__(self, **overrides):
        super().__init__(**overrides)
        tree = self.tree = self.tmp / "tree"
        for d in ("falkor-chat/scripts", "falkor-chat/server/.venv/bin", "cpg/infra/toolchain",
                  "falkor-chat/config", "cpg/.venv/bin", "dashboard/.venv/bin", "dashboard/dashboard", "bin", "behaviour",
                  "fakes"):
            (tree / d).mkdir(parents=True)
        for venv in ("falkor-chat/server", "dashboard"):
            for name in ("python", "python3"):
                (tree / venv / ".venv/bin" / name).symlink_to("/usr/bin/python3")
        for src, dst in {
            "uvicorn": "falkor-chat/server/.venv/bin/uvicorn",
            "start_server.sh": "falkor-chat/scripts/start_server.sh",
            "start_falkordb.sh": "falkor-chat/scripts/start_falkordb.sh",
            "ccg-falkordb.sh": "cpg/infra/ccg-falkordb.sh", "ccg-python": "cpg/.venv/bin/python",
            "ccg-broker.sh": "cpg/infra/ccg-broker.sh",
            "toolchain-build.sh": "cpg/infra/toolchain/build.sh", "refreshed.json": "fakes/refreshed.json",
            "dashboard_main.py": "dashboard/dashboard/__main__.py", "docker": "bin/docker", "ss": "bin/ss",
            "fakedb.py": "fakes/fakedb.py", "add_container.py": "fakes/add_container.py",
        }.items():
            shutil.copy(FAKES / src, tree / dst)
        shutil.copy(FIXTURE, tree / "fakes/inspect.json")
        self.broker_venv(tree)
        shutil.copy(tree / "falkor-chat/scripts/start_server.sh",
                    tree / "falkor-chat/scripts/start_agent_team.sh")
        (tree / "falkor-chat/config/models.json").write_text(
            '{"defaults": {"embedding": "lmstudio/stub-embedding"}}')
        run = tree / "dashboard/run.sh"
        run.write_text('#!/usr/bin/env bash\nset -e\nhere="$(cd "$(dirname "$0")" && pwd)"\n'
                       'echo run.sh >>"$here/../launches.log"\n'
                       'if [ -f "$here/../behaviour/run.sh" ]; then . "$here/../behaviour/run.sh"; fi\n'
                       'cd "$here"; exec "$here/.venv/bin/python" -m dashboard\n')
        run.chmod(0o755)
        self.set_containers([])
        self.docker_says("images", "devenv-test-toolchain:1")
        (tree / "bin/ss").chmod(0o755)
        # Of its own, so that neither this machine's broker nor another test's is taken for one of this sandbox.
        self.broker_socket = str(tree / "broker/broker sock")
        self.change(docker=str(tree / "bin/docker"), ss=str(tree / "bin/ss"), broker_socket=self.broker_socket)
        self.claude("echo '[]'")

    @staticmethod
    def broker_venv(repo: Path) -> Path:
        """The Python that runs the stub broker of a checkout, which its command line names."""
        venv = repo / "cpg/.venv"
        package = venv / f"lib/python{sys.version_info[0]}.{sys.version_info[1]}/site-packages/ccg/broker"
        package.mkdir(parents=True)
        (venv / "bin").mkdir(exist_ok=True)
        (venv / "bin/python3").symlink_to("/usr/bin/python3")
        (venv / "pyvenv.cfg").write_text("home = /usr/bin\n")
        shutil.copy(FAKES / "broker_server.py", package / "server.py")
        return venv / "bin/python3"

    def broker_by_hand(self, repo: Path | None = None, *more: str) -> subprocess.Popen:
        """One that somebody started, of this or another checkout; the entry point finds it at the socket."""
        python = (repo or self.tree) / "cpg/.venv/bin/python3"
        p = self.spawn([python if python.exists() else self.broker_venv(repo), "-I", "-m", "ccg.broker.server",
                        "--system", "x.yaml", *(more or ("--socket", self.broker_socket))])
        (self.tree / "broker").mkdir(exist_ok=True)
        if not more:
            (self.tree / "broker/pid").write_text(str(p.pid))
        assert until(lambda: b"ccg.broker.server" in Path(f"/proc/{p.pid}/cmdline").read_bytes())
        return p

    def broker_pid(self) -> int:
        """The stub broker that the entry point knows of, if it runs."""
        path = self.tree / "broker/pid"
        pid = int(path.read_text()) if path.exists() else 0
        return pid if pid and alive(pid) else 0

    def broker_says(self, **replies) -> None:
        """What the stand-in for its entry point answers, by verb (fakes/ccg-broker.sh)."""
        (self.tree / "behaviour/broker.json").write_text(json.dumps(replies))
        (self.tree / "broker/calls").unlink(missing_ok=True)  # its count begins anew

    def broker_open(self, calls: object) -> None:
        (self.tree / "broker").mkdir(exist_ok=True)
        (self.tree / "broker/open").write_text(str(calls))

    def broker_calls(self) -> list[str]:
        path = self.tree / "broker/calls"
        return path.read_text().split() if path.exists() else []

    def set_containers(self, found: list[dict]) -> None:
        (self.tree / "bin/containers.json").write_text(json.dumps(found))

    def behave(self, script: str, shell: str) -> None:
        (self.tree / "behaviour" / script).write_text(shell + "\n")

    def launches(self) -> list[str]:
        path = self.tree / "launches.log"
        return path.read_text().splitlines() if path.exists() else []

    def who(self, port: int) -> dict:
        path = self.tree / f"{port}.json"
        assert until(lambda: path.exists() and path.read_text().endswith("}")), f"no stub on {port}"
        return json.loads(path.read_text())

    def docker_says(self, name: str, *lines: str) -> None:
        """One of the files that change the stand-in for Docker (fakes/docker)."""
        (self.tree / f"bin/docker.{name}").write_text("\n".join(lines))

    def docker_calls(self) -> list[str]:
        path = self.tree / "bin/docker.calls"
        return path.read_text().splitlines() if path.exists() else []

    def our_database(self, mode: str = "ok") -> dict:
        """The main database as already running: its container and a stub that answers."""
        db = containers()["falkordb-dev"]
        db["Name"] = f"/{self.cfg.db_container}"
        db["Mounts"][0]["Name"] = self.cfg.db_volume
        db["NetworkSettings"]["Ports"]["6379/tcp"][0]["HostPort"] = str(self.cfg.db_port)
        db["NetworkSettings"]["Networks"] = {"bridge": {"IPAddress": "172.17.0.30"}}
        self.fake_database(self.cfg.db_port, mode)
        self.set_containers([db])
        return db

    def ended_database(self, code: int = 0, log=None, **state) -> dict:
        """The main database's container after its end, which is not running. `log`: [[time, line], ...]."""
        db = containers()["falkordb-dev"]
        db["Name"], db["Mounts"][0]["Name"] = f"/{self.cfg.db_container}", self.cfg.db_volume
        db["Id"], db["HostConfig"]["AutoRemove"], db["NetworkSettings"]["Ports"] = os.urandom(32).hex(), False, {}
        db["State"] |= {"Status": "exited", "Running": False, "ExitCode": code, "StartedAt": "2026-12-25T09:00:00Z",
                        "FinishedAt": "2026-12-25T10:00:00.123456789Z"} | state
        db["_log"] = SAVED_LOG if log is None else log
        self.set_containers([db])
        return db

    def fake_database(self, port: int, mode: str = "ok") -> Path:
        log = self.tree / f"db-{port}.bytes"
        self.spawn(["/usr/bin/python3", "-I", FAKES / "fakedb.py", port, log, mode])
        assert until(lambda: listening(port)), "the fake database did not start"
        return log

    def health(self, port: int, now=(), drained=()) -> None:
        """What the stub server on the port answers from now on (fakes/uvicorn)."""
        path = self.tree / f"health.{port}"
        path.with_suffix(".new").write_text(json.dumps({"now": list(now), "drained": list(drained)}))
        path.with_suffix(".new").replace(path)

    def health_log(self, port: int) -> list[tuple[str, float]]:
        path = self.tree / "health.log"
        rows = [ln.split() for ln in path.read_text().splitlines()] if path.exists() else []
        return [(what, float(at)) for p, what, at in rows if p == str(port)]

    def server(self, port: int, workspace: str = "acme", venv: Path | None = None, **env):
        """A stub falkor-chat server started by hand."""
        venv = venv or self.tree / "falkor-chat/server/.venv"
        p = self.spawn([venv / "bin/python3", venv / "bin/uvicorn", "falkorchat.app:app",
                        "--port", port], env=CLEAN | {"FALKORCHAT_WS_ID": workspace} | env)
        assert until(lambda: listening(port)), "the stub server did not start"
        return p


def listening(port: int) -> bool:
    """Read from the kernel's table, so that nothing is sent to the port."""
    out = subprocess.run(["ss", "-Hltn", f"sport = :{port}"], capture_output=True, text=True).stdout
    return bool(out.strip())
