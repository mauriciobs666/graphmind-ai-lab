"""The command and the environment of everything `dev-env` launches (plan 3.2).

Every launch gets an explicit environment: the few variables kept of the caller's
(`config.KEEP_ENV`) and the service's own settings, all from `Config`. `execute` is the only
place that runs one.
"""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from devenv import units
from devenv.config import AGENTS, CCG, DASHBOARD, DATABASE, MAIN, Config, kept_environment

LOCK_HELD = 75  # flock's exit status when the agents' server's lock is taken

# Settings of the dashboard's unit. ProtectKernelModules= and CapabilityBoundingSet= are left out:
# this system's user manager refuses them and the unit would not start. PrivateTmp=,
# ProtectKernelTunables= and ProtectControlGroups= are accepted but have no effect here
# (docs/reviews/dev-environment-switch-evidence/README.md).
DASHBOARD_PROPERTIES = (
    "NoNewPrivileges=yes", "PrivateTmp=yes", "RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6",
    "LockPersonality=yes", "ProtectKernelTunables=yes", "ProtectControlGroups=yes",
    "RestrictRealtime=yes", "RestrictNamespaces=yes", "UMask=0077",
    "SystemCallFilter=@system-service", "TasksMax=512", "MemoryMax=512M",
    "KillMode=control-group", "Restart=on-failure", "RestartSec=5", "RestartPreventExitStatus=2",
    "StartLimitIntervalSec=300", "StartLimitBurst=5",
)


@dataclass(frozen=True)
class Launch:
    service: str
    argv: tuple[str, ...]
    env: Mapping[str, str]           # complete: the program sees nothing else
    cwd: str
    log: Path
    unit: str | None = None          # None: a command that ends by itself, run as a child
    ends: Path | None = None
    properties: tuple[str, ...] = ()


def _environment(cfg: Config, service: str, environ: Mapping[str, str], own: Mapping) -> dict[str, str]:
    return (kept_environment(environ) | {k: str(v) for k, v in own.items()}
            | dict(cfg.extra_env.get(service, {})))


def _database_variables(cfg: Config, web_port: int | None = None) -> dict:
    """With these a start script that finds no database never falls back to another name."""
    return {"FALKORDB_HOST": "127.0.0.1", "FALKORDB_PORT": cfg.db_port,
            "FALKORDB_CONTAINER_NAME": cfg.db_container, "FALKORDB_VOLUME": cfg.db_volume,
            "FALKORDB_WEB_PORT": web_port or cfg.db_web_port}


def database(cfg: Config, environ: Mapping[str, str], web_port: int) -> Launch:
    return Launch(DATABASE, (f"{cfg.repo}/falkor-chat/scripts/start_falkordb.sh", "-d"),
                  _environment(cfg, DATABASE, environ, _database_variables(cfg, web_port)),
                  f"{cfg.repo}/falkor-chat", cfg.log_file(DATABASE))


def _ccg(cfg: Config, environ: Mapping[str, str], *argv: str) -> Launch:
    own = {"CCG_FALKORDB_NAME": cfg.ccg_container, "CCG_FALKORDB_PORT": cfg.ccg_port}
    if cfg.ccg_config_dir:
        own["CCG_CONFIG_DIR"] = cfg.ccg_config_dir
    if cfg.ccg_credentials_dir:
        own["CCG_CREDENTIALS_DIR"] = cfg.ccg_credentials_dir
    return Launch(CCG, argv, _environment(cfg, CCG, environ, own), f"{cfg.repo}/cpg", cfg.log_file(CCG))


def ccg_up(cfg: Config, environ: Mapping[str, str]) -> Launch:
    return _ccg(cfg, environ, f"{cfg.repo}/cpg/infra/ccg-falkordb.sh", "up")


def ccg_ready(cfg: Config, environ: Mapping[str, str]) -> Launch:
    return _ccg(cfg, environ, f"{cfg.repo}/cpg/.venv/bin/python", "-I", "-m", "ccg.store.ready")


def server(cfg: Config, service: str, environ: Mapping[str, str]) -> Launch:
    """A service that keeps running: one of the two falkor-chat servers, or the dashboard."""
    unit = cfg.unit(service)
    common = {"log": cfg.log_file(service), "unit": unit, "ends": cfg.ends_file(unit)}
    if service == DASHBOARD:
        own = {
            "DASHBOARD_BIND": cfg.dashboard_bind, "DASHBOARD_PORT": cfg.dashboard_port,
            "DASHBOARD_FALKORDB_DEV_PORT": cfg.db_port, "DASHBOARD_COORD_PORT": cfg.db_port,
            "DASHBOARD_CCG_PORT": cfg.ccg_port,
            "DASHBOARD_FALKOR_CHAT_URL": f"http://127.0.0.1:{cfg.agents_port}",
        }
        return Launch(service, (f"{cfg.repo}/dashboard/run.sh",),
                      _environment(cfg, service, environ, own), f"{cfg.repo}/dashboard",
                      properties=DASHBOARD_PROPERTIES, **common)
    port = {AGENTS: cfg.agents_port, MAIN: cfg.main_port}[service]
    own = _database_variables(cfg) | {
        "FALKORCHAT_WS_ID": {AGENTS: cfg.agents_workspace, MAIN: cfg.main_workspace}[service],
        "FALKORCHAT_DRAIN_FILE": cfg.drain_file,
        # One worker, said explicitly: /health counts the work of one process only.
        "UVICORN_ARGS": f"--port {port} --workers 1 --timeout-graceful-shutdown 10",
    }
    argv = (f"{cfg.repo}/falkor-chat/scripts/start_server.sh",)
    if service == AGENTS:
        own["AGENT_TEAM_PORT"] = port
        # --no-fork: uvicorn becomes the unit's main process and gets the stop signal.
        argv = ("/usr/bin/flock", "--no-fork", "-n", "-E", str(LOCK_HELD), str(cfg.agents_lock_file),
                f"{cfg.repo}/falkor-chat/scripts/start_agent_team.sh")
    return Launch(service, argv, _environment(cfg, service, environ, own), f"{cfg.repo}/falkor-chat",
                  properties=("KillMode=mixed",), **common)


def unit_command(cfg: Config, what: Launch) -> list[str]:
    """`systemd-run` with an explicit environment and nothing expanded on the way.

    The fixed description matters: the default one writes the whole command, a proxy password
    included, to the journal. `UnsetEnvironment=` covers what `env` itself would still load.
    """
    properties = (
        *what.properties, f"TimeoutStopSec={cfg.stop_wait_s:g}",
        "UnsetEnvironment=LD_PRELOAD BASH_ENV ENV PYTHONPATH",
        f"StandardOutput=append:{what.log}", f"StandardError=append:{what.log}",
        f"ExecStopPost={_quoted(units.RECORD_END)} {_quoted(what.ends)}",
    )
    return [cfg.systemd_run, "--user", "--collect", "--quiet", "--expand-environment=no",
            f"--unit={what.unit}", f"--description={what.service}", f"--working-directory={what.cwd}",
            *[f"--property={p}" for p in properties],
            "/usr/bin/env", "-i", *[f"{k}={v}" for k, v in what.env.items()], *what.argv]


def _quoted(word: object) -> str:
    """One word of a systemd command line (systemd.service(5), "Command lines")."""
    text = str(word).replace("\\", "\\\\").replace('"', '\\"').replace("$", "$$")
    return f'"{text}"'


def open_log(path: Path, headline: str) -> int:
    """Creates the log (0600) and marks the launch in it; the position where its output begins."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_CLOEXEC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, f"=== {time.strftime('%Y-%m-%dT%H:%M:%S%z')} dev-env: {headline}\n".encode())
        return os.lseek(fd, 0, os.SEEK_END)
    finally:
        os.close(fd)


def last_lines(path: Path, since: int = 0, count: int = 5) -> list[str]:
    """The last lines written to a log after the position `since`, fit for a terminal."""
    try:
        with open(path, "rb") as f:
            f.seek(max(since, f.seek(0, os.SEEK_END) - 8192))
            text = f.read().decode(errors="replace")
    except OSError:
        return []
    clean = ("".join(c for c in line if c.isprintable()).rstrip()[:300] for line in text.splitlines())
    return [line for line in clean if line][-count:]


class TooSlow(RuntimeError):
    """The command did not end within its limit, and was ended with everything it started."""


_running: set[subprocess.Popen] = set()
_running_lock = threading.Lock()


def execute(what: Launch, argv: list[str], env: Mapping[str, str], *, limit_s: float = 60,
            log: bool = False, detach: bool = False) -> subprocess.Popen | subprocess.CompletedProcess:
    """Runs one command of a launch, in a session of its own.

    `log`: its output goes to the service's log, not to the result. `detach`: returns at once and
    leaves it running.
    """
    sink = os.open(what.log, os.O_WRONLY | os.O_APPEND | os.O_CLOEXEC) if log else subprocess.PIPE
    try:
        p = subprocess.Popen(argv, env=dict(env), cwd=what.cwd, stdin=subprocess.DEVNULL, stdout=sink,
                             stderr=sink, text=True, start_new_session=True)
    finally:
        if log:
            os.close(sink)
    if detach:
        return p
    with _running_lock:
        _running.add(p)
    try:
        out, err = p.communicate(timeout=limit_s)
    except subprocess.TimeoutExpired:
        _end(p)
        p.communicate()
        raise TooSlow(f"{os.path.basename(argv[0])} did not end within {limit_s:.0f} s") from None
    except BaseException:  # Ctrl-C or SIGTERM: it must not go on without the lock
        _end(p)
        raise
    finally:
        with _running_lock:
            _running.discard(p)
    return subprocess.CompletedProcess(argv, p.returncode, out or "", err or "")


def end_children() -> None:
    """For an early exit: commands that other threads run would go on without the lock."""
    with _running_lock:
        for p in _running:
            if p.poll() is None:
                _end(p)


def _end(p: subprocess.Popen) -> None:
    try:
        os.killpg(p.pid, signal.SIGKILL)  # its own session, and not reaped yet
    except ProcessLookupError:
        pass


def in_unit(cfg: Config, what: Launch) -> subprocess.CompletedProcess:
    return execute(what, unit_command(cfg, what), units.manager_environment(what.env))


def detached(what: Launch) -> subprocess.Popen:
    """Without a user manager: a session of its own, but the caller's control group."""
    return execute(what, list(what.argv), what.env, log=True, detach=True)


def as_child(what: Launch, limit_s: float, *, log: bool = True) -> subprocess.CompletedProcess:
    return execute(what, list(what.argv), what.env, limit_s=limit_s, log=log)
