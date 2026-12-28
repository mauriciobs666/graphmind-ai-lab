"""The command and the environment of everything `dev-env` launches (plan 3.2).

Every launch gets an explicit environment: the few variables of `config.KEEP_ENV` and the service's own settings, all from `Config`. `execute` is the only
place that runs one.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from devenv import units
from devenv.config import AGENTS, BROKER, CCG, DASHBOARD, DATABASE, MAIN, Config, kept_environment
from devenv.folder import private_folder
from devenv.text import masked, plain

CCG_GRAPHS = Path(__file__).resolve().parents[1] / "libexec/ccg-graphs"

CCG_REBUILD = "ccg-rebuild"
IMAGE_PULL = "image-pull"

LOCK_HELD = 75  # flock's exit status when the agents' server's lock is taken

# Settings of the dashboard's unit. ProtectKernelModules= and CapabilityBoundingSet= are left out:
# this system's user manager refuses them and the unit would not start. PrivateTmp=,
# ProtectKernelTunables= and ProtectControlGroups= are accepted but have no effect here
# (docs/reviews/dev-environment-switch-evidence/README.md).
DASHBOARD_PROPERTIES = (
    "NoNewPrivileges=yes", "PrivateTmp=yes", "RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6",
    "LockPersonality=yes", "ProtectKernelTunables=yes", "ProtectControlGroups=yes",
    "RestrictRealtime=yes", "RestrictNamespaces=yes", "UMask=0077",
    "RestrictSUIDSGID=yes", "MemoryDenyWriteExecute=yes",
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
    launched: float | None = None    # goes into the record of its end, to know how long it ran
    properties: tuple[str, ...] = ()


def _environment(cfg: Config, service: str, environ: Mapping[str, str], own: Mapping) -> dict[str, str]:
    return (kept_environment(environ) | {k: str(v) for k, v in own.items()}
            | dict(cfg.extra_env.get(service, {})))


def _database_variables(cfg: Config, web_port: int | None = None) -> dict:
    """With these a start script that finds no database never falls back to another name."""
    return {"FALKORDB_HOST": "127.0.0.1", "FALKORDB_PORT": cfg.db_port,
            "FALKORDB_CONTAINER_NAME": cfg.db_container, "FALKORDB_VOLUME": cfg.db_volume,
            "FALKORDB_WEB_PORT": web_port or cfg.db_web_port, "FALKORDB_LOG_DIR": cfg.db_log_dir}


def database(cfg: Config, environ: Mapping[str, str], web_port: int) -> Launch:
    return Launch(DATABASE, (f"{cfg.repo}/falkor-chat/scripts/start_falkordb.sh", "-d"),
                  _environment(cfg, DATABASE, environ, _database_variables(cfg, web_port)),
                  f"{cfg.repo}/falkor-chat", cfg.log_file(DATABASE))


def image(cfg: Config, service: str) -> str | None:
    """The image that the start script of a database runs, read from it; None: it does not say."""
    script, pattern = {
        DATABASE: ("falkor-chat/scripts/start_falkordb.sh", r'(?m)^FALKORDB_IMAGE="\$\{FALKORDB_IMAGE:-([^}"]+)\}"'),
        CCG: ("cpg/infra/ccg-falkordb.sh", r'(?m)^PINNED_IMAGE="([^"$]+)"')}[service]
    named = re.search(pattern, Path(cfg.repo, script).read_text(errors="replace"))
    return named[1] if named else None


def image_pull(cfg: Config, environ: Mapping[str, str], image: str) -> Launch:
    """The download of an image, in a unit of its own: one at a time, whoever asked for it."""
    unit = cfg.unit(IMAGE_PULL)
    return Launch(IMAGE_PULL, (cfg.docker, "pull", image), _environment(cfg, IMAGE_PULL, environ, {}), "/",
                  cfg.log_file(IMAGE_PULL), unit, cfg.ends_file(unit))


def _ccg(cfg: Config, environ: Mapping[str, str], *argv: str) -> Launch:
    own = {"CCG_FALKORDB_NAME": cfg.ccg_container, "CCG_FALKORDB_PORT": cfg.ccg_port}
    if cfg.ccg_config_dir:
        own["CCG_CONFIG_DIR"] = cfg.ccg_config_dir
    if cfg.ccg_credentials_dir:
        own["CCG_CREDENTIALS_DIR"] = cfg.ccg_credentials_dir
    if cfg.ccg_work_root:
        own["CCG_WORK_ROOT"] = cfg.ccg_work_root
    return Launch(CCG, argv, _environment(cfg, CCG, environ, own), f"{cfg.repo}/cpg", cfg.log_file(CCG))


def ccg_up(cfg: Config, environ: Mapping[str, str]) -> Launch:
    return _ccg(cfg, environ, f"{cfg.repo}/cpg/infra/ccg-falkordb.sh", "up")


def ccg_down(cfg: Config, environ: Mapping[str, str]) -> Launch:
    return _ccg(cfg, environ, f"{cfg.repo}/cpg/infra/ccg-falkordb.sh", "down", "--force")


def ccg_ready(cfg: Config, environ: Mapping[str, str]) -> Launch:
    return _ccg(cfg, environ, f"{cfg.repo}/cpg/.venv/bin/python", "-I", "-m", "ccg.store.ready")


def ccg_graphs(cfg: Config, environ: Mapping[str, str]) -> Launch:
    """Like `ccg_ready`, but it only reads: that one makes new passwords when it is refused."""
    return _ccg(cfg, environ, f"{cfg.repo}/cpg/.venv/bin/python", "-I", "-B", str(CCG_GRAPHS))


def ccg_systems(cfg: Config, environ: Mapping[str, str]) -> Launch:
    return _ccg(cfg, environ, f"{cfg.repo}/cpg/.venv/bin/python", "-I", "-B", "-m", "ccg.projects", "--all")


def ccg_toolchain(cfg: Config, environ: Mapping[str, str]) -> Launch:
    """It prints the tag of the image that ccg's sandboxes run in, and builds nothing."""
    return _ccg(cfg, environ, f"{cfg.repo}/cpg/infra/toolchain/build.sh", "--print-tag")


def ccg_rebuild(cfg: Config, environ: Mapping[str, str], system: str, manifest: str, root: str,
                now: float) -> Launch:
    """ccg's own refresh of one system, in a unit of its own; it takes from half an hour to several hours."""
    base = _ccg(cfg, environ, f"{cfg.repo}/cpg/.venv/bin/python", "-I", "-m", "clients.cli.main",
                "--system", system, "--manifest", manifest, "--repo-root", root, "refresh")
    name = f"ccg-rebuild-{system}"
    unit = cfg.unit(name)
    return replace(base, service=CCG_REBUILD, log=cfg.log_file(name), unit=unit, ends=cfg.ends_file(unit),
                   launched=now, properties=("OOMScoreAdjust=600",))  # ended before a server when memory runs out


def broker(cfg: Config, environ: Mapping[str, str], verb: str) -> Launch:
    """The broker's own entry point, which takes the verb and nothing else. It has no log here: the broker
    keeps its own."""
    return Launch(BROKER, (str(cfg.broker_entry), verb), _environment(cfg, BROKER, environ, {}), "/",
                  cfg.log_file(BROKER))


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
        argv = _under_lock(cfg, service, f"{cfg.repo}/falkor-chat/scripts/start_agent_team.sh")
    return Launch(service, argv, _environment(cfg, service, environ, own), f"{cfg.repo}/falkor-chat",
                  properties=("KillMode=mixed",), **common)


def _under_lock(cfg: Config, service: str, *argv: str) -> tuple[str, ...]:
    return ("/usr/bin/flock", "--no-fork", "-n", "-E", str(LOCK_HELD),
            str(cfg.fallback_lock_file(service)), *argv)


def without_a_unit(cfg: Config, what: Launch) -> Launch:
    """For a machine without a user manager. No unit says that it runs already, so it holds a lock
    for its whole life, as the agents' server always does."""
    return what if what.service == AGENTS else replace(what, argv=_under_lock(cfg, what.service, *what.argv))


def unit_command(cfg: Config, what: Launch) -> list[str]:
    """`systemd-run` with an explicit environment and nothing expanded on the way.

    The fixed description matters: the default one writes the whole command, its environment
    included, to the journal. `UnsetEnvironment=` covers what `env` itself, and `record-end`, would
    still load.
    """
    properties = (
        *what.properties, f"TimeoutStopSec={cfg.stop_wait_s:g}",
        "UnsetEnvironment=LD_PRELOAD LD_AUDIT LD_LIBRARY_PATH BASH_ENV ENV PYTHONPATH",
        f"StandardOutput=append:{what.log}", f"StandardError=append:{what.log}",
        f"ExecStopPost={_quoted(units.RECORD_END)} {_quoted(what.ends)}"
        + (f" {what.launched:.3f}" if what.launched else ""),
    )
    return [cfg.systemd_run, "--user", "--collect", "--quiet", "--expand-environment=no",
            f"--unit={what.unit}", f"--description={what.service}", f"--working-directory={what.cwd}",
            *[f"--property={p}" for p in properties],
            "/usr/bin/env", "-i", *[f"{k}={v}" for k, v in what.env.items()], *what.argv]


def scope_command(cfg: Config, what: Launch) -> list[str]:
    """For a program that puts itself in the background: only a control group of its own, without a fixed name."""
    return [cfg.systemd_run, "--user", "--scope", "--collect", "--quiet", "--expand-environment=no",
            f"--description={what.service}", "/usr/bin/env", "-i", *[f"{k}={v}" for k, v in what.env.items()],
            *what.argv]


def _quoted(word: object) -> str:
    """One word of a systemd command line (systemd.service(5), "Command lines")."""
    text = str(word).replace("\\", "\\\\").replace('"', '\\"').replace("$", "$$")
    return f'"{text}"'


def open_log(path: Path, headline: str) -> int:
    """Creates the log (0600) and marks the launch in it; the position where its output begins."""
    private_folder(path.parent)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, f"=== {time.strftime('%Y-%m-%dT%H:%M:%S%z')} dev-env: {headline}\n".encode())
        return os.lseek(fd, 0, os.SEEK_END)
    finally:
        os.close(fd)


def last_lines(path: Path, since: int = 0, count: int = 5) -> list[str]:
    """The last lines written to a log after the position `since`, or since the last launch that
    `open_log` marked, fit for a terminal."""
    try:
        with open(path, "rb") as f:
            begins = f.seek(0, os.SEEK_END) - 8192
            f.seek(max(since, begins - 1, 0))
            data = f.read()
    except OSError:
        return []
    if begins > since:  # it begins inside a line, and of a part nobody can say whether it is a secret
        _, _, data = data.partition(b"\n")
        if not data.strip():
            return ["(a line too long to be shown)"]
    text = re.split(r"(?m)^=== \S+ dev-env: .*\n", data.decode(errors="replace"))[-1]
    lines = masked("\n".join(map(plain, text.splitlines()))).splitlines()
    return [line for line in (ln.rstrip()[:300] for ln in lines) if line][-count:]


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
    sink = os.open(what.log, os.O_WRONLY | os.O_APPEND | os.O_CLOEXEC | os.O_NOFOLLOW) if log else subprocess.PIPE
    try:
        p = subprocess.Popen(argv, env=dict(env), cwd=what.cwd, stdin=subprocess.DEVNULL, stdout=sink,
                             stderr=sink, text=True, errors="replace", start_new_session=True)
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


def in_unit(cfg: Config, what: Launch, limit_s: float = 60) -> subprocess.CompletedProcess:
    return execute(what, unit_command(cfg, what), units.manager_environment(what.env), limit_s=limit_s)


def in_scope(cfg: Config, what: Launch, limit_s: float) -> subprocess.CompletedProcess:
    return execute(what, scope_command(cfg, what), units.manager_environment(what.env), limit_s=limit_s)


def detached(what: Launch) -> subprocess.Popen:
    """Without a user manager: a session of its own, but the caller's control group."""
    return execute(what, list(what.argv), what.env, log=True, detach=True)


def as_child(what: Launch, limit_s: float, *, log: bool = True) -> subprocess.CompletedProcess:
    return execute(what, list(what.argv), what.env, limit_s=limit_s, log=log)
