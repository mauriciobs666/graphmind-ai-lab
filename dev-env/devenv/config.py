"""Every name, port, path and limit of the environment, as one `Config`.

`Config.live()` is the everyday environment and the only one the shipped entry uses. Tests build
another one and pass it through `dev-env/tests/run-dev-env`; nothing else in this package names a
container, a port or a path of its own.
"""

from __future__ import annotations

import dataclasses
import os
import pwd
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

DATABASE = "database"
AGENTS = "agents-server"
MAIN = "main-server"
CCG = "ccg-database"
DASHBOARD = "dashboard"
BROKER = "broker"

# What a launched service gets, beside its own settings (plan 3.2, "Fixed environment"). A proxy, if
# one is ever needed, is set in `Config.extra_env`.
KEEP_ENV = ("PATH", "HOME", "USER", "LOGNAME", "LANG", "XDG_RUNTIME_DIR")
# The endpoint that was found to be on this machine (`identity.docker_refusal`). Every later question to
# Docker, and every launch, gets it as DOCKER_HOST, so nobody can send them elsewhere meanwhile.
ACCEPTED_DOCKER = "DEVENV_DOCKER_HOST"
DEFAULT_PATH = "/usr/local/bin:/usr/bin:/bin"


def fixed_environment(environ: Mapping[str, str]) -> dict[str, str]:
    """What the shipped entry replaces its own environment with, whoever calls it. The command
    serves every project, so nothing of the caller's project may reach services that outlive it."""
    me = pwd.getpwuid(os.getuid())
    fixed = {"HOME": me.pw_dir, "USER": me.pw_name, "LOGNAME": me.pw_name, "PATH": DEFAULT_PATH,
             "XDG_RUNTIME_DIR": f"/run/user/{os.getuid()}"}
    # The session's id is for the command itself; `kept_environment` passes it to nothing.
    return fixed | {k: environ[k] for k in ("LANG", "CLAUDE_CODE_SESSION_ID") if k in environ}


def kept_environment(environ: Mapping[str, str]) -> dict[str, str]:
    kept = {name: environ[name] for name in KEEP_ENV if name in environ}
    kept.setdefault("PATH", DEFAULT_PATH)
    if ACCEPTED_DOCKER in environ:
        kept["DOCKER_HOST"] = environ[ACCEPTED_DOCKER]
    return kept


@dataclass(frozen=True)
class Service:
    name: str
    title: str
    needs_database: bool = False


SERVICES = (
    Service(DATABASE, "Main database"),
    Service(AGENTS, "Agents' server", needs_database=True),
    Service(MAIN, "Main server", needs_database=True),
    Service(CCG, "ccg's database"),
    Service(DASHBOARD, "Dashboard"),
    Service(BROKER, "ccg's broker"),
)
BY_NAME = {s.name: s for s in SERVICES}


@dataclass(frozen=True)
class Config:
    repo: str            # this repository's real path
    state_dir: str       # logs, locks, the drain file and the records of how each unit ended

    db_container: str
    db_volume: str
    db_port: int
    db_web_port: int
    db_web_port_2: int   # tried once when the first is taken

    agents_workspace: str
    agents_port: int
    main_workspace: str
    main_port: int

    ccg_container: str
    ccg_port: int

    dashboard_bind: str
    dashboard_port: int

    unit_prefix: str     # a unit is <prefix><service>

    ccg_config_dir: str | None = None        # None: the default of ccg's own scripts
    ccg_credentials_dir: str | None = None
    ccg_work_root: str | None = None         # of ccg's builds; None: ccg's own default
    broker_script: str = ""                  # the broker's entry point; "": this repository's
    broker_socket: str = ""                  # where it listens; "": at its own default

    lock_wait_s: float = 600
    start_wait_s: float = 360                # one `start`, from taking the lock
    first_wait_s: float = 240                # of it, the main database and the agents' server together
    ready_wait_s: float = 120                # one service
    command_limit_s: float = 20              # one question to Docker or another program
    systemctl_limit_s: float = 20            # one question to systemd
    created_wait_s: float = 15               # a container that only exists may be about to run
    stop_wait_s: float = 45                  # a unit's time between SIGTERM and SIGKILL
    status_wait_s: float = 12                # `status`: a server silent for longer is busy or stuck
    broker_start_wait_s: float = 40          # `start`: until the broker answers, over several calls
    broker_call_wait_s: float = 45           # one start or stop of it: it waits 25 s for another caller, then 10
    poll_s: float = 0.3

    answer_wait_s: float = 120               # `stop`: no answer to its question is a "no"
    drain_wait_s: float = 90                 # `stop`: both servers together, until nothing is unfinished
    drain_pause_s: float = 1                 # between a server's reply and the next question to it
    unit_stop_wait_s: float = 60             # `stop`: one `systemctl stop`, more than `stop_wait_s`
    save_wait_s: float = 120                 # `stop`: the main database's first save, repeats included
    shutdown_wait_s: float = 60              # `stop`: from telling it to shut down to its end

    sandbox_wait_s: float = 10               # `stop`: until the sandboxes of a rebuild that it ended are gone

    docker: str = "docker"                   # found on the PATH, as the scripts find it
    systemctl: str = "/usr/bin/systemctl"
    systemd_run: str = "/usr/bin/systemd-run"
    meminfo: str = "/proc/meminfo"
    ss: str = "/usr/bin/ss"
    claude: str = ""                         # Claude Code, by its full path; "": not known, never guessed

    # Further environment per service name. Empty in the everyday environment.
    extra_env: Mapping[str, Mapping[str, str]] = field(default_factory=dict)

    @classmethod
    def live(cls, repo: str, environ: Mapping[str, str] = os.environ) -> Config:
        home = environ.get("HOME") or os.path.expanduser("~")
        return cls(
            repo=repo,
            # Not XDG_STATE_HOME: the start scripts' default drain path ignores it too.
            state_dir=f"{home}/.local/state/graphmind-ai-lab",
            db_container="falkordb-dev", db_volume="falkordb-data",
            db_port=6379, db_web_port=3000, db_web_port_2=3001,
            agents_workspace="agent-team", agents_port=8200,
            main_workspace="acme", main_port=8000,
            ccg_container="ccg-falkordb", ccg_port=6390,
            dashboard_bind="0.0.0.0", dashboard_port=8300,
            unit_prefix="graphmind-", claude=f"{home}/.local/bin/claude",
        )

    @classmethod
    def from_dict(cls, values: Mapping) -> Config:
        return cls(**values)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    # Paths in the state directory. `status` and `stop` use the same ones.
    @property
    def lock_file(self) -> Path:
        return Path(self.state_dir, "dev-env.lock")

    @property
    def drain_file(self) -> Path:
        return Path(self.state_dir, "drain")

    @property
    def shutdown_mark_file(self) -> Path:
        """While it exists the main database may still shut down (`mark.py`)."""
        return Path(self.state_dir, "db-shutdown-sent")

    @property
    def agents_lock_file(self) -> Path:
        """Held by the agents' server for its whole life, also when the older hook started it."""
        return Path(self.state_dir, f"agent-team-{self.agents_port}.lock")

    def fallback_lock_file(self, service: str) -> Path:
        """Held for its whole life by a server that was launched without a user manager."""
        return self.agents_lock_file if service == AGENTS else Path(self.state_dir, f"{service}.lock")

    @property
    def db_log_dir(self) -> Path:
        """Where falkor-chat/scripts/start_falkordb.sh keeps the logs of the main database's ended runs."""
        return Path(self.state_dir, "db-logs")

    def log_file(self, service: str) -> Path:
        return Path(self.state_dir, f"{service}.log")

    def ends_file(self, unit: str) -> Path:
        """One line for each end of the unit (`units.py`, `read_ends`)."""
        return Path(self.state_dir, f"{unit}.ends")

    def launched_file(self, unit: str) -> Path:
        """When the last launch of the unit was, for one whose end can go unrecorded (`ccg.py`)."""
        return Path(self.state_dir, f"{unit}.launched")

    def unit(self, service: str) -> str:
        return f"{self.unit_prefix}{service}"

    def ccg_lock_file(self, system: str) -> Path:
        """Held by every refresh of the system, whoever runs it (cpg/ccg/refresh.py)."""
        return Path(self.ccg_work_root or f"{self.repo}/cpg/.ccg-work", f"refresh-{system}.lock")

    @property
    def broker_entry(self) -> Path:
        return Path(self.broker_script or f"{self.repo}/cpg/infra/ccg-broker.sh")

    # The Python environments that identify this repository's processes.
    @property
    def server_venv(self) -> Path:
        return Path(self.repo, "falkor-chat/server/.venv")

    @property
    def dashboard_venv(self) -> Path:
        return Path(self.repo, "dashboard/.venv")

    def port(self, service: str) -> int:
        return {DATABASE: self.db_port, AGENTS: self.agents_port, MAIN: self.main_port,
                CCG: self.ccg_port, DASHBOARD: self.dashboard_port}[service]

    def address(self, service: str) -> str | None:
        return {
            DATABASE: f"127.0.0.1:{self.db_port}",
            AGENTS: f"http://127.0.0.1:{self.agents_port}/",
            MAIN: f"http://127.0.0.1:{self.main_port}/",
            CCG: f"127.0.0.1:{self.ccg_port}",
            DASHBOARD: f"http://127.0.0.1:{self.dashboard_port}/",
        }.get(service)
