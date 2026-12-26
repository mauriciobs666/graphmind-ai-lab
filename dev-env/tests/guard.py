"""Refuses to run a test against anything live.

The live values are written out here on purpose: taken from `devenv.config`, a wrong value there
would be wrong here as well. `run-dev-env` checks the whole `Config` first, then the command of
every launch at the moment it would be executed, from the environment that is really in it.
"""

from __future__ import annotations

import json
import os
import pwd
import re
import subprocess
from collections.abc import Mapping, Sequence

PREFIX = "devenv-test-"  # of every container, volume and unit a test makes

LIVE_NAMES = {"falkordb-dev", "ccg-falkordb", "falkordb-data"}
LIVE_PORTS = {3000, 3001, 6379, 6390, 8000, 8001, 8200, 8300}
LIVE_UNIT_PREFIX = "graphmind-"
REAL_HOME = os.path.realpath(pwd.getpwuid(os.getuid()).pw_dir)
LIVE_DIRS = tuple(os.path.join(REAL_HOME, d) for d in (
    ".local/state/graphmind-ai-lab", "prg/graphmind-ai-lab/cpg/.ccg-work", ".config/ccg", ".config/graphmind-ai-lab", ".config/opencode"))

DATABASE_VARIABLES = ("FALKORDB_PORT", "FALKORDB_CONTAINER_NAME", "FALKORDB_VOLUME",
                      "FALKORDB_WEB_PORT")
CCG_VARIABLES = ("CCG_FALKORDB_NAME", "CCG_FALKORDB_PORT", "CCG_CONFIG_DIR", "CCG_CREDENTIALS_DIR")


class Refused(RuntimeError):
    pass


def _name(what: str, value: str | None) -> None:
    if value in LIVE_NAMES or (value or "").startswith(LIVE_UNIT_PREFIX):
        raise Refused(f"{what} {value!r} is a live name")
    if not (value or "").startswith(PREFIX):
        raise Refused(f"{what} {value!r} does not start with {PREFIX!r}")


def _port(what: str, value) -> None:
    if not str(value or "").isdigit():
        raise Refused(f"{what} {value!r} is not a port")
    if int(value) in LIVE_PORTS:
        raise Refused(f"{what} {value} is a live port")


def _path(what: str, value) -> None:
    if not value:
        raise Refused(f"{what} is not set")
    real = os.path.realpath(value)
    for live in LIVE_DIRS:
        if (real + "/").startswith(os.path.realpath(live) + "/"):
            raise Refused(f"{what} {value} is in the live directory {live}")


def _home(what: str, value) -> None:
    if not value or os.path.realpath(value) == REAL_HOME:
        raise Refused(f"{what} {value!r} is the real home")


def check_config(cfg) -> None:
    for key in ("db_container", "db_volume", "ccg_container", "unit_prefix"):
        _name(key, getattr(cfg, key))
    for key in ("db_port", "db_web_port", "db_web_port_2", "agents_port", "main_port", "ccg_port",
                "dashboard_port"):
        _port(key, getattr(cfg, key))
    for key in ("state_dir", "lock_file", "drain_file", "agents_lock_file", "ccg_config_dir",
                "ccg_credentials_dir", "ccg_work_root"):
        _path(key, getattr(cfg, key))
    if not cfg.broker_socket:
        raise Refused("broker_socket is the live broker's")
    _stand_in("broker_socket", cfg.broker_socket)
    if cfg.claude:
        _stand_in("claude", cfg.claude)
    if cfg.dashboard_bind != "127.0.0.1":
        raise Refused(f"dashboard_bind {cfg.dashboard_bind} is visible on the network")


def command_environment(argv: Sequence[str]) -> dict[str, str]:
    """The assignments after `env -i` in a command, which is all its program gets to see."""
    argv = list(argv)
    try:
        at = argv.index("/usr/bin/env")
    except ValueError:
        raise Refused(f"no /usr/bin/env in the command {argv[:3]}") from None
    if argv[at + 1] != "-i":
        raise Refused("the command keeps the environment it is started in (no env -i)")
    found = {}
    for word in argv[at + 2:]:
        name, sep, value = word.partition("=")
        if not sep or "/" in name:
            break
        found[name] = value
    return found


def check_environment(env: Mapping[str, str]) -> None:
    """The environment of one launch, whatever it launches."""
    _home("HOME", env.get("HOME"))
    for key in ("XDG_CONFIG_HOME", "XDG_CACHE_HOME"):
        if key in env:
            _path(key, env[key])
    for name, value in env.items():
        if value in LIVE_NAMES:
            raise Refused(f"{name} {value!r} is a live name")
        if name.endswith("PORT"):
            _port(name, value)
        if name.endswith(("_URL", "_CONFIG")) or value.startswith("/"):
            for port in LIVE_PORTS:
                if value.rstrip("/").endswith(f":{port}"):
                    raise Refused(f"{name} {value} is a live address")
            for live in LIVE_DIRS:
                if (value + "/").startswith(live + "/"):
                    raise Refused(f"{name} {value} is in the live directory {live}")


def check_launch(service: str, env: Mapping[str, str]) -> None:
    check_environment(env)
    if service in ("database", "agents-server", "main-server"):
        _port("FALKORDB_PORT", env.get("FALKORDB_PORT"))
        _name("FALKORDB_CONTAINER_NAME", env.get("FALKORDB_CONTAINER_NAME"))
        _name("FALKORDB_VOLUME", env.get("FALKORDB_VOLUME"))
        _port("FALKORDB_WEB_PORT", env.get("FALKORDB_WEB_PORT"))
        _path("FALKORDB_LOG_DIR", env.get("FALKORDB_LOG_DIR"))
    if service in ("agents-server", "main-server"):
        _path("FALKORCHAT_DRAIN_FILE", env.get("FALKORCHAT_DRAIN_FILE"))
        _only_local_models(env)
    if service in ("ccg-database", "ccg-rebuild"):
        _path("CCG_WORK_ROOT", env.get("CCG_WORK_ROOT"))
        _name("CCG_FALKORDB_NAME", env.get("CCG_FALKORDB_NAME"))
        _port("CCG_FALKORDB_PORT", env.get("CCG_FALKORDB_PORT"))
        _path("CCG_CONFIG_DIR", env.get("CCG_CONFIG_DIR"))
        _path("CCG_CREDENTIALS_DIR", env.get("CCG_CREDENTIALS_DIR"))
    if service == "dashboard":
        if env.get("DASHBOARD_BIND") != "127.0.0.1":
            raise Refused("DASHBOARD_BIND is not 127.0.0.1")
        _port("DASHBOARD_PORT", env.get("DASHBOARD_PORT"))


def check_rebuild(argv: Sequence[str]) -> None:
    """The refresh of a real checkout takes half an hour and gigabytes: only a stand-in is launched."""
    program = next((a for a in argv if a.endswith("/cpg/.venv/bin/python")), "")
    if not program or f"/{PREFIX}" not in program:
        raise Refused(f"the rebuild would run {program or argv[-1]}, which is no stand-in")


def check_pull(argv: Sequence[str]) -> None:
    """No test downloads anything: only a stand-in for docker is asked to."""
    argv = list(argv)
    _stand_in("docker", argv[argv.index("pull") - 1])


def check_program(argv: Sequence[str]) -> None:
    """The real broker finds the owner's key folder without looking at HOME, so no test runs its entry point,
    not even to ask, nor its module, nor what sets the key up."""
    for word in argv:
        if os.path.basename(word) in ("ccg-broker.sh", "control.py", "simple-key"):
            _stand_in("the broker's entry point", word)
        if word.startswith(("ccg.broker", "llmgateway")):
            raise Refused(f"{word} is the broker itself, or what holds its key")


def _stand_in(what: str, program: str) -> None:
    if f"/{PREFIX}" not in os.path.realpath(program):
        raise Refused(f"{what} {program} is no stand-in of a test")


def check_question(argv: Sequence[str]) -> None:
    """What `stop` asks through `tools.run`: `ss`, about ports of a test only, or a stand-in."""
    if not argv:
        raise Refused("no command")
    if argv[0] != "/usr/bin/ss":
        _stand_in("the program", argv[0])
    if os.path.basename(argv[0]) != "ss":
        return
    asked = " ".join(argv[1:])
    ports = re.findall(r"\b(?:sport|dport) = :(\d+)", asked)
    if not ports:
        raise Refused("ss is asked about every port")
    for port in ports:
        _port("ss: port", port)


def check_database(port) -> None:
    _port("the database's port", port)


def check_docker(argv: Sequence[str]) -> None:
    """`docker exec` and `docker wait` of the shutdown: only on a container of a test, by its name."""
    if argv[1] not in ("exec", "wait") or not re.fullmatch("[0-9a-f]{64}", argv[2]):
        raise Refused(f"docker {argv[1:3]} does not name a container by its full id")
    said = subprocess.run([argv[0], "inspect", "--type", "container", argv[2]], capture_output=True, text=True).stdout
    for found in json.loads(said or "[]"):  # one that has gone cannot be reached any more
        _name("the container", found["Name"].lstrip("/"))


def check_signal(pid: int) -> None:
    """Every process that a test starts has the prefix in its command line or its environment."""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as c, open(f"/proc/{pid}/environ", "rb") as e:
            text = c.read() + e.read()
    except OSError:
        return  # it has ended
    if text and PREFIX.encode() not in text:
        raise Refused(f"process {pid} was not started by a test")


def _only_local_models(env: Mapping[str, str]) -> None:
    """This machine's configured model is paid: the test's own file must name 127.0.0.1 only."""
    path = env.get("FALKORCHAT_OPENCODE_CONFIG") or os.path.join(
        env["HOME"], ".config/opencode/opencode.local.json")
    try:
        with open(path) as f:
            providers = json.load(f)["provider"]
        urls = [p["options"]["baseURL"] for p in providers.values()]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise Refused(f"no usable model configuration at {path} ({type(exc).__name__})") from None
    if not urls or not all(u.startswith("http://127.0.0.1:") for u in urls):
        raise Refused(f"{path} names a model that is not on 127.0.0.1")
