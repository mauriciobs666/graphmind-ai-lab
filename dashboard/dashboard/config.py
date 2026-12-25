"""Configuration: env only (`DASHBOARD_*`), read once, validated at start (plan 3.5, 4.2).

`load()` raises `ConfigError` for any refusal; the caller (D7's `__main__`) logs it and exits
non-zero. Nothing here imports or executes repo code: a planted `COORDGRAPH_WI_ROOT` is
refused by name, before anything could act on it.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from dashboard.model import POLL_S

PREFIX = "DASHBOARD_"
BUDGET_LIMIT_S = 55.0  # cycle + check timeout + poll + 1 must not exceed this (plan 3.5)
RENDER_S = 1.0
DEFAULT_PATH = "/usr/local/bin:/usr/bin:/bin"  # the cypher probe child's PATH (plan 3.3)
# the shop's own default; whoever changes FALKORCHAT_SPEND_DB must set DASHBOARD_SHOP_SPEND_DB too
DEFAULT_SHOP_SPEND_DB = "~/.local/state/graphmind-ai-lab/spend.sqlite3"


class ConfigError(Exception):
    """A startup refusal."""


@dataclass(frozen=True)
class Config:
    bind: str
    port: int
    repo_root: Path
    cycle_s: float
    check_timeout_s: float
    allowed_hosts: tuple[str, ...]
    max_connections: int
    falkordb_dev_host: str
    falkordb_dev_port: int
    ccg_host: str
    ccg_port: int
    falkor_chat_url: str
    coord_host: str
    coord_port: int
    coord_key: str
    mcp_config: Path
    shop_spend_db: Path
    shop_spend_db_is_set: bool  # set explicitly: a missing file is then a wrong path
    docker_host: str | None
    docker_context: str | None
    path: str
    test_seams: bool
    cypher_command: tuple[str, ...] | None
    cypher_env: Mapping[str, str] | None

    @property
    def worst_age_s(self) -> float:
        return worst_age_s(self.cycle_s, self.check_timeout_s)


def default_repo_root() -> Path:
    # <repo>/dashboard/dashboard/config.py -> parents[2] is the repo root
    return Path(__file__).resolve().parents[2]


def worst_age_s(cycle_s: float, check_timeout_s: float) -> float:
    """The one budget formula (plan 3.5): the longest a displayed fact can be old."""
    return cycle_s + check_timeout_s + POLL_S + RENDER_S


# Sane bounds, in seconds: a cycle or timeout under 1 s hammers the sources; over 55 s can
# never fit the budget on its own.
SECONDS_BOUNDS = (1.0, BUDGET_LIMIT_S)
MAX_CONNECTIONS_BOUNDS = (1, 1024)
_DIGITS = re.compile(r"[0-9]{1,9}")  # ASCII only: no sign, '_', exponent, fraction or other scripts


def _get[T](env: Mapping[str, str], key: str, default: T) -> str | T:
    """A text setting; set-but-blank is a mistake, never a silent empty value."""
    raw = env.get(PREFIX + key)
    if raw is None:
        return default
    if not raw.strip():
        raise ConfigError(f"{PREFIX}{key} is set but empty")
    return raw


def _seconds(env: Mapping[str, str], key: str, default: float) -> float:
    raw = env.get(PREFIX + key)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ConfigError(f"{PREFIX}{key} must be a number, got {raw!r}") from None
    lo, hi = SECONDS_BOUNDS
    if not lo <= value <= hi:  # also false for nan
        raise ConfigError(f"{PREFIX}{key} must be between {lo:g} and {hi:g}, got {raw!r}")
    return value


def _int(env: Mapping[str, str], key: str, default: int, lo: int, hi: int) -> int:
    raw = env.get(PREFIX + key)
    if raw is None:
        return default
    if not _DIGITS.fullmatch(raw):
        raise ConfigError(f"{PREFIX}{key} must be a plain integer, got {raw!r}")
    value = int(raw)
    if not lo <= value <= hi:
        raise ConfigError(f"{PREFIX}{key} must be {lo}-{hi}, got {value}")
    return value


def _port(env: Mapping[str, str], key: str, default: int) -> int:
    return _int(env, key, default, 1, 65535)


def _path(env: Mapping[str, str]) -> str:
    """`DASHBOARD_PATH`: `:`-joined absolute, existing directories; no empty or `.` entry."""
    value = _get(env, "PATH", DEFAULT_PATH)
    if PREFIX + "PATH" not in env:
        return value
    for entry in value.split(":"):
        # '' and '.' are not absolute; a symlink (`/proc/self/cwd`, `/bin`) is not its own realpath
        if not os.path.isabs(entry) or not os.path.isdir(entry) or os.path.realpath(entry) != entry:
            raise ConfigError(
                f"{PREFIX}PATH must list absolute existing directories that are their own "
                f"realpath (no symlinks), bad entry {entry!r}"
            )
    return value


def _shop_spend_db(env: Mapping[str, str]) -> Path:
    raw = _get(env, "SHOP_SPEND_DB", None)
    try:
        path = Path(DEFAULT_SHOP_SPEND_DB).expanduser() if raw is None else Path(raw)
    except RuntimeError as exc:  # no home directory
        raise ConfigError(f"{PREFIX}SHOP_SPEND_DB must be set: {exc}") from None
    if not path.is_absolute():
        raise ConfigError(f"{PREFIX}SHOP_SPEND_DB must be an absolute path, got {str(path)!r}")
    return path


def _parse_cypher_env(raw: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in raw.split():
        name, sep, value = part.partition("=")
        if not sep or not name:
            raise ConfigError(f"{PREFIX}CYPHER_ENV entries must be KEY=VALUE, got {part!r}")
        out[name] = value
    return out


def load(env: Mapping[str, str] | None = None) -> Config:
    env = os.environ if env is None else env

    planted = sorted(k for k in env if k.startswith("COORDGRAPH_"))
    if planted:
        # coordgraph reads COORDGRAPH_WI_ROOT into sys.path: code execution in this process.
        raise ConfigError("COORDGRAPH_* is set (" + ", ".join(planted) + "); unset it")

    seams = env.get(PREFIX + "TEST_SEAMS") == "1"
    cypher_command_raw = env.get(PREFIX + "CYPHER_COMMAND")
    cypher_env_raw = env.get(PREFIX + "CYPHER_ENV")
    if (cypher_command_raw is not None or cypher_env_raw is not None) and not seams:
        raise ConfigError(
            f"{PREFIX}CYPHER_COMMAND/{PREFIX}CYPHER_ENV are test seams; "
            f"they need {PREFIX}TEST_SEAMS=1"
        )

    cycle_s = _seconds(env, "CYCLE_S", 15.0)
    check_timeout_s = _seconds(env, "CHECK_TIMEOUT_S", 12.0)
    worst = worst_age_s(cycle_s, check_timeout_s)
    if worst > BUDGET_LIMIT_S:
        raise ConfigError(
            f"freshness budget exceeded: cycle {cycle_s:g} + timeout {check_timeout_s:g} + "
            f"poll {POLL_S} + {RENDER_S:g} = {worst:g} s > {BUDGET_LIMIT_S:g} s"
        )

    max_connections = _int(env, "MAX_CONNECTIONS", 32, *MAX_CONNECTIONS_BOUNDS)
    repo_root = Path(_get(env, "REPO_ROOT", str(default_repo_root())))
    allowed = env.get(PREFIX + "ALLOWED_HOSTS", "")  # blank = no extra names
    hosts = tuple(h.strip().lower() for h in allowed.split(",") if h.strip())

    return Config(
        bind=_get(env, "BIND", "0.0.0.0"),
        port=_port(env, "PORT", 8300),
        repo_root=repo_root,
        cycle_s=cycle_s,
        check_timeout_s=check_timeout_s,
        allowed_hosts=hosts,
        max_connections=max_connections,
        falkordb_dev_host=_get(env, "FALKORDB_DEV_HOST", "127.0.0.1"),
        falkordb_dev_port=_port(env, "FALKORDB_DEV_PORT", 6379),
        ccg_host=_get(env, "CCG_HOST", "127.0.0.1"),
        ccg_port=_port(env, "CCG_PORT", 6390),
        falkor_chat_url=_get(env, "FALKOR_CHAT_URL", "http://127.0.0.1:8200"),
        coord_host=_get(env, "COORD_HOST", "127.0.0.1"),
        coord_port=_port(env, "COORD_PORT", 6379),
        coord_key=_get(env, "COORD_KEY", "coordination"),
        mcp_config=Path(_get(env, "MCP_CONFIG", str(repo_root / ".mcp.json"))),
        shop_spend_db=_shop_spend_db(env),
        shop_spend_db_is_set=PREFIX + "SHOP_SPEND_DB" in env,
        docker_host=_get(env, "DOCKER_HOST", None),
        docker_context=_get(env, "DOCKER_CONTEXT", None),
        path=_path(env),
        test_seams=seams,
        cypher_command=tuple(cypher_command_raw.split()) if cypher_command_raw else None,
        cypher_env=_parse_cypher_env(cypher_env_raw) if cypher_env_raw else None,
    )
