"""A server of ours that runs outside its unit brought its settings from the shell that started it."""

from __future__ import annotations

import re
from collections.abc import Mapping

from devenv import launch, notes
from devenv.config import DASHBOARD, Config
from devenv.identity import Process

# What decides which code a server loads, whom it talks to and how it works.
_TELLING = re.compile(
    r"(?i:(https?|all|no|ftp)_proxy)|SSL_\w+|\w*_CA_BUNDLE|LD_\w+|PYTHON\w+|BASH_ENV|ENV|WEB_CONCURRENCY"
    r"|(FALKORCHAT|FALKORDB|UVICORN|DASHBOARD|COORDGRAPH|CCG|DOCKER|OPENAI|ANTHROPIC)_\w+")
# The start scripts export these whoever calls them, so nobody can tell whose value it is.
SET_BY_SCRIPTS = frozenset({
    "FALKORCHAT_WS_ID", "FALKORCHAT_USER_ID", "FALKORCHAT_EMBEDDING_DIM", "FALKORCHAT_ENABLE_AGENT",
    "FALKORCHAT_AGENT_ID", "FALKORCHAT_WORKFLOW_ENABLED", "FALKORCHAT_TRIGGER_DEF_KEY",
    "FALKORCHAT_TRIGGER_DEF_VERSION", "FALKORCHAT_WORKFLOW_SWEEP_INTERVAL_S", "FALKORCHAT_DRAIN_FILE",
    "FALKORDB_HOST", "FALKORDB_PORT"})
MODEL_FILES = frozenset({"FALKORCHAT_OPENCODE_CONFIG", "FALKORCHAT_MODEL_CONFIG"})


def settings(cfg: Config, service: str, environ: Mapping[str, str], p: Process) -> list[str]:
    """The names, never a value, of the settings that a launch by `dev-env` would not have given it."""
    ours = dict(launch.server(cfg, service, environ).env)
    if service != DASHBOARD:
        ours |= zip(("FALKORCHAT_OPENCODE_CONFIG", "FALKORCHAT_MODEL_CONFIG"), map(str, notes.model_files(cfg, ours)))
    return sorted(name for name, value in p.environ.items()
                  if _TELLING.fullmatch(name) and name not in SET_BY_SCRIPTS and ours.get(name) != value)


def note(cfg: Config, service: str, environ: Mapping[str, str], p: Process) -> list[str]:
    names = settings(cfg, service, environ, p)
    return [f"started outside dev-env, with settings of its own: {', '.join(names)}"] if names else []
