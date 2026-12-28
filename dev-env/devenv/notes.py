"""What `start` and `status` say beside the services (plan 3.1). A note is {"kind", "text", ...}."""

from __future__ import annotations

import ipaddress
import json
import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from urllib.parse import urlsplit

from devenv import ccg, identity, launch, probe
from devenv.config import AGENTS, BY_NAME, Config
from devenv.text import quoted, shown

REBUILD_NEEDS_MB = 3584  # 3.5 GB: the rebuild 2.2, its store 0.4, its sandboxes 0.8
RECONNECT = "/mcp reconnect falkor-chat-agent-team"


def graphs(cfg: Config, found: Mapping[str, str] | None) -> list[dict]:
    """One for each ccg system whose graph can be read."""
    notes = []
    for system, graph in (found or {}).items():
        if graph == "present":
            text = f"ccg's graph of {system} is present"
        elif graph == "empty":
            text = (f"ccg's graph of {system} is empty; `dev-env start --rebuild-ccg {system}` rebuilds it, "
                    f"which takes about {ccg.minutes(cfg, system)} minutes; {ccg.WHEN_BUSY}")
        else:
            continue
        notes.append({"kind": "ccg-graph", "system": system, "graph": graph,
                      "minutes": ccg.minutes(cfg, system), "text": text})
    return notes


def no_drain(results: Iterable) -> list[dict]:
    return [{"kind": "no-drain", "service": r.name, "text":
             f"{BY_NAME[r.name].title}: a stop cannot make it refuse new work or see what is unfinished, "
             f"because {r.cannot_drain}"} for r in results if r.cannot_drain]


def not_yet(results: Iterable) -> list[dict]:
    """After a `start` that ran out of time: what comes up by itself, and what nothing starts later."""
    results = list(results)
    later, again = ([r.name for r in results if r.next == what] for what in ("later", "again"))
    notes = []
    if later:
        notes.append({"kind": "still-starting", "services": later, "text":
                      f"{_titles(later)}: still on the way; `dev-env status` shows when that is done"})
    if again:
        notes.append({"kind": "start-again", "services": again, "command": "dev-env start", "text":
                      f"{_titles(again)}: nothing starts what is missing by itself; run `dev-env start` again, which "
                      "waits for what is still on the way"})
    return notes


def _titles(names: list[str]) -> str:
    *most, last = (BY_NAME[n].title for n in names)
    return f"{', '.join(most)} and {last}" if most else last


def reconnect(results: Iterable) -> list[dict]:
    """Whoever launched the server: an open session can have given up on it before."""
    if not any(r.name == AGENTS and r.ready for r in results):
        return []
    return [{"kind": "reconnect", "command": RECONNECT, "text":
             f"in an agent session that is already open and lacks the falkor-chat-agent-team tools, type "
             f"{RECONNECT}"}]


def memory(cfg: Config) -> dict | None:
    try:
        kb = int(re.search(r"^MemAvailable:\s+(\d+) kB", Path(cfg.meminfo).read_text(), re.MULTILINE)[1])
    except (OSError, TypeError):
        return None
    return {"kind": "memory", "availableMb": kb // 1024, "text": f"{kb / 1024 ** 2:.1f} GB of memory available"}


def little_memory(cfg: Config) -> dict | None:
    """The warning before a rebuild; it goes on all the same."""
    found = memory(cfg)
    if not found or found["availableMb"] >= REBUILD_NEEDS_MB:
        return None
    return {"kind": "rebuild-memory", "availableMb": found["availableMb"], "text":
            f"only {found['text']}, and a ccg rebuild can need {REBUILD_NEEDS_MB / 1024:.1f} GB: close what you "
            "do not need"}


def running_sandboxes(containers: Iterable[identity.Container]) -> list[identity.Container]:
    return [c for c in containers if c.running and "ccg.sandbox" in c.labels]  # cpg/sandbox/offline-run.sh


def sandboxes(cfg: Config, environ: Mapping[str, str], limit_s: float) -> list[dict]:
    """Asked when no rebuild runs. Docker goes on with a container whose `docker run` was ended by force."""
    try:
        found = identity.containers(cfg, launch.kept_environment(environ), limit_s)
    except identity.DockerError:
        return []  # the databases say so
    names = [shown(c.name, 100) for c in running_sandboxes(found)]
    if not names:
        return []
    return [{"kind": "ccg-sandbox", "containers": names, "text":
             f"ccg's sandbox {', '.join(map(quoted, names))} runs, and no rebuild of dev-env does: it was "
             "left by one that was ended by force, or belongs to another build. It ends by itself and can use "
             "up to 4 GB until then"}]


# The local model server. Of the configuration files only the address is ever shown: they hold keys.

def model_server(cfg: Config, environ: Mapping[str, str]) -> dict:
    address = model_address(cfg, environ)
    note = {"kind": "model-server", "address": None, "answers": None, "text":
            "the model server for knowledge-base search was not asked: its address is not a local one, or is "
            "not in the configuration files"}
    if not address:
        return note
    where = f"{address[0]}:{address[1]}"
    if probe.speaks_http(*address, "/v1/models", timeout_s=3):
        return note | {"address": where, "answers": True, "text": f"the local model server answers at {where}"}
    return note | {"address": where, "answers": False, "text":
                   f"the local model server at {where} does not answer: knowledge-base search will not work"}


def model_files(cfg: Config, env: Mapping[str, str]) -> tuple[Path, Path]:
    """The providers' file and the overlay that a server started with this environment reads: the
    rules of falkor-chat/scripts/shlib/opencode_config.sh and model_overlay.sh."""
    home = Path(env.get("HOME") or os.path.expanduser("~"))
    opencode = env.get("FALKORCHAT_OPENCODE_CONFIG")
    if not opencode:
        local = home / ".config/opencode/opencode.local.json"
        opencode = local if local.is_file() else local.with_name("opencode.json")
    overlay = env.get("FALKORCHAT_MODEL_CONFIG")
    if not overlay:
        mine = home / ".config/graphmind-ai-lab/models.json"
        overlay = mine if os.path.lexists(mine) else f"{cfg.repo}/falkor-chat/config/models.json"
    return Path(opencode), Path(overlay)


def model_address(cfg: Config, environ: Mapping[str, str]) -> tuple[str, int] | None:
    """Host and port of the provider of the embedding model, which knowledge-base search needs. None
    unless it is written out in the files and lies on this machine or a private network: another one
    may be a paid service."""
    files = model_files(cfg, launch.server(cfg, AGENTS, environ).env)
    try:
        opencode, overlay = (json.loads(p.read_text()) for p in files)
        model = overlay["defaults"]["embedding"]
        if "/" not in model:
            model = overlay["roles"][model]["models"][0]
        provider = model.split("/")[0]
        url = (overlay.get("providers", {}).get(provider, {}).get("baseURL")
               or opencode["provider"][provider]["options"]["baseURL"])
        parts = urlsplit(url)
        if parts.scheme != "http" or not _is_local(parts.hostname):
            return None
        return parts.hostname, parts.port or 80
    except (OSError, ValueError, LookupError, TypeError, AttributeError):
        return None


def _is_local(host: str | None) -> bool:
    if host == "localhost":
        return True
    try:
        address = ipaddress.ip_address(host or "")
    except ValueError:
        return False
    return address.is_loopback or address.is_private
