"""What `dev-env` asks of ccg, and the rebuild of a graph (plan 3.6).

Which systems exist, whether their graphs can be read and which refresh runs are ccg's own answers.
A rebuild is launched only by `start --rebuild-ccg`.
"""

from __future__ import annotations

import re
import subprocess
import time
from collections.abc import Mapping
from dataclasses import dataclass

from devenv import launch, lock, units
from devenv.clock import Clock
from devenv.config import Config
from devenv.text import shown

LIMIT_S = 60
EXIT_ALREADY_RUNNING = 75  # of ccg's refresh: another one holds the system's lock
USUAL_MINUTES = 36         # measured before this command existed; used until it has measured one

LAUNCHED = "launched now"
ALREADY = "already running"


@dataclass(frozen=True)
class System:
    name: str
    manifest: str
    root: str


class LookupFailed(RuntimeError):
    """ccg could not say which systems it serves. It never means that there are none."""


def systems(cfg: Config, environ: Mapping[str, str]) -> list[System]:
    try:
        done = launch.as_child(launch.ccg_systems(cfg, environ), LIMIT_S, log=False)
    except OSError as exc:
        raise LookupFailed(f"ccg's list of systems: {exc.strerror}: {exc.filename}") from None
    except launch.TooSlow as exc:
        raise LookupFailed(f"ccg's list of systems: {exc}") from None
    found = re.findall(r"^system=([^\t\n]+)\tmanifest=([^\t\n]+)\troot=([^\t\n]+)", done.stdout, re.MULTILINE)
    if done.returncode or not found:
        said = (done.stderr.strip().splitlines() or [f"exit status {done.returncode}"])[-1]
        raise LookupFailed(f"ccg's list of systems: {shown(said)}")
    return [System(*f) for f in found]


def graphs(done: subprocess.CompletedProcess) -> tuple[dict[str, str], str | None]:
    """From the output of `ccg.store.ready` or `libexec/ccg-graphs`: the graph of each system
    (present, empty or unknown), and why ccg cannot read its store, or None."""
    lines = re.findall(r"^system=(\S+) graph=(\w+)(?: reason=(\S+))?$", done.stdout, re.MULTILINE)
    found = {system: graph for system, graph, _ in lines}
    if not done.returncode:
        return found, None
    reasons = [f"{system}: {reason}" for system, _, reason in lines if reason]
    said = [ln[:300] for ln in done.stderr.strip().splitlines()[-3:]]
    return found, "ccg cannot read it: " + "; ".join(
        [*reasons, *said] or [f"exit status {done.returncode}"])


# The rebuild

def service(system: str) -> str:
    """Its unit and its log are named like those of a service."""
    return f"ccg-rebuild-{system}"


def _seconds(end: units.End) -> float | None:
    """How long a rebuild took that finished; one that did not measures nothing."""
    finished = (end.result, end.code, end.status) == ("success", "exited", "0")
    return round(end.at - end.launched, 1) if finished and end.launched else None


def minutes(cfg: Config, system: str) -> int:
    """How long the last finished rebuild took, for the owner to expect."""
    ends = units.read_ends(cfg.ends_file(cfg.unit(service(system))))
    known = [s for s in map(_seconds, ends) if s is not None]
    return max(1, round(known[-1] / 60)) if known else USUAL_MINUTES


def rebuild_state(cfg: Config, environ: Mapping[str, str], system: str) -> dict:
    """`status`'s entry. `state`: never, running, finished, failed, stopped (before its end) or
    not run (another one was running), unknown; `at`: when it began or ended."""
    name, env = service(system), launch.kept_environment(environ)
    unit, log = cfg.unit(name), cfg.log_file(name)
    entry = {"system": system, "state": "never", "at": None, "seconds": None, "reason": None, "unit": None,
             "log": str(log) if log.exists() else None, "logTail": []}
    state = units.state(cfg, env, unit)
    if state is units.SILENT:
        return entry | {"state": "unknown", "reason": "systemd does not answer"}
    if state.alive:
        return entry | {"state": "running", "unit": unit, "at": state.since or None}
    if lock.is_held(cfg.ccg_lock_file(system)):
        return entry | {"state": "running", "log": None,
                        "reason": "started outside dev-env, by an agent session or by hand"}
    ends = units.read_ends(cfg.ends_file(unit))
    if not ends:
        return entry
    end = ends[-1]
    entry["at"] = end.at
    if _seconds(end) is not None:
        return entry | {"state": "finished", "seconds": _seconds(end)}
    if (end.code, end.status) == ("exited", str(EXIT_ALREADY_RUNNING)):
        return entry | {"state": "not run", "reason": "another rebuild was running"}
    if end.result == "success":
        return entry | {"state": "stopped", "reason": "it was ended before it had finished"}
    return entry | {"state": "failed", "reason": f"it ended{end.how}", "logTail": launch.last_lines(log)}


def rebuild(cfg: Config, environ: Mapping[str, str], system: System, clock: Clock) -> dict:
    """Launches the refresh in its own unit and returns; `start`'s `rebuild` entry."""
    what = launch.ccg_rebuild(cfg, environ, system.name, system.manifest, system.root, time.time())
    entry = {"system": system.name, "outcome": None, "reason": None, "unit": None, "log": None,
             "minutes": minutes(cfg, system.name)}
    launched = {"unit": what.unit, "log": str(what.log)}
    env = launch.kept_environment(environ)
    state = units.state(cfg, env, what.unit, clock.left())
    if state.alive:
        return entry | launched | {"outcome": ALREADY}
    if lock.is_held(cfg.ccg_lock_file(system.name)):
        return entry | {"outcome": ALREADY, "reason": "started outside dev-env"}
    if not units.has_manager(env) or state is units.SILENT:
        return entry | {"reason": "no user manager answers, and a rebuild runs only in its own unit"}
    if clock.left() < 1:
        return entry | {"reason": "no time left"}
    launch.open_log(what.log, f"start launches the rebuild of {system.name}")
    try:
        asked = launch.in_unit(cfg, what, clock.left(60))
    except launch.TooSlow as exc:
        return entry | {"reason": str(exc)}
    if asked.returncode:
        said = asked.stderr.strip().splitlines() or [f"exit status {asked.returncode}"]
        return entry | {"reason": f"systemd-run refused it: {shown(said[-1])}"}
    return entry | launched | {"outcome": LAUNCHED}
