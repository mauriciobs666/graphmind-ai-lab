"""What `dev-env` asks of ccg, and the rebuild of a graph (plan 3.6).

Which systems exist, whether their graphs can be read and which refresh runs are ccg's own answers.
A rebuild is launched only by `start --rebuild-ccg`.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from devenv import identity, launch, lock, units
from devenv.clock import Clock
from devenv.config import Config
from devenv.text import shown

LIMIT_S = 60
LAUNCH_S = 60              # for systemd-run to take a rebuild
EXIT_ALREADY_RUNNING = 75  # of ccg's refresh: another one holds the system's lock
USUAL_MINUTES = 36         # measured before this command existed; used until it has measured one
WHEN_BUSY = "on a busy machine it can take several hours (3 h 22 min measured once)"  # said beside every estimate
REPORTS_LIMIT = 8 << 20    # read of the log, from its end; one report has about 150 bytes for each part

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
    said = [shown(ln, 300) for ln in done.stderr.strip().splitlines()[-3:]]
    return found, "ccg cannot read it: " + "; ".join(
        [*reasons, *said] or [f"exit status {done.returncode}"])


# The rebuild

def service(system: str) -> str:
    """Its unit and its log are named like those of a service."""
    return f"ccg-rebuild-{system}"


def ever_rebuilt(cfg: Config) -> list[str]:
    """The systems of every rebuild that this checkout or `dev-env` began, without asking ccg: each one
    leaves its lock file, and each launch in a unit its time."""
    unit = cfg.unit(service(""))
    return sorted({p.name.removeprefix("refresh-").removesuffix(".lock")
                   for p in cfg.ccg_lock_file("").parent.glob("refresh-?*.lock")}
                  | {p.name.removeprefix(unit).removesuffix(".launched")
                     for p in Path(cfg.state_dir).glob(f"{unit}?*.launched")})


def _seconds(end: units.End) -> float | None:
    """How long a rebuild took that ran to its end; one that did not measures nothing."""
    ran = (end.result, end.code, end.status) == ("success", "exited", "0")
    return round(end.at - end.launched, 1) if ran and end.launched else None


def _marked(launched: float) -> str:
    """Closes the headline of a launch in the log, so that its report is found again."""
    return f", launch {launched:.3f}"


class _Reports:
    """What ccg's refresh printed about each launch. It exits 0 also when parts of the system, or all of
    them, could not be rebuilt: only its report says so."""

    def __init__(self, log: Path):
        try:
            with open(log, "rb") as f:
                f.seek(max(0, f.seek(0, os.SEEK_END) - REPORTS_LIMIT))
                text = f.read().decode(errors="replace")
        except OSError:
            text = ""
        self.sections = re.split(r"(?m)^=== \S+ dev-env: ", text)[1:]

    def of(self, end: units.End) -> tuple[dict | None, list[str]]:
        """({"rebuilt": n, "all": m}, a line for each of the first parts that were not), or (None, [])."""
        for section in self.sections:
            head, _, text = section.partition("\n")
            if head.endswith(_marked(end.launched or 0)):
                for line in reversed(text.splitlines()):
                    try:
                        found = json.loads(line) if line.startswith("{") else {}
                        states = [u["status"] for u in found["units"]]
                        told = [ln for ln in found["report"] if ln.startswith(("stale-kept ", "not-mapped "))]
                    except (ValueError, LookupError, TypeError, AttributeError):
                        continue
                    return ({"rebuilt": states.count("fresh"), "all": len(states)}, [shown(ln, 300) for ln in told[:5]])
        return None, []


def _missing(parts: dict | None) -> str | None:
    """What a rebuild that ran to its end did not do, or None when it did everything."""
    if parts is None:
        return "there is no report of it in the log, so it cannot be told what was rebuilt"
    done, whole = parts["rebuilt"], parts["all"]
    if not whole:
        return "there was nothing to rebuild"
    if not done:
        return f"none of its {whole} parts was rebuilt"
    return f"{whole - done} of its {whole} parts were not rebuilt" if done < whole else None


def minutes(cfg: Config, system: str) -> int:
    """How long the last whole rebuild took, for the owner to expect."""
    name = service(system)
    reports = None
    for end in reversed(units.read_ends(cfg.ends_file(cfg.unit(name)))):
        seconds = _seconds(end)
        if seconds is not None:
            reports = reports or _Reports(cfg.log_file(name))
            if not _missing(reports.of(end)[0]):
                return max(1, round(seconds / 60))
    return USUAL_MINUTES


def _launched_at(cfg: Config, unit: str) -> float | None:
    try:
        return float(cfg.launched_file(unit).read_text())
    except (OSError, ValueError):
        return None


def rebuild_state(cfg: Config, environ: Mapping[str, str], system: str) -> dict:
    """`status`'s entry. `state`: never, running, finished, incomplete (it ran to its end and did not
    rebuild everything), failed, stopped (before its end), interrupted (no record of its end), not run
    (another one was running), unknown; `at`: when it began or ended."""
    name, env = service(system), launch.kept_environment(environ)
    unit, log = cfg.unit(name), cfg.log_file(name)
    entry = {"system": system, "state": "never", "at": None, "seconds": None, "parts": None, "reason": None,
             "unit": None, "log": str(log) if log.exists() else None, "logTail": []}
    # In this order: a launch that is under way is seen by its lock, and afterwards by its unit.
    launched, starting = _launched_at(cfg, unit), lock.holder(cfg.lock_file)
    state = units.state(cfg, env, unit)
    if state is units.SILENT:
        return entry | {"state": "unknown", "reason": "systemd does not answer"}
    if state.alive:
        return entry | {"state": "running", "unit": unit, "at": state.since or None}
    if lock.is_held(cfg.ccg_lock_file(system)):
        return entry | {"state": "running", "log": None,
                        "reason": "started outside dev-env, by an agent session or by hand"}
    ends = units.read_ends(cfg.ends_file(unit))
    if launched and not any(e.launched == launched for e in ends):
        if (starting or {}).get("command") == "start" and time.time() - launched < LAUNCH_S:
            return entry | {"state": "running", "reason": "it is just being launched"}
        return entry | {"state": "interrupted", "at": launched, "reason":
                        "there is no record of its end, as after a restart of the machine"}
    if not ends:
        return entry
    end = ends[-1]
    entry["at"] = end.at
    if _seconds(end) is not None:
        parts, told = _Reports(log).of(end)
        entry |= {"seconds": _seconds(end), "parts": parts}
        missing = _missing(parts)
        return entry | ({"state": "incomplete", "reason": missing, "logTail": told} if missing
                        else {"state": "finished"})
    if (end.code, end.status) == ("exited", str(EXIT_ALREADY_RUNNING)):
        return entry | {"state": "not run", "reason": "another rebuild was running"}
    if end.result == "success":
        return entry | {"state": "stopped", "reason": "it was ended before it had finished"}
    return entry | {"state": "failed", "reason": f"it ended{end.how}", "logTail": launch.last_lines(log)}


def _no_toolchain(cfg: Config, environ: Mapping[str, str], clock: Clock) -> str | None:
    """Why a rebuild could do nothing: its sandboxes run in an image that is built here, never fetched."""
    what = launch.ccg_toolchain(cfg, environ)
    try:
        named = launch.as_child(what, clock.left(LIMIT_S), log=False)
        image = named.stdout.strip()
        if named.returncode or not image:
            said = named.stderr.strip().splitlines() or [f"exit status {named.returncode}"]
            return f"it cannot be told which image it needs: {shown(said[-1])}"
        if identity.has_image(cfg, launch.kept_environment(environ), clock.left(), image):
            return None
    except (OSError, launch.TooSlow, identity.DockerError) as exc:
        return f"it cannot be told whether the image it needs is there: {shown(exc)}"
    return f"its image {shown(image)} is not on this machine; build it with: {what.argv[0]}"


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
    if missing := _no_toolchain(cfg, environ, clock):
        return entry | {"reason": missing}
    launch.open_log(what.log, f"start launches the rebuild of {system.name}{_marked(what.launched)}")
    # Before it runs: a machine that goes down writes no record of the end.
    mark = cfg.launched_file(what.unit)
    mark.write_text(f"{what.launched:.3f}\n")
    try:
        asked = launch.in_unit(cfg, what, clock.left(LAUNCH_S))
    except launch.TooSlow as exc:
        return entry | {"reason": str(exc)}
    if asked.returncode:
        mark.unlink(missing_ok=True)
        said = asked.stderr.strip().splitlines() or [f"exit status {asked.returncode}"]
        return entry | {"reason": f"systemd-run refused it: {shown(said[-1])}"}
    return entry | launched | {"outcome": LAUNCHED}
