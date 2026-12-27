"""systemd user units: their state, and the record of how each one ended."""

from __future__ import annotations

import json
import math
import os
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from devenv.config import DEFAULT_PATH, Config
from devenv.text import quoted, shown

RECORD_END = Path(__file__).resolve().parents[1] / "libexec/record-end"


@dataclass(frozen=True)
class State:
    load: str            # loaded | not-found
    active: str          # active | activating | deactivating | inactive | failed
    sub: str             # auto-restart: waiting for the next attempt
    main_pid: int
    invocation: str      # of the current run; the same id is in its record
    since: float = 0     # epoch seconds, when the current run became active
    folder: str = ""     # its working directory: which checkout launched it

    @property
    def coming_up(self) -> bool:
        """Running, starting or waiting for its automatic restart: nothing is launched beside it."""
        return self.active in ("active", "activating", "reloading")

    @property
    def restarting(self) -> bool:
        """Between two attempts after a failure."""
        return self.active == "activating" and self.sub.startswith("auto-restart")

    @property
    def ending(self) -> bool:
        return self.active == "deactivating"

    @property
    def alive(self) -> bool:
        return self.coming_up or self.ending


GONE = State("not-found", "inactive", "dead", 0, "")
SILENT = State("", "", "", 0, "")   # systemd did not answer: nothing is known, least of all an end


def manager_environment(env: Mapping[str, str]) -> dict[str, str]:
    """What systemctl and systemd-run need to reach the user manager, and nothing else."""
    return {"PATH": DEFAULT_PATH,
            "XDG_RUNTIME_DIR": env.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"}


def has_manager(env: Mapping[str, str]) -> bool:
    """Whether there is a user manager at all. One that is there may still not answer."""
    return os.path.lexists(os.path.join(manager_environment(env)["XDG_RUNTIME_DIR"], "systemd/private"))


def _systemctl(cfg: Config, env: Mapping[str, str], limit_s: float, *args: str) -> str | None:
    """Its output, or None when the user manager does not answer."""
    try:
        p = subprocess.run([cfg.systemctl, "--user", *args], env=manager_environment(env),
                           stdin=subprocess.DEVNULL, capture_output=True, text=True,
                           timeout=min(limit_s, cfg.systemctl_limit_s))
    except (OSError, subprocess.TimeoutExpired):
        return None
    return p.stdout if p.returncode == 0 else None


def state(cfg: Config, env: Mapping[str, str], unit: str, limit_s: float = math.inf) -> State:
    if not has_manager(env):
        return GONE
    out = _systemctl(cfg, env, limit_s, "show", f"{unit}.service", "--timestamp=unix", "--property=LoadState,"
                     "ActiveState,SubState,MainPID,InvocationID,ActiveEnterTimestamp,WorkingDirectory")
    if out is None:
        return SILENT
    got = dict(ln.split("=", 1) for ln in out.splitlines() if "=" in ln)
    return State(got.get("LoadState", ""), got.get("ActiveState", ""), got.get("SubState", ""),
                 int(got.get("MainPID") or 0), got.get("InvocationID", ""),
                 float(got.get("ActiveEnterTimestamp", "").lstrip("@") or 0), got.get("WorkingDirectory", ""))


def elsewhere(cfg: Config, seen: State) -> str:
    """Why a unit with one of our names is not this checkout's, or "". Worktrees share the names of the
    units, and one can lie inside this checkout, so the folder has to be one that a launch from here uses."""
    folders = [os.path.realpath(os.path.join(cfg.repo, name)) for name in ("falkor-chat", "dashboard", "cpg")]
    if not seen.alive or not seen.folder or os.path.realpath(seen.folder) in folders:
        return ""
    return f"it runs from another checkout of this repository, {quoted(seen.folder, 300)}, and "


def unit_of(pid: int) -> str:
    """The service unit whose control group the process is in, by the kernel; "" for none."""
    try:
        group = Path(f"/proc/{pid}/cgroup").read_text().strip().rsplit("/", 1)[-1]
    except OSError:
        return ""
    return group.removesuffix(".service") if group.endswith(".service") else ""


def holds(seen: State, unit: str, pid: int) -> bool:
    """Whether the process belongs to the unit (plan 3.3). That the unit is alive proves nothing: it can
    wait for its restart while a server started by hand has the port."""
    return seen.alive and pid > 0 and (seen.main_pid == pid or unit_of(pid) == unit)


@dataclass(frozen=True)
class End:
    """One line of `Config.ends_file(unit)`, written by libexec/record-end."""

    at: float            # epoch seconds
    invocation: str      # systemd's id of the run that ended
    result: str          # success: a clean end; timeout: ended by force; exit-code, signal, ...
    code: str            # exited | killed | dumped, or empty when nothing ran
    status: str          # the exit status, or the signal's name
    launched: float | None = None  # when it was launched; only a ccg rebuild records it

    @property
    def how(self) -> str:
        """To follow "it ended"."""
        if self.result == "oom-kill":  # also when it was a child, and `code` reads like a normal stop
            return ": out of memory"
        return {"exited": f" with exit status {self.status}", "killed": f" by signal {self.status}",
                "dumped": f" by signal {self.status}"}.get(self.code, f" ({self.result})")


def read_ends(path: Path) -> list[End]:
    """Oldest first. A line that is not a complete and sound record is left out."""
    try:
        lines = path.read_text(errors="replace").splitlines()
    except FileNotFoundError:
        return []
    ends = []
    for line in lines:
        try:
            found = json.loads(line)
            words = [found[k] for k in ("invocation", "result", "code", "status")]
            at, launched = found["at"], found.get("launched")
        except (ValueError, TypeError, KeyError, AttributeError):
            continue
        if _is_time(at) and (launched is None or _is_time(launched)) \
                and all(isinstance(w, str) and len(w) <= 200 for w in words):
            ends.append(End(at, *map(shown, words), launched))
    return ends


def _is_time(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)
