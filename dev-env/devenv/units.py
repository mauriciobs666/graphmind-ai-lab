"""systemd user units: their state, and the record of how each one ended."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from devenv.config import DEFAULT_PATH, Config

RECORD_END = Path(__file__).resolve().parents[1] / "libexec/record-end"


@dataclass(frozen=True)
class State:
    load: str            # loaded | not-found
    active: str          # active | activating | deactivating | inactive | failed
    sub: str             # auto-restart: waiting for the next attempt
    main_pid: int
    invocation: str      # of the current run; the same id is in its record

    @property
    def coming_up(self) -> bool:
        """Running, starting or waiting for its automatic restart: nothing is launched beside it."""
        return self.active in ("active", "activating", "reloading")

    @property
    def ending(self) -> bool:
        return self.active == "deactivating"

    @property
    def alive(self) -> bool:
        return self.coming_up or self.ending


GONE = State("not-found", "inactive", "dead", 0, "")


def manager_environment(env: Mapping[str, str]) -> dict[str, str]:
    """What systemctl and systemd-run need to reach the user manager, and nothing else."""
    return {"PATH": DEFAULT_PATH,
            "XDG_RUNTIME_DIR": env.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"}


def _systemctl(cfg: Config, env: Mapping[str, str], *args: str) -> str | None:
    """Its output, or None when no user manager answers."""
    try:
        p = subprocess.run([cfg.systemctl, "--user", *args], env=manager_environment(env),
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return p.stdout if p.returncode == 0 else None


def manager_answers(cfg: Config, env: Mapping[str, str]) -> bool:
    return bool(_systemctl(cfg, env, "show", "--property=Version"))


def state(cfg: Config, env: Mapping[str, str], unit: str) -> State:
    out = _systemctl(cfg, env, "show", f"{unit}.service", "--property=LoadState,ActiveState,SubState,"
                     "MainPID,InvocationID")
    if out is None:
        return GONE
    got = dict(ln.split("=", 1) for ln in out.splitlines() if "=" in ln)
    return State(got.get("LoadState", ""), got.get("ActiveState", ""), got.get("SubState", ""),
                 int(got.get("MainPID") or 0), got.get("InvocationID", ""))


@dataclass(frozen=True)
class End:
    """One line of `Config.ends_file(unit)`, written by libexec/record-end."""

    at: float            # epoch seconds
    invocation: str      # systemd's id of the run that ended
    result: str          # success: a clean end; timeout: ended by force; exit-code, signal, ...
    code: str            # exited | killed | dumped, or empty when nothing ran
    status: str          # the exit status, or the signal's name


def read_ends(path: Path) -> list[End]:
    """Oldest first. A line that is not a complete record is left out."""
    try:
        lines = path.read_text(errors="replace").splitlines()
    except FileNotFoundError:
        return []
    ends = []
    for line in lines:
        try:
            ends.append(End(**json.loads(line)))
        except (ValueError, TypeError):
            continue
    return ends
