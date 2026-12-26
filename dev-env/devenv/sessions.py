"""The agent sessions that are open on this machine, as Claude Code lists them (plan 3.5, step 2)."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from devenv import tools
from devenv.config import Config, kept_environment
from devenv.text import quoted, shown

NOTE_LIMIT_S = 5  # `start`'s note is not worth more


@dataclass(frozen=True)
class Session:
    """Its title is left out: Claude Code makes it up from what was said in the session."""

    pid: int | None      # None: a background session whose process has ended for now
    project: str
    state: str
    since: float         # epoch seconds, 0 when not told
    own: bool = False    # the one that runs this command


def open_sessions(cfg: Config, environ: Mapping[str, str], limit_s: float) -> list[Session]:
    """All of them, or `tools.NoAnswer`."""
    if not cfg.claude:
        raise tools.NoAnswer("where Claude Code is installed is not known")
    # The caller's session id is passed to nothing, this program included.
    printed = tools.run([cfg.claude, "agents", "--json"], kept_environment(environ),
                        min(limit_s, cfg.command_limit_s))
    return read(printed, environ)


def read(printed: str, environ: Mapping[str, str]) -> list[Session]:
    try:
        entries = json.loads(printed)
        if type(entries) is not list or not all(_is_session(e) for e in entries):
            raise ValueError
    except ValueError:
        raise tools.NoAnswer("Claude Code's list of sessions is not in the known form") from None
    own = _own(entries, environ)
    return [Session(e.get("pid"), shown(e["cwd"], 200),
                    shown(e.get("status") or e.get("state") or "state not told", 40),
                    _seconds(e.get("startedAt")), e is own) for e in entries]


def _is_session(e: object) -> bool:
    return isinstance(e, dict) and isinstance(e.get("cwd"), str) and type(e.get("pid")) in (int, type(None))


def _seconds(value: object) -> float:
    return value / 1000 if type(value) in (int, float) else 0


def _own(entries: Sequence[dict], environ: Mapping[str, str]) -> dict | None:
    """By the id that Claude Code gives its commands, else the nearest one above this process. Only
    one: a session in which another one was started is not the caller's."""
    mine = environ.get("CLAUDE_CODE_SESSION_ID")
    for e in entries:
        if mine and e.get("sessionId") == mine:
            return e
    for pid in ancestors(os.getpid()):
        for e in entries:
            if e.get("pid") == pid:
                return e
    return None


def birth(pid: int) -> tuple[int, str]:
    """The process beyond its number, which another one can get later: with the time of its start."""
    try:
        return pid, Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except OSError:
        return pid, ""


def lives(who: tuple[int, str]) -> bool:
    """Whether this very process still runs. One that has ended keeps its number until its parent asks."""
    try:
        fields = Path(f"/proc/{who[0]}/stat").read_text().rsplit(")", 1)[1].split()
    except OSError:
        return False
    return fields[19] == who[1] and fields[0] not in "ZX"


def ancestors(pid: int) -> list[int]:
    """The nearest first."""
    found = []
    while True:
        try:
            pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
        except OSError:
            return found
        if pid < 1:
            return found
        found.append(pid)


def owner(pid: int, found: Sequence[Session]) -> Session | None:
    """The session that started the process, directly or not."""
    for above in (pid, *ancestors(pid)):
        for session in found:
            if session.pid == above:
                return session
    return None


def with_sessions(notes: list[dict], cfg: Config, environ: Mapping[str, str]) -> list[dict]:
    """`start`'s note on reconnecting, with the sessions that it is for. `sessions`: None when they
    cannot be read."""
    if not notes:
        return notes
    try:
        found = open_sessions(cfg, environ, NOTE_LIMIT_S)
    except tools.NoAnswer:
        return [note | {"sessions": None} for note in notes]
    told = ", ".join(f"{quoted(s.project)} ({quoted(s.state)}{', this session' if s.own else ''})" for s in found)
    listed = [{"project": s.project, "state": s.state, "own": s.own} for s in found]
    return [note | {"sessions": listed, "text": note["text"] + (f"; open now: {told}" if told else "")}
            for note in notes]
