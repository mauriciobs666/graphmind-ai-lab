"""Which previews exist and when each was last used (C-1001 P3 B4): the client-side lifecycle record.

``docs/plans/connected-code-graph-p3.md`` §3.2 (Lifecycle). The engine role cannot write, so the *client* that creates or reads a preview records it here, in one JSON
state file under the work root (``<work>/previews/state.json``, mode 0600), and enforces the cap: past ``cap`` previews of a system the one **least recently used**
(creation counts as a use) is retired. ``EXPIRE`` on the overlay key is set once at creation (``ccg.store.loader.load_overlay``) and never renewed, so an entry whose
expiry has passed is retired too: the state is a record, the store holds the truth, and a key the store no longer has is dropped at the next create.

The module holds no connection and deletes nothing itself. :meth:`Previews.register` returns the ids to retire and leaves them recorded; the caller deletes the key and the
bundle area (:func:`area`) and then calls :meth:`Previews.forget`, so a deletion that failed is retried at the next create instead of being lost.

State shape: ``{"<system>": {"<overlay id>": {"createdAt", "lastUsed", "expiresAt"}}}``, epoch seconds. Writes are atomic (``os.replace``) under an ``flock``, so the CLI
and the MCP server can share one work root. An unreadable or malformed file is treated as empty (the record is advisory: the store's ``EXPIRE`` still bounds every key).
"""
from __future__ import annotations

import fcntl
import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from ccg import sysname

DEFAULT_CAP = 2
STATE_NAME = "state.json"


BASE_SUFFIX = "-base"


def base_id(ov_id: str) -> str:
    """The id of the companion graph that holds a preview's *base* side (``ccg_<s>__ov_<id>-base``, ``docs/plans/connected-code-graph-p3.md`` §3.2 "With preview"): a change ask
    reads deleted symbols and old-side callers there, since the engine reads only graph keys. It is created, retired and expires with ``ov_id``."""
    sysname.overlay_key("x", ov_id)
    return ov_id + BASE_SUFFIX


def previews_dir(work_root: Path) -> Path:
    """``<work>/previews``, created 0700: the scratch areas and the state file live here (``ccg.overlay`` writes its areas into the same directory)."""
    d = Path(work_root) / "previews"
    os.makedirs(d, mode=0o700, exist_ok=True)
    return d


def area(work_root: Path, ov_id: str) -> Path:
    """The preview's bundle area root (``<work>/previews/<id>``); ``ov_id`` is checked as an overlay id first, so it can never be a path."""
    sysname.overlay_key("x", ov_id)
    return previews_dir(work_root) / ov_id


def remove_area(work_root: Path, ov_id: str) -> None:
    shutil.rmtree(area(work_root, ov_id), ignore_errors=True)


class Previews:
    """The record of one work root. ``clock`` is injectable (epoch seconds)."""

    def __init__(self, work_root: str | Path, *, cap: int = DEFAULT_CAP):
        if type(cap) is not int or cap < 1:
            raise ValueError("the preview cap is a positive integer")
        self.work_root, self.cap = Path(work_root), cap

    @property
    def path(self) -> Path:
        return previews_dir(self.work_root) / STATE_NAME

    @contextmanager
    def _locked(self) -> Iterator[dict]:
        lock = os.open(previews_dir(self.work_root) / (STATE_NAME + ".lock"), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                state = json.loads(self.path.read_text())
                if not isinstance(state, dict):
                    state = {}
            except (OSError, ValueError):
                state = {}
            yield state
            tmp = self.path.with_name(STATE_NAME + ".tmp")
            fd = os.open(tmp, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as f:
                json.dump(state, f, sort_keys=True)
            os.replace(tmp, self.path)
        finally:
            os.close(lock)

    @staticmethod
    def _entries(state: dict, system: str) -> dict:
        entries = state.setdefault(system, {})
        if not isinstance(entries, dict):
            entries = state[system] = {}
        return entries

    def ids(self, system: str) -> list[str]:
        """The recorded ids of ``system``, least recently used first."""
        with self._locked() as state:
            entries = self._entries(state, system)
            return sorted(entries, key=lambda i: (entries[i].get("lastUsed", 0), i))

    def register(self, system: str, ov_id: str, *, now: float, ttl_s: int) -> list[str]:
        """Record ``ov_id`` as created and just used (a rebuild of the same id renews all three times) and return the ids to retire: every other entry whose expiry passed,
        then the least recently used ones beyond :attr:`cap`. ``ov_id`` itself is never returned."""
        sysname.overlay_key(system, ov_id)
        with self._locked() as state:
            entries = self._entries(state, system)
            entries[ov_id] = {"createdAt": now, "lastUsed": now, "expiresAt": now + ttl_s}
            others = [i for i in entries if i != ov_id]
            victims = [i for i in others if entries[i].get("expiresAt", 0) <= now]
            live = sorted((i for i in others if i not in victims), key=lambda i: (entries[i].get("lastUsed", 0), i))
            victims += live[:max(0, len(live) + 1 - self.cap)]
            return sorted(victims, key=lambda i: (entries[i].get("lastUsed", 0), i))

    def touch(self, system: str, ov_id: str, *, now: float) -> bool:
        """Record a use of ``ov_id``; ``False`` (and no entry made) when it is not recorded."""
        sysname.overlay_key(system, ov_id)
        with self._locked() as state:
            entry = self._entries(state, system).get(ov_id)
            if entry is None:
                return False
            entry["lastUsed"] = now
            return True

    def forget(self, system: str, ov_id: str) -> None:
        with self._locked() as state:
            self._entries(state, system).pop(ov_id, None)
