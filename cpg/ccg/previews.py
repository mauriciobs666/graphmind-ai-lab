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
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

from ccg import sysname

DEFAULT_CAP = 2
STATE_NAME = "state.json"
BUILDING, READY = "building", "ready"
#: a ``building`` entry whose process is gone is orphaned at once; one whose process still runs is given this long (seconds) before it is
BUILD_GRACE_S = 3600
#: a ``tmp*`` scratch directory of a build older than this (seconds) belongs to a build that died
SCRATCH_GRACE_S = 3600


class PreviewBusy(RuntimeError):
    """The cap cannot be held: every recorded preview is being built right now (or this very id is). Nothing was recorded."""


@dataclass(frozen=True)
class Begin:
    """``current``: the id is recorded ready and unexpired (reuse it, build nothing); ``victims``: ids to retire before anything is loaded; ``changed``: the ready entry's changed units; ``replaced``: the id was recorded ready in the other change form (range vs patch), so its two graphs and area are to be removed and it is built again."""
    current: bool
    victims: list[str]
    changed: list[str]
    replaced: bool = False


def pid_alive(pid: object) -> bool:
    if type(pid) is not int or pid < 1:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:                                         # EPERM: it exists
        return True
    return True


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

    def begin(self, system: str, ov_id: str, *, now: float, ttl_s: int, pid: int | None = None, alive: Callable[[object], bool] = pid_alive, patch_sha: str | None = None) -> Begin:
        """Record ``ov_id`` as ``building`` BEFORE anything of it is written to the store, and choose the previews to retire so that the cap holds with it counted
        (``docs/plans/connected-code-graph-p3.md`` §3.2; the cap counts previews, each of which holds a head key and a base key). One lock covers the decision, so two
        creators never both see room. Victims: every other entry past its expiry, a ``building`` one whose process is gone (or older than :data:`BUILD_GRACE_S`: a crashed
        build), then least recently used *ready* ones; a build in progress is never evicted, so when only builds in progress remain :class:`PreviewBusy` is raised and
        nothing is recorded. An id already recorded ready and unexpired is ``current``: it is touched and returned, to be reused as it is. The same id being built by a live
        process is :class:`PreviewBusy`. ``patch_sha`` is the form the caller builds in (``None``: a range); an unexpired ready entry of the other form is ``replaced``, not ``current``."""
        sysname.overlay_key(system, ov_id)
        with self._locked() as state:
            entries = self._entries(state, system)
            mine = entries.get(ov_id)
            replaced = False
            if isinstance(mine, dict) and mine.get("state", READY) == READY and mine.get("expiresAt", 0) > now:
                if mine.get("patchSha") == patch_sha:               # the same change in the same form (a range and a patch of one change share an id but are asked differently)
                    mine["lastUsed"] = now
                    return Begin(True, [], list(mine.get("changed", [])))
                replaced = True

            def building(e: dict) -> bool:
                return e.get("state", READY) == BUILDING and now - e.get("createdAt", 0) < BUILD_GRACE_S and alive(e.get("pid"))
            if isinstance(mine, dict) and building(mine):
                raise PreviewBusy("this preview is being built by another process")
            others = [i for i in entries if i != ov_id]
            victims = [i for i in others if entries[i].get("expiresAt", 0) <= now or (entries[i].get("state", READY) == BUILDING and not building(entries[i]))]
            rest = [i for i in others if i not in victims]
            idle = sorted((i for i in rest if not building(entries[i])), key=lambda i: (entries[i].get("lastUsed", 0), i))
            need = len(rest) + 1 - self.cap
            if need > len(idle):
                raise PreviewBusy("every preview of this system is being built; retry when one finishes")
            victims += idle[:max(0, need)]
            order = {i: (entries[i].get("lastUsed", 0), i) for i in victims}
            entries[ov_id] = {"state": BUILDING, "pid": os.getpid() if pid is None else pid, "createdAt": now, "lastUsed": now, "expiresAt": now + ttl_s}
            return Begin(False, sorted(victims, key=order.__getitem__), [], replaced)

    def finish(self, system: str, ov_id: str, *, now: float, changed: list[str], ttl_s: int | None = None, patch_sha: str | None = None) -> bool:
        """Mark a ``building`` entry ``ready``. ``ttl_s`` restarts its expiry at ``now`` (the keys' ``EXPIRE`` is reset at the end of the build); ``patch_sha`` is the sha256 of the patch the
        preview was built from, kept so a patch ask can be held against it (:meth:`patch_sha`). ``False`` when it is no longer recorded."""
        sysname.overlay_key(system, ov_id)
        with self._locked() as state:
            entry = self._entries(state, system).get(ov_id)
            if not isinstance(entry, dict):
                return False
            entry.update({"state": READY, "lastUsed": now, "changed": list(changed)})
            if ttl_s is not None:
                entry["expiresAt"] = now + ttl_s
            if patch_sha is not None:
                entry["patchSha"] = patch_sha
            entry.pop("pid", None)
            return True

    def patch_sha(self, system: str, ov_id: str) -> str | None:
        """The sha256 of the patch ``ov_id`` was built from; ``None`` for a preview built from a range, an unrecorded one, or a record that lost it."""
        with self._locked() as state:
            entry = self._entries(state, system).get(ov_id)
            sha = entry.get("patchSha") if isinstance(entry, dict) else None
            return sha if isinstance(sha, str) else None

    def expired(self, system: str, ov_id: str, *, now: float) -> bool:
        """Whether ``ov_id`` is recorded and its recorded expiry has passed: the keys' ``EXPIRE`` was set to that expiry, so the overlay graph is gone with no read of the store. ``False`` for an
        unrecorded id (the graph, not the record, answers for it) and for a record that lost its expiry."""
        with self._locked() as state:
            entry = self._entries(state, system).get(ov_id)
            expires = entry.get("expiresAt") if isinstance(entry, dict) else None
            return isinstance(expires, (int, float)) and expires <= now

    def building_elsewhere(self, except_id: str | None = None, *, alive: Callable[[object], bool] = pid_alive) -> bool:
        """Is a build recorded ``building`` with a live process, other than ``except_id``, under any system?"""
        with self._locked() as state:
            return any(i != except_id and e.get("state", READY) == BUILDING and alive(e.get("pid"))
                       for entries in state.values() if isinstance(entries, dict) for i, e in entries.items() if isinstance(e, dict))

    def abandon(self, system: str, ov_id: str) -> None:
        """Give up a ``building`` entry whose cleanup failed: it no longer has a live owner, so the next create retires it."""
        with self._locked() as state:
            entry = self._entries(state, system).get(ov_id)
            if isinstance(entry, dict):
                entry["pid"] = 0

    def recorded(self) -> set[str]:
        """Every id recorded under any system."""
        with self._locked() as state:
            return {i for entries in state.values() if isinstance(entries, dict) for i in entries}

    def orphan_areas(self) -> list[str]:
        """Area directories under ``<work>/previews`` that no record names (state lost or a forget that never ran); ``tmp*`` scratch directories are not areas."""
        known = self.recorded()
        found = []
        for d in sorted(previews_dir(self.work_root).iterdir()):
            if not d.is_dir() or d.name.startswith("tmp") or d.name in known:
                continue
            try:
                sysname.overlay_key("x", d.name)
            except ValueError:
                continue
            found.append(d.name)
        return found

    def sweep_scratch(self, *, now: float, grace_s: float = SCRATCH_GRACE_S, except_id: str | None = None) -> list[str]:
        """Remove ``tmp*`` scratch directories (a killed build's copy of the source's objects) last modified more than ``grace_s`` before ``now``, unless a build other than
        ``except_id`` is recorded ``building`` with a live process: its scratch directory (a patch preview's head side reads it) cannot be told from a dead build's, so none is swept."""
        gone = []
        if self.building_elsewhere(except_id):
            return gone
        for d in sorted(previews_dir(self.work_root).iterdir()):
            if d.is_dir() and d.name.startswith("tmp") and now - d.stat().st_mtime > grace_s:
                shutil.rmtree(d, ignore_errors=True)
                gone.append(d.name)
        return gone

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
