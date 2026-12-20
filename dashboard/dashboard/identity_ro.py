"""The work-item registry as a lock-free, write-free read (plan 3.4, review M1).

coordgraph's own loader takes the exclusive work-items lock that agents use to allocate IDs
and may append to the git-common-dir journal. A dashboard polling every 15 s must do neither.
This module builds the same `coordgraph.identity.Identity` from pure file reads: the fold of
the journal and the tracked copy (a fold deduplicates by event id, so it equals the union the
locking reader computes). Both files are needed: an ID allocated but not yet flushed lives only
in the journal.

Known gap, degrading safely: the locking reader's empty-journal branch (IDs known only from other
branches' registry copies) is not replicated. In a fresh clone an ID known only on another branch
resolves unknown, never blocked.

`wilib` is imported from the pinned in-repo directory only, and its `__file__` is asserted to lie
there: an inherited `COORDGRAPH_WI_ROOT` (which coordgraph appends to `sys.path`) can never
substitute another package into this process. This is the only module that imports `wilib`.
"""

from __future__ import annotations

import importlib
import logging
import sys
from pathlib import Path
from typing import Any

from coordgraph.identity import Identity, Registry

log = logging.getLogger("dashboard.identity")

WILIB_REL = Path("skills") / "work-items" / "scripts"


class WilibOriginError(RuntimeError):
    """`wilib` was imported from somewhere other than the pinned in-repo directory."""


def assert_wilib_origin(module_file: str | None, pinned: Path) -> None:
    """Raise unless `module_file` lies under `pinned` (both resolved)."""
    if not module_file:
        raise WilibOriginError("wilib has no __file__")
    resolved = Path(module_file).resolve()
    if not resolved.is_relative_to(pinned.resolve()):
        raise WilibOriginError(f"wilib imported from {resolved}, not under {pinned}")


def import_pinned_wilib(pinned: Path) -> Any:
    """Import `wilib` with `pinned` first on the path and verify where it came from."""
    path = str(pinned)
    if path not in sys.path:
        sys.path.insert(0, path)
    module = importlib.import_module("wilib")
    assert_wilib_origin(getattr(module, "__file__", None), pinned)
    return module


class ReadOnlyIdentity:
    """Builds a fresh `Identity` each cycle from the registry files, never locking or writing."""

    def __init__(self, repo_root: Path | str, wilib_root: Path | str | None = None) -> None:
        self.repo_root = Path(repo_root)
        pinned = Path(wilib_root) if wilib_root is not None else self.repo_root / WILIB_REL
        import_pinned_wilib(pinned)  # raises WilibOriginError: a startup refusal, not a degrade
        self._pinned = pinned
        self._store: Any = None

    def _ensure_store(self) -> Any:
        """The `Store`, built once (its constructor only runs `git rev-parse`)."""
        if self._store is None:
            from wilib import alloc  # noqa: PLC0415 - after the pinned import
            from wilib.store import Store  # noqa: PLC0415

            self._store = Store(self.repo_root, alloc.load_key(self.repo_root))
        return self._store

    def _read_once(self) -> Identity:
        from wilib import events, project  # noqa: PLC0415 - after the pinned import

        store = self._ensure_store()
        namespaces = project.load_namespaces(self.repo_root)
        journal = store.read_journal()
        tracked = store.read_tracked()
        state = events.fold(journal + tracked)
        known = {e["evid"] for e in tracked}
        unflushed = sum(1 for e in journal if e["evid"] not in known)
        return Identity(Registry(state, namespaces, unflushed))

    def load(self) -> Identity:
        """The registry as of now; `Identity(None, ...)` when it cannot be read (never raises).

        One retry covers a torn read of a file another process is appending to. The raw
        failure text goes to the log; `why` carries the exception class only.
        """
        failure: Exception | None = None
        for _ in range(2):
            try:
                return self._read_once()
            except Exception as exc:  # noqa: BLE001 - any failure degrades visibly, never raises
                failure = exc
        assert failure is not None
        log.warning("work-item registry unreadable: %s: %s", type(failure).__name__, failure)
        return Identity(None, why=type(failure).__name__)
