"""Shared project keys (plan 3.9, FR-17/FR-18): ``keys.json`` in the team repo.

``suggest`` and ``pool`` are read-only.  ``claim`` and ``set_pool`` are the only writers and
touch nothing but the key list; the stakeholder's agreement that must precede either is a
prompt-side rule.  ``init`` neither claims nor requires a claim (a project not feeding the
pool may skip listing).

A writer never changes the list's bytes in place: it writes a new file and renames it over the
old one, so a reader that takes no lock always sees a whole list.
"""
import fcntl
import json
import os
import re
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from . import rules

RESERVED = frozenset({"FR", "AC", "TP", "R"})
ENV_PATH = "WI_KEYS_FILE"                   # test / override hook


class KeyRefused(RuntimeError):
    """The key is malformed, reserved, already claimed or unlisted, or the list is unusable."""


def keys_path():
    override = os.environ.get(ENV_PATH)
    if override:
        return Path(override)
    # wilib/keys.py -> wilib -> scripts -> <skill dir>; resolve() follows the skill symlink
    return Path(__file__).resolve().parents[2] / "keys.json"


def _load(text, path):
    try:
        entries = json.loads(text) if text.strip() else []
    except json.JSONDecodeError as exc:
        raise KeyRefused(f"{path} is not valid JSON ({exc}); fix the key list") from None
    if not isinstance(entries, list):
        raise KeyRefused(f"{path} must hold a JSON list of key entries")
    if not all(isinstance(e, dict) for e in entries):
        raise KeyRefused(f"{path} holds an entry that is not an object; fix the key list")
    return entries


def check_key(key, entries):
    """Raise KeyRefused unless ``key`` may be claimed given the current ``entries``."""
    if key in RESERVED:
        raise KeyRefused(f"{key} is reserved (FR/AC/TP/R)")
    if not rules.PROJECT_RE.fullmatch(key):
        raise KeyRefused(f"malformed key {key!r}: must match [A-Z]{{2,6}}")
    if any(e.get("key") == key for e in entries):
        raise KeyRefused(f"{key} is already claimed")


def _candidates(name):
    words = re.findall(r"[A-Za-z]+", name)
    letters = "".join(words).upper()
    initials = "".join(w[0] for w in words).upper()
    seen = []

    def add(c):
        if c not in seen:
            seen.append(c)
    add(initials[:6])
    for n in (3, 4, 5, 6, 2):
        add(letters[:n])
    for head in (initials[:2], letters[:2]):
        for ch in letters:
            add(head + ch)
    return [c for c in seen if rules.PROJECT_RE.fullmatch(c)]


def _missing(path):
    return KeyRefused(f"key list {path} not found: the skill ships keys.json as []")


def _read(path):
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise _missing(path) from None
    return _load(text, path)


def suggest(name, path=None):
    """Propose the first acceptable key derived from ``name``; never writes."""
    path = Path(path) if path else keys_path()
    entries = _read(path)
    for cand in _candidates(name):
        try:
            check_key(cand, entries)
        except KeyRefused:
            continue
        return cand
    raise KeyRefused(f"no acceptable key can be derived from {name!r}")


def _after_read():
    """Seam between the read-check and the write (tests widen the race window here)."""


def _lock_current(path):
    """Open and flock the file now at ``path``: a writer we waited for has replaced it."""
    while True:
        try:
            fd = os.open(path, os.O_RDWR)   # the list must exist: the skill ships it as []
        except FileNotFoundError:
            raise _missing(path) from None
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                if os.path.samestat(os.fstat(fd), os.stat(path)):
                    return fd
            except FileNotFoundError:
                pass                        # removed while we waited: the next open says so
        except BaseException:
            os.close(fd)
            raise
        os.close(fd)


@contextmanager
def _locked(path):
    """Yield ``(fd, entries)`` under an exclusive flock on the list itself."""
    fd = _lock_current(path)
    try:
        yield fd, _load(os.pread(fd, 1 << 24, 0).decode("utf-8"), path)
    finally:
        os.close(fd)                    # releases the flock


def _write(fd, entries, path):
    """Replace the list with ``entries``, keeping its mode; on failure the old list stays."""
    target = path.resolve()             # rename over the file, not over a symlink to it
    tmp_fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        with open(tmp_fd, "w", encoding="utf-8") as out:
            os.fchmod(tmp_fd, os.fstat(fd).st_mode & 0o777)
            out.write(json.dumps(entries, indent=2) + "\n")
            out.flush()
            os.fsync(tmp_fd)
        os.replace(tmp, target)
    finally:
        Path(tmp).unlink(missing_ok=True)


def claim(key, repo, path=None, feeds_pool=True):
    """Append the key under the lock; refuses a duplicate."""
    path = Path(path) if path else keys_path()
    with _locked(path) as (fd, entries):
        check_key(key, entries)
        _after_read()
        entries.append({"key": key, "repo": repo, "claimed": time.strftime("%Y-%m-%d"),
                        "feeds_pool": bool(feeds_pool)})
        _write(fd, entries, path)
    return path


def _entries_of(key, entries, path):
    """Every entry listed for ``key`` (a hand edit can list it twice); refuses none."""
    found = [e for e in entries if e.get("key") == key]
    if not found:
        raise KeyRefused(f"{key} is not listed in {path}")
    return found


def pool(key, path=None):
    """Whether the listed project feeds the shared pool; never writes, never guesses."""
    path = Path(path) if path else keys_path()
    flags = [e.get("feeds_pool") for e in _entries_of(key, _read(path), path)]
    if any(type(f) is not bool for f in flags) or len(set(flags)) > 1:
        raise KeyRefused(f"{key} has no single true/false feeds_pool in {path}; "
                         "set it with on or off")
    return flags[0]


def set_pool(key, feeds_pool, path=None):
    """Set ``feeds_pool`` on every entry of a listed key, under the same lock as ``claim``."""
    path = Path(path) if path else keys_path()
    with _locked(path) as (fd, entries):
        found = _entries_of(key, entries, path)
        _after_read()
        for entry in found:
            entry["feeds_pool"] = bool(feeds_pool)
        _write(fd, entries, path)
    return path
