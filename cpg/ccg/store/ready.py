"""Whether ccg's store is ready: ccg's engine user can read it, for every system ccg serves (GAL-F0080, ``docs/plans/dev-environment-switch.md`` §3.6).

    <repo>/cpg/.venv/bin/python -I -m ccg.store.ready [--check]

It checks each system of ``ccg.projects`` on ``CCG_FALKORDB_HOST``/``CCG_FALKORDB_PORT`` (default ``127.0.0.1:6390``). Run it only after ``infra/ccg-falkordb.sh up`` succeeded:
that script is what establishes that the store on the port is ours, and this command sends it passwords.

* **stdout**, one line per known system, in the order of ``ccg.projects --all``: ``system=<name> graph=present``, ``system=<name> graph=empty`` (readable, nothing built), or
  ``system=<name> graph=unknown reason=<reason>`` (not readable; the sentence is on stderr). Reasons: ``store-unreachable``, ``store-auth``, ``no-admin-password``, ``admin-refused``,
  ``users-not-created``, ``credentials-unusable``, ``credentials-of-another-store``, ``read-failed``, ``internal-error``.
* **Exit:** 0 every system is readable (an empty graph is ready); 1 at least one is not; 2 nothing was checked (arguments, endpoint or manifest), stdout empty.

**When users are made.** The store keeps nothing across a restart, so its ACL users can be gone while the credentials file is still there. Only when the store refuses the engine
password, or the credentials file is missing, are the system's four users created (``acl.create_users``), once, and the graph read again. That renews the passwords and ends the
sessions that use them, so no other failure does it: not an unreachable store, not an exposed or malformed credentials file. Two runs at once are serialised per system by a lock
file, and the second reads again before it would create. No password is ever printed.

**One store, one credentials directory.** A credentials file does not say which store it is for, so users are not created (``credentials-of-another-store``, nothing written) on
another endpoint than the everyday store while the directory is the default ``~/.config/ccg/keys``, nor on the everyday store when the directory is another one and the default one
holds this system's credentials. Either would cut off the everyday store's clients. A test store gets both ``CCG_FALKORDB_PORT`` and its own ``CCG_CREDENTIALS_DIR``.

**``--check`` only reads.** Same lines and exit codes, but where users would be made it answers ``store-auth``: no password is renewed, nothing is sent to the store as its
administrator, and no file, lock or folder is made (``python -B`` keeps the interpreter from writing its own).
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import ipaddress
import os
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

from ccg import atrest, projects, sysname
from ccg.engine.reader import CypherReader, GraphMissing, ReaderError
from ccg.store import acl
from ccg.store import loader as L

DEFAULT_HOST, DEFAULT_PORT = "127.0.0.1", 6390
SOCKET_TIMEOUT_S = 15           # above the engine's 10 s query limit; the loader's own is minutes, for writes
LOCK_WAIT_S = 60                # longer than a creation can take
EXIT_READY, EXIT_NOT_READY, EXIT_CONFIG = 0, 1, 2


class ConfigError(RuntimeError):
    """The endpoint is unusable; nothing was checked."""


class NotReady(RuntimeError):
    """The system's graph cannot be read. ``reason`` is the token of the output line; the text never holds a secret or the driver's words."""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


class _NeedsUsers(Exception):
    """The store refused the engine password, or there is no credentials file: the two cases new users repair."""


def endpoint(env: Mapping[str, str] | None = None) -> tuple[str, int]:
    """``(host, port)``, by the rule of ``clients.common.endpoint``."""
    env = os.environ if env is None else env
    raw = env.get("CCG_FALKORDB_PORT") or str(DEFAULT_PORT)
    port = int(raw) if raw.isascii() and raw.isdigit() else 0
    if not 1 <= port <= 65535 or port == L.FORBIDDEN_PORT:
        raise ConfigError(f"CCG_FALKORDB_PORT is not a port ccg may use ({L.FORBIDDEN_PORT} is falkordb-dev)")
    return env.get("CCG_FALKORDB_HOST") or DEFAULT_HOST, port


@contextlib.contextmanager
def _connected(host: str, port: int, username: str | None, password: str) -> Iterator:
    db = L.connect(host, port, username=username, password=password, socket_timeout=SOCKET_TIMEOUT_S)
    try:
        yield db
    finally:
        db.connection.close()


def _refused(exc: Exception) -> bool:
    from redis.exceptions import AuthenticationError
    return isinstance(exc, AuthenticationError)


def _unreachable(exc: Exception) -> NotReady:
    from redis.exceptions import ConnectionError as Connection
    from redis.exceptions import TimeoutError as Timeout
    if isinstance(exc, (Connection, Timeout, OSError)):
        return NotReady("store-unreachable", f"the store does not answer ({type(exc).__name__})")
    return NotReady("read-failed", f"the store refused the engine user's connection ({type(exc).__name__})")


def _read(system: str, host: str, port: int) -> str:
    """``present`` or ``empty``, read as the engine user; :class:`_NeedsUsers` or :class:`NotReady` otherwise."""
    if not os.path.lexists(atrest.acl_path(system)):
        raise _NeedsUsers
    try:
        password = acl.read_credentials(system)["engine"]
    except (OSError, acl.AclError) as exc:                        # an ``AtRestError`` is an ``OSError``
        raise NotReady("credentials-unusable", f"the credentials file {atrest.acl_path(system)} is not usable ({type(exc).__name__}): check its owner, mode and "
                                               "content, or remove it to get new passwords") from None
    try:
        with _connected(host, port, sysname.acl_user("engine", system), password) as db:
            return "present" if CypherReader(db, system).read("snapshot") else "empty"
    except GraphMissing:
        return "empty"
    except ReaderError as exc:
        raise NotReady("read-failed", str(exc)) from None
    except Exception as exc:  # noqa: BLE001 - the driver's errors, by class, value-free
        if _refused(exc):
            raise _NeedsUsers from None
        raise _unreachable(exc) from None


@contextlib.contextmanager
def _users_lock(system: str) -> Iterator[None]:
    path = atrest.prepare_acl_target(system).parent / f".{system}.ready.lock"      # creates the private directory
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        limit = time.monotonic() + LOCK_WAIT_S
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= limit:
                    raise NotReady("users-not-created", "another run is still creating this system's users") from None
                time.sleep(0.1)
        yield
    finally:
        os.close(fd)


def _admin_password() -> str:
    """The password ``infra/ccg-falkordb.sh`` made, from the directory it uses."""
    directory = Path(os.environ.get("CCG_CONFIG_DIR") or Path.home() / ".config" / "ccg")
    try:
        password = atrest.read_private(directory / "falkordb-admin.pass", area=directory).decode("ascii").strip()
    except (OSError, UnicodeDecodeError) as exc:
        raise NotReady("no-admin-password", f"the store's admin password in {directory} is not readable ({type(exc).__name__}); infra/ccg-falkordb.sh up creates it") from None
    if not password:
        raise NotReady("no-admin-password", f"the store's admin password in {directory} is empty")
    return password


def _may_be_this_host(host: str) -> bool:
    """True unless ``host`` is a plain IP address that is neither loopback nor unspecified. Nothing is resolved (``ccg`` opens no network but FalkorDB's), so a name or a short
    form such as ``127.1`` may be this host."""
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return True
    ip = getattr(ip, "ipv4_mapped", None) or ip                  # Python 3.12 does not look inside ::ffff:127.0.0.1 itself
    return ip.is_loopback or ip.is_unspecified


def _check_pairing(system: str, host: str, port: int) -> None:
    """Refuse to renew passwords when the store and the credentials directory do not go together (the module text says why). The directories are compared, not whether the variable is set.
    The two sides differ on purpose: only the everyday address itself may use the default directory, while any host that may be this one may be the everyday store."""
    everyday = port == DEFAULT_PORT and host in (DEFAULT_HOST, "localhost")
    directory = atrest.credentials_dir()
    default = os.path.realpath(directory) == os.path.realpath(atrest.KEY_ROOT)
    if default and not everyday:
        raise NotReady("credentials-of-another-store", f"{host}:{port} needs new users, but {directory} is where the credentials of the store on {DEFAULT_HOST}:{DEFAULT_PORT} are kept: "
                                                       "set CCG_CREDENTIALS_DIR to a directory of this store's own")
    if not default and port == DEFAULT_PORT and os.path.lexists(Path(atrest.KEY_ROOT) / f"{system}.acl") and _may_be_this_host(host):
        raise NotReady("credentials-of-another-store", f"the store on {host}:{port} needs new users, but its credentials are in {atrest.KEY_ROOT}, not in {directory}: unset "
                                                       "CCG_CREDENTIALS_DIR, or set CCG_FALKORDB_PORT to the store you mean (one on another machine: CCG_FALKORDB_HOST as an IP address)")


def _create_users(system: str, host: str, port: int) -> None:
    password = _admin_password()
    try:
        with _connected(host, port, None, password) as admin:
            acl.create_users(admin, system)
    except acl.AclError as exc:
        raise NotReady("users-not-created", str(exc)) from None
    except Exception as exc:  # noqa: BLE001 - as in :func:`_read`
        if _refused(exc):
            raise NotReady("admin-refused", "the store refused its admin password") from None
        raise _unreachable(exc) from None


def state(system: str, host: str, port: int) -> str:
    """``present`` or ``empty``; :class:`NotReady` when the engine user cannot read the store, new users included."""
    try:
        return _read(system, host, port)
    except _NeedsUsers:
        pass
    try:
        _check_pairing(system, host, port)                       # before the lock, which is a file in the credentials directory
        with _users_lock(system):
            try:
                return _read(system, host, port)                 # another run may have made them while this one waited
            except _NeedsUsers:
                _create_users(system, host, port)
            return _read(system, host, port)
    except _NeedsUsers:
        raise NotReady("store-auth", "the store refuses the engine user's password even after creating the users again") from None
    except OSError as exc:
        raise NotReady("credentials-unusable", f"the credentials directory is not usable ({type(exc).__name__})") from None


def check(system: str, host: str, port: int) -> str:
    """As :func:`state`, and it changes nothing: where that would make new users, this is :class:`NotReady` (``store-auth``)."""
    try:
        return _read(system, host, port)
    except _NeedsUsers:
        raise NotReady("store-auth", "the store refuses the engine user's password, or there is no credentials file; a run without --check creates the users") from None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ccg.store.ready", description="Whether ccg can read its store, one line per known system.", allow_abbrev=False)
    parser.add_argument("--check", action="store_true", help="only read: never make users, and so never renew a password")
    look = check if parser.parse_args(argv).check else state
    try:
        host, port = endpoint()
        known = projects.known()
    except (ConfigError, projects.ProjectsError) as exc:
        print(f"ccg.store.ready: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    code = EXIT_READY
    for project in known:
        try:
            line = f"graph={look(project.system, host, port)}"
        except Exception as exc:  # noqa: BLE001 - the backstop: one system's failure never hides another, and no driver text is printed
            failure = exc if isinstance(exc, NotReady) else NotReady("internal-error", f"unexpected failure ({type(exc).__name__})")
            line, code = f"graph=unknown reason={failure.reason}", EXIT_NOT_READY
            print(f"ccg.store.ready: {project.system}: {failure}", file=sys.stderr)
        print(f"system={project.system} {line}", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
