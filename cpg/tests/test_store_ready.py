"""``ccg.store.ready``: ccg's store counts as ready when ccg's engine user can read it (GAL-F0080 U3, ``docs/plans/dev-environment-switch.md`` §3.6).

The server here is :class:`Server`, a fake of what the unit needs of the store (users, passwords, graph keys, live sessions). ``tests/test_store_ready_live.py`` runs the
same cases against a throwaway instance.

    cd cpg && .venv/bin/python -m pytest tests/test_store_ready.py
"""
from __future__ import annotations

import os
import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from project_helpers import ALPHA, BETA, install, two_systems
from redis import exceptions as RX

from ccg import atrest, projects, sysname
from ccg.store import acl, ready
from clients import common

ADMIN = "admin-pw-of-the-test"
PORT = 16399


class Server:
    def __init__(self):
        self.at = ("127.0.0.1", PORT)
        self.users: dict[str, str] = {}
        self.graphs: dict[str, list] = {}
        self.log: list[tuple] = []
        self.down: Exception | None = None
        self.read_error: Exception | None = None
        self.refuse_setuser = False

    def connect(self, host, port, *, username, password, socket_timeout):
        assert (host, port) == self.at and socket_timeout <= 30         # a frozen store must not hold a start for the loader's minutes
        self.log.append(("connect", username or "admin"))
        if self.down is not None:
            raise self.down
        if password != (ADMIN if username is None else self.users.get(username)):
            raise RX.AuthenticationError("WRONGPASS invalid username-password pair or user is disabled.")
        return SimpleNamespace(connection=SimpleNamespace(execute_command=self.command, close=lambda: None), select_graph=self.graph)

    def command(self, *args):
        self.log.append(args[:3])
        if args[:2] == ("ACL", "SETUSER"):
            if self.refuse_setuser:
                raise RX.ResponseError("ERR Error in ACL SETUSER modifier '>" + args[4][1:] + "'")
            secret = [t[1:] for t in args[3:] if t.startswith(">")]
            self.users[args[2]] = secret[0] if secret else ""
        return "user" if args[:2] == ("ACL", "GETUSER") and args[2] in self.users else None

    def graph(self, key):
        def ro_query(text, params=None, timeout=None):
            if self.read_error is not None:
                raise self.read_error
            if key not in self.graphs:
                raise RX.ResponseError("Invalid graph operation on empty key")
            return SimpleNamespace(result_set=self.graphs[key])
        return SimpleNamespace(ro_query=ro_query)

    def rotations(self):
        return [a for a in self.log if a[:2] == ("ACL", "SETUSER")]


SNAPSHOT = [["snap1", 0, "0" * 64, "1", "1"]]


@pytest.fixture
def server(monkeypatch):
    s = Server()
    monkeypatch.setattr(ready.L, "connect", s.connect)
    monkeypatch.setenv("CCG_FALKORDB_PORT", str(PORT))
    monkeypatch.delenv("CCG_FALKORDB_HOST", raising=False)
    config = Path(os.environ["CCG_CONFIG_DIR"])
    config.mkdir(mode=0o700)
    (config / "falkordb-admin.pass").write_text(ADMIN + "\n")
    (config / "falkordb-admin.pass").chmod(0o600)
    return s


@pytest.fixture
def world(tmp_path, monkeypatch, server):
    return install(monkeypatch, two_systems(tmp_path))


@pytest.fixture
def one(monkeypatch, world):
    monkeypatch.setattr(projects, "sources", lambda env=None: (world.first,))
    return world


def give_users(server, *systems):
    """The users and the credentials files as an earlier ``create_users`` left them; the log then starts empty."""
    for system in systems:
        acl.create_users(SimpleNamespace(connection=SimpleNamespace(execute_command=server.command)), system)
    server.log.clear()


def atrest_lines():
    """A credentials file with passwords no store here accepts."""
    return "".join(f"{sysname.acl_user(role, ALPHA)} {'0' * 64}\n" for role in sysname.ROLES).encode()


def run(capsys, *argv):
    code = ready.main(list(argv))
    out, err = capsys.readouterr()
    assert ADMIN not in out + err and not any(pw and pw in out + err for pw in ready_secrets())
    return code, out, err


def ready_secrets():
    d = Path(os.environ["CCG_CREDENTIALS_DIR"])
    return [line.split()[1] for f in d.glob("*.acl") for line in f.read_text().splitlines() if " " in line]


# ------------------------------------------------------------------------------------------------ what it prints

def test_one_line_per_known_system_with_its_own_graph_state(server, world, capsys):
    give_users(server, ALPHA, BETA)
    server.graphs[sysname.live_key(BETA)] = SNAPSHOT
    assert run(capsys) == (0, f"system={ALPHA} graph=empty\nsystem={BETA} graph=present\n", "")


def test_a_graph_key_without_a_snapshot_is_empty(server, one, capsys):
    give_users(server, ALPHA)
    server.graphs[sysname.live_key(ALPHA)] = []
    assert run(capsys)[:2] == (0, f"system={ALPHA} graph=empty\n")


def test_it_reads_as_the_engine_user_and_as_nobody_else_when_that_works(server, one, capsys):
    give_users(server, ALPHA)
    run(capsys)
    assert server.log == [("connect", f"ccg_engine_{ALPHA}")]


# ------------------------------------------------------------------------------------------------ --check: reading only

def everything_below(folder):
    return {str(p): (p.stat().st_mode, p.stat().st_mtime_ns, p.is_file() and p.read_bytes()) for p in sorted(Path(folder).rglob("*"))}


def test_check_says_the_same_of_a_store_that_can_be_read(server, world, capsys):
    give_users(server, ALPHA, BETA)
    server.graphs[sysname.live_key(BETA)] = SNAPSHOT
    assert run(capsys, "--check") == (0, f"system={ALPHA} graph=empty\nsystem={BETA} graph=present\n", "")


@pytest.mark.parametrize("lost", ["users", "file", "directory"])
def test_check_makes_no_users_where_a_run_without_it_would(server, one, capsys, lost):
    """Nothing is sent to the store as its administrator, and no file, lock or folder appears."""
    if lost != "directory":
        give_users(server, ALPHA)
    server.users.clear()
    if lost == "file":
        atrest.remove_acl(ALPHA)
    keys = Path(os.environ["CCG_CREDENTIALS_DIR"])
    assert keys.exists() is (lost != "directory")
    before = everything_below(keys.parent)
    code, out, err = run(capsys, "--check")
    assert (code, out) == (1, f"system={ALPHA} graph=unknown reason=store-auth\n") and ALPHA in err and "ccg.store.ready" in err
    assert server.log == ([("connect", f"ccg_engine_{ALPHA}")] if lost == "users" else [])
    assert everything_below(keys.parent) == before and keys.exists() is (lost != "directory")
    assert run(capsys)[0] == 0 and len(server.rotations()) == 4      # control: this is a case where users are made


def test_check_reports_every_other_failure_by_its_own_reason_and_goes_on(server, world, capsys):
    give_users(server, ALPHA, BETA)
    atrest.acl_path(ALPHA).chmod(0o644)
    code, out, err = run(capsys, "--check")
    assert (code, out) == (1, f"system={ALPHA} graph=unknown reason=credentials-unusable\nsystem={BETA} graph=empty\n") and ALPHA in err


def test_check_with_a_bad_endpoint_checks_nothing(server, one, capsys, monkeypatch):
    monkeypatch.setenv("CCG_FALKORDB_PORT", "6379")
    assert run(capsys, "--check")[:2] == (2, "") and server.log == []


# ------------------------------------------------------------------------------------------------ when users are made

def test_passwords_are_not_renewed_when_the_first_read_succeeds(server, one, capsys):
    """The one mistake that cuts off every open session: checked on the server's log, on its passwords and on the credentials file."""
    give_users(server, ALPHA)
    users, file = dict(server.users), atrest.acl_path(ALPHA).read_bytes()
    for state in (SNAPSHOT, None):
        server.graphs = {} if state is None else {sysname.live_key(ALPHA): state}
        assert run(capsys)[0] == 0
    assert server.rotations() == [] and server.users == users and atrest.acl_path(ALPHA).read_bytes() == file


def test_a_refused_password_makes_the_users_once_and_reads_again(server, one, capsys):
    """A recreated container: the file is there, the users are gone."""
    give_users(server, ALPHA)
    server.users.clear()
    assert run(capsys)[:2] == (0, f"system={ALPHA} graph=empty\n")
    assert len(server.rotations()) == 4 and server.log[-1] == ("connect", f"ccg_engine_{ALPHA}")


def test_a_missing_credentials_file_makes_the_users_once_and_reads_again(server, one, capsys):
    give_users(server, ALPHA)
    atrest.remove_acl(ALPHA)
    assert run(capsys)[:2] == (0, f"system={ALPHA} graph=empty\n")
    assert len(server.rotations()) == 4


def test_a_first_start_with_no_credentials_directory_at_all_works(server, one, capsys):
    assert not Path(os.environ["CCG_CREDENTIALS_DIR"]).exists()
    assert run(capsys)[:2] == (0, f"system={ALPHA} graph=empty\n") and len(server.rotations()) == 4


def test_only_the_system_that_was_refused_gets_new_passwords(server, world, capsys):
    give_users(server, ALPHA, BETA)
    keep = {u: p for u, p in server.users.items() if u.endswith(ALPHA)}
    for u in [u for u in server.users if u.endswith(BETA)]:
        del server.users[u]
    assert run(capsys)[0] == 0
    assert {u: p for u, p in server.users.items() if u.endswith(ALPHA)} == keep and {a[2].rsplit("_", 1)[1] for a in server.rotations()} == {BETA}


def test_a_store_that_still_refuses_after_new_users_is_not_ready_and_is_tried_once(server, one, capsys, monkeypatch):
    def lost(admin, system, **kw):                        # the users were made and then disappeared
        made.append(system)
    made = []
    give_users(server, ALPHA)
    server.users.clear()
    monkeypatch.setattr(ready.acl, "create_users", lost)
    code, out, err = run(capsys)
    assert (code, out, made) == (1, f"system={ALPHA} graph=unknown reason=store-auth\n", [ALPHA]) and ALPHA in err


@pytest.mark.parametrize("problem, reason", [
    (lambda s: setattr(s, "down", RX.ConnectionError("Error 111 connecting")), "store-unreachable"),
    (lambda s: setattr(s, "down", RX.TimeoutError("Timeout reading from socket")), "store-unreachable"),
    (lambda s: setattr(s, "down", RX.BusyLoadingError("loading")), "store-unreachable"),
    (lambda s: setattr(s, "down", RX.NoPermissionError("NOPERM")), "read-failed"),
    (lambda s: setattr(s, "read_error", RX.ResponseError("Query timed out")), "read-failed"),
    (lambda s: atrest.acl_path(ALPHA).chmod(0o644), "credentials-unusable"),
    (lambda s: atrest.acl_path(ALPHA).write_text("nonsense\n"), "credentials-unusable"),
], ids=["refused connection", "timeout", "loading", "no permission", "query timeout", "exposed file", "malformed file"])
def test_any_other_failure_is_not_ready_with_its_reason_and_renews_nothing(server, one, capsys, problem, reason):
    give_users(server, ALPHA)
    problem(server)
    code, out, err = run(capsys)
    assert (code, out) == (1, f"system={ALPHA} graph=unknown reason={reason}\n") and err.startswith(f"ccg.store.ready: {ALPHA}: ")
    assert server.rotations() == []


def test_one_unreadable_system_does_not_hide_the_other(server, world, capsys):
    give_users(server, ALPHA, BETA)
    atrest.acl_path(ALPHA).chmod(0o644)
    assert run(capsys)[:2] == (1, f"system={ALPHA} graph=unknown reason=credentials-unusable\nsystem={BETA} graph=empty\n")


@pytest.mark.parametrize("content, reason", [(None, "no-admin-password"), ("", "no-admin-password"), ("wrong", "admin-refused")])
def test_users_that_cannot_be_made_are_not_ready_with_the_reason(server, one, capsys, content, reason):
    file = Path(os.environ["CCG_CONFIG_DIR"]) / "falkordb-admin.pass"
    file.unlink() if content is None else file.write_text(content)
    assert run(capsys)[:2] == (1, f"system={ALPHA} graph=unknown reason={reason}\n") and server.rotations() == []


def test_a_failed_user_creation_is_reported_without_a_secret(server, one, capsys):
    server.refuse_setuser = True
    code, out, err = run(capsys)
    assert (code, out) == (1, f"system={ALPHA} graph=unknown reason=users-not-created\n") and ">" not in err


def test_two_runs_at_once_renew_the_passwords_once(server, one, monkeypatch):
    """The second run finds the refusal too, waits for the first, and must then read again instead of cutting the first one's sessions off."""
    give_users(server, ALPHA)
    server.users.clear()
    real, both = ready.acl.create_users, threading.Barrier(2, timeout=10)
    results = []
    first_read = threading.local()
    connect = server.connect

    def together(host, port, **kw):
        try:
            return connect(host, port, **kw)
        finally:
            if not getattr(first_read, "done", False):
                first_read.done = True
                both.wait()                                 # both were refused before either makes users

    def slow(admin, system, **kw):
        time.sleep(0.2)
        return real(admin, system, **kw)
    monkeypatch.setattr(ready.L, "connect", together)
    monkeypatch.setattr(ready.acl, "create_users", slow)
    threads = [threading.Thread(target=lambda: results.append(ready.state(ALPHA, "127.0.0.1", PORT))) for _ in range(2)]
    [t.start() for t in threads]
    [t.join(20) for t in threads]
    assert results == ["empty", "empty"] and len(server.rotations()) == 4


# ------------------------------------------------------------------------------------------------ configuration

def test_a_silent_store_is_given_up_on(monkeypatch):
    """A store that accepts and never answers (a frozen container): not an error it can report, a hang it must bound."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        monkeypatch.setattr(ready, "SOCKET_TIMEOUT_S", 0.5)
        atrest.write_acl(ALPHA, "".join(f"{sysname.acl_user(r, ALPHA)} x\n" for r in sysname.ROLES).encode())
        t = time.monotonic()
        with pytest.raises(ready.NotReady) as e:
            ready.state(ALPHA, "127.0.0.1", s.getsockname()[1])
    assert e.value.reason == "store-unreachable" and time.monotonic() - t < 5


def test_a_lock_that_is_never_released_is_not_waited_for_for_ever(server, one, capsys, monkeypatch):
    monkeypatch.setattr(ready, "LOCK_WAIT_S", 0.3)
    with ready._users_lock(ALPHA):
        assert run(capsys)[:2] == (1, f"system={ALPHA} graph=unknown reason=users-not-created\n")
    assert server.rotations() == [] and run(capsys)[0] == 0


def test_the_endpoint_is_the_one_the_clients_use():
    """One rule in two modules (``clients`` imports ``ccg``, never the reverse)."""
    for env in ({}, {"CCG_FALKORDB_PORT": "16400"}, {"CCG_FALKORDB_HOST": "127.0.0.2", "CCG_FALKORDB_PORT": ""}):
        assert ready.endpoint(env) == common.endpoint(env)
    for port in ("6379", "x", "0", "70000"):
        with pytest.raises(common.BadRequest):
            common.endpoint({"CCG_FALKORDB_PORT": port})
        with pytest.raises(ready.ConfigError):
            ready.endpoint({"CCG_FALKORDB_PORT": port})


def test_a_bad_configuration_exits_2_and_checks_nothing(server, one, capsys, monkeypatch):
    monkeypatch.setenv("CCG_FALKORDB_PORT", "6379")
    assert run(capsys)[:2] == (2, "") and server.log == []
    monkeypatch.setenv("CCG_FALKORDB_PORT", str(PORT))
    monkeypatch.setattr(projects, "sources", lambda env=None: ((one.neither / "none.yaml", one.neither),))
    assert run(capsys)[:2] == (2, "") and server.log == []


# ------------------------------------------------------------------------------------------------ whose credentials it may renew

@pytest.fixture
def default_area(tmp_path, monkeypatch):
    """A stand-in for ``~/.config/ccg/keys``, where the everyday store's credentials live."""
    area = tmp_path / "home" / ".config" / "ccg" / "keys"
    monkeypatch.setattr(atrest, "KEY_ROOT", area)
    return area


def tree(path):
    return sorted((p.name, p.read_bytes()) for p in path.rglob("*") if p.is_file()) if path.exists() else None


def default_store(monkeypatch, server, host="127.0.0.1"):
    monkeypatch.delenv("CCG_FALKORDB_PORT", raising=False)
    monkeypatch.setenv("CCG_FALKORDB_HOST", host)
    server.at = (host, 6390)


@pytest.mark.parametrize("have_file", [True, False])
@pytest.mark.parametrize("named", [True, False])
def test_another_store_never_replaces_the_everyday_stores_credentials(server, one, capsys, monkeypatch, default_area, have_file, named):
    """``named``: the variable set to the default directory is no protection, so the directory counts and not the variable."""
    if named:
        monkeypatch.setenv("CCG_CREDENTIALS_DIR", str(default_area))
    else:
        monkeypatch.delenv("CCG_CREDENTIALS_DIR")
    if have_file:
        default_area.parent.mkdir(parents=True)
        atrest.write_acl(ALPHA, atrest_lines())
    before = tree(default_area)
    code = ready.main([])
    out, err = capsys.readouterr()
    assert (code, out) == (1, f"system={ALPHA} graph=unknown reason=credentials-of-another-store\n") and "CCG_CREDENTIALS_DIR" in err
    assert tree(default_area) == before and server.rotations() == []                      # no file, and no lock file, was written there


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost"])
def test_the_everyday_store_makes_its_users_in_the_default_directory(server, one, capsys, monkeypatch, default_area, host):
    monkeypatch.delenv("CCG_CREDENTIALS_DIR")
    default_store(monkeypatch, server, host)
    assert ready.main([]) == 0 and capsys.readouterr().out == f"system={ALPHA} graph=empty\n"
    assert (default_area / f"{ALPHA}.acl").exists() and len(server.rotations()) == 4


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "LOCALHOST", "localhost.", "0.0.0.0", "127.1", "2130706433", "::ffff:127.0.0.1", "::ffff:0.0.0.0", "::1", "an-alias"])
def test_a_test_directory_never_renews_the_everyday_stores_passwords(server, one, capsys, monkeypatch, default_area, host):
    """The mirror image: ``CCG_CREDENTIALS_DIR`` set and the port forgotten. The store's sessions would end while their file stays as it was.
    It holds for every way to write this host, and for any name: ``ready`` resolves none, so a name may be this host."""
    own = os.environ["CCG_CREDENTIALS_DIR"]
    monkeypatch.setenv("CCG_CREDENTIALS_DIR", str(default_area))
    atrest.write_acl(ALPHA, atrest_lines())
    monkeypatch.setenv("CCG_CREDENTIALS_DIR", own)
    default_store(monkeypatch, server, host)
    code, out, err = run(capsys)
    assert (code, out) == (1, f"system={ALPHA} graph=unknown reason=credentials-of-another-store\n") and "CCG_FALKORDB_PORT" in err and server.rotations() == []


@pytest.mark.parametrize("host", ["192.0.2.7", "2001:db8::7"])
def test_a_store_on_another_machine_with_its_own_directory_gets_its_users(server, one, capsys, monkeypatch, default_area, host):
    default_area.mkdir(parents=True)
    (default_area / f"{ALPHA}.acl").write_bytes(atrest_lines())
    default_store(monkeypatch, server, host)
    assert run(capsys)[0] == 0 and len(server.rotations()) == 4


def test_only_the_everyday_address_may_use_the_default_directory(server, one, capsys, monkeypatch, default_area):
    """The strict side: another loopback address can be another store, so its users never go into the default directory."""
    monkeypatch.delenv("CCG_CREDENTIALS_DIR")
    default_store(monkeypatch, server, "127.0.0.2")
    assert ready.main([]) == 1 and "reason=credentials-of-another-store" in capsys.readouterr().out and server.rotations() == [] and not default_area.exists()


def test_a_credentials_directory_moved_for_good_works_on_the_everyday_store(server, one, capsys, monkeypatch, default_area):
    default_store(monkeypatch, server)
    assert run(capsys)[0] == 0 and len(server.rotations()) == 4


def test_another_store_whose_users_work_is_only_read(server, one, capsys, monkeypatch, default_area):
    monkeypatch.delenv("CCG_CREDENTIALS_DIR")
    give_users(server, ALPHA)
    assert ready.main([]) == 0 and server.rotations() == []


def test_the_store_is_reached_at_the_host_it_was_given(server, one, capsys, monkeypatch):
    monkeypatch.setenv("CCG_FALKORDB_HOST", "127.0.0.2")
    server.at = ("127.0.0.2", PORT)
    assert run(capsys)[0] == 0
