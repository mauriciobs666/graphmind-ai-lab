"""GAL-F0080 U3, LIVE on a throwaway instance only (``-m live``): ``ccg.store.ready`` and ``ccg-falkordb.sh up`` over a real store that is restarted behind the script.

Same plumbing and rules as ``test_loader_live.py`` (``infra/ccg-falkordb.sh --throwaway up``, ``CCG_FALKORDB_PORT``, a scratch ``CCG_CONFIG_DIR``; a gate sets ``CCG_REQUIRE_LIVE=1``
and asserts ``0 skipped``). It restarts and pauses that container, so give it one of its own: users and graphs another test keeps there are lost.
"""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from loader_helpers import EMPTY_HASH, admin_password, skip_or_fail, throwaway_port
from project_helpers import ALPHA, install, two_systems

from ccg import atrest, projects, sysname
from ccg.store import acl, ready
from ccg.store import loader as L

pytestmark = pytest.mark.live
SCRIPT = Path(L.__file__).resolve().parents[2] / "infra" / "ccg-falkordb.sh"
HOST = "127.0.0.1"
LIMITS = {"TIMEOUT_MAX": 10000, "MAX_INFO_QUERIES": 0, "QUERY_MEM_CAPACITY": 268435456}


def docker(*args):
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL, check=True).stdout.strip()


@pytest.fixture(scope="module")
def instance():
    port = throwaway_port()
    if port is None:
        skip_or_fail("no throwaway instance named by CCG_FALKORDB_PORT")
    name = f"ccg-falkordb-tw-{port}"
    return SimpleNamespace(port=port, name=name, id=docker("inspect", "-f", "{{.Id}}", name), password=admin_password(), config=os.environ["CCG_CONFIG_DIR"])


@pytest.fixture
def store(instance, tmp_path, monkeypatch):
    """One known system on an instance without users or graphs, and this test's own credentials directory."""
    world = install(monkeypatch, two_systems(tmp_path))
    monkeypatch.setattr(projects, "sources", lambda env=None: (world.first,))
    monkeypatch.setenv("CCG_CONFIG_DIR", instance.config)
    monkeypatch.setenv("CCG_FALKORDB_PORT", str(instance.port))
    admin = connect(instance)
    admin.connection.flushall()
    for role in sysname.ROLES:
        admin.connection.execute_command("ACL", "DELUSER", sysname.acl_user(role, ALPHA))
    return instance


def connect(instance, username=None, password=None):
    return L.connect(HOST, instance.port, username=username, password=password or instance.password)


def load_graph(instance):
    connect(instance).select_graph(sysname.live_key(ALPHA)).query(
        "CREATE (:Snapshot {snapshotId: 's1', verdictLogOffset: 0, verdictLogHash: $h, graphModelVersion: '1', bundleSchemaVersion: '1'}), (:Marker {v: 'mine'})", {"h": EMPTY_HASH})


def marker(instance):
    return connect(instance).select_graph(sysname.live_key(ALPHA)).ro_query("MATCH (m:Marker) RETURN m.v").result_set


def limits(instance):
    c = connect(instance).connection
    return {k: int(c.execute_command("GRAPH.CONFIG", "GET", k)[1]) for k in LIMITS}


def restart(instance):
    docker("restart", instance.id)
    for _ in range(100):
        try:
            return connect(instance).connection.ping()
        except Exception:  # noqa: BLE001 - not up yet
            time.sleep(0.2)
    pytest.fail("the throwaway did not come back")


def up(instance):
    """The everyday ``up``, on the throwaway: every value it could otherwise take from the live instance is named."""
    env = {"PATH": os.environ["PATH"], "HOME": instance.config, "CCG_CONFIG_DIR": instance.config, "CCG_FALKORDB_NAME": instance.name, "CCG_FALKORDB_PORT": str(instance.port)}
    return subprocess.run(["bash", str(SCRIPT), "up"], env=env, capture_output=True, text=True, timeout=90, stdin=subprocess.DEVNULL)


def test_users_are_made_once_and_a_running_client_is_never_cut_off(store, capsys):
    assert ready.main([]) == 0 and capsys.readouterr().out == f"system={ALPHA} graph=empty\n"
    file = atrest.acl_path(ALPHA).read_bytes()
    session = connect(store, sysname.acl_user("engine", ALPHA), acl.read_credentials(ALPHA)["engine"])
    client_id = session.connection.info("server")["run_id"]
    before = [c["id"] for c in connect(store).connection.client_list() if c["user"] == sysname.acl_user("engine", ALPHA)]
    load_graph(store)
    assert ready.main([]) == 0 and capsys.readouterr().out == f"system={ALPHA} graph=present\n"
    after = [c["id"] for c in connect(store).connection.client_list() if c["user"] == sysname.acl_user("engine", ALPHA)]
    assert before and set(before) <= set(after)                          # the open session is the same one, not a reconnected one
    assert session.connection.info("server")["run_id"] == client_id and atrest.acl_path(ALPHA).read_bytes() == file


def test_a_store_restarted_behind_the_script_keeps_its_graph_gets_its_limits_back_and_is_readable_again(store, capsys):
    assert ready.main([]) == 0
    old = atrest.acl_path(ALPHA).read_bytes()
    restart(store)
    load_graph(store)
    assert limits(store) != LIMITS                                      # the premise: a restart does lose them
    r = up(store)
    assert r.returncode == 0, r.stderr
    assert limits(store) == LIMITS and marker(store) == [["mine"]] and docker("inspect", "-f", "{{.Id}}", store.name) == store.id
    capsys.readouterr()
    assert ready.main([]) == 0 and capsys.readouterr().out == f"system={ALPHA} graph=present\n"
    assert atrest.acl_path(ALPHA).read_bytes() != old                   # the restart had dropped the users


def test_a_frozen_store_is_not_ready_within_a_bound_and_nothing_is_renewed(store, capsys, monkeypatch):
    assert ready.main([]) == 0
    file = atrest.acl_path(ALPHA).read_bytes()
    capsys.readouterr()
    monkeypatch.setattr(ready, "SOCKET_TIMEOUT_S", 2)
    docker("pause", store.id)
    try:
        t = time.monotonic()
        assert ready.main([]) == 1 and time.monotonic() - t < 15
    finally:
        docker("unpause", store.id)
    assert capsys.readouterr().out == f"system={ALPHA} graph=unknown reason=store-unreachable\n"
    assert atrest.acl_path(ALPHA).read_bytes() == file and ready.main([]) == 0
