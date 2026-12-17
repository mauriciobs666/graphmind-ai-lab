"""P5-1 (``docs/reviews/connected-code-graph-p1-32b-impl.md``): a failure inside a refresh after ``swap``'s ``RENAME`` leaves the new graph live.
The caller of ``Client.refresh`` (the MCP tool and the CLI) gets a typed error that says so and what to do, and the next refresh recovers.

The real ``ccg.refresh.refresh`` and the real ``ccg.store.swap.swap`` over the fake connections of ``test_refresh``."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from redis.exceptions import AuthenticationError, ResponseError, TimeoutError as RedisTimeoutError
from test_clients import run_cli, write_credentials
from test_refresh import SYSTEM, World, make_target

from ccg import atrest, sysname
from ccg import refresh as RF
from ccg.store import swap as SW
from clients.common import Client, RefreshFailed, StoreAuthError, StoreError

LIVE, LOCK = sysname.live_key(SYSTEM), sysname.lock_key(SYSTEM)


@pytest.fixture
def rig(tmp_path, monkeypatch):
    """A ``Client`` whose refresh runs the real P1-20 over one set of fake connections (``rig.fakes``) that lasts across refreshes."""
    world = World(tmp_path)
    write_credentials(SYSTEM)
    target, fakes = make_target()
    real = RF.refresh

    def refresh(system, scope=None, override=None, *, target=None, **kw):    # the client's Target wraps a real LiveStore: swap in the fake one
        return real(system, scope, override, **world.kw(rig_target), **kw)

    rig_target = target
    monkeypatch.setattr(RF, "refresh", refresh)
    return SimpleNamespace(client=Client(SYSTEM, host="h", port=16399, connect=lambda *a, **k: object()), fakes=fakes, world=world)


def boom(exc):
    def raise_(*a, **k):
        raise exc
    return raise_


def plant_replay(mp, rig, exc):
    """The verdict replay on the live key: the step right after the post-``RENAME`` stamp check."""
    def replay(conn, key, system):
        if key == LIVE:
            raise exc
        return 0
    mp.setattr(SW, "replay_verdicts", replay)


def plant_stamp(mp, rig, exc):
    """The post-``RENAME`` stamp read on live, as the verdict user."""
    mp.setattr(rig.fakes.vdb, "select_graph", boom(exc))


def plant_bad_stamp(mp, rig, exc):
    """The live graph does not carry the empty log's stamp: ``swap``'s own refusal after ``RENAME``."""
    real = rig.fakes.vdb.select_graph

    def select_graph(key):
        rig.fakes.store.stamps[key] = (7, "not-the-empty-log")
        return real(key)
    mp.setattr(rig.fakes.vdb, "select_graph", select_graph)


def plant_after_rename_lock_read(mp, rig, exc):
    conn = rig.fakes.bdb.connection
    real_rename = conn.rename

    def rename(src, dst):
        real_rename(src, dst)
        mp.setattr(conn, "get", boom(exc))
    mp.setattr(conn, "rename", rename)


def plant_release(mp, rig, exc):
    """An interrupt inside the lock release (``swap`` swallows an ``Exception`` there, never an interrupt)."""
    mp.setattr(rig.fakes.bdb.connection, "eval", boom(exc))


def plant_prune(mp, rig, exc):
    """Retention, after ``swap`` returned: only ``AtRestError`` is counted."""
    mp.setattr(atrest, "prune_unit", boom(exc))


AFTER_RENAME = [
    pytest.param(plant_bad_stamp, None, id="stamp-refused"),
    pytest.param(plant_stamp, ResponseError("Query timed out"), id="stamp-query-failed"),
    pytest.param(plant_replay, RuntimeError("replay"), id="replay-failed"),
    pytest.param(plant_replay, KeyboardInterrupt(), id="interrupt-in-replay"),
    pytest.param(plant_replay, SystemExit(1), id="exit-in-replay"),
    pytest.param(plant_after_rename_lock_read, RedisTimeoutError("t"), id="lock-read-failed"),
    pytest.param(plant_release, KeyboardInterrupt(), id="interrupt-in-release"),
    pytest.param(plant_prune, OSError("disk"), id="retention-failed"),
    pytest.param(plant_prune, KeyboardInterrupt(), id="interrupt-in-retention"),
]


@pytest.mark.parametrize("plant,exc", AFTER_RENAME)
def test_a_failure_after_the_rename_says_the_live_graph_was_replaced_and_the_next_refresh_recovers(rig, monkeypatch, plant, exc):
    with monkeypatch.context() as mp:
        plant(mp, rig, exc)
        with pytest.raises(RefreshFailed) as info:
            rig.client.refresh()
    message = str(info.value)
    assert "live graph has been replaced" in message and "run refresh again" in message
    assert rig.fakes.shared[LIVE] == "new"
    assert (LOCK in rig.fakes.shared) is (plant is plant_release)
    rig.fakes.shared.pop(LOCK, None)                                  # an unreleased lock lapses by its ttl
    assert rig.client.refresh()["snapshotId"]


def applied_then(exc):
    """``RENAME`` reaches the server and runs; the reply is lost."""
    def plant(mp, conn):
        real = conn.rename

        def rename(src, dst):
            real(src, dst)
            raise exc
        mp.setattr(conn, "rename", rename)
    return plant


@pytest.mark.parametrize("exc", [RedisTimeoutError("t"), KeyboardInterrupt()], ids=["timeout", "interrupt"])
def test_a_rename_with_no_reply_says_the_live_graph_may_have_been_replaced(rig, monkeypatch, exc):
    with monkeypatch.context() as mp:
        applied_then(exc)(mp, rig.fakes.bdb.connection)
        with pytest.raises(RefreshFailed) as info:
            rig.client.refresh()
    assert "may have been replaced" in str(info.value) and "run refresh again" in str(info.value)
    assert rig.client.refresh()["snapshotId"]


def test_a_rename_the_server_refused_claims_no_replacement(rig, monkeypatch):
    monkeypatch.setattr(rig.fakes.bdb.connection, "rename", boom(ResponseError("NOPERM")))
    with pytest.raises(StoreError) as info:
        rig.client.refresh()
    assert "replaced" not in str(info.value) and rig.fakes.shared[LIVE] == "old"


@pytest.mark.parametrize("exc", [RuntimeError("x"), KeyboardInterrupt()], ids=["error", "interrupt"])
def test_a_failure_before_the_rename_is_reported_as_before(rig, monkeypatch, exc):
    monkeypatch.setattr(SW, "replay_verdicts", boom(exc))              # the first call is the pre-RENAME replay
    with pytest.raises(StoreError if isinstance(exc, Exception) else KeyboardInterrupt) as info:
        rig.client.refresh()
    assert "replaced" not in str(info.value) and rig.fakes.shared[LIVE] == "old"


def test_a_credential_refused_after_the_rename_keeps_its_code_and_says_the_live_graph_was_replaced(rig, monkeypatch):
    plant_stamp(monkeypatch, rig, AuthenticationError("bad password: hunter2"))
    with pytest.raises(StoreAuthError) as info:
        rig.client.refresh()
    message = str(info.value)
    assert "live graph has been replaced" in message and "credential" in message and "run refresh again" in message
    assert "hunter2" not in message


def test_the_cli_prints_the_typed_payload_for_an_interrupt_after_the_rename(rig, monkeypatch):
    plant_replay(monkeypatch, rig, KeyboardInterrupt())
    code, out, err = run_cli(["refresh"], rig.client)
    error = json.loads(err)["error"]
    assert (code, out, error["code"]) == (2, "", "refresh-failed") and "live graph has been replaced" in error["message"]


@pytest.mark.parametrize("exc", [RuntimeError("replay"), KeyboardInterrupt()], ids=["error", "interrupt"])
def test_refresh_itself_raises_what_it_always_did_and_marks_the_swap_result(tmp_path, monkeypatch, exc):
    """``gate_run`` calls ``ccg.refresh.refresh`` and classifies by exception type: only the client turns a failure into its own error."""
    target, fakes = make_target()
    plant_replay(monkeypatch, None, exc)
    swapped = SW.SwapResult()
    with pytest.raises(type(exc)) as info:
        RF.refresh(SYSTEM, **World(tmp_path).kw(target), swap_result=swapped)
    assert info.value is exc and swapped.renamed is True


def test_report_failed(rig, monkeypatch):
    monkeypatch.setattr(RF.RefreshReport, "lines", boom(RuntimeError("r")))
    with pytest.raises(RefreshFailed, match="live graph has been replaced"):
        rig.client.refresh()


def test_lock_lost_before_rename(rig, monkeypatch):
    def replay(conn, key, system):
        rig.fakes.shared[LOCK] = "someone-else"
        return 0
    monkeypatch.setattr(SW, "replay_verdicts", replay)
    with pytest.raises(StoreError) as info:
        rig.client.refresh()
    assert "replaced" not in str(info.value) and rig.fakes.shared[LIVE] == "old"
