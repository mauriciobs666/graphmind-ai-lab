"""M-5 — the single-flight lock is inside ``ccg.refresh.refresh``: the CLI, the MCP tool and the scripts share it (offline, fakes)."""
from __future__ import annotations

import fcntl
import os
import threading
from types import SimpleNamespace

import pytest
from test_refresh import SYSTEM, FakeBroker, failing, make_target, spies, world  # noqa: F401 - fixtures

from ccg import atrest
from ccg import refresh as RF
from clients import common
from clients.common import Client, RefreshFailed, RefreshRunning


def hold(w):
    """Hold the refresh lock of ``SYSTEM`` in ``w``'s work directory as another process would (its own open file description)."""
    fd = os.open(w.work / RF.lock_name(SYSTEM), os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)
    return fd


def test_a_refresh_while_another_holds_the_lock_is_typed_and_does_nothing(world, spies):
    fd = hold(world)
    target, fakes = make_target()
    with pytest.raises(RF.RefreshRunning, match="^refresh-running") as e:
        RF.refresh(SYSTEM, **world.kw(target))
    os.close(fd)
    assert isinstance(e.value, RF.RefreshError) and spies.calls == []
    assert fakes.store.calls == [] and not list(world.work.glob("bundles/**/*.bundle*"))


def test_a_refused_refresh_opens_no_broker_run(world, spies):
    fd = hold(world)
    try:
        with pytest.raises(RF.RefreshRunning):
            RF.refresh(SYSTEM, None, "local", **world.kw(make_target()[0], broker=FakeBroker(spies.calls)))
    finally:
        os.close(fd)
    assert spies.calls == []                                               # no policy record for a run that never started


def test_the_lock_is_released_after_a_refresh_and_after_a_failed_one(world):
    RF.refresh(SYSTEM, **world.kw(make_target()[0]))

    def boom(unit, repo, commit, system, ctx):
        raise RuntimeError("a caller bug")

    with pytest.raises(RuntimeError):
        RF.refresh(SYSTEM, **world.kw(make_target()[0], build=boom))
    RF.refresh(SYSTEM, **world.kw(make_target()[0]))                       # neither left it held


def test_the_lock_is_per_system(world):
    other = os.open(world.work / RF.lock_name("another"), os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(other, fcntl.LOCK_EX)
    try:
        RF.refresh(SYSTEM, **world.kw(make_target()[0]))
    finally:
        os.close(other)


def test_two_concurrent_refreshes_the_second_is_typed_and_deletes_no_key(world):
    entered, release = threading.Event(), threading.Event()
    real = failing()

    def slow(unit, repo, commit, system, ctx):
        entered.set()
        assert release.wait(30)
        return real(unit, repo, commit, system, ctx)

    t1, f1 = make_target()
    t2, f2 = make_target()
    out = {}
    th = threading.Thread(target=lambda: out.setdefault("first", RF.refresh(SYSTEM, **world.kw(t1, build=slow))))
    th.start()
    try:
        assert entered.wait(30)
        with pytest.raises(RF.RefreshRunning):
            RF.refresh(SYSTEM, **world.kw(t2))
    finally:
        release.set()
        th.join(60)
    assert "first" in out and f2.store.calls == [] and not any(c[0] == "delete" for c in f2.store.calls)


def test_the_lock_file_is_not_inherited_by_children(world):
    seen = {}

    def build(unit, repo, commit, system, ctx):
        fds = [f for f in os.listdir("/proc/self/fd") if os.path.exists(f"/proc/self/fd/{f}") and os.path.realpath(f"/proc/self/fd/{f}").endswith(RF.lock_name(SYSTEM))]
        seen["fds"] = fds
        flags = [open(f"/proc/self/fdinfo/{f}").read() for f in fds]
        seen["cloexec"] = all(int(next(l for l in t.splitlines() if l.startswith("flags:")).split()[1], 8) & os.O_CLOEXEC for t in flags)
        return failing_build(unit, repo, commit, system, ctx)

    failing_build = failing()
    RF.refresh(SYSTEM, **world.kw(make_target()[0], build=build))
    assert seen["fds"] and seen["cloexec"]


def test_the_client_path_reports_refresh_running_not_a_build(world, monkeypatch):
    """``Client.refresh`` (CLI and MCP) goes through ``ccg.refresh.refresh``, so it is locked too; its error message begins ``refresh-running`` (the scripts map that to exit 75)."""
    monkeypatch.setattr(common, "_credential", lambda system, role: "pw", raising=True)
    target, fakes = make_target()
    real = RF.refresh
    monkeypatch.setattr(RF, "refresh", lambda system, scope=None, **kw: real(system, scope, **{**kw, **world.kw(target)}))
    c = Client(SYSTEM, host="127.0.0.1", port=16399, connect=lambda *a, **k: SimpleNamespace())
    fd = hold(world)
    try:
        with pytest.raises(RefreshRunning, match="^refresh-running") as e:
            c.refresh(None)
    finally:
        os.close(fd)
    assert e.value.code == "refresh-running" and not isinstance(e.value, RefreshFailed)
    assert fakes.store.calls == []
