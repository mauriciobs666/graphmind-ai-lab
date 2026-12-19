"""B6 M-3 / M-7 and the B8 client items (``docs/reviews/connected-code-graph-p3-b-impl.md``): the preview lifecycle through the client, offline.

The record is made BEFORE anything of a preview is written (state ``building``), the cap is applied before the load, a crash leaves a record the next create retires, a lost
record leaves an area the next create reconciles, and a current preview of the same id is returned untouched. A preview holds two graphs (head key and ``-base`` key); every
retirement covers both. ``previewCap`` comes from the manifest. ``Client.refresh`` reports a running refresh as ``refresh-running`` and the CLI exits 75.

    cd cpg && .venv/bin/python -m pytest tests/test_preview_lifecycle.py
"""
from __future__ import annotations

import json
import os
import threading
import time
from types import SimpleNamespace

import pytest
from test_clients import SYSTEM, run_cli, write_credentials
from test_manifest import good, write

from ccg import previews, sysname
from ccg import refresh as refresh_mod
from clients import common
from clients.common import Client, PreviewFailed, RefreshRunning

DEAD_PID = 2 ** 22 + 12345                                   # above pid_max on a default kernel; checked in the fixture below


def key(ov):
    return sysname.overlay_key(SYSTEM, ov)


class Store:
    """A fake store: a set of keys, ``exists``/``delete`` through ``.connection`` (as ``L.LiveStore`` reaches them); ``peak`` is the most keys it ever held."""

    def __init__(self):
        self.keys, self.peak, self.refuse_delete = set(), 0, False
        self.connection = self

    def add(self, k):
        self.keys.add(k)
        self.peak = max(self.peak, len(self.keys))

    def delete(self, k):
        if self.refuse_delete:
            raise RuntimeError("down")
        self.keys.discard(k)

    def exists(self, k):
        return k in self.keys


class Builder:
    """Stands for ``build_preview``: ``on_id`` first, then the base key, the area, the head key (``hook(stage)`` runs between), as the real build orders them."""

    fixed_id = None                                               # a range and a patch of one change get the same id (it is derived from the trees)

    def __init__(self, store, hook=None):
        self.store, self.hook, self.runs = store, hook, 0

    def __call__(self, system, change, *, store, work_root, on_id=None, **_):
        ov = self.fixed_id or f"ov{change.head or 'patch'}"
        on_id(ov)
        self.runs += 1
        previews.area(work_root, ov).mkdir(parents=True, exist_ok=True)
        self.store.add(key(previews.base_id(ov)))
        self.hook and self.hook("after-base", ov)
        self.store.add(key(ov))
        self.hook and self.hook("after-head", ov)
        return SimpleNamespace(overlay_id=ov, changed_units=["u1"], base=SimpleNamespace(built=["u1"], reused=[]), head=SimpleNamespace(built=["u1"], reused=[]), seconds={})


def make(tmp_path, cap=2, hook=None, store=None):
    write_credentials()
    store = store or Store()
    builder = Builder(store, hook)
    c = Client(SYSTEM, host="127.0.0.1", port=16399, connect=lambda *a, **k: SimpleNamespace(connection=store), work_root=tmp_path / "work", preview_cap=cap,
               preview_builder=builder, clock=lambda: time.time())
    c._store = store
    return c, store, builder


def create(c, head):
    return c.preview_create({"repo": "r1", "base": "b0", "head": head})


def entry(c, ov):
    return json.loads(c._previews.path.read_text()).get(SYSTEM, {}).get(ov)


@pytest.fixture(autouse=True)
def _dead_pid_is_dead():
    assert not previews.pid_alive(DEAD_PID)


# ------------------------------------------------------------------------------------------------------------------ M-3: record first

def test_the_preview_is_recorded_building_before_the_first_write_to_the_store(tmp_path):
    states = []
    c, store, builder = make(tmp_path)
    builder.hook = lambda stage, ov: states.append((stage, len(store.keys), (entry(c, ov) or {}).get("state")))
    create(c, "h1")
    assert states == [("after-base", 1, "building"), ("after-head", 2, "building")]
    assert entry(c, "ovh1")["state"] == "ready" and entry(c, "ovh1")["changed"] == ["u1"] and "pid" not in entry(c, "ovh1")


def test_a_failure_after_the_head_load_retires_both_keys_area_and_record(tmp_path):
    def boom(stage, ov):
        if stage == "after-head":
            raise RuntimeError("late failure")
    c, store, _ = make(tmp_path, hook=boom)
    with pytest.raises(PreviewFailed):
        create(c, "h1")
    assert store.keys == set() and entry(c, "ovh1") is None and not previews.area(tmp_path / "work", "ovh1").exists()


def test_an_interrupt_between_the_two_loads_leaves_neither_key(tmp_path):
    def kill(stage, ov):
        if stage == "after-base":
            raise KeyboardInterrupt
    c, store, _ = make(tmp_path, hook=kill)
    with pytest.raises(KeyboardInterrupt):
        create(c, "h1")
    assert store.keys == set() and entry(c, "ovh1") is None


def test_a_cleanup_the_store_refuses_leaves_an_ownerless_record_the_next_create_retires(tmp_path):
    def late(stage, ov):
        if stage == "after-head":
            c._store.refuse_delete = True
            raise RuntimeError("late failure")
    c, store, builder = make(tmp_path, hook=late)
    with pytest.raises(PreviewFailed):
        create(c, "h1")
    assert entry(c, "ovh1")["pid"] == 0 and len(store.keys) == 2
    store.refuse_delete, builder.hook = False, None
    out = create(c, "h2")
    assert out["retired"] == ["ovh1"] and store.keys == {key("ovh2"), key("ovh2-base")} and entry(c, "ovh1") is None


def test_a_process_killed_between_load_and_register_is_retired_by_the_next_create(tmp_path):
    """The record exists from before the build, so a kill -9 (planted here: a building entry of a dead pid, both keys, an area) is a recorded orphan, not an invisible one."""
    c, store, _ = make(tmp_path)
    c._previews.begin(SYSTEM, "ovdead", now=time.time(), ttl_s=3600, pid=DEAD_PID)
    previews.area(tmp_path / "work", "ovdead").mkdir(parents=True)
    store.add(key("ovdead"))
    store.add(key("ovdead-base"))
    out = create(c, "h1")
    assert out["retired"] == ["ovdead"] and store.keys == {key("ovh1"), key("ovh1-base")}
    assert entry(c, "ovdead") is None and not previews.area(tmp_path / "work", "ovdead").exists()


def test_a_crash_between_the_two_loads_leaves_a_base_key_the_next_create_deletes(tmp_path):
    c, store, _ = make(tmp_path)
    c._previews.begin(SYSTEM, "ovhalf", now=time.time(), ttl_s=3600, pid=DEAD_PID)
    store.add(key("ovhalf-base"))                                       # the head key was never loaded
    create(c, "h1")
    assert key("ovhalf-base") not in store.keys and entry(c, "ovhalf") is None


# ------------------------------------------------------------------------------------------------------------------ M-3: the cap

def test_the_cap_is_applied_before_the_new_preview_loads_anything(tmp_path):
    at_load = []
    c, store, builder = make(tmp_path, cap=2)
    create(c, "h1")
    create(c, "h2")
    builder.hook = lambda stage, ov: at_load.append((stage, sorted(store.keys))) if stage == "after-base" else None
    create(c, "h3")
    stage, keys = at_load[0]
    assert len(keys) == 3 and key("ovh1") not in keys and key("ovh1-base") not in keys          # h1 (oldest) was gone before h3's head key was written


def test_two_creators_at_the_cap_never_hold_more_than_cap_previews(tmp_path):
    """Both creators are held between their base and head loads: each has already been recorded and has already retired its victim."""
    barrier = threading.Barrier(2, timeout=10)
    c, store, builder = make(tmp_path, cap=2)
    create(c, "h1")
    create(c, "h2")
    builder.hook = lambda stage, ov: barrier.wait() if stage == "after-base" else None
    errors = []

    def run(h):
        try:
            create(c, h)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
    ts = [threading.Thread(target=run, args=(h,)) for h in ("h3", "h4")]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errors
    assert sorted(c._previews.ids(SYSTEM)) == ["ovh3", "ovh4"] and len(store.keys) == 4
    assert store.peak <= 2 * 2                                          # cap previews of two keys each: never a third


def test_a_create_that_finds_every_slot_in_a_live_build_is_refused_and_touches_nothing(tmp_path):
    c, store, _ = make(tmp_path, cap=1)
    c._previews.begin(SYSTEM, "ovbusy", now=time.time(), ttl_s=3600)           # this very process: alive
    store.add(key("ovbusy"))
    with pytest.raises(PreviewFailed, match="being built"):
        create(c, "h1")
    assert store.keys == {key("ovbusy")} and entry(c, "ovbusy")["state"] == "building" and entry(c, "ovh1") is None


def test_the_same_id_being_built_by_a_live_process_is_refused(tmp_path):
    c, store, builder = make(tmp_path)
    c._previews.begin(SYSTEM, "ovh1", now=time.time(), ttl_s=3600)
    with pytest.raises(PreviewFailed, match="being built"):
        create(c, "h1")
    assert builder.runs == 0


# ------------------------------------------------------------------------------------------------------------------ M-3: reconcile, same id

def test_a_lost_record_with_an_area_and_keys_is_reconciled_at_the_next_create(tmp_path):
    c, store, _ = make(tmp_path)
    create(c, "h1")
    c._previews.path.unlink()                                          # state.json deleted: ovh1 is invisible to the cap
    out = create(c, "h2")
    assert out["retired"] == []
    assert key("ovh1") not in store.keys and key("ovh1-base") not in store.keys and not previews.area(tmp_path / "work", "ovh1").exists()
    assert previews.area(tmp_path / "work", "ovh2").exists() and c._previews.ids(SYSTEM) == ["ovh2"]


def test_a_dead_builds_scratch_directory_is_swept_and_a_fresh_one_is_not(tmp_path):
    c, _, _ = make(tmp_path)
    d = previews.previews_dir(tmp_path / "work")
    old, fresh = d / "tmpold1", d / "tmpnew1"
    old.mkdir()
    fresh.mkdir()
    os.utime(old, (1, 1))
    create(c, "h1")
    assert not old.exists() and fresh.exists()


def test_a_scratch_directory_is_not_swept_while_another_live_build_is_recorded(tmp_path):
    """N-3: a patch preview's head side reads its scratch directory for as long as its build runs; its directory is not told from a dead build's, so none is swept then."""
    c, _, _ = make(tmp_path)
    c._previews.begin(SYSTEM, "ovother", now=time.time(), ttl_s=3600)           # a live build (this process's pid) of another preview
    old = previews.previews_dir(tmp_path / "work") / "tmpold2"
    old.mkdir()
    os.utime(old, (1, 1))
    create(c, "h1")
    assert old.exists()
    c._previews.abandon(SYSTEM, "ovother")                                      # its owner is gone: now it is a dead build's
    create(c, "h2")
    assert not old.exists()


def test_a_same_id_create_of_a_current_preview_returns_it_and_deletes_nothing(tmp_path):
    c, store, builder = make(tmp_path)
    create(c, "h1")
    deleted = []
    orig = store.delete
    store.delete = lambda k: (deleted.append(k), orig(k))
    builder.runs = 0
    out = create(c, "h1")
    assert out["overlay"] == "ovh1" and out["current"] is True and out["changedUnits"] == ["u1"] and out["retired"] == []
    assert builder.runs == 0 and deleted == [] and store.keys == {key("ovh1"), key("ovh1-base")}


def test_a_same_id_create_whose_graphs_are_gone_from_the_store_builds_again(tmp_path):
    c, store, builder = make(tmp_path)
    create(c, "h1")
    store.keys.clear()                                                  # the store restarted
    builder.runs = 0
    out = create(c, "h1")
    assert builder.runs == 1 and "current" not in out and store.keys == {key("ovh1"), key("ovh1-base")}


def test_a_current_preview_with_only_one_of_its_two_graphs_is_built_again(tmp_path):
    c, store, builder = make(tmp_path)
    create(c, "h1")
    store.keys.discard(key("ovh1-base"))
    builder.runs = 0
    create(c, "h1")
    assert builder.runs == 1 and key("ovh1-base") in store.keys


def test_dropping_the_base_graphs_id_drops_the_whole_preview(tmp_path):
    """N-4: ``<id>-base`` is the second graph of the preview ``<id>``, not a preview of its own."""
    c, store, _ = make(tmp_path)
    create(c, "h1")
    out = c.preview_drop("ovh1-base")
    assert out == {"overlay": "ovh1", "dropped": True}
    assert store.keys == set() and c._previews.ids(SYSTEM) == [] and not previews.area(tmp_path / "work", "ovh1").exists()


def test_a_preview_created_from_a_patch_records_the_patchs_digest_and_one_from_a_range_does_not(tmp_path):
    import hashlib
    c, _, _ = make(tmp_path)
    text = "--- a/x\n+++ b/x\n"
    c.preview_create({"repo": "r1", "base": "b0", "patch": text})
    assert c._previews.patch_sha(SYSTEM, "ovpatch") == hashlib.sha256(text.encode()).hexdigest()
    create(c, "h1")
    assert c._previews.patch_sha(SYSTEM, "ovh1") is None


def test_a_create_in_the_other_change_form_replaces_the_preview_instead_of_returning_it(tmp_path):
    """QA D-1: a range and a patch of one change share an id; a preview built from one is not what the other form is asked against, so it is built again (both old keys removed first)."""
    c, store, builder = make(tmp_path)
    builder.fixed_id = "ovsame"
    deleted = []
    orig = store.delete
    store.delete = lambda k: (deleted.append(k), orig(k))
    text = "--- a/x\n+++ b/x\n"
    create(c, "h1")
    out = c.preview_create({"repo": "r1", "base": "b0", "patch": text})
    assert "current" not in out and builder.runs == 2
    assert deleted == [key("ovsame"), key("ovsame-base")] and store.keys == {key("ovsame"), key("ovsame-base")}
    assert c._previews.patch_sha(SYSTEM, "ovsame") is not None and c._previews.ids(SYSTEM) == ["ovsame"]
    assert c.preview_create({"repo": "r1", "base": "b0", "patch": text})["current"] is True        # the same form again: current
    out = create(c, "h1")                                                                        # back to the range form: built again, the patch digest gone
    assert "current" not in out and builder.runs == 3 and c._previews.patch_sha(SYSTEM, "ovsame") is None
    assert create(c, "h1")["current"] is True


def test_a_finished_preview_expires_from_the_end_of_its_build(tmp_path):
    ticks = iter([100.0, 5000.0, 5001.0, 5002.0, 5003.0, 5004.0])
    c, _, _ = make(tmp_path)
    c._clock = lambda: next(ticks)
    create(c, "h1")
    assert entry(c, "ovh1")["expiresAt"] == 5000.0 + 24 * 3600


# ------------------------------------------------------------------------------------------------------------------ M-7

def test_the_cap_comes_from_the_manifests_policy(tmp_path, monkeypatch):
    doc = good()
    doc["repos"][0]["policy"]["previewCap"] = 3
    monkeypatch.setattr(common, "DEFAULT_MANIFEST", write(tmp_path, doc))
    write_credentials()
    store = Store()
    c = Client(SYSTEM, host="127.0.0.1", port=16399, connect=lambda *a, **k: SimpleNamespace(connection=store), work_root=tmp_path / "work",
               preview_builder=Builder(store))
    outs = [create(c, h) for h in ("h1", "h2", "h3")]
    assert [o["retired"] for o in outs] == [[], [], []] and len(c._previews.ids(SYSTEM)) == 3
    assert create(c, "h4")["retired"] == ["ovh1"]


def test_a_manifest_that_is_unusable_or_another_systems_gives_the_default_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "DEFAULT_MANIFEST", tmp_path / "missing.yaml")
    assert common.system_preview_cap(SYSTEM) == previews.DEFAULT_CAP
    doc = good()
    doc["repos"][0]["policy"]["previewCap"] = 5
    monkeypatch.setattr(common, "DEFAULT_MANIFEST", write(tmp_path, doc))
    assert common.system_preview_cap("other") == previews.DEFAULT_CAP and common.system_preview_cap(SYSTEM) == 5


def test_the_strictest_repository_cap_wins(tmp_path, monkeypatch):
    doc = good()
    doc["repos"][0]["policy"]["previewCap"] = 4
    doc["repos"].append({"repoId": "Other", "path": "o", "policy": {"egress": "local-only", "previewCap": 1}})
    monkeypatch.setattr(common, "DEFAULT_MANIFEST", write(tmp_path, doc))
    assert common.system_preview_cap(SYSTEM) == 1


# ------------------------------------------------------------------------------------------------------------------ B8: refresh-running

def test_a_running_refresh_is_the_typed_refresh_running_error_and_the_cli_exits_75(monkeypatch):
    write_credentials()
    monkeypatch.setattr(refresh_mod, "refresh", lambda *a, **k: (_ for _ in ()).throw(refresh_mod.RefreshRunning("refresh-running: another refresh of this system holds the lock; nothing was run")))
    c = Client(SYSTEM, host="127.0.0.1", port=16399, connect=lambda *a, **k: SimpleNamespace())
    with pytest.raises(RefreshRunning) as e:
        c.refresh()
    assert e.value.payload()["error"]["code"] == "refresh-running"
    code, out, err = run_cli(["refresh"], c)
    assert (code, out) == (75, "") and json.loads(err)["error"]["code"] == "refresh-running" and "refresh-running" in err


def test_other_refresh_failures_still_exit_2(monkeypatch):
    write_credentials()
    monkeypatch.setattr(refresh_mod, "refresh", lambda *a, **k: (_ for _ in ()).throw(refresh_mod.RefreshError("no unit left")))
    code, _, err = run_cli(["refresh"], Client(SYSTEM, host="127.0.0.1", port=16399, connect=lambda *a, **k: SimpleNamespace()))
    assert code == 2 and json.loads(err)["error"]["code"] == "refresh-failed"


def test_a_record_is_expired_exactly_from_its_recorded_expiry_and_an_unrecorded_id_never_is(tmp_path):
    p = previews.Previews(tmp_path)
    p.begin(SYSTEM, "aaaa1111", now=10.0, ttl_s=100)
    assert p.expired(SYSTEM, "aaaa1111", now=109.0) is False
    assert p.expired(SYSTEM, "aaaa1111", now=110.0) is True and p.expired(SYSTEM, "aaaa1111", now=500.0) is True
    assert p.expired(SYSTEM, "bbbb2222", now=500.0) is False                                  # not recorded: the graph answers for it, not the record
    assert p.expired("other", "aaaa1111", now=500.0) is False                                 # a record of another system is not this system's
