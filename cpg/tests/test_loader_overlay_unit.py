"""B3b: the loader writes a preview (``ccg_<s>__ov_<id>``) the way it writes a build key, and sets its expiry once, at creation.

``docs/plans/connected-code-graph-p3.md`` §3.2 (Lifecycle: ``EXPIRE`` set at creation and not renewed; Stamp). Fake store only."""
from __future__ import annotations

import pytest
from loader_helpers import FakeStore, snapshot_row, tiny_rows

from ccg.store import loader as L

SYSTEM = "shop"
OV = "7f3a-1"
KEY = f"ccg_{SYSTEM}__ov_{OV}"


class ExpiringStore(FakeStore):
    def expire(self, key, seconds):
        self.calls.append(("expire", key, seconds))


def _load(store=None, **kw):
    store = store or ExpiringStore()
    rows = tiny_rows(SYSTEM)
    report = L.load_overlay(store, rows, SYSTEM, OV, ttl_s=3600, **kw)
    return store, rows, report


def test_an_overlay_load_writes_only_the_overlay_key_and_reports_it():
    store, rows, report = _load()
    keys = {c[1] for c in store.calls if len(c) > 1 and isinstance(c[1], str)}
    assert keys == {KEY}
    assert report.build_key == KEY and report.snapshot_id == rows.snapshot["snapshotId"] and report.node_total > 0
    assert store.queries()[-1][2] == L.SNAPSHOT_STATEMENT          # :Snapshot last, as for a build


def test_the_expiry_is_set_once_after_the_key_exists_and_before_the_first_node():
    store, _, _ = _load()
    assert store.ops("expire") == [("expire", KEY, 3600)]
    kinds = [c[0] for c in store.calls]
    first_query = kinds.index("query")
    assert kinds.index("expire") > first_query                       # the key exists only once the first index query ran
    first_node = next(i for i, c in enumerate(store.calls) if c[0] == "query" and c[2].startswith("UNWIND"))
    assert kinds.index("expire") < first_node                        # a killed load must not leave an immortal key


@pytest.mark.parametrize("ttl", [0, -1, True, 1.5, "60"])
def test_a_ttl_that_is_not_a_positive_integer_is_refused_before_any_store_call(ttl):
    store = ExpiringStore()
    with pytest.raises(ValueError):
        L.load_overlay(store, tiny_rows(SYSTEM), SYSTEM, OV, ttl_s=ttl)
    assert store.calls == []


@pytest.mark.parametrize("bad", ["a__b", "a b", "*", "", "a/b", "x\n"])
def test_an_overlay_id_that_is_not_one_token_is_refused_before_any_store_call(bad):
    store = ExpiringStore()
    with pytest.raises(ValueError):
        L.load_overlay(store, tiny_rows(SYSTEM), SYSTEM, bad, ttl_s=60)
    assert store.calls == []


def test_an_existing_overlay_of_the_same_id_is_replaced_never_loaded_into():
    store = ExpiringStore(existing={KEY})
    L.load_overlay(store, tiny_rows(SYSTEM), SYSTEM, OV, ttl_s=60)
    assert store.ops("delete") == [("delete", KEY)]
    assert store.calls.index(("delete", KEY)) < store.calls.index(store.queries()[0])


def test_a_failed_overlay_load_removes_its_own_key_and_reraises():
    from loader_helpers import Boom, fail_at
    store = ExpiringStore(fail_on=fail_at(40))
    with pytest.raises(Boom):
        L.load_overlay(store, tiny_rows(SYSTEM), SYSTEM, OV, ttl_s=60)
    assert store.ops("delete") == [("delete", KEY)]


def test_an_overlay_load_keeps_the_stamp_properties_of_the_snapshot_row():
    rows = tiny_rows(SYSTEM)
    rows.snapshot = {**snapshot_row(SYSTEM), "overlayId": OV, "overlayChangedUnits": ["u1"]}
    store = ExpiringStore()
    L.load_overlay(store, rows, SYSTEM, OV, ttl_s=60)
    assert store.queries()[-1][3] == {"props": rows.snapshot}


def test_a_build_load_never_sets_an_expiry():
    store = ExpiringStore()
    L.load(store, tiny_rows(SYSTEM), SYSTEM)
    assert not store.ops("expire")


# ------------------------------------------------------------------------------------- keys

@pytest.mark.parametrize("key", ["ccg_shop", "ccg_shop__build_1", "ccg_shop2__ov_1", "ccg_shop__ov_", "ccg_shop__ov_a__b", "ccg_shop__ov_a*",
                                 "ccg_other__ov_1", "ccg_shop__ov_1\n", "ccg_shop:verdict_lock", "shop"])
def test_the_loader_refuses_every_overlay_key_it_does_not_own(key):
    with pytest.raises(L.LoadError, match="not owned"):
        L.owned_overlay_key(SYSTEM, key)


def test_the_loader_owns_this_systems_overlay_keys_and_a_build_key_is_not_one():
    assert L.owned_overlay_key(SYSTEM, KEY) == KEY
    with pytest.raises(L.LoadError):
        L.owned_overlay_key(SYSTEM, "ccg_shop__build_1")


class _Conn:
    def __init__(self):
        self.log = []

    def expire(self, key, seconds):
        self.log.append(("expire", key, seconds))
        return True


class _Db:
    def __init__(self):
        self.connection = _Conn()


def test_livestore_expires_only_an_overlay_or_build_key_of_its_system():
    db = _Db()
    store = L.LiveStore(db, SYSTEM)
    store.expire(KEY, 60)
    assert db.connection.log == [("expire", KEY, 60)]
    for bad in ("ccg_shop", "ccg_other__ov_1", "ccg_shop2__ov_1", "ccg_shop:verdict_lock"):
        with pytest.raises(L.LoadError, match="not owned"):
            store.expire(bad, 60)
    assert len(db.connection.log) == 1


def test_livestore_now_reaches_an_overlay_key_through_exists_and_delete_and_still_not_the_live_key():
    db = _Db()
    db.connection.exists = lambda key: db.connection.log.append(("exists", key)) or 0
    db.connection.delete = lambda key: db.connection.log.append(("delete", key))
    store = L.LiveStore(db, SYSTEM)
    assert store.exists(KEY) is False
    store.delete(KEY)
    with pytest.raises(L.LoadError):
        store.delete("ccg_shop")
    assert db.connection.log == [("exists", KEY), ("delete", KEY)]


@pytest.mark.parametrize("value", [{"id": "x"}, [{"a": 1}], [["x"]], object(), b"x"])
def test_a_snapshot_property_that_the_database_cannot_store_is_refused_before_any_store_call(value):
    rows = tiny_rows(SYSTEM)
    rows.snapshot = {**snapshot_row(SYSTEM), "overlayChangedUnits": value}
    store = ExpiringStore()
    with pytest.raises(L.LoadError, match="overlayChangedUnits"):
        L.load_overlay(store, rows, SYSTEM, OV, ttl_s=60)
    assert store.calls == []


def test_a_snapshot_property_that_is_a_list_of_strings_is_stored():
    rows = tiny_rows(SYSTEM)
    rows.snapshot = {**snapshot_row(SYSTEM), "overlayChangedUnits": ["a", "b"], "overlayBuiltAt": "2027-01-01T00:00:00Z"}
    store = ExpiringStore()
    L.load_overlay(store, rows, SYSTEM, OV, ttl_s=60)
    assert store.queries()[-1][3]["props"]["overlayChangedUnits"] == ["a", "b"]


def test_an_overlay_load_writes_the_delta_nodes_before_its_edges_and_checks_the_edge_count():
    rows = tiny_rows(SYSTEM, delta=True)
    store = ExpiringStore()
    L.load_overlay(store, rows, SYSTEM, OV, ttl_s=60)
    kinds = [c[2] for c in store.queries()]
    node = next(i for i, q in enumerate(kinds) if q == "UNWIND $rows AS r CREATE (n:RemovedPoint) SET n = r")
    edge = next(i for i, q in enumerate(kinds) if "[e:WAS_CONSUMED_BY]" in q)
    assert node < edge and "MATCH (a:RemovedPoint {removedId: r.s}) MATCH (b:CallSite {callSiteId: r.t})" in kinds[edge]
    class LosesDeltaEdge(ExpiringStore):
        def query(self, key, cypher, params=None, timeout=None):
            res = super().query(key, cypher, params, timeout)
            return type(res)(relationships_created=0) if "[e:WAS_CONSUMED_BY]" in cypher else res

    lost = LosesDeltaEdge()
    with pytest.raises(L.LoadError, match="WAS_CONSUMED_BY"):
        L.load_overlay(lost, rows, SYSTEM, OV, ttl_s=60)
