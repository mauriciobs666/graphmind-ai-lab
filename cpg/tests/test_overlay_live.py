"""B3b LIVE on a throwaway instance only (``infra/ccg-falkordb.sh --throwaway up``; ``-m live``): the preview is loaded under the system's ``build`` user into
``ccg_<s>__ov_<id>``, expires, is replaced by a rebuild of the same id, and is read by the ``engine`` and ``raw`` users. Same environment and fixtures as
``tests/test_loader_live.py`` (``CCG_FALKORDB_PORT``, ``CCG_CONFIG_DIR``; ``CCG_REQUIRE_LIVE=1`` makes a missing instance a failure)."""
from __future__ import annotations

import pytest
from loader_helpers import tiny_rows
from test_loader_live import HOST, _credentials_dir, _count, env, instance  # noqa: F401  (fixtures)

from ccg import sysname
from ccg.store import acl
from ccg.store import loader as L

OV = "feed-1"


def _ttl(env, key):
    return env.admin.connection.ttl(key)


@pytest.mark.live
def test_an_overlay_loads_under_the_build_user_with_its_expiry_that_the_writes_do_not_clear(env):
    rows = tiny_rows(env.system)
    rows.snapshot = {**rows.snapshot, "overlayId": OV, "overlayChangedUnits": ["u1", "u2"], "overlayBuiltAt": "2027-01-01T00:00:00Z"}
    store = L.LiveStore(env.build_db, env.system)
    report = L.load_overlay(store, rows, env.system, OV, ttl_s=900)
    key = sysname.overlay_key(env.system, OV)
    env.cleanup_keys.append(key)
    assert report.build_key == key and not env.admin.connection.exists(env.live)
    assert 0 < _ttl(env, key) <= 900                                      # set once, early, and still there after every node, edge and constraint
    g = env.admin.select_graph(key)
    assert _count(g, "MATCH (n:Symbol) RETURN count(n)") == len(rows.nodes["Symbol"])
    assert g.ro_query("MATCH (s:Snapshot) RETURN s.overlayId, s.overlayChangedUnits, s.overlayBuiltAt").result_set == [[OV, ["u1", "u2"], "2027-01-01T00:00:00Z"]]


@pytest.mark.live
def test_a_rebuild_of_the_same_overlay_replaces_it_and_never_doubles_the_rows(env):
    store = L.LiveStore(env.build_db, env.system)
    for _ in range(2):
        L.load_overlay(store, tiny_rows(env.system), env.system, OV, ttl_s=900)
    key = sysname.overlay_key(env.system, OV)
    env.cleanup_keys.append(key)
    assert _count(env.admin.select_graph(key), "MATCH (n:Symbol) RETURN count(n)") == 2


@pytest.mark.live
def test_the_engine_and_raw_users_read_an_overlay_and_cannot_write_it(env):
    L.load_overlay(L.LiveStore(env.build_db, env.system), tiny_rows(env.system), env.system, OV, ttl_s=900)
    key = sysname.overlay_key(env.system, OV)
    env.cleanup_keys.append(key)
    pw = acl.read_credentials(env.system)
    for role in ("engine", "raw"):
        db = L.connect(HOST, env.port, username=sysname.acl_user(role, env.system), password=pw[role])
        g = db.select_graph(key)
        assert _count_ro(g) == 2
        with pytest.raises(Exception, match="(?i)permission|noperm|not allowed"):
            g.query("CREATE (:X)")


def _count_ro(g):
    return g.ro_query("MATCH (n:Symbol) RETURN count(n)").result_set[0][0]


@pytest.mark.live
def test_the_build_user_cannot_expire_or_write_the_live_key_and_the_store_refuses_it_first(env):
    store = L.LiveStore(env.build_db, env.system)
    with pytest.raises(L.LoadError, match="not owned"):
        store.expire(env.live, 10)
    with pytest.raises(Exception, match="(?i)permission|noperm|not allowed"):
        env.build_db.connection.expire(env.live, 10)


@pytest.mark.live
def test_a_real_preview_of_three_repositories_loads_its_head_side_and_the_graph_holds_the_stamp(env, tmp_path):
    from test_overlay_preview import REPOS, two_commits
    from test_refresh import World, make_target

    from ccg import overlay
    from ccg import refresh as RF

    world = World(tmp_path, repos=REPOS, system=env.system)
    RF.refresh(env.system, **world.kw(make_target()[0]))                 # the live bundle store (a fake target: the throwaway's live key stays absent)
    c0, c1, c2 = two_commits(world, live=False)
    res = overlay.build_preview(env.system, overlay.Change("r2", c1, head=c2), store=L.LiveStore(env.build_db, env.system), manifest=world.manifest,
                                repo_root=world.root, work_root=world.work, keys_root=world.keys, audit_dir=world.audit, ttl_s=900)
    env.cleanup_keys.append(res.key)
    g = env.admin.select_graph(res.key)
    assert _count(g, "MATCH (u:Unit) RETURN count(u)") == 9 and 0 < _ttl(env, res.key) <= 900
    assert g.ro_query("MATCH (s:Snapshot) RETURN s.overlayId, s.overlayBaseSnapshotId, s.overlayChangedUnits").result_set == [
        [res.overlay_id, res.base.rows.snapshot["snapshotId"], res.changed_units]]
    assert not env.admin.connection.exists(env.live)


# ---------------------------------------------------------------------------------------------- the delta (P3 D1)

def _planted_overlay_rows(system):
    """tiny_rows as the head side, with the delta of a planted change: one removed point of each kind, each with an old consumer in head
    (``CallSite1``), a dynamic reader of the removed label (``CallSite2`` on ``data:unresolved``) and one consumer of a key dangling in base."""
    from test_delta import KINDS, consumed, provided, rows_with

    from ccg import delta
    base = rows_with([(k, v) for k, v in KINDS.items()] + [("http", "GET /legacy")], [provided(k, v) for k, v in KINDS.items()],
                     [], callsites=("CallSite1", "CallSite2"))
    head = rows_with([(k, v) for k, v in KINDS.items()] + [("http", "GET /legacy"), ("data_entity", "data:unresolved")], [],
                     [consumed(k, v, "CallSite1") for k, v in KINDS.items()] + [consumed("http", "GET /legacy", "CallSite1"),
                     ("data_entity", "data:unresolved", "CallSite2", "READS", "possible", "runtime-built")], callsites=("CallSite1", "CallSite2"))
    rows = tiny_rows(system, delta=True)
    d = delta.compute(base, head)
    rows.nodes["RemovedPoint"], rows.edges[("RemovedPoint", "WAS_CONSUMED_BY", "CallSite")] = d.nodes, d.edges
    return rows, KINDS


@pytest.mark.live
def test_a_query_on_the_loaded_overlay_returns_each_removed_kind_with_its_old_consumers(env):
    rows, kinds = _planted_overlay_rows(env.system)
    L.load_overlay(L.LiveStore(env.build_db, env.system), rows, env.system, OV, ttl_s=900)
    key = sysname.overlay_key(env.system, OV)
    env.cleanup_keys.append(key)
    g = env.admin.select_graph(key)
    got = g.ro_query("MATCH (r:RemovedPoint)-[e:WAS_CONSUMED_BY]->(c:CallSite) RETURN r.kind, r.key, c.callSiteId, e.access, e.status, e.unresolved "
                     "ORDER BY r.kind, r.key, c.callSiteId").result_set
    assert {(k, v) for k, v, *_ in got} == {(k, v) for k, v in kinds.items()}                       # the four kinds, and not the dangling GET /legacy
    by = {(k, v, c): (a, s, u) for k, v, c, a, s, u in got}
    assert by[("http", "POST /orders", "CallSite1")] == ("CONSUMES", "confirmed", None)
    assert by[("mcp_tool", "lookup", "CallSite1")] == ("CONSUMES", "confirmed", None)
    assert by[("env_var", "env:DB_URL", "CallSite1")] == ("READS", "confirmed", None)
    assert by[("data_entity", "label:Order", "CallSite1")] == ("READS", "confirmed", None)
    assert by[("data_entity", "label:Order", "CallSite2")] == ("READS", "possible", True)             # the dynamic reader of the removed label
    assert len(got) == 5
    flags = dict(g.ro_query("MATCH (r:RemovedPoint) RETURN r.key, r.dynamicOnly").result_set)
    assert set(flags.values()) == {False}                                                              # every planted point has a direct consumer


@pytest.mark.live
def test_a_live_load_and_an_overlay_of_a_change_that_removes_nothing_hold_zero_delta_nodes(env):
    store = L.LiveStore(env.build_db, env.system)
    rep = L.load(store, tiny_rows(env.system), env.system)
    env.cleanup_keys.append(rep.build_key)
    assert _count(env.admin.select_graph(rep.build_key), "MATCH (n:RemovedPoint) RETURN count(n)") == 0
    L.load_overlay(store, tiny_rows(env.system), env.system, OV, ttl_s=900)
    key = sysname.overlay_key(env.system, OV)
    env.cleanup_keys.append(key)
    assert _count(env.admin.select_graph(key), "MATCH (n:RemovedPoint) RETURN count(n)") == 0
    with pytest.raises(L.LoadError, match="RemovedPoint"):
        L.load(store, _planted_overlay_rows(env.system)[0], env.system)
