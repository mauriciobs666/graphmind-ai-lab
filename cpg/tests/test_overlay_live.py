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
