"""B4 done-condition, LIVE on a throwaway instance only (``infra/ccg-falkordb.sh --throwaway up``; ``-m live``; ``CCG_FALKORDB_PORT``, ``CCG_CONFIG_DIR`` as ``tests/test_loader_live.py``).

``docs/plans/connected-code-graph-p3.md`` §4.2 B4: a preview is created and queried through the CLI and the MCP server; a third one retires the oldest idle; a preview answer's
recipe, replayed by ``raw_query`` with its overlay id, returns the same facts, on a planted change where the live graph gives different ones; an expired id is a typed error.

The planted change: in the live graph ``A`` is called by ``C`` (``svc/c.py``); in the preview ``A`` is called by ``E`` (``svc/e.py``). The preview's rows are loaded by the
build user into ``ccg_<s>__ov_<id>`` as ``ccg.overlay`` does (the build itself, from git, is B3b's and tested there); everything after the load is the real client, CLI and MCP
server over the real engine, raw and build roles.
"""
from __future__ import annotations

import asyncio
import io
import json
import time
from types import SimpleNamespace

import pytest
from engine_answer_helpers import hexify
from engine_walk_helpers import G
from loader_helpers import snapshot_row
from test_fixture_gate_p1_ac import Underivable, replay_chains
from test_loader_live import HOST, _credentials_dir, env, instance  # noqa: F401  (fixtures)

import test_engine_answer as TA
from ccg import answer, previews, sysname
from ccg.store import loader as L
from clients.cli import main as cli
from clients.common import Client, PreviewExpired, RawRefused
from clients.mcp import server as mcp_server

pytestmark = pytest.mark.live


def preview_world():
    """The change as it is in the preview: ``E`` (not ``C``) calls ``A``."""
    g = G(unit="u1", flow=True, lang="python")
    g.unit_node("u2", flow=True, root="svc", lang="python")
    g.sym("A", "m.py::A", path="m.py", start=3, end=9)
    g.sym("E", "svc/e.py::E", path="svc/e.py", start=10, end=30, unit="u2")
    g.site("cE", "E", line=12, callee="A", path="svc/e.py", unit="u2")
    g.calls("cE", "A")
    return g


def loader_of(env, rows_for):
    """A ``preview_builder`` that loads ``rows_for(n)`` under the build user as ``ccg.overlay`` does, with the TTL ``ttl[0]``."""
    ttl = [3600]

    def build(system, change, *, store, work_root, on_id=None, **_):
        n = int(change.head)
        if on_id:
            on_id(f"ov{n}")
        graph, _ = hexify(rows_for(n))
        graph.rows.snapshot = {**snapshot_row(system, f"ov{n}"), "overlayId": f"ov{n}", "overlayChangedUnits": [], "overlayBuiltAt": "2027-01-01T00:00:00Z"}
        L.load_overlay(store, graph.rows, system, f"ov{n}", ttl_s=ttl[0])
        env.cleanup_keys.append(sysname.overlay_key(system, f"ov{n}"))
        side = SimpleNamespace(built=[], reused=[])
        return SimpleNamespace(overlay_id=f"ov{n}", changed_units=["u2"], base=side, head=side, seconds={"total": 0.0})
    build.ttl = ttl
    return build


@pytest.fixture
def live(env, tmp_path):
    live_graph, ids_ = hexify(TA.caller_world_g(flow=True))
    live_graph.rows.snapshot = snapshot_row(env.system, "live")
    report = L.load(L.LiveStore(env.build_db, env.system), live_graph.rows, env.system)
    env.admin.connection.rename(report.build_key, env.live)
    builder = loader_of(env, lambda n: preview_world())
    client = Client(env.system, host=HOST, port=env.port, work_root=tmp_path / "work", preview_builder=builder, preview_cap=2)
    return SimpleNamespace(env=env, client=client, builder=builder, ids=ids_, graph=live_graph)


def a_request(overlay=None):
    return {"useCase": "impact", "anchor": {"kind": "name", "name": "m.py::A"}, **({"overlay": overlay} if overlay else {})}


def run_cli(client, argv):
    out, err = io.StringIO(), io.StringIO()
    code = cli.main(argv, client_factory=lambda system: client, stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def mcp(client, tool, args):
    res = asyncio.run(mcp_server.build_server(lambda system: client).call_tool(tool, args))
    (content,) = res.content
    return res.isError, content.text


def callers(doc):
    return sorted(i["subject"]["qname"] for i in doc["items"])


def test_a_preview_is_created_and_asked_through_the_cli_and_the_mcp_server_and_differs_from_the_live_graph(live):
    code, out, err = run_cli(live.client, ["preview", "create", "--repo", "repo-a", "--base", "b", "--head", "1"])
    assert (code, err) == (0, "") and json.loads(out)["overlay"] == "ov1"
    live_doc = live.client.ask(a_request())
    assert callers(live_doc) == ["svc/c.py::C"] and "overlay" not in live_doc["recipe"]
    code, out, err = run_cli(live.client, ["ask", "--request", json.dumps(a_request()), "--overlay", "ov1"])
    assert (code, err) == (0, "")
    cli_doc = json.loads(out)
    assert callers(cli_doc) == ["svc/e.py::E"] and cli_doc["recipe"]["overlay"] == "ov1"
    is_error, text = mcp(live.client, "ask", {"request": a_request("ov1")})
    assert not is_error and text == out and answer.is_canonical(text.encode())
    is_error, text = mcp(live.client, "preview", {"change": {"repo": "repo-a", "base": "b", "head": "2"}})
    assert not is_error and json.loads(text)["overlay"] == "ov2"


def test_the_recipe_of_a_preview_answer_replays_through_raw_query_with_its_overlay_id_and_not_through_the_live_graph(live):
    live.client.preview_create({"repo": "repo-a", "base": "b", "head": "1"})
    doc = live.client.ask(a_request("ov1"))
    assert callers(doc) == ["svc/e.py::E"]

    def raw_overlay(text):
        return live.client.raw_query(text, overlay=doc["recipe"]["overlay"])["rows"]

    summary = replay_chains(doc, raw_overlay)
    assert summary["hops_replayed"] >= 2 and summary["first_level_sites"] == 1

    def raw_live(text):
        return live.client.raw_query(text)["rows"]
    with pytest.raises(Underivable):                                  # the same recipe on the live graph does not reproduce the preview's chains
        replay_chains(doc, raw_live)
    live_doc = live.client.ask(a_request())
    replay_chains(live_doc, raw_live)                                 # and the live answer still replays on the live graph
    with pytest.raises(Underivable):
        replay_chains(live_doc, raw_overlay)


def test_a_third_preview_retires_the_oldest_idle_and_its_key_is_gone(live):
    admin = live.env.admin.connection
    keys = [sysname.overlay_key(live.env.system, f"ov{n}") for n in (1, 2, 3)]
    live.client.preview_create({"repo": "repo-a", "base": "b", "head": "1"})
    time.sleep(1.1)
    live.client.preview_create({"repo": "repo-a", "base": "b", "head": "2"})
    time.sleep(1.1)
    live.client.ask(a_request("ov1"))                                 # ov1 is used after ov2 was created: ov2 is now the oldest idle
    assert [bool(admin.exists(k)) for k in keys] == [True, True, False]
    out = live.client.preview_create({"repo": "repo-a", "base": "b", "head": "3"})
    assert out["retired"] == ["ov2"]
    assert [bool(admin.exists(k)) for k in keys] == [True, False, True]
    with pytest.raises(PreviewExpired):
        live.client.ask(a_request("ov2"))
    assert callers(live.client.ask(a_request("ov1"))) == ["svc/e.py::E"]
    code, _, err = run_cli(live.client, ["ask", "--request", json.dumps(a_request()), "--overlay", "ov2"])
    assert code == 2 and json.loads(err)["error"]["code"] == "preview-expired"
    is_error, text = mcp(live.client, "raw_query", {"cypher": "MATCH (n) RETURN count(n)", "overlay": "ov2"})
    assert is_error and json.loads(text)["error"]["code"] == "preview-expired"


def test_an_expired_preview_is_a_typed_error_and_a_dropped_one_is_gone(live):
    live.builder.ttl[0] = 1
    live.client.preview_create({"repo": "repo-a", "base": "b", "head": "1"})
    time.sleep(2.5)
    with pytest.raises(PreviewExpired):
        live.client.ask(a_request("ov1"))
    live.builder.ttl[0] = 3600
    live.client.preview_create({"repo": "repo-a", "base": "b", "head": "2"})
    assert json.loads(run_cli(live.client, ["preview", "drop", "ov2"])[1])["dropped"] is True
    assert not live.env.admin.connection.exists(sysname.overlay_key(live.env.system, "ov2"))
    with pytest.raises(PreviewExpired):
        live.client.resolve({"kind": "name", "name": "m.py::A"}, overlay="ov2")


def test_the_preview_path_never_reads_or_writes_the_live_key(live):
    before = live.env.admin.select_graph(live.env.live).ro_query("MATCH (n) RETURN count(n)").result_set
    live.client.preview_create({"repo": "repo-a", "base": "b", "head": "1"})
    live.client.ask(a_request("ov1"))
    assert live.env.admin.select_graph(live.env.live).ro_query("MATCH (n) RETURN count(n)").result_set == before
    with pytest.raises(RawRefused):
        live.client.raw_query("CREATE (:X)", overlay="ov1")


def test_the_real_build_through_the_client_loads_a_preview_the_raw_role_reads_by_its_id(env, tmp_path):
    """``Client.preview_create`` with the shipped builder over the three-repository fixture of B3b: the key holds the head side and carries the stamp."""
    import functools

    from test_overlay_preview import REPOS, two_commits
    from test_refresh import World, make_target

    from ccg import overlay
    from ccg import refresh as RF

    world = World(tmp_path, repos=REPOS, system=env.system)
    RF.refresh(env.system, **world.kw(make_target()[0]))
    _, c1, c2 = two_commits(world, live=False)
    builder = functools.partial(overlay.build_preview, manifest=world.manifest, repo_root=world.root, keys_root=world.keys, audit_dir=world.audit)
    client = Client(env.system, host=HOST, port=env.port, work_root=world.work, preview_builder=builder, manifest=world.manifest, repo_root=world.root)
    out = client.preview_create({"repo": "r2", "base": c1, "head": c2})
    env.cleanup_keys.append(sysname.overlay_key(env.system, out["overlay"]))
    assert out["changedUnits"] and out["retired"] == [] and client._previews.ids(env.system) == [out["overlay"]]
    rows = client.raw_query("MATCH (s:Snapshot) RETURN s.overlayId, s.overlayChangedUnits", overlay=out["overlay"])["rows"]
    assert rows == [[out["overlay"], out["changedUnits"]]]
    assert client.raw_query("MATCH (u:Unit) RETURN count(u)", overlay=out["overlay"])["rows"] == [[9]]
    assert client.preview_drop(out["overlay"])["dropped"] and client._previews.ids(env.system) == []
    with pytest.raises(PreviewExpired):
        client.raw_query("RETURN 1", overlay=out["overlay"])


def test_a_change_ask_on_a_preview_answers_both_sides_for_other_repositories_and_never_touches_the_live_graph(env, tmp_path):
    """B6 B-1 (AC-19 shape) on a real store: the live graph is at a third commit; the preview's two graphs (head ``<id>``, base ``<id>-base``) are loaded by the build user as
    ``ccg.overlay.build_preview`` does (the build from git is B3b's); the change anchor + overlay is answered through the CLI and the MCP server over the real engine."""
    from test_change import Repo
    from test_clients_change_preview import M_V1, M_V2, OV, planted_commits, world as two_side_world

    repo = Repo(tmp_path / "clone")
    c0, c1, c2 = planted_commits(repo)
    live_g, _ = two_side_world(c0, deleted_present=True)
    live_g.rows.snapshot = snapshot_row(env.system, "live")
    report = L.load(L.LiveStore(env.build_db, env.system), live_g.rows, env.system)
    env.admin.connection.rename(report.build_key, env.live)
    store = L.LiveStore(env.build_db, env.system)
    for ov_id, built, present, tag in ((previews.base_id(OV), c1, True, "base"), (OV, c2, False, "head")):
        g, _ = two_side_world(built, deleted_present=present)
        g.rows.snapshot = {**snapshot_row(env.system, tag), "overlayId": ov_id, "overlayChangedUnits": [], "overlayBuiltAt": "2027-01-01T00:00:00Z"}
        L.load_overlay(store, g.rows, env.system, ov_id, ttl_s=3600)
        env.cleanup_keys.append(sysname.overlay_key(env.system, ov_id))
    client = Client(env.system, host=HOST, port=env.port, work_root=tmp_path / "work", repo_paths=lambda repo_id: repo.path)
    count = lambda: env.admin.select_graph(env.live).ro_query("MATCH (n) RETURN count(n)").result_set + env.admin.select_graph(env.live).ro_query("MATCH ()-[r]->() RETURN count(r)").result_set    # noqa: E731
    before = count()
    request = {"useCase": "impact", "anchor": {"kind": "change", "repo": "repo-a", "base": c1, "head": c2}, "overlay": OV}
    code, out, err = run_cli(client, ["ask", "--request", json.dumps(request)])
    assert code == 0, err
    doc = json.loads(out)
    assert callers(doc["answer"]) == ["job.CD", "web.CA"] and [d["qname"] for d in doc["change"]["deleted"]] == ["m.D"] and doc["change"]["preview"] == OV
    is_error, text = mcp(client, "ask", {"request": request})
    assert not is_error and text == out
    assert count() == before


def test_a_mixed_change_answer_replays_each_item_on_its_own_graph_through_the_two_overlays_of_its_recipe(env, tmp_path):
    """B6 N-2: ``job.CD`` (reached from the deleted ``D``) exists only in the preview's base graph, ``web.CA`` (from the changed ``A``) in its head graph. The recipe names both graphs
    (``overlay``, ``baseOverlay``); the head-side item derives on the head graph; the base-side item derives on the base graph and not on the head."""
    import copy

    from test_change import Repo
    from test_clients_change_preview import OV, planted_commits, world as two_side_world

    repo = Repo(tmp_path / "clone")
    c0, c1, c2 = planted_commits(repo)
    store = L.LiveStore(env.build_db, env.system)
    for ov_id, built, present, tag in ((previews.base_id(OV), c1, True, "base"), (OV, c2, False, "head")):
        g, _ = two_side_world(built, deleted_present=present)
        g.rows.snapshot = {**snapshot_row(env.system, tag), "overlayId": ov_id, "overlayChangedUnits": [], "overlayBuiltAt": "2027-01-01T00:00:00Z"}
        L.load_overlay(store, g.rows, env.system, ov_id, ttl_s=3600)
        env.cleanup_keys.append(sysname.overlay_key(env.system, ov_id))
    client = Client(env.system, host=HOST, port=env.port, work_root=tmp_path / "work", repo_paths=lambda repo_id: repo.path)
    doc = client.ask_change({"useCase": "impact", "anchor": {"kind": "change", "repo": "repo-a", "base": c1, "head": c2}, "overlay": OV})["answer"]
    recipe = doc["recipe"]
    assert (recipe["overlay"], recipe["baseOverlay"]) == (OV, previews.base_id(OV))

    def derives(item, graph):
        """Does ``item``'s chain replay on ``graph``? (``replay_chains`` over a document that holds only that item and the anchor it starts from.)"""
        sub = copy.deepcopy(doc)
        sub["items"], sub["groups"] = [item], []
        sub["interpretation"]["request"]["anchors"] = [a for a in doc["interpretation"]["request"]["anchors"] if a.get("symbolId") == item["chain"][0]["id"]]
        try:
            replay_chains(sub, lambda text: client.raw_query(text, overlay=graph)["rows"])
        except Underivable:
            return False
        return True
    where = {i["subject"]["qname"]: (derives(i, recipe["overlay"]), derives(i, recipe["baseOverlay"])) for i in doc["items"]}
    assert where["web.CA"][0] is True                                                   # the head-side item derives on the head graph (A is unchanged in the base, so it derives there too)
    assert where["job.CD"] == (False, True)                                              # the deleted symbol's consumer derives only on the base graph: the head id alone could not replay it
