"""P3 D2b LIVE on a throwaway instance only (``infra/ccg-falkordb.sh --throwaway up``; ``-m live``; ``CCG_REQUIRE_LIVE=1``): the review's reads (``docs/plans/connected-code-graph-p3.md`` §3.4) run
through ``CypherReader.read`` by name as the ``engine`` role over real overlay graphs, and the ``raw`` role reads the delta label. Same environment as ``tests/test_overlay_live.py``."""
from __future__ import annotations

import pytest
from loader_helpers import tiny_rows
from test_loader_live import HOST, _credentials_dir, env, instance  # noqa: F401  (fixtures)

from ccg import sysname
from ccg.engine.reader import CypherReader
from ccg.store import acl
from ccg.store import loader as L

BASE_OV = "feed-1-base"
pytestmark = pytest.mark.live


def role_db(env, role):
    pw = acl.read_credentials(env.system)
    return L.connect(HOST, env.port, username=sysname.acl_user(role, env.system), password=pw[role])


def reader_of(env, overlay):
    return CypherReader(role_db(env, "engine"), env.system, overlay=overlay)


def load(env, rows, overlay):
    L.load_overlay(L.LiveStore(env.build_db, env.system), rows, env.system, overlay, ttl_s=900)
    env.cleanup_keys.append(sysname.overlay_key(env.system, overlay))


# ------------------------------------------------------------------------------------------------ the two checks the plan left unverified

def test_a_graph_with_no_removed_point_label_answers_the_delta_read_with_no_rows_for_the_engine_and_the_raw_role(env):
    load(env, tiny_rows(env.system), BASE_OV)                                          # no delta label was ever created in this graph
    assert reader_of(env, BASE_OV).read("review_delta") == []
    raw = role_db(env, "raw").select_graph(sysname.overlay_key(env.system, BASE_OV))
    assert raw.ro_query("MATCH (r:RemovedPoint) RETURN r.kind").result_set == []         # nor does the raw role (no label allow-list of its own) refuse the unknown label


def test_the_unwind_pairs_where_form_returns_the_points_it_names_and_only_those(env):
    rows = tiny_rows(env.system)
    rows.nodes["ContractPoint"] += [{"cpId": "a1", "kind": "http", "key": "GET /a", "keyNorm": "GET /a"}, {"cpId": "a2", "kind": "env_var", "key": "env:X", "keyNorm": "env:X"},
                                    {"cpId": "a3", "kind": "http", "key": "GET /b", "keyNorm": "GET /b"}]
    for entry in rows.nodes["ConfigEntry"]:
        entry.update(keyPath=f"services.a.environment.{entry['entryId']}", repoId="repo-a", path="compose.yaml", line=3)
    rows.edges[("ConfigEntry", "WRITES", "ContractPoint")] = [{"s": "ConfigEntry1", "t": "a2", "p": {"status": "confirmed", "reason": "key-match"}},
                                                              {"s": "ConfigEntry2", "t": "a3", "p": {"status": "possible", "reason": "example-config"}}]
    rows.nodes["Link"][0].update(status="confirmed", reason="binding-confirmed")
    rows.nodes["Link"][1].update(status="possible", reason="port-shared")                                                              # a weaker link on the same point
    rows.edges[("Link", "ON", "ContractPoint")] = [{"s": "Link1", "t": "a1"}, {"s": "Link2", "t": "a1"}]
    rows.edges[("Link", "BOUND_BY", "ConfigEntry")] = [{"s": "Link1", "t": "ConfigEntry1", "p": {"siteId": "CallSite1", "ord": 0}},
                                                       {"s": "Link2", "t": "ConfigEntry2", "p": {"siteId": "CallSite1", "ord": 0}}]
    load(env, rows, BASE_OV)
    r = reader_of(env, BASE_OV)
    pairs = [["http", "GET /a"], ["env_var", "env:X"], ["http", "GET /b"], ["http", "GET /nope"]]
    bound = r.read("review_wiring_bound", {"pairs": pairs})
    assert [(row[0], row[1], row[2]) for row in bound] == [("http", "GET /a", "ConfigEntry1"), ("http", "GET /a", "ConfigEntry2")]   # the pair's kind and key both select (env:X is no http point, a possible write is none)
    assert sorted((row[2], row[7], row[8]) for row in bound) == [("ConfigEntry1", "confirmed", "binding-confirmed"), ("ConfigEntry2", "possible", "port-shared")]   # the link's own status and reason
    writes = r.read("review_wiring_writes", {"pairs": pairs})
    assert [(row[0], row[1], row[2]) for row in writes] == [("env_var", "env:X", "ConfigEntry1")]        # the possible (example) write of GET /b is no wiring
    assert r.read("review_wiring_bound", {"pairs": [["env_var", "GET /a"]]}) == []                       # kind and key are matched together, not each alone
    assert r.read("review_wiring_writes", {"pairs": [["http", "env:X"]]}) == []                          # the key of an environment point under another kind names no point written by an entry
    assert r.read("review_wiring_head", {"ids": ["ConfigEntry1", "ConfigEntry9"]}) == [("ConfigEntry1",)]


# ------------------------------------------------------------------------------------------------ the planted removal, through the real link() and build_rows, read from two loaded overlays

def test_the_planted_removal_is_read_from_the_two_loaded_overlays_as_the_in_memory_reader_reads_it(env, tmp_path):
    from loader_helpers import snapshot_row
    from review_helpers import KEY, LAUNCH, PLANTED_WIRING, planted_removal

    from ccg.engine import review
    base, head = planted_removal(tmp_path)
    for rows, ov in ((base, BASE_OV), (head, "feed-1")):
        rows.snapshot = {**snapshot_row(env.system, ov), "overlayId": ov, "overlayChangedUnits": [], "overlayBuiltAt": "2027-01-01T00:00:00Z"}
        load(env, rows, ov)
    hr, br = reader_of(env, "feed-1"), reader_of(env, BASE_OV)
    brokens = review.broken_contracts(hr.read("review_delta"))
    assert [(b["kind"], b["key"], b["dynamicOnly"], [(c["access"], c["status"], c["reason"]) for c in b["consumers"]]) for b in brokens] == [
        ("http", KEY, False, [("CONSUMES", "confirmed", "key-match")])]
    wiring = review.read_wiring(hr, br, brokens)
    assert [(r["entry"]["entryId"], r["entry"]["keyPath"], r["entry"]["line"], r["via"], r["stillWired"], r["status"], r["reason"]) for r in wiring] == PLANTED_WIRING
    assert LAUNCH not in {r["entry"]["entryId"] for r in wiring}
    assert br.read("review_delta") == []                                                                       # the base overlay holds no delta


def test_every_entry_of_a_chain_is_looked_up_in_the_head_so_two_staying_entries_and_a_deleted_one_each_read_their_own_wiring(env, tmp_path):
    """The wiring read of the head takes ``$ids`` of EVERY entry the base found: with two entries that stay (ce1, ce3) around one deleted with its provider (ce2) none may read as
    unwired (a review that looks up only the first id leaves ce3 ``stillWired: false``, invisible on a case with one staying entry)."""
    import copy

    from linker_helpers import FakeBindings, binding
    from review_helpers import ENTRY_GONE, ENTRY_STAYS, KEY, LAUNCH, SITE_B, facts, head_bundles
    from test_assemble_rows import H, build, pack_def, pack_dir, world

    from ccg import delta
    from ccg.engine import review
    from ccg.linker import link
    ce3 = H("ce", 3)
    entry3 = {"type": "configEntry", "id": ce3, "repoId": "repo-a", "path": "compose.yaml", "line": 11, "format": "compose", "keyPath": "services.web.environment.EXTRA",
              "valueHash": "6" * 64, "example": False}

    def rows_of(sub, *, provider, bundles):
        bundles[1] = [*bundles[1], {**entry3, "repoId": next(r["repoId"] for r in bundles[1] if r.get("id") == ENTRY_STAYS)}]
        chain = tuple(i for i in (ENTRY_STAYS, ENTRY_GONE, ce3, LAUNCH) if any(r.get("id") == i for b in bundles for r in b))
        links = link(facts(provider=provider), bundles, bindings=FakeBindings({SITE_B: binding(H("unit", "U1"), entries=chain)}))
        return build(tmp_path / sub, bundles=bundles, links=links, facts=facts(provider=provider), packs=[pack_def()], pack_dirs={"fastapi": pack_dir(tmp_path / sub)})
    base = rows_of("base", provider=True, bundles=copy.deepcopy(world()))
    head = rows_of("head", provider=False, bundles=head_bundles())
    delta.attach(head, base)
    from loader_helpers import snapshot_row
    for rows, ov in ((base, BASE_OV), (head, "feed-3")):
        rows.snapshot = {**snapshot_row(env.system, ov), "overlayId": ov, "overlayChangedUnits": [], "overlayBuiltAt": "2027-01-01T00:00:00Z"}
        load(env, rows, ov)
    hr, br = reader_of(env, "feed-3"), reader_of(env, BASE_OV)
    wiring = review.read_wiring(hr, br, review.broken_contracts(hr.read("review_delta")))
    assert {r["entry"]["entryId"]: r["stillWired"] for r in wiring} == {ENTRY_STAYS: True, ENTRY_GONE: False, ce3: True}
    assert KEY and LAUNCH not in {r["entry"]["entryId"] for r in wiring}


# ------------------------------------------------------------------------------------------------ the recipe of a review, replayed LIVE

def test_the_recipe_of_a_review_replays_on_a_real_store_chained_in_order_and_gives_every_section_back(env):
    from loader_helpers import snapshot_row
    from review_helpers import OV as MEM_OV
    from review_helpers import BASE_OV as MEM_BASE_OV
    from review_helpers import PlantedReview, replay_review

    from ccg import answer
    from ccg.engine import review
    w = PlantedReview()
    doc = review.build_review_answer(w.head_reader, w.base_reader, w.head_anchors("A", "N"), w.gone_anchors("H"), show_existing=True)       # built in memory
    for g, ov in ((w.head_g, MEM_OV), (w.base_g, MEM_BASE_OV)):
        g.rows.snapshot = {**snapshot_row(env.system, ov), "overlayId": ov, "overlayChangedUnits": [], "overlayBuiltAt": "2027-01-01T00:00:00Z"}
        load(env, g.rows, ov)
    live = {ov: reader_of(env, ov) for ov in (MEM_OV, MEM_BASE_OV)}
    brokens, wiring, count, existing, kept = replay_review(doc, lambda ov: live[ov], w.head_anchors("A", "N"), w.gone_anchors("H"))
    assert brokens == doc["review"]["brokenContracts"] and wiring == doc["review"]["configWiring"]                                        # rows equal to the section's facts, from the store
    assert count == doc["review"]["existingCount"] == 1 and existing == doc["review"]["existing"]["code"] and kept == doc["review"]["testImpact"]["code"]
    names = {q["name"] for q in doc["recipe"]["queries"]}
    for name in sorted(names):                                                                                                               # every recorded text is a read of the table, run by name on its graph
        assert answer.recipe_graph(doc["recipe"], name) == (MEM_BASE_OV if name.startswith("base_") else MEM_OV)
    assert {"review_delta", "review_wiring_head", "base_review_wiring_bound", "base_review_wiring_writes"} <= names


def test_a_delta_edge_with_no_status_reads_as_confirmed_and_one_with_it_keeps_it(env):
    rows = tiny_rows(env.system, delta=True)
    rows.edges[("RemovedPoint", "WAS_CONSUMED_BY", "CallSite")] = [{"s": "RemovedPoint1", "t": "CallSite1", "p": {"access": "CONSUMES"}},
                                                                   {"s": "RemovedPoint2", "t": "CallSite2", "p": {"access": "READS", "status": "possible", "reason": "runtime-built", "unresolved": True}}]
    load(env, rows, "feed-2")
    got = reader_of(env, "feed-2").read("review_delta")
    assert sorted((r[3], r[8], r[9], r[10], r[11]) for r in got) == [("CallSite1", "CONSUMES", "confirmed", None, None), ("CallSite2", "READS", "possible", "runtime-built", True)]
