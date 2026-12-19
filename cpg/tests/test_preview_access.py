"""B4 (``docs/plans/connected-code-graph-p3.md`` §3.2, §4.2): access to a preview through the client, the CLI and the MCP server, offline.

A preview is created (``preview create``) and read by its id: ``ask`` (request field ``overlay``), ``resolve`` and ``raw_query`` (argument ``overlay``); a third one retires
the least recently used; the recipe of a preview answer names the id (``recipe.overlay``). The builder, the store and the readers are fakes here; the replay of a recipe on a
planted change that the live graph answers differently is live (``tests/test_preview_access_live.py``).

    cd cpg && .venv/bin/python -m pytest tests/test_preview_access.py
"""
from __future__ import annotations

import io
import json
import threading
from types import SimpleNamespace

import pytest
from test_clients import FakeDB, ClientReader, mcp_call, req, run_cli, world, write_credentials, SYSTEM

from ccg import answer, previews, sysname
from ccg.engine.reader import CypherReader, GraphMissing, ReaderError
from clients.common import BadRequest, Client, NotBuilt, PreviewExpired, PreviewFailed

OV = ["aaaa1111", "bbbb2222", "cccc3333", "dddd4444"]


# ------------------------------------------------------------------------------------------------------------------ the record

def test_registering_past_the_cap_returns_the_least_recently_used_and_never_the_new_one(tmp_path):
    p = previews.Previews(tmp_path, cap=2)
    assert p.register(SYSTEM, OV[0], now=100, ttl_s=1000) == []
    assert p.register(SYSTEM, OV[1], now=200, ttl_s=1000) == []
    assert p.touch(SYSTEM, OV[0], now=300)                                  # the first is now the more recently used
    assert p.register(SYSTEM, OV[2], now=400, ttl_s=1000) == [OV[1]]
    assert p.ids(SYSTEM) == [OV[1], OV[0], OV[2]]                           # a victim stays recorded until it is forgotten
    p.forget(SYSTEM, OV[1])
    assert p.ids(SYSTEM) == [OV[0], OV[2]]


def test_an_entry_past_its_expiry_is_retired_whatever_the_cap(tmp_path):
    p = previews.Previews(tmp_path, cap=5)
    p.register(SYSTEM, OV[0], now=100, ttl_s=50)
    assert p.register(SYSTEM, OV[1], now=151, ttl_s=50) == [OV[0]]
    p.forget(SYSTEM, OV[0])
    assert p.register(SYSTEM, OV[1], now=152, ttl_s=50) == []               # a rebuild of the same id renews it and is never its own victim


def test_systems_have_separate_caps_and_a_use_of_an_unrecorded_id_records_nothing(tmp_path):
    p = previews.Previews(tmp_path, cap=1)
    p.register("shop", OV[0], now=1, ttl_s=100)
    assert p.register("other", OV[1], now=2, ttl_s=100) == []
    assert not p.touch("shop", OV[3], now=3) and p.ids("shop") == [OV[0]]


@pytest.mark.parametrize("junk", ["", "not json", "[1]", '{"shop": 3}'])
def test_an_unreadable_record_is_empty_not_a_crash(tmp_path, junk):
    p = previews.Previews(tmp_path, cap=2)
    p.path.write_text(junk)
    assert p.ids(SYSTEM) == [] and p.register(SYSTEM, OV[0], now=1, ttl_s=10) == []


def test_the_record_is_private_and_an_id_is_never_a_path(tmp_path):
    p = previews.Previews(tmp_path)
    p.register(SYSTEM, OV[0], now=1, ttl_s=10)
    assert oct(p.path.stat().st_mode & 0o777) == "0o600"
    for bad in ("../x", "a/b", "", "a__b", ".."):
        with pytest.raises(ValueError):
            previews.area(tmp_path, bad)
        with pytest.raises(ValueError):
            p.register(SYSTEM, bad, now=1, ttl_s=10)


def test_concurrent_registrations_lose_nothing(tmp_path):
    p = previews.Previews(tmp_path, cap=50)
    ids = [f"id{i:03d}" for i in range(20)]
    threads = [threading.Thread(target=p.register, args=(SYSTEM, i), kwargs={"now": n, "ttl_s": 1000}) for n, i in enumerate(ids)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(p.ids(SYSTEM)) == ids


# ------------------------------------------------------------------------------------------------------------------ the reader and the recipe

class RecordingDB:
    def __init__(self):
        self.keys = []

    def select_graph(self, key):
        self.keys.append(key)
        return SimpleNamespace()


def test_a_reader_reads_the_overlay_key_when_given_one_and_the_live_key_otherwise():
    db = RecordingDB()
    live, ov = CypherReader(db, SYSTEM), CypherReader(db, SYSTEM, overlay=OV[0])
    assert db.keys == [sysname.live_key(SYSTEM), sysname.overlay_key(SYSTEM, OV[0])]
    assert live.overlay is None and ov.overlay == OV[0]
    for bad in ("../x", "a__b", "x y", ""):
        with pytest.raises(ReaderError, match="overlay"):
            CypherReader(RecordingDB(), SYSTEM, overlay=bad)


def test_a_missing_graph_is_a_typed_reader_error_without_the_servers_text():
    class Gone:
        def ro_query(self, *a):
            raise RuntimeError("Invalid graph operation on empty key")

    class DB:
        def select_graph(self, key):
            return Gone()
    with pytest.raises(GraphMissing) as e:
        CypherReader(DB(), SYSTEM, overlay=OV[0]).read("snapshot")
    assert "empty key" not in str(e.value)


def test_an_answer_over_a_preview_reader_names_the_preview_in_its_recipe_and_the_schema_accepts_it():
    g, _, reader = world(flow=False)
    plain = Client(SYSTEM, host="127.0.0.1", port=16399, reader_factory=lambda s, h, p: ClientReader(g)).ask(req(g))
    assert "overlay" not in plain["recipe"]

    def factory(system, host, port, overlay=None):
        r = ClientReader(g)
        r.overlay = overlay
        return r
    doc = Client(SYSTEM, host="127.0.0.1", port=16399, reader_factory=factory).ask({**req(g), "overlay": OV[0]})
    assert doc["recipe"]["overlay"] == OV[0]
    answer.validate(doc)
    assert answer.loads(answer.dumps(doc)) == doc and answer.is_canonical(answer.dumps(doc))
    assert {k: v for k, v in doc["recipe"].items() if k != "overlay"} == plain["recipe"]       # nothing else of the recipe moved
    bad = json.loads(json.dumps(doc))
    bad["recipe"]["overlay"] = "../x"
    with pytest.raises(answer.AnswerError):
        answer.validate(bad)


# ------------------------------------------------------------------------------------------------------------------ the client

class Opened:
    """Records which reader the client opened (the overlay it was given) and answers ``snapshot`` as the store would for a present or absent preview."""

    def __init__(self, g, present=()):
        self.g, self.present, self.opened = g, set(present), []

    def __call__(self, system, host, port, overlay=None):
        self.opened.append(overlay)
        r = ClientReader(self.g)
        r.overlay = overlay
        if overlay is not None and overlay not in self.present:
            def gone(name, params=None):
                raise GraphMissing("the graph does not exist")
            r.read = gone
        return r


def client(tmp_path, g, present=(), **kw):
    opened = Opened(g, present)
    kw.setdefault("work_root", tmp_path / "work")
    return Client(SYSTEM, host="127.0.0.1", port=16399, reader_factory=opened, **kw), opened


def test_ask_resolve_and_raw_query_select_the_preview_by_its_id(tmp_path):
    g, _, _ = world(flow=False)
    c, opened = client(tmp_path, g, present={OV[0]})
    write_credentials()
    assert c.ask({**req(g), "overlay": OV[0]})["recipe"]["overlay"] == OV[0]
    assert c.resolve({"kind": "symbol", "repo": g.repo, "qname": "m.py::A"}, overlay=OV[0])["status"] == "resolved"
    assert opened.opened[0] == OV[0] and None not in opened.opened                         # no read of the live graph on the preview path
    db = FakeDB()
    c._raw_connect = lambda *a, **k: db
    out = c.raw_query("MATCH (n) RETURN n", overlay=OV[0])
    assert db.keys == [sysname.overlay_key(SYSTEM, OV[0])] and out["overlay"] == OV[0]
    c.raw_query("MATCH (n) RETURN n")
    assert db.keys[-1] == sysname.live_key(SYSTEM)


def test_without_an_overlay_every_read_is_the_live_graph(tmp_path):
    g, _, _ = world(flow=False)
    c, opened = client(tmp_path, g)
    assert "overlay" not in c.ask(req(g))["recipe"] and set(opened.opened) == {None}


def test_a_preview_that_is_gone_is_a_typed_expiry_not_an_empty_answer(tmp_path):
    g, _, _ = world(flow=False)
    c, _ = client(tmp_path, g, present={OV[0]})
    with pytest.raises(PreviewExpired):
        c.ask({**req(g), "overlay": OV[1]})
    with pytest.raises(PreviewExpired):
        c.resolve({"kind": "name", "name": "A"}, overlay=OV[1])
    write_credentials()

    class Gone(FakeDB):
        def select_graph(self, key):
            class G:
                def ro_query(self, *a):
                    raise RuntimeError("Invalid graph operation on empty key")
            return G()
    c._raw_connect = lambda *a, **k: Gone()
    with pytest.raises(PreviewExpired):
        c.raw_query("MATCH (n) RETURN n", overlay=OV[1])


def test_a_preview_graph_without_its_snapshot_node_is_not_a_preview(tmp_path):
    g, _, _ = world(flow=False)
    c = Client(SYSTEM, host="127.0.0.1", port=16399, work_root=tmp_path, reader_factory=lambda s, h, p, overlay=None: ClientReader(g, snapshot_rows=[]))
    with pytest.raises(PreviewExpired):
        c.ask({**req(g), "overlay": OV[0]})


@pytest.mark.parametrize("bad", ["../x", "a__b", 5, "", ["x"]])
def test_a_malformed_overlay_is_a_bad_request_before_any_store_call(tmp_path, bad):
    g, _, _ = world(flow=False)
    c, opened = client(tmp_path, g)
    for call in (lambda: c.ask({**req(g), "overlay": bad}), lambda: c.resolve({"kind": "name", "name": "A"}, overlay=bad),
                 lambda: c.raw_query("MATCH (n) RETURN n", overlay=bad)):
        with pytest.raises(BadRequest):
            call()
    assert opened.opened == []


def test_a_change_ask_on_a_preview_whose_input_cannot_be_read_opens_no_graph_at_all(tmp_path):      # answered from both sides since B6 B-1: tests/test_clients_change_preview.py
    g, _, _ = world(flow=False)
    c, opened = client(tmp_path, g, present={OV[0]})
    request = {"useCase": "impact", "anchor": {"kind": "change", "repo": g.repo, "base": "a", "head": "b"}, "overlay": OV[0]}
    with pytest.raises(BadRequest):                                          # this client has no clone of the repository
        c.ask(request)
    with pytest.raises(BadRequest):
        c.ask_change(request)
    assert opened.opened == []


def test_using_a_preview_records_the_use_for_the_cap(tmp_path):
    g, _, _ = world(flow=False)
    ticks = iter(range(100, 200))
    c, _ = client(tmp_path, g, present={OV[0], OV[1]}, clock=lambda: next(ticks), preview_cap=2)
    c._previews.register(SYSTEM, OV[0], now=1, ttl_s=10 ** 6)
    c._previews.register(SYSTEM, OV[1], now=2, ttl_s=10 ** 6)
    c.ask({**req(g), "overlay": OV[0]})
    assert c._previews.ids(SYSTEM) == [OV[1], OV[0]]
    write_credentials()
    c._raw_connect = lambda *a, **k: FakeDB()
    c.raw_query("RETURN 1", overlay=OV[1])
    assert c._previews.ids(SYSTEM) == [OV[0], OV[1]]


# ------------------------------------------------------------------------------------------------------------------ create, cap, drop

class Conn:
    def __init__(self):
        self.deleted = []

    def delete(self, key):
        self.deleted.append(key)


class StoreDB:
    def __init__(self):
        self.connection = Conn()


class Builder:
    """Stands for ``ccg.overlay.build_preview``: the id is the change's head, the area is made as the real build makes it."""

    def __init__(self, work, fail=None):
        self.work, self.fail, self.seen = work, fail, []

    def __call__(self, system, change, *, store, work_root, on_id=None, **_):
        self.seen.append((system, change, work_root))
        if self.fail:
            raise self.fail
        ov = f"ov{change.head or 'patch'}"
        if on_id:
            on_id(ov)
        (previews.area(work_root, ov) / ".ccg-work").mkdir(parents=True, exist_ok=True)
        return SimpleNamespace(overlay_id=ov, changed_units=["u1"], base=SimpleNamespace(built=["u1"], reused=["u2", "u3"]),
                               head=SimpleNamespace(built=["u1"], reused=["u2", "u3"]), seconds={"total": 1.23456, "base": 1.0})


def creator(tmp_path, cap=2, fail=None):
    write_credentials()
    db = StoreDB()
    ticks = iter(range(1000, 2000))
    builder = Builder(tmp_path / "work", fail)
    c = Client(SYSTEM, host="127.0.0.1", port=16399, connect=lambda *a, **k: db, work_root=tmp_path / "work", preview_cap=cap,
               preview_builder=builder, clock=lambda: next(ticks))
    return c, db, builder


def test_create_builds_as_the_build_user_and_records_the_preview(tmp_path):
    c, db, builder = creator(tmp_path)
    out = c.preview_create({"repo": "r1", "base": "b0", "head": "h1"})
    assert out["overlay"] == "ovh1" and out["changedUnits"] == ["u1"] and out["retired"] == [] and out["ttlS"] == 24 * 3600
    assert out["built"] == {"base": 1, "head": 1} and out["reused"] == {"base": 2, "head": 2} and out["seconds"] == {"base": 1.0, "total": 1.235}
    (system, change, work), = builder.seen
    assert (system, change.repo_id, change.base, change.head, change.patch) == (SYSTEM, "r1", "b0", "h1", None) and work == tmp_path / "work"
    assert c._previews.ids(SYSTEM) == ["ovh1"] and db.connection.deleted == []


def test_a_patch_travels_as_bytes(tmp_path):
    c, _, builder = creator(tmp_path)
    c.preview_create({"repo": "r1", "base": "b0", "patch": "--- a/x\n+++ b/x\n"})
    assert builder.seen[0][1].patch == b"--- a/x\n+++ b/x\n" and builder.seen[0][1].head is None


def test_the_third_preview_retires_the_least_recently_used_one_its_key_its_area_and_its_record(tmp_path):
    c, db, _ = creator(tmp_path, cap=2)
    c.preview_create({"repo": "r1", "base": "b0", "head": "h1"})
    c.preview_create({"repo": "r1", "base": "b0", "head": "h2"})
    c._previews.touch(SYSTEM, "ovh1", now=5000)                         # h1 was used after h2 was created: h2 is the oldest idle
    out = c.preview_create({"repo": "r1", "base": "b0", "head": "h3"})
    assert out["retired"] == ["ovh2"]
    assert db.connection.deleted == [sysname.overlay_key(SYSTEM, "ovh2"), sysname.overlay_key(SYSTEM, "ovh2-base")]
    assert sorted(c._previews.ids(SYSTEM)) == ["ovh1", "ovh3"]
    assert not previews.area(tmp_path / "work", "ovh2").exists() and previews.area(tmp_path / "work", "ovh1").exists()


def test_a_retirement_the_store_refuses_stays_recorded_for_the_next_create(tmp_path):
    c, db, _ = creator(tmp_path, cap=1)
    c.preview_create({"repo": "r1", "base": "b0", "head": "h1"})
    db.connection.delete = lambda key: (_ for _ in ()).throw(RuntimeError("down"))
    out = c.preview_create({"repo": "r1", "base": "b0", "head": "h2"})
    assert out["retired"] == [] and sorted(c._previews.ids(SYSTEM)) == ["ovh1", "ovh2"]


def test_drop_removes_key_area_and_record_and_a_gone_preview_is_not_an_error(tmp_path):
    c, db, _ = creator(tmp_path)
    c.preview_create({"repo": "r1", "base": "b0", "head": "h1"})
    assert c.preview_drop("ovh1") == {"overlay": "ovh1", "dropped": True}
    assert db.connection.deleted == [sysname.overlay_key(SYSTEM, "ovh1"), sysname.overlay_key(SYSTEM, "ovh1-base")] and c._previews.ids(SYSTEM) == []
    assert not previews.area(tmp_path / "work", "ovh1").exists()
    assert c.preview_drop("ovh1")["dropped"] is True
    with pytest.raises(BadRequest):
        c.preview_drop("../x")


@pytest.mark.parametrize("change", [None, "x", {}, {"repo": "r"}, {"repo": "r", "base": "b"}, {"repo": "r", "base": "b", "head": "h", "patch": "p"},
                                    {"repo": "r", "base": "b", "head": 3}, {"repo": "r", "base": "", "head": "h"}, {"repo": "r", "base": "b", "head": "h", "x": 1}])
def test_a_malformed_change_is_a_bad_request_before_any_build(tmp_path, change):
    c, _, builder = creator(tmp_path)
    with pytest.raises(BadRequest):
        c.preview_create(change)
    assert builder.seen == []


def test_build_failures_are_typed_and_value_free(tmp_path):
    from ccg.change import ChangeError
    from ccg.overlay import PreviewError
    from ccg.store import loader as L
    for exc, cls in ((PreviewError("the changed repository is not in the manifest"), BadRequest), (ChangeError("unknown revision"), BadRequest),
                     (L.LoadError("constraint failed"), PreviewFailed), (OSError("/secret/path"), PreviewFailed)):
        c, _, _ = creator(tmp_path, fail=exc)
        with pytest.raises(cls) as e:
            c.preview_create({"repo": "r1", "base": "b0", "head": "h1"})
        assert "/secret/path" not in str(e.value)
        assert c._previews.ids(SYSTEM) == []                           # a failed build records nothing


# ------------------------------------------------------------------------------------------------------------------ CLI and MCP

class Recorder:
    def __init__(self):
        self.calls = []

    def preview_create(self, change):
        self.calls.append(("create", change))
        return {"overlay": "ovx"}

    def preview_drop(self, overlay):
        self.calls.append(("drop", overlay))
        return {"overlay": overlay, "dropped": True}

    def ask(self, request=None, *, question=None, cache_bypass=False):
        self.calls.append(("ask", request, question))
        return golden_doc()

    def resolve(self, anchor, **kw):
        self.calls.append(("resolve", anchor, kw))
        return {}

    def raw_query(self, cypher, *, timeout_ms=None, **kw):
        self.calls.append(("raw", cypher, timeout_ms, kw))
        return {"rows": []}


def golden_doc():
    from test_answer import b_12
    return b_12()


def test_cli_preview_create_and_drop_reach_the_client(tmp_path):
    r = Recorder()
    patch = tmp_path / "p.diff"
    patch.write_text("--- a/x\n+++ b/x\n", encoding="utf-8")
    code, out, _ = run_cli(["preview", "create", "--repo", "r1", "--base", "b0", "--head", "h1"], r)
    assert code == 0 and json.loads(out) == {"overlay": "ovx"}
    run_cli(["preview", "create", "--repo", "r1", "--base", "b0", "--patch", str(patch)], r)
    code, out, _ = run_cli(["preview", "drop", "ovx"], r)
    assert code == 0 and json.loads(out)["dropped"] is True
    assert r.calls == [("create", {"repo": "r1", "base": "b0", "head": "h1"}), ("create", {"repo": "r1", "base": "b0", "patch": "--- a/x\n+++ b/x\n"}), ("drop", "ovx")]


def test_cli_preview_needs_exactly_one_of_head_and_patch_and_a_readable_patch(tmp_path, capsys):
    r = Recorder()
    for argv in (["preview", "create", "--repo", "r", "--base", "b"], ["preview", "create", "--repo", "r", "--base", "b", "--head", "h", "--patch", "p"]):
        with pytest.raises(SystemExit):
            run_cli(argv, r)
    code, out, err = run_cli(["preview", "create", "--repo", "r", "--base", "b", "--patch", str(tmp_path / "missing")], r)
    assert code == 2 and out == "" and json.loads(err)["error"]["code"] == "bad-request" and str(tmp_path) not in err
    assert r.calls == []


def test_cli_overlay_flags_select_the_preview_and_the_live_call_shape_is_unchanged():
    r = Recorder()
    request = json.dumps({"useCase": "impact", "anchor": {"kind": "name", "name": "A"}})
    run_cli(["ask", "--request", request, "--overlay", "ovx"], r)
    run_cli(["ask", "--request", request], r)
    run_cli(["resolve", "--anchor", '{"kind": "name", "name": "A"}', "--overlay", "ovx"], r)
    run_cli(["resolve", "--anchor", '{"kind": "name", "name": "A"}'], r)
    run_cli(["raw", "--cypher", "RETURN 1", "--overlay", "ovx"], r)
    run_cli(["raw", "--cypher", "RETURN 1"], r)
    assert [c[1] for c in r.calls if c[0] == "ask"] == [{"useCase": "impact", "anchor": {"kind": "name", "name": "A"}, "overlay": "ovx"},
                                                         {"useCase": "impact", "anchor": {"kind": "name", "name": "A"}}]
    assert [c[2] for c in r.calls if c[0] == "resolve"] == [{"overlay": "ovx"}, {}]
    assert [c[3] for c in r.calls if c[0] == "raw"] == [{"overlay": "ovx"}, {}]


def test_cli_overlay_conflicts_and_question_use_are_bad_requests():
    r = Recorder()
    both = json.dumps({"useCase": "impact", "anchor": {"kind": "name", "name": "A"}, "overlay": "one"})
    for argv in (["ask", "--request", both, "--overlay", "two"], ["ask", "--question", "who calls A", "--overlay", "ovx"]):
        code, out, err = run_cli(argv, r)
        assert code == 2 and out == "" and json.loads(err)["error"]["code"] == "bad-request"
    assert r.calls == []


def test_mcp_preview_creates_or_drops_exactly_one_and_overlay_reaches_the_client():
    r = Recorder()
    err, text, _ = mcp_call("preview", {"change": {"repo": "r1", "base": "b0", "head": "h1"}}, r)
    assert not err and json.loads(text) == {"overlay": "ovx"}
    err, text, _ = mcp_call("preview", {"drop": "ovx"}, r)
    assert not err and json.loads(text)["dropped"] is True
    for args in ({}, {"change": {"repo": "r", "base": "b", "head": "h"}, "drop": "ovx"}):
        err, text, _ = mcp_call("preview", args, r)
        assert err and json.loads(text)["error"]["code"] == "bad-request"
    mcp_call("raw_query", {"cypher": "RETURN 1", "overlay": "ovx"}, r)
    mcp_call("raw_query", {"cypher": "RETURN 1"}, r)
    mcp_call("resolve", {"anchor": {"kind": "name", "name": "A"}, "overlay": "ovx"}, r)
    assert [c[3] for c in r.calls if c[0] == "raw"] == [{"overlay": "ovx"}, {}]
    assert [c[2] for c in r.calls if c[0] == "resolve"] == [{"overlay": "ovx"}]
    assert [c[0] for c in r.calls[:2]] == ["create", "drop"]


def test_mcp_ask_passes_the_overlay_field_and_an_expired_preview_is_a_typed_tool_error(tmp_path):
    g, _, _ = world(flow=False)
    c, _ = client(tmp_path, g, present={OV[0]})
    err, text, _ = mcp_call("ask", {"request": {**req(g), "overlay": OV[0]}}, c)
    assert not err and json.loads(text)["recipe"]["overlay"] == OV[0]
    err, text, _ = mcp_call("ask", {"request": {**req(g), "overlay": OV[1]}}, c)
    assert err and json.loads(text)["error"]["code"] == "preview-expired"
    code, out, errtxt = run_cli(["ask", "--request", json.dumps(req(g)), "--overlay", OV[1]], c)
    assert code == 2 and out == "" and json.loads(errtxt)["error"]["code"] == "preview-expired"
