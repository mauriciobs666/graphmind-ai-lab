"""Plumbing of the review tests (C-1001 P3 D2b): a planted endpoint removal built through the real ``ccg.linker.link`` and ``ccg.assemble.rows.build_rows`` (a base side and a head side of one repository),
the delta of ``ccg.delta.attach`` on the head rows, and an in-memory reader that answers the four review reads over graph rows with the semantics of ``ccg.engine.reader.QUERIES`` (the Cypher itself is
run by ``tests/test_review_live.py``)."""
from __future__ import annotations

import copy

from linker_helpers import FakeBindings, binding, cons, prov
from test_assemble_rows import CALLER, HANDLER, SITE_B, H, build, pack_def, pack_dir, world

from ccg import answer, delta, sysname
from ccg.linker import link
from ccg.packrt import PackFacts

KEY = "GET /items/{}"
ENTRY_STAYS, ENTRY_GONE = H("ce", 1), H("ce", 2)          # two compose entries of the one chain that binds the consumer to the provider: ce1 stays, ce2 is deleted with the provider
LAUNCH = H("lf", 2)                                         # a launch fact of the chain: no entry of a wiring row


#: what the planted removal's ``configWiring`` says, written out: ``(entryId, keyPath, line, via, stillWired, status, reason)``. The point is ``(http, KEY)``; the launch fact of the chain is no entry
PLANTED_WIRING = [(ENTRY_STAYS, "services.web.environment.API_BASE", 3, "bound", True, "confirmed", "binding-confirmed"),
                  (ENTRY_GONE, "services.web.ports[0]", 9, "bound", False, "confirmed", "binding-confirmed")]


def facts(*, provider: bool) -> PackFacts:
    return PackFacts([prov(HANDLER, "http", KEY, site="decl", line=10)] if provider else [], [cons(CALLER, "http", KEY, SITE_B)], [], [], [], [], [])


def head_bundles() -> list[list[dict]]:
    """The head's bundles: the compose entry ``ce2`` is gone."""
    bundles = copy.deepcopy(world())
    bundles[1] = [r for r in bundles[1] if r.get("id") != ENTRY_GONE]
    return bundles


def real_rows(tmp_path, *, provider: bool, bundles):
    """Rows through ``link`` (a real linker over the bundles, its bindings supplied as the binder's chain: the two entries and a launch fact) and ``build_rows``."""
    f = facts(provider=provider)
    chain = tuple(i for i in (ENTRY_STAYS, ENTRY_GONE, LAUNCH) if any(r.get("id") == i for b in bundles for r in b))
    links = link(f, bundles, bindings=FakeBindings({SITE_B: binding(H("unit", "U1"), entries=chain)}))
    return build(tmp_path, bundles=bundles, links=links, facts=f, packs=[pack_def()], pack_dirs={"fastapi": pack_dir(tmp_path)})


def planted_removal(tmp_path):
    """``(base rows, head rows)``: the provider of ``GET /items/{}`` is gone from the head, its consumer stays, and so does compose entry ``ce1`` (``ce2`` is deleted). ``delta.attach`` has written the head's delta."""
    base = real_rows(tmp_path / "base", provider=True, bundles=copy.deepcopy(world()))
    head = real_rows(tmp_path / "head", provider=False, bundles=head_bundles())
    delta.attach(head, base)
    return base, head


# --------------------------------------------------------------------------------------------- the four review reads over rows

class ReviewReads:
    """(``self.g`` is the graph: a ``G`` or anything with ``.rows``.) The review reads of ``ccg.engine.reader.QUERIES`` over an in-memory graph (mix into an ``engine_answer_helpers.AnswerReader``): the same names, parameters and columns. The Cypher
    texts themselves are run only by ``tests/test_review_live.py``, which holds this class to them on a real store."""

    def _cp_ids(self, pairs):
        want = {tuple(p) for p in pairs}
        return {n["cpId"]: (n["kind"], n["key"]) for n in self._nodes.get("ContractPoint", {}).values() if (n["kind"], n["key"]) in want}

    def _x_review_delta(self):
        out = []
        for r in self.g.rows.nodes.get("RemovedPoint", []):
            rid = r["removedId"]
            for site, p in self.outof("RemovedPoint", "WAS_CONSUMED_BY", "CallSite", rid):
                c = self.n("CallSite", site)
                out.append((r["kind"], r["key"], r["dynamicOnly"], site, c.get("repoId"), c.get("path"), c.get("line"), c.get("calleeName"), p.get("access"), p.get("status", "confirmed"),
                            p.get("reason"), p.get("unresolved")))
        return out

    @staticmethod
    def _entry_row(e):
        return (e["entryId"], e.get("repoId"), e.get("path"), e.get("line"), e.get("keyPath"))

    def _x_review_wiring_bound(self, pairs):
        out = set()
        for cp, (kind, key) in self._cp_ids(pairs).items():
            for lid, _ in self.into("Link", "ON", "ContractPoint", cp):
                lk = self.n("Link", lid)
                for eid, _ in self.outof("Link", "BOUND_BY", "ConfigEntry", lid):
                    e = self.n("ConfigEntry", eid)
                    if e.get("launchKind") is None and e.get("keyPath") is not None:
                        out.add((kind, key, *self._entry_row(e), lk.get("status"), lk.get("reason")))
        return sorted(out)

    def _x_review_wiring_writes(self, pairs):
        out = set()
        for cp, (kind, key) in self._cp_ids(pairs).items():
            for eid, p in self.into("ConfigEntry", "WRITES", "ContractPoint", cp):
                if p.get("status") == "confirmed":
                    out.add((kind, key, *self._entry_row(self.n("ConfigEntry", eid))))
        return sorted(out)

    def _x_review_wiring_head(self, ids):
        return sorted({(i,) for i in ids if self.n("ConfigEntry", i)})


# --------------------------------------------------------------------------------------------- the planted review world (two graphs, in memory)
#
#   base: A (changed) is called by U (untested), V (tested by t_v), W (tested by t_w); t_a calls A; H (a handler, deleted by the change) provides ``GET /gone``, called by CW2
#   head: U, W as before; t_v is deleted, so V is untested; N is new and calls A; H is gone; the consumers of ``GET /gone``, ``env:OLD`` and ``label:Old`` stay
#   so: U is untested on both sides (existing), V was tested and no longer is (new), N is new, A and N are anchors (never existing)

from engine_answer_helpers import hexify, hid  # noqa: E402
from engine_walk_helpers import G  # noqa: E402
from test_clients_change import ChangeReader  # noqa: E402
from tests_map_helpers import C1, RUN_AT, MapReader, call, mk_test, sym_anchor  # noqa: E402

OV, BASE_OV = "ov1", "ov1-base"
HEAD_SNAP, BASE_SNAP = "a" * 32, "b" * 32


def dp(g, cpid, kind, key):
    g.node("ContractPoint", cpId=cpid, kind=kind, key=key, keyNorm=key)


def review_world(side: str):
    """``(graph, ids)`` of the ``base`` or the ``head`` graph, ids hexed; the delta of the head is added by :func:`add_delta`."""
    base = side == "base"
    g = G(unit="u1", repo="repo-a")
    g.unit_node("u2", "repo-b", root="web")
    for sid, line in (("A", 3), ("U", 12), ("V", 22), ("W", 32)):
        g.sym(sid, f"m.py::{sid}", path="pkg/m.py", start=line, end=line + 6)
        if sid != "A":
            call(g, sid, "A", path="pkg/m.py", line=line + 1)
    mk_test(g, "t_a", "tests/test_a.py")
    call(g, "t_a", "A", path="tests/test_a.py")
    mk_test(g, "t_w", "tests/test_w.py")
    call(g, "t_w", "W", path="tests/test_w.py")
    if base:
        mk_test(g, "t_v", "tests/test_v.py")
        call(g, "t_v", "V", path="tests/test_v.py")
        g.sym("H", "h.py::H", path="pkg/h.py", start=3, end=9)
    else:
        g.sym("N", "n.py::N", path="pkg/n.py", start=3, end=9)
        call(g, "N", "A", path="pkg/n.py", line=4)
    g.sym("CW2", "web.CW2", path="web/c.py", start=1, end=40, unit="u2", repo="repo-b")
    if base:
        call(g, "CW2", "H", path="web/c.py", line=3, unit="u2")
    dp(g, "cp_gone", "http", "GET /gone")
    dp(g, "cp_env", "env_var", "env:OLD")
    dp(g, "cp_old", "data_entity", "label:Old")
    dp(g, "cp_unres", "data_entity", "data:unresolved")
    g.site("cs_con", "CW2", line=10, callee="get", path="web/c.py", unit="u2", repo="repo-b")
    g.consumes("cs_con", "cp_gone")
    g.site("ce", "CW2", line=11, callee="getenv", path="web/c.py", unit="u2", repo="repo-b")
    g.reads("ce", "cp_env")
    cfg = dict(repo="repo-a", unit="u1")
    g.entry("E1", key_path="services.api.environment.X", path="compose.yaml", line=3, **cfg)
    g.entry("E3", launch="command", path="compose.yaml", line=4, **cfg)
    g.entry("E4", key_path="services.api.environment.OLD", path="compose.yaml", line=5, **cfg)
    if base:
        g.provides("H", "cp_gone")
        g.entry("E2", key_path="services.api.environment.X", path="old.yaml", line=4, **cfg)             # the same masked keyPath as E1, in another file
        g.entry("E5", key_path="services.old.environment.LABEL", path="old.yaml", line=6, **cfg)
        g.link("L1", cp="cp_gone", status="confirmed", reason="binding-confirmed")
        for i, e in enumerate(("E1", "E2", "E3")):
            g.bound("L1", e, "cs_con", ord=i)
        g.entry("E6", key_path="services.example.ports[0]", path="example.yaml", line=2, **cfg)
        g.link("L2", cp="cp_gone", status="possible", reason="port-shared")                       # a weaker link on the same point: its status and reason are the row's
        g.bound("L2", "E6", "cs_con", ord=0)
        g.writes("E4", "cp_env", label="ConfigEntry")
        g.writes("E5", "cp_old", label="ConfigEntry")
        g.site("cw", "CW2", line=12, callee="exec", path="web/c.py", unit="u2", repo="repo-b")
        g.writes("cw", "cp_old")
    else:
        g.site("cd", "CW2", line=13, callee="exec", path="web/c.py", unit="u2", repo="repo-b")
        g.reads("cd", "cp_unres", "possible", "runtime-built")
    g, ids_ = hexify(g)
    g.rows.nodes["Repo"] = [{"repoId": "repo-a", "headCommit": C1}, {"repoId": "repo-b"}]
    return g, ids_


def add_delta(head_g, ids_):
    """The head's delta: ``GET /gone`` and ``env:OLD`` with a direct consumer each, ``label:Old`` ``dynamicOnly`` (its one dynamic reader), as ``ccg.delta`` writes them."""
    pts = (("http", "GET /gone", False, "cs_con", {"access": "CONSUMES", "status": "confirmed", "reason": "key-match"}),
           ("env_var", "env:OLD", False, "ce", {"access": "READS", "status": "confirmed", "reason": "key-match"}),
           ("data_entity", "label:Old", True, "cd", {"access": "READS", "status": "possible", "reason": "runtime-built", "unresolved": True}))
    for kind, key, dyn, site, props in pts:
        rid = hid(f"removed-{key}")
        head_g.rows.nodes.setdefault("RemovedPoint", []).append({"removedId": rid, "kind": kind, "key": key, "dynamicOnly": dyn})
        head_g.edge("RemovedPoint", "WAS_CONSUMED_BY", "CallSite", rid, ids_[site], **props)


class ReviewReader(ReviewReads, ChangeReader, MapReader):
    """The impact and test-map reads, the change anchors' and the review reads over one in-memory graph, as the reader of preview ``overlay``."""

    def __init__(self, g, overlay, snapshot=None):
        super().__init__(g)
        self.overlay = overlay
        if snapshot is not None:
            self.snapshot_rows = [(snapshot, 0, answer.EMPTY_VERDICT_LOG_HASH, "1.1", "1.0")]


def plant_runtime(w, head_run: str | None):
    """The base's test ``t_a`` reached ``U`` at run time (a ``RAN`` edge), and the head has no such edge; ``head_run`` is the head's coverage run: ``"stale"`` (a patch preview, at another commit
    than the built one) or ``"merged"`` (a ``--head`` preview, at the built commit, its roots covering ``pkg``)."""
    w.base_g.edge("Symbol", "RAN", "Symbol", w.base_ids["t_a"], w.base_ids["U"], runId=hid("r_base"))
    w.base_g.node("CoverageRun", runId=hid("r_base"), repoId="repo-a", commit=C1, collectedAt=RUN_AT, tool="coverage.py 7.6", status="merged", builtCommit=C1, measuredRoots=["pkg"])
    if head_run:
        w.head_g.node("CoverageRun", runId=hid("r_head"), repoId="repo-a", commit=C1 if head_run == "merged" else "b" * 40, collectedAt=RUN_AT, tool="coverage.py 7.6",
                      status=head_run, builtCommit=C1, measuredRoots=["pkg"])


class PlantedReview:
    """The two graphs, a reader factory per side and the anchors; ``log`` lists the (overlay, read name) of every read made."""

    def __init__(self, base_ran: bool = False, head_run: str | None = None):
        self.head_g, self.ids = review_world("head")
        self.base_g, self.base_ids = review_world("base")
        add_delta(self.head_g, self.ids)
        if base_ran:
            plant_runtime(self, head_run)
        self.log: list[tuple[str, str]] = []

    def reader(self, overlay):
        g = self.head_g if overlay == OV else self.base_g
        log = self.log
        r = ReviewReader(g, overlay, HEAD_SNAP if overlay == OV else BASE_SNAP)
        original = r.read

        def read(name, params=None):
            log.append((overlay, name))
            return original(name, params)
        r.read = read
        return r

    def head_reader(self):
        return self.reader(OV)

    def base_reader(self):
        return self.reader(BASE_OV)

    def head_anchors(self, *names):
        return [sym_anchor(self.head_g, self.ids, n) for n in names]

    def gone_anchors(self, *names):
        return [sym_anchor(self.base_g, self.base_ids, n) for n in names]


# --------------------------------------------------------------------------------------------- the replay of a review's recipe

from ccg.engine import review as RV  # noqa: E402
from ccg.engine import tests_map as TM  # noqa: E402
from ccg.engine.reader import QUERIES, CypherReader, assert_read_only  # noqa: E402

SYSTEM = "shop"


class _Result:
    def __init__(self, rows):
        self.result_set = [list(r) for r in rows]


class _Graph:
    def __init__(self, reader, by_text):
        self._reader, self._by_text = reader, by_text

    def ro_query(self, text, params=None, timeout=None):
        return _Result(self._reader.read(self._by_text[text], params))


class FakeClient:
    """A falkordb-py stand-in over in-memory readers: ``select_graph(key)`` answers a text of ``QUERIES`` by the reader of the overlay the key names (what ``CypherReader`` sends is the text, not the name)."""

    def __init__(self, readers: dict[str, object]):
        self._by_key = {sysname.overlay_key(SYSTEM, ov): r for ov, r in readers.items()}
        self._by_text = {t: n for n, t in QUERIES.items()}
        assert len(self._by_text) == len(QUERIES)                  # a text names one read

    def select_graph(self, key):
        return _Graph(self._by_key[key], self._by_text)


class Recorded:
    """A reader that refuses a read the recipe did not record: ``prefix + name`` must be one of ``texts`` with the text of ``QUERIES[name]`` (the replay of a recipe runs what it names, by name)."""

    def __init__(self, inner, texts, prefix=""):
        self.inner, self.texts, self.prefix, self.system, self.overlay = inner, texts, prefix, inner.system, inner.overlay

    def read(self, name, params=None):
        assert self.texts.get(self.prefix + name) == QUERIES[name], f"the recipe does not record {self.prefix + name}"
        return self.inner.read(name, params)

    def recipe_queries(self):
        return self.inner.recipe_queries()


def replay_review(doc, reader_of, head_anchors, gone_anchors):
    """The review sections recomputed from the rows of the doc's own recipe, read by name through ``reader_of(overlay)`` (a ``CypherReader``): every recorded text is the text of ``QUERIES`` and read-only, the delta
    gives the points, ``$pairs`` of them the base wiring, ``$ids`` of its entries the head's. ``existing`` is recomputed by building the head and the base test maps again, the base one over a reader that may run only ``base_*`` reads. Returns
    ``(brokenContracts, configWiring, existingCount, existing entries, the code that stays in testImpact)``."""
    recipe = doc["recipe"]
    texts = {q["name"]: q["cypher"] for q in recipe["queries"]}
    for name, text in texts.items():
        assert_read_only(text)
        assert text == QUERIES[name.removeprefix(answer.BASE_PREFIX)], name
    head, base = Recorded(reader_of(answer.recipe_graph(recipe, "review_delta")), texts), Recorded(reader_of(answer.recipe_graph(recipe, "base_review_wiring_bound")), texts, answer.BASE_PREFIX)
    brokens = RV.broken_contracts(head.read("review_delta"))
    wiring = RV.read_wiring(head, base, brokens)
    banchors = RV.base_anchors(base, head_anchors, gone_anchors)
    btm = TM.build_test_answer(base, banchors, question="test-map")["testMap"] if banchors else None
    head_tm = TM.build_test_answer(head, head_anchors, question="test-map")["testMap"] if head_anchors else {"code": []}
    kept, existing = RV.split_existing(head_tm, btm)
    return brokens, wiring, len(existing), existing, kept

