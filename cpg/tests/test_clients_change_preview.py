"""B6 B-1 (AC-19, ``docs/plans/connected-code-graph-p3.md`` §3.2/§5): ``ask`` with ``{change anchor, overlay}`` answers a planted change in one repository, for its consumers in
others, from a preview's two graphs (head: ``<id>``, base: ``<id>-base``) while the live snapshot is at a third commit, and never reads the live key. Offline: a real repository
in ``tmp_path`` for the git side, in-memory worlds for the graphs."""
from __future__ import annotations

import pytest
from engine_answer_helpers import hexify, hid
from engine_walk_helpers import G
from test_change import Repo
from test_clients_change import ChangeReader, edit, M_V1, range_request

from ccg import answer, previews
from clients.common import BaseNotBuiltError, Client, NoChangedSymbols, NotBuilt, PreviewExpired

SYSTEM = "shop"
OV = "aaaa1111"
OV_BASE = previews.base_id(OV)

#: base: ``A`` 3-9 and ``D`` 12-19 of fx-svc's m.py, ``E`` 22-31; consumers ``CA`` (fx-web) of ``A`` and ``CD`` (fx-job) of ``D``
#: head: ``D`` is gone (lines 12-19 removed, so ``E`` is 14-23), ``A`` changed inside; ``CA`` still calls ``A``
M_V2 = "\n".join(edit(M_V1, 5, "changed").split("\n")[:11] + edit(M_V1, 5, "changed").split("\n")[19:])


def world(built_commit, *, deleted_present, consumers=("CA", "CD")):
    g = G(unit="u1", flow=False)
    g.rows.nodes["Unit"][0]["rootPath"] = "svc"                                   # G(unit="u1") made the unit; its files live under svc/
    g.unit_node("u2", repo="fx-web", flow=False, root="")
    g.unit_node("u3", repo="fx-job", flow=False, root="")
    g.sym("A", "m.A", path="svc/m.py", start=3, end=9)
    if deleted_present:
        g.sym("D", "m.D", path="svc/m.py", start=12, end=19)
        g.sym("E", "m.E", path="svc/m.py", start=22, end=31)
    else:
        g.sym("E", "m.E", path="svc/m.py", start=14, end=23)
    g.sym("CA", "web.CA", path="web/c.py", start=1, end=9, unit="u2", repo="fx-web")
    g.site("sa", "CA", line=3, callee="A", path="web/c.py", unit="u2", repo="fx-web")
    g.calls("sa", "A")
    if deleted_present:
        g.sym("CD", "job.CD", path="job/c.py", start=1, end=9, unit="u3", repo="fx-job")
        g.site("sd", "CD", line=3, callee="D", path="job/c.py", unit="u3", repo="fx-job")
        g.calls("sd", "D")
    g, ids_ = hexify(g)
    for u in g.rows.nodes["Unit"]:
        u["builtCommit"] = built_commit
    g.rows.nodes["Repo"] = [{"repoId": r} for r in ("repo-a", "fx-web", "fx-job")]       # after hexify: it would rewrite a repoId
    files = {}                                                                    # a real store answers ``file_by_path`` and ``symbols_of_file`` from File nodes
    for sym in g.rows.nodes["Symbol"]:
        f = files.setdefault((sym["repoId"], sym["path"]), {"fileId": hid(f"{sym['repoId']}:{sym['path']}"), "repoId": sym["repoId"], "unitId": sym["unitId"], "path": sym["path"]})
        g.rows.edges.setdefault(("File", "DEFINES", "Symbol"), []).append({"s": f["fileId"], "t": sym["symbolId"]})
    g.rows.nodes["File"] = list(files.values())
    return g, ids_


class Gone:
    def read(self, name, params=None):
        from ccg.engine.reader import GraphMissing
        raise GraphMissing("gone")


class Store:
    """The three graphs of the planted situation, and what the client asked of them."""

    def __init__(self, c1, c2, c0):
        self.head, _ = world(c2, deleted_present=False)
        self.base, _ = world(c1, deleted_present=True)
        self.live, _ = world(c0, deleted_present=True)                    # the live snapshot is at a third commit
        self.opened: list = []

    def factory(self, system, host, port, overlay=None):
        self.opened.append(overlay)
        g = {OV: self.head, OV_BASE: self.base}.get(overlay, self.live if overlay is None else None)
        if g is None:
            return Gone()
        r = ChangeReader(g)
        r.overlay = overlay
        return r


@pytest.fixture
def repo(tmp_path):
    return Repo(tmp_path / "clone")


def planted_commits(repo):
    c0 = repo.commit({"svc/m.py": M_V1 + "extra\n", "svc/other.py": "x\n"})       # what the live graph was built from
    c1 = repo.commit({"svc/m.py": M_V1})                                          # the base of the change
    c2 = repo.commit({"svc/m.py": M_V2})
    return c0, c1, c2


@pytest.fixture
def planted(repo):
    return planted_commits(repo)


def client(store, repo, work=None):
    return Client(SYSTEM, host="127.0.0.1", port=16399, reader_factory=store.factory, repo_paths=lambda repo_id: repo.path, work_root=work)


def patch_of(repo, a, b):
    import subprocess
    return subprocess.run(["git", "-C", str(repo.path), "diff", a, b], check=True, capture_output=True, text=True, env=repo.env).stdout


def record_patch_preview(c, patch):
    """What ``preview_create`` records for a preview built from ``patch``: the id as ready, with the patch's digest."""
    import hashlib
    c._previews.begin(SYSTEM, OV, now=1.0, ttl_s=10 ** 12)
    assert c._previews.finish(SYSTEM, OV, now=1.0, changed=[], patch_sha=hashlib.sha256(patch.encode()).hexdigest())


def patch_request(patch):
    return {"useCase": "impact", "anchor": {"kind": "change", "repo": "repo-a", "patch": patch}, "overlay": OV}


def ask(c, base, head, **kw):
    return c.ask_change({**range_request(base, head, **kw), "overlay": OV})


def consumers(out):
    return sorted(i["subject"]["qname"] for i in out["answer"]["items"])


def test_a_planted_change_is_answered_from_both_sides_for_its_consumers_in_other_repositories(repo, planted):
    c0, c1, c2 = planted
    store = Store(c1, c2, c0)
    out = ask(client(store, repo), c1, c2)
    answer.validate(out["answer"])
    assert consumers(out) == ["job.CD", "web.CA"]                               # CD calls the deleted D (base side), CA calls the changed A (head side)
    assert sorted(a["qname"] for a in out["answer"]["interpretation"]["request"]["anchors"]) == ["m.A", "m.D"]
    assert None not in store.opened, "the live graph key was read"


def test_the_change_report_names_the_preview_the_sides_and_each_symbol_by_side(repo, planted):
    c0, c1, c2 = planted
    out = ask(client(Store(c1, c2, c0), repo), c1, c2)
    rep = out["change"]
    assert rep["preview"] == OV and rep["base"] == c1 and rep["head"] == c2
    assert sorted((a["qname"], a["side"]) for a in rep["anchors"]) == [("m.A", "head"), ("m.D", "base")]
    assert [d["qname"] for d in rep["deleted"]] == ["m.D"] and rep["added"] == [] and rep["new"] == []


def test_the_live_graph_is_never_opened_even_when_nothing_is_met(repo, planted):
    c0, c1, c2 = planted
    store = Store(c1, c2, c0)
    out = client(store, repo).ask_change({**range_request(c1, c1), "overlay": OV})            # an empty change
    assert out["answer"] is None and None not in store.opened


def test_a_preview_that_is_not_of_this_change_is_refused_not_answered_by_line_numbers(repo, planted):
    c0, c1, c2 = planted
    store = Store(c1, c2, c0)
    store.base, _ = world(c0, deleted_present=True)                                           # the preview's base graph was built from another commit
    with pytest.raises(BaseNotBuiltError):
        ask(client(store, repo), c1, c2)


def test_an_expired_preview_is_a_typed_error(repo, planted):
    c0, c1, c2 = planted
    store = Store(c1, c2, c0)
    c = client(store, repo)
    with pytest.raises(PreviewExpired):
        c.ask_change({**range_request(c1, c2), "overlay": "zzzz9999"})


def test_ask_returns_the_same_answer_and_a_change_with_nothing_met_carries_its_report(repo, planted):
    c0, c1, c2 = planted
    store = Store(c1, c2, c0)
    c = client(store, repo)
    assert answer.dumps(c.ask({**range_request(c1, c2), "overlay": OV})) == answer.dumps(ask(c, c1, c2)["answer"])
    with pytest.raises(NoChangedSymbols) as e:
        c.ask({**range_request(c1, c1), "overlay": OV})
    assert e.value.detail["change"]["preview"] == OV


def test_a_patch_is_answered_on_the_preview_like_the_range_it_was_cut_from(repo, planted, tmp_path):
    c0, c1, c2 = planted
    patch = patch_of(repo, c1, c2)
    store = Store(c1, c2, c0)
    c = client(store, repo, tmp_path / "work")
    record_patch_preview(c, patch)
    by_patch = c.ask_change(patch_request(patch))
    by_range = ask(c, c1, c2)
    assert answer.dumps(by_patch["answer"]) == answer.dumps(by_range["answer"]) and None not in store.opened
    assert by_patch["change"]["base"] is None and by_patch["change"]["preview"] == OV


def test_a_patch_whose_old_lines_are_not_the_previews_base_is_refused(repo, planted, tmp_path):
    c0, c1, c2 = planted
    patch = patch_of(repo, c1, c2)
    store = Store(c1, c2, c0)
    store.base, _ = world(c2, deleted_present=True)                                         # the preview's base graph was built from the head commit
    c = client(store, repo, tmp_path / "work")
    record_patch_preview(c, patch)
    with pytest.raises(BaseNotBuiltError):
        c.ask_change(patch_request(patch))


def test_a_different_patch_of_the_same_base_is_not_answered_against_the_preview_of_another_patch(repo, planted, tmp_path):
    """N-1: the head side of a patch cannot be matched against the graph, so the preview must be the one built from this very patch."""
    c0, c1, c2 = planted
    c3 = repo.commit({"svc/m.py": edit(M_V1, 7, "another edit")})                          # a different change on the same base
    built_from, asked = patch_of(repo, c1, c2), patch_of(repo, c1, c3)
    store = Store(c1, c2, c0)
    c = client(store, repo, tmp_path / "work")
    record_patch_preview(c, built_from)
    with pytest.raises(BaseNotBuiltError, match="not built from this patch"):
        c.ask_change(patch_request(asked))
    assert store.opened == []                                                               # refused before any graph was read


def record_patch_preview_ttl(c, patch, ttl_s):
    """As :func:`record_patch_preview` with a real expiry: the record's ``expiresAt`` is ``1.0 + ttl_s`` (the graph's keys carry the same ``EXPIRE``)."""
    import hashlib
    c._previews.begin(SYSTEM, OV, now=1.0, ttl_s=ttl_s)
    assert c._previews.finish(SYSTEM, OV, now=1.0, changed=[], ttl_s=ttl_s, patch_sha=hashlib.sha256(patch.encode()).hexdigest())


def clocked(store, repo, work, now):
    return Client(SYSTEM, host="127.0.0.1", port=16399, reader_factory=store.factory, repo_paths=lambda repo_id: repo.path, work_root=work, clock=lambda: now)


@pytest.mark.parametrize("use_case", ["impact", "review"])
def test_a_different_patch_on_a_record_past_its_expiry_is_expired_not_base_not_built(repo, planted, tmp_path, use_case):
    """D5-2 residual: the record still exists with another patch's digest but its overlay has expired (the keys' ``EXPIRE`` is the record's ``expiresAt``): ``preview-expired``,
    decided from the record, with no graph read."""
    c0, c1, c2 = planted
    c3 = repo.commit({"svc/m.py": edit(M_V1, 7, "another edit")})
    store = Store(c1, c2, c0)
    c = clocked(store, repo, tmp_path / "work", now=1000.0)
    record_patch_preview_ttl(c, patch_of(repo, c1, c2), ttl_s=100)                        # expired at 101
    with pytest.raises(PreviewExpired):
        c.ask_change({**patch_request(patch_of(repo, c1, c3)), "useCase": use_case})
    assert store.opened == []


def test_a_different_patch_on_a_record_before_its_expiry_is_still_base_not_built_and_reads_nothing(repo, planted, tmp_path):
    c0, c1, c2 = planted
    c3 = repo.commit({"svc/m.py": edit(M_V1, 7, "another edit")})
    store = Store(c1, c2, c0)
    c = clocked(store, repo, tmp_path / "work", now=50.0)
    record_patch_preview_ttl(c, patch_of(repo, c1, c2), ttl_s=100)
    with pytest.raises(BaseNotBuiltError, match="not built from this patch"):
        c.ask_change(patch_request(patch_of(repo, c1, c3)))
    assert store.opened == []


def test_the_same_patch_on_a_record_past_its_expiry_is_still_decided_by_the_graph(repo, planted, tmp_path):
    """The expiry shortcut is only for a digest that does not match; a matching digest is answered whenever the graph is there (the record's clock is not the store's)."""
    c0, c1, c2 = planted
    patch = patch_of(repo, c1, c2)
    c = clocked(Store(c1, c2, c0), repo, tmp_path / "work", now=1000.0)
    record_patch_preview_ttl(c, patch, ttl_s=100)
    assert c.ask_change(patch_request(patch))["answer"] is not None


@pytest.mark.parametrize("use_case", ["impact", "review"])
def test_a_patch_ask_on_an_overlay_that_is_gone_is_expired_not_base_not_built(repo, planted, tmp_path, use_case):
    """D5-2: a dropped, retired or never provisioned overlay is ``preview-expired`` for a patch anchor as for every other ask (the digest check must not hide it)."""
    c0, c1, c2 = planted
    patch = patch_of(repo, c1, c2)
    c = client(Store(c1, c2, c0), repo, tmp_path / "work")
    req = {**patch_request(patch), "useCase": use_case, "overlay": "zzzz9999"}
    with pytest.raises(PreviewExpired):
        c.ask_change(req)


def test_a_patch_ask_on_a_preview_built_from_a_range_or_not_recorded_is_refused(repo, planted, tmp_path):
    c0, c1, c2 = planted
    patch = patch_of(repo, c1, c2)
    c = client(Store(c1, c2, c0), repo, tmp_path / "work")
    with pytest.raises(BaseNotBuiltError):                                                  # not recorded at all
        c.ask_change(patch_request(patch))
    c._previews.begin(SYSTEM, OV, now=1.0, ttl_s=10 ** 12)
    c._previews.finish(SYSTEM, OV, now=1.0, changed=[])                                     # recorded, built from a range
    with pytest.raises(BaseNotBuiltError):
        c.ask_change(patch_request(patch))


def test_a_mixed_change_answer_names_both_graphs_in_its_recipe(repo, planted, tmp_path):
    """N-2: ``CD`` is reached from the deleted ``D`` (base graph only), ``CA`` from the changed ``A`` (head graph): the recipe names both graphs. The replay of each item on
    its own graph is live: ``tests/test_preview_access_live.py``."""
    c0, c1, c2 = planted
    out = ask(client(Store(c1, c2, c0), repo, tmp_path / "work"), c1, c2)
    assert out["answer"]["recipe"]["overlay"] == OV and out["answer"]["recipe"]["baseOverlay"] == OV_BASE
    answer.validate(out["answer"])

