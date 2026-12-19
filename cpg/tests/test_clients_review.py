"""P3 D2b through the client: ``ask_change`` of a ``change`` anchor with ``overlay`` answers ``useCase: "review"`` (schema 1.4) and, for the first time, ``tests-for-change`` and ``test-map`` on the preview's head graph
(``docs/plans/connected-code-graph-p3.md`` §3.4 "Test map of a preview is in D"). Offline over the planted change of ``tests/test_clients_change_preview.py`` (a real repository for the git side, in-memory graphs);
the review's own sections are held by ``tests/test_review.py``."""
from __future__ import annotations

import pytest
from review_helpers import ReviewReads
from test_change import Repo  # noqa: F401  (the ``repo`` fixture's class)
from test_clients_change import ChangeReader, range_request
from test_clients_change_preview import OV, OV_BASE, Store, ask, client, planted, planted_commits, repo  # noqa: F401  (fixtures)
from tests_map_helpers import MapReader

from ccg import answer
from clients import common
from clients.common import BadRequest, NoChangedSymbols


class ReviewReader(ReviewReads, ChangeReader, MapReader):
    def __init__(self, g, overlay):
        super().__init__(g)
        self.overlay = overlay


class ReviewStore(Store):
    def factory(self, system, host, port, overlay=None):
        self.opened.append(overlay)
        g = {OV: self.head, OV_BASE: self.base}.get(overlay, self.live if overlay is None else None)
        if g is None:
            from test_clients_change_preview import Gone
            return Gone()
        return ReviewReader(g, overlay)


def review_request(base, head, **extra):
    return {**range_request(base, head), "useCase": "review", "overlay": OV, **extra}


def test_a_review_of_a_planted_change_is_a_1_4_answer_of_both_graphs_and_never_reads_the_live_key(repo, planted):
    c0, c1, c2 = planted
    store = ReviewStore(c1, c2, c0)
    out = client(store, repo).ask_change(review_request(c1, c2))
    doc = out["answer"]
    answer.validate(doc)
    assert doc["answerSchemaVersion"] == "1.4" and doc["interpretation"]["request"]["useCase"] == "review"
    assert (doc["recipe"]["overlay"], doc["recipe"]["baseOverlay"]) == (OV, OV_BASE)
    assert sorted(a["qname"] for a in doc["interpretation"]["request"]["anchors"]) == ["m.A", "m.D"]            # D, which the head lost, is walked on the base
    assert sorted(i["subject"]["qname"] for i in doc["items"]) == ["job.CD", "web.CA"]
    assert doc["review"]["brokenContracts"] == [] and doc["review"]["configWiring"] == []
    assert doc["review"]["existingCount"] == 1 and "existing" not in doc["review"]                         # web.CA calls A, untested in the base and in the head: existing, and hidden
    assert [(a["qname"], a["side"]) for a in sorted(out["change"]["anchors"], key=lambda a: a["qname"])] == [("m.A", "head"), ("m.D", "base")]
    assert None not in store.opened


def test_show_existing_adds_the_group_and_ask_returns_the_same_bytes_as_ask_change(repo, planted):
    c0, c1, c2 = planted
    c = client(ReviewStore(c1, c2, c0), repo)
    shown = c.ask(review_request(c1, c2, showExisting=True))
    assert shown["interpretation"]["request"]["showExisting"] is True and [e["qname"] for e in shown["review"]["existing"]["code"]] == ["web.CA"] and shown["review"]["existingCount"] == 1
    assert answer.dumps(c.ask(review_request(c1, c2))) == answer.dumps(c.ask_change(review_request(c1, c2))["answer"])


def test_a_review_needs_the_overlay_of_a_preview_and_a_change_anchor_and_show_existing_belongs_to_it_only(repo, planted):
    c0, c1, c2 = planted
    c = client(ReviewStore(c1, c2, c0), repo)
    with pytest.raises(BadRequest, match="preview"):
        c.ask_change({**review_request(c1, c2), "overlay": None})
    with pytest.raises(BadRequest, match="change anchor"):
        c.ask({"useCase": "review", "anchor": {"kind": "symbol", "repo": "repo-a", "qname": "m.A"}, "overlay": OV})
    with pytest.raises(BadRequest, match="review"):
        c.ask_change({**range_request(c1, c2), "overlay": OV, "showExisting": True})
    assert "review" in common.USE_CASES


def test_a_change_that_meets_no_symbol_is_the_typed_no_changed_symbols(repo, planted):
    c0, c1, c2 = planted
    with pytest.raises(NoChangedSymbols):
        client(ReviewStore(c1, c2, c0), repo).ask(review_request(c1, c1))


@pytest.mark.parametrize("use_case", ["test-map", "tests-for-change"])
def test_the_test_map_of_a_preview_is_answered_on_the_head_graph_and_a_symbol_the_head_lost_is_under_deleted(repo, planted, use_case):
    c0, c1, c2 = planted
    store = ReviewStore(c1, c2, c0)
    out = client(store, repo).ask_change({**range_request(c1, c2), "useCase": use_case, "overlay": OV})
    doc = out["answer"]
    answer.validate(doc)
    assert doc["answerSchemaVersion"] == "1.3" and doc["interpretation"]["request"]["useCase"] == use_case and doc["recipe"]["overlay"] == OV
    assert [a["qname"] for a in doc["interpretation"]["request"]["anchors"]] == ["m.A"]                    # D is gone from the head: no test map
    assert [d["qname"] for d in out["change"]["deleted"]] == ["m.D"] and set(store.opened) == {OV, OV_BASE}
    assert not any(q["name"].startswith("base_") for q in doc["recipe"]["queries"])


def test_a_test_map_of_a_change_whose_only_symbol_was_deleted_is_no_answer_with_its_report(repo, planted, monkeypatch):
    from ccg.engine import anchors as A
    c0, c1, c2 = planted
    store = ReviewStore(c1, c2, c0)
    real = A.resolve_change_sides
    monkeypatch.setattr(A, "resolve_change_sides", lambda *a, **k: (lambda r: A.SidedResolution(head=(), base=r.base, added=r.added, not_mapped=r.not_mapped, not_mapped_head=r.not_mapped_head))(real(*a, **k)))
    out = client(store, repo).ask_change({**range_request(c1, c2), "useCase": "test-map", "overlay": OV})
    assert out["answer"] is None and [a["qname"] for a in out["change"]["deleted"]] == ["m.D"]
    with pytest.raises(NoChangedSymbols):
        client(store, repo).ask({**range_request(c1, c2), "useCase": "test-map", "overlay": OV})
