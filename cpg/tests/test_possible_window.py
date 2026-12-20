"""U1 of ``docs/plans/connected-code-graph-p3-tests-recall.md`` §2.1: a bounded, ordered window on the ``possible`` tests of a test answer. An absent window keeps today's bytes on every path (digests in
``tests/golden/window-default-digests.json``, captured before the window existed); an explicit window echoes itself and carries ``possibleTestsTotal``; V21 and the request parser hold the rest."""
from __future__ import annotations

import copy
import hashlib
import json

import pytest
from engine_answer_helpers import hid
from test_ac14_planted import load_world
from test_answer import rejects, t_entry, tm_doc
from tests_map_helpers import MapReader, sym_anchor
from window_default_helpers import GOLDEN, digests

from ccg import answer
from ccg.engine import tests_map as TM
from ccg.render import render_markdown
from clients import common
from clients.common import BadRequest, Client

pytestmark = pytest.mark.filterwarnings("ignore")

#: sha256 of the 55 stable digests (Markdown, impact, depends-on) as captured before the run counts widened the recipe query; computed from the old golden, so a re-pin of the file cannot move it
STABLE_SHA = "dc8105412a3a65a15934795bdaae528e0fc4c167cf11f4d736ccae8b12b3714c"


@pytest.fixture(scope="module")
def world():
    return load_world()


def ask(world, window=None, names=("hub_target",), question="tests-for-change"):
    g, ids_, _ = world
    kw = {} if window is None else {"window": window}
    return TM.build_test_answer(MapReader(g), [sym_anchor(g, ids_, n) for n in names], question=question, **kw)


def key(t, anchor_repos={"mono"}):
    return (t["distance"], t["repoId"] not in anchor_repos, t["repoId"], t["path"], t["symbolId"])


def possible(doc):
    return [t for t in doc["testMap"]["tests"] if t["status"] == "possible"]


def confirmed(doc):
    return [t for t in doc["testMap"]["tests"] if t["status"] == "confirmed"]


def page(world, offset, limit, **kw):
    return ask(world, {"offset": offset, "limit": limit}, **kw)


@pytest.fixture(scope="module")
def ordering(world):
    """The one ordering of the hub's 1,000 possible tests, from the independent key (not from any window)."""
    return [t["symbolId"] for t in sorted(possible(page(world, 0, answer.TESTS_WINDOW_MAX, names=("hub_target",))), key=key)]


# --- byte compatibility of the absent window -------------------------------------------------------

def test_every_default_answer_keeps_the_bytes_captured_before_the_window_existed():
    golden = json.loads(GOLDEN.read_text())
    got = digests()
    assert len(golden) == 90
    assert got == golden


def test_only_the_json_test_answer_digests_moved_when_the_run_counts_widened_the_recipe_query():
    """State-coupled plan S3a/S3c: the ``coverage_runs`` query text sits in ``recipe.queries``, so the 35 JSON test-answer digests were re-pinned once; the
    35 Markdown digests and the impact/depends-on digests (JSON and Markdown) are the bytes captured before the window existed and never move."""
    golden, got = json.loads(GOLDEN.read_text()), digests()
    stable = {k for k in golden if k.endswith(":markdown") or k.startswith(("impact:", "depends-on:"))}
    assert len(stable) == 55 and {k for k in golden if k not in stable} == {k for k in golden if k.endswith(":json") and not k.startswith(("impact:", "depends-on:"))}
    assert {k: got[k] for k in stable} == {k: golden[k] for k in stable}
    assert STABLE_SHA == hashlib.sha256(json.dumps({k: golden[k] for k in sorted(stable)}, sort_keys=True).encode()).hexdigest()


def test_a_default_answer_carries_neither_the_echo_nor_the_total(world):
    doc = ask(world)
    assert "possibleTestsWindow" not in doc["interpretation"]["request"]
    assert "possibleTestsTotal" not in doc["testMap"]
    assert doc["testMap"]["possibleTestsCap"] == answer.TESTS_POSSIBLE_MAX == 200


# --- the window --------------------------------------------------------------------------------

def test_the_window_constant_is_2000():
    assert answer.TESTS_WINDOW_MAX == 2000


def test_window_0_200_is_the_default_plus_the_echo_and_the_total_and_nothing_else(world):
    default, windowed = ask(world), page(world, 0, 200)
    echo = windowed["interpretation"]["request"].pop("possibleTestsWindow")
    total = windowed["testMap"].pop("possibleTestsTotal")
    assert (echo, total) == ({"offset": 0, "limit": 200}, 1000)
    assert answer.dumps(windowed) == answer.dumps(default)


def test_window_200_200_lists_the_201st_to_400th_of_the_one_ordering_and_no_confirmed_entry(world, ordering):
    doc = page(world, 200, 200)
    assert sorted(t["symbolId"] for t in possible(doc)) == sorted(ordering[200:400])
    assert confirmed(doc) == []
    tm = doc["testMap"]
    assert (tm["possibleTestsCap"], tm["possibleTestsTotal"], tm["possibleTestsNotListed"]) == (200, 1000, 600)
    assert tm["nearestUnlistedDistance"] == min(t["distance"] for t in possible(page(world, 0, 1000)) if t["symbolId"] in set(ordering[400:]))


def test_pages_0_to_4_concatenate_to_the_1000_without_duplicate_and_the_last_has_no_after_page_count(world, ordering):
    seen = []
    for n in range(5):
        doc = page(world, 200 * n, 200)
        ids = [t["symbolId"] for t in sorted(possible(doc), key=key)]
        assert ids == ordering[200 * n:200 * n + 200]
        seen += ids
        assert ("possibleTestsNotListed" in doc["testMap"]) == (n < 4)
        assert len(confirmed(doc)) == (2 if n == 0 else 0)
    assert seen == ordering and len(set(seen)) == 1000


def test_window_900_500_lists_100_and_has_no_after_page_count(world, ordering):
    doc = page(world, 900, 500)
    assert [t["symbolId"] for t in sorted(possible(doc), key=key)] == ordering[900:]
    assert "possibleTestsNotListed" not in doc["testMap"] and "nearestUnlistedDistance" not in doc["testMap"]
    assert doc["testMap"]["possibleTestsCap"] == 500


def test_an_offset_past_the_end_lists_no_possible_test_and_no_confirmed_one(world):
    doc = page(world, 1500, 10)
    assert doc["testMap"]["tests"] == [] and doc["testMap"]["possibleTestsTotal"] == 1000
    assert "possibleTestsNotListed" not in doc["testMap"]


def test_the_largest_window_lists_every_possible_test_and_the_confirmed_ones(world):
    doc = page(world, 0, answer.TESTS_WINDOW_MAX)
    assert (len(possible(doc)), len(confirmed(doc))) == (1000, 2)
    assert "possibleTestsNotListed" not in doc["testMap"]


def test_limit_1_lists_the_first_of_the_ordering(world, ordering):
    assert [t["symbolId"] for t in possible(page(world, 0, 1))] == ordering[:1]
    assert [t["symbolId"] for t in possible(page(world, 1, 1))] == ordering[1:2]


def test_a_window_on_test_map_keeps_the_code_section_and_the_page_of_tests(world, ordering):
    doc = page(world, 200, 200, question="test-map")
    assert [t["symbolId"] for t in sorted(possible(doc), key=key)] == ordering[200:400]
    assert doc["interpretation"]["request"]["possibleTestsWindow"] == {"offset": 200, "limit": 200}


def test_two_builds_of_one_window_are_the_same_bytes(world):
    assert answer.dumps(page(world, 200, 200)) == answer.dumps(page(world, 200, 200))


# --- V21 -------------------------------------------------------------------------------------------

def windowed_doc(world, offset=200, limit=200):
    return page(world, offset, limit)


def test_v21_accepts_every_page_of_the_hub(world):
    for off, lim in ((0, 200), (200, 200), (800, 200), (900, 500), (1500, 10), (0, 2000)):
        answer.validate(windowed_doc(world, off, lim))


def rej(world, mutate, pattern, window=(200, 200)):
    doc = windowed_doc(world, *window)
    answer.validate(doc)
    mutate(doc)
    with pytest.raises(answer.AnswerError, match=pattern):
        answer.validate(doc)


def test_v21_rejects_a_confirmed_entry_on_a_later_page(world):
    conf = confirmed(ask(world))[0]
    rej(world, lambda d: d["testMap"]["tests"].append(conf), "V21.*confirmed")


def test_v21_rejects_a_limit_over_the_constant(world):
    def m(d):
        d["interpretation"]["request"]["possibleTestsWindow"]["limit"] = 2001
        d["testMap"]["possibleTestsCap"] = 2001
    rej(world, m, "V21.*possibleTestsWindow")


def test_v21_accepts_the_limit_at_the_constant(world):
    answer.validate(windowed_doc(world, 0, 2000))


def test_v21_rejects_a_cap_that_disagrees_with_the_echo(world):
    rej(world, lambda d: d["testMap"].update(possibleTestsCap=200 + 1), "V21.*possibleTestsCap")


def test_v21_rejects_a_total_without_a_window(world):
    doc = ask(world)
    doc["testMap"]["possibleTestsTotal"] = 1000
    with pytest.raises(answer.AnswerError, match="V21.*possibleTestsTotal"):
        answer.validate(doc)


def test_v21_rejects_a_window_without_a_total(world):
    rej(world, lambda d: d["testMap"].pop("possibleTestsTotal"), "V21.*possibleTestsTotal")


def test_v21_rejects_a_wrong_listed_count(world):
    rej(world, lambda d: d["testMap"]["tests"].pop(), "V21.*lists")


def test_v21_rejects_a_total_that_is_not_offset_plus_listed_plus_after_page(world):
    rej(world, lambda d: d["testMap"].update(possibleTestsTotal=1001), "V21.*possibleTestsTotal")


def test_v21_still_reads_the_default_cap_from_the_constant_when_no_window_is_asked():
    doc = tm_doc("tests-for-change")
    rejects(doc, lambda d: d["testMap"].update(possibleTestsCap=201), "V21.*possibleTestsCap")


def test_v21_rejects_after_page_distance_below_a_listed_one(world):
    rej(world, lambda d: d["testMap"].update(nearestUnlistedDistance=1), "V21.*nearestUnlistedDistance", window=(0, 150))


def test_schema_accepts_the_window_echo_and_rejects_an_extra_or_a_negative_key(world):
    rej(world, lambda d: d["interpretation"]["request"]["possibleTestsWindow"].update(extra=1), "")
    rej(world, lambda d: d["interpretation"]["request"]["possibleTestsWindow"].update(offset=-1), "")
    rej(world, lambda d: d["testMap"].update(possibleTestsTotal=-1), "")


# --- Markdown --------------------------------------------------------------------------------------

HINT = "ask with possibleTestsWindow"


def test_the_markdown_hint_appears_for_a_window_request_that_leaves_tests_after_the_page(world):
    text = render_markdown(page(world, 0, 200))
    assert HINT in text and "{offset: 200, limit:" in text


def test_the_markdown_hint_names_the_next_offset_of_a_later_page(world):
    assert "{offset: 400, limit:" in render_markdown(page(world, 200, 200))


def test_no_hint_for_a_default_cut_answer(world):
    text = render_markdown(ask(world))
    assert "800 further possible tests not listed" in text and HINT not in text


def test_no_hint_for_a_window_that_reaches_the_end(world):
    assert HINT not in render_markdown(page(world, 900, 500))


# --- the request ----------------------------------------------------------------------------------

SYMBOL = {"kind": "symbol", "repo": "r", "qname": "m.py::f"}
LOCATION = {"kind": "location", "repo": "r", "path": "m.py"}


def req(use_case="tests-for-change", anchor=SYMBOL, **extra):
    return {"useCase": use_case, "anchor": anchor, **extra}


@pytest.mark.parametrize("use_case", ["tests-for-change", "test-map"])
@pytest.mark.parametrize("anchor", [SYMBOL, LOCATION, {"kind": "location", "repo": "r", "path": "m.py", "line": 3}])
def test_a_window_is_accepted_for_a_test_use_case_on_a_symbol_or_location(use_case, anchor):
    assert common.check_window(req(use_case, anchor, possibleTestsWindow={"offset": 0, "limit": 5}), use_case, anchor) == {"offset": 0, "limit": 5}


def test_no_window_is_none():
    assert common.check_window(req(), "tests-for-change", SYMBOL) is None


@pytest.mark.parametrize("bad", [
    {"offset": -1, "limit": 5}, {"offset": 0, "limit": 0}, {"offset": 0, "limit": 2001}, {"offset": 0.5, "limit": 5}, {"offset": True, "limit": 5}, {"offset": "0", "limit": 5},
    {"offset": 0}, {"limit": 5}, {"offset": 0, "limit": 5, "extra": 1}, [0, 5], None, 7,
])
def test_a_malformed_window_is_a_bad_request(bad):
    with pytest.raises(BadRequest):
        common.check_window(req(possibleTestsWindow=bad), "tests-for-change", SYMBOL)


def test_the_limit_2000_is_accepted_and_the_offset_0_with_limit_1_too():
    assert common.check_window(req(possibleTestsWindow={"offset": 7, "limit": 2000}), "tests-for-change", SYMBOL)["limit"] == 2000
    assert common.check_window(req(possibleTestsWindow={"offset": 0, "limit": 1}), "tests-for-change", SYMBOL) == {"offset": 0, "limit": 1}


@pytest.mark.parametrize("use_case,anchor", [
    ("impact", SYMBOL), ("depends-on", SYMBOL), ("review", {"kind": "change", "repo": "r", "base": "a", "head": "b"}),
    ("tests-for-change", {"kind": "change", "repo": "r", "base": "a", "head": "b"}), ("tests-for-change", {"kind": "name", "name": "f"}),
    ("test-map", {"kind": "contract", "key": "k"}), ("test-map", {"kind": "config", "repo": "r", "path": "p"}),
])
def test_a_window_is_a_bad_request_for_another_use_case_or_anchor_kind(use_case, anchor):
    with pytest.raises(BadRequest):
        common.check_window(req(use_case, anchor, possibleTestsWindow={"offset": 0, "limit": 5}), use_case, anchor)


def test_parse_request_lets_the_window_key_through():
    assert common.parse_request(req(possibleTestsWindow={"offset": 0, "limit": 5}))[0] == "tests-for-change"


class _Stub:
    """A client over stub readers: the test builder records what it was asked."""

    def __init__(self):
        self.calls = []

    def builder(self, reader, anchors, *, question, **kw):
        self.calls.append(kw)
        return {"stub": True}


def _client(stub):
    return Client(system="s", reader_factory=lambda *a, **k: object(), test_builder=stub.builder, manifest=None, host="127.0.0.1", port=1)


def test_the_client_passes_the_window_to_the_builder_only_when_asked(monkeypatch):
    stub = _Stub()
    c = _client(stub)
    monkeypatch.setattr(common, "_resolve_anchor", lambda reader, spec: type("R", (), {"status": "resolved", "anchors": [common.A.SymbolAnchor.__new__(common.A.SymbolAnchor)]})())
    monkeypatch.setattr(answer, "validate", lambda doc: None)
    c.ask(req())
    c.ask(req(possibleTestsWindow={"offset": 3, "limit": 4}))
    assert stub.calls == [{}, {"window": {"offset": 3, "limit": 4}}]


def test_a_change_request_with_a_window_is_a_bad_request():
    stub = _Stub()
    with pytest.raises(BadRequest):
        _client(stub).ask(req(anchor={"kind": "change", "repo": "r", "base": "a", "head": "b"}, possibleTestsWindow={"offset": 0, "limit": 5}))


# --- the surface: Client, CLI, MCP over the planted hub ------------------------------------------------

class HubReader(MapReader):
    def _x_repo_exists(self, repo):
        return [(repo,)] if any(n.get("repoId") == repo for nodes in self._nodes.values() for n in nodes.values()) else []


HUB = {"kind": "symbol", "repo": "mono", "qname": "svc/pkg/hub.py::hub_target"}


@pytest.fixture
def hub_client(world):
    g = world[0]
    return Client("s", host="127.0.0.1", port=16399, reader_factory=lambda system, host, port: HubReader(g))


def test_the_client_answers_a_window_request_with_that_page(hub_client, ordering):
    doc = hub_client.ask(req(anchor=HUB, possibleTestsWindow={"offset": 200, "limit": 200}))
    assert doc["interpretation"]["request"]["possibleTestsWindow"] == {"offset": 200, "limit": 200}
    assert sorted(t["symbolId"] for t in possible(doc)) == sorted(ordering[200:400])


def test_the_client_answers_a_request_without_a_window_with_the_default_bytes(hub_client, world):
    assert answer.dumps(hub_client.ask(req(anchor=HUB))) == answer.dumps(ask(world))


def test_the_cli_and_the_mcp_server_print_the_same_window_page_as_the_client(hub_client):
    import asyncio
    import io

    from clients.cli import main as cli
    from clients.mcp import server as S
    request = req(anchor=HUB, possibleTestsWindow={"offset": 800, "limit": 500})
    want = answer.dumps(hub_client.ask(request))
    out = io.StringIO()
    assert cli.main(["ask", "--request", json.dumps(request)], client_factory=lambda system: hub_client, stdout=out, stderr=io.StringIO()) == 0
    assert out.getvalue().encode() == want
    res = asyncio.run(S.build_server(lambda system: hub_client).call_tool("ask", {"request": request}))
    assert not res.isError and res.content[0].text.encode() == want


def test_the_mcp_server_refuses_a_bad_window_as_a_bad_request(hub_client):
    import asyncio

    from clients.mcp import server as S
    res = asyncio.run(S.build_server(lambda system: hub_client).call_tool("ask", {"request": req(anchor=HUB, possibleTestsWindow={"offset": 0, "limit": 2001})}))
    assert res.isError and "bad-request" in res.content[0].text


def test_the_client_windows_a_whole_file_ask_too(hub_client, world, monkeypatch):
    g, ids_, _ = world
    resolved = type("R", (), {"status": "resolved", "anchors": [sym_anchor(g, ids_, "hub_target")]})()
    monkeypatch.setattr(common, "_resolve_file", lambda reader, spec: resolved)                  # the file resolver needs File nodes the planted world lacks
    doc = hub_client.ask(req(anchor={"kind": "location", "repo": "mono", "path": "svc/pkg/hub.py"}, possibleTestsWindow={"offset": 0, "limit": 7}))
    assert doc["interpretation"]["request"]["possibleTestsWindow"] == {"offset": 0, "limit": 7}
    assert len(possible(doc)) == 7 and doc["testMap"]["possibleTestsCap"] == 7


def test_v21_rejects_a_listed_possible_test_past_the_end_of_the_possible_tests(world):
    extra = copy.deepcopy(possible(page(world, 0, 1))[0])
    rej(world, lambda d: d["testMap"]["tests"].append(extra), "V21.*lists", window=(1500, 10))
