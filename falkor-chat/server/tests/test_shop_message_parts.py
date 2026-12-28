"""Facts and own words on an agent message, live (cyber-storefront U3, graph note G8)."""

from __future__ import annotations

import pytest
from shop_graph_helpers import (
    AGENT,
    WS,
    StagedConnection,
    assert_index_scans,
    graph_image,
    join_visitor,
    plan_of,
    raw,
    services_on,
)

from falkorchat.config import CallContext

THREAD = "ada-t1"
AGENT_CTX = CallContext(ws=WS, actor=AGENT)


@pytest.fixture()
def shop(conn, wf_repo):
    return services_on(conn)


@pytest.fixture()
def ada(conn, wf_repo, shop):
    return join_visitor(wf_repo, "ada")


@pytest.fixture(params=[True, False], ids=["first message", "later message"])
def thread(request, shop, ada):
    if not request.param:
        shop.post_message(ada, thread_id=THREAD, text="hello")
    return THREAD


def answer(svc, **parts):
    return svc.post_agent_answer(AGENT_CTX, thread_id=THREAD, text="Hi.", **parts)["msgId"]


def properties(conn, msg_id):
    return raw(conn, "MATCH (m:Message {msgId: $m}) RETURN properties(m)", {"m": msg_id})[0][0]


@pytest.mark.parametrize("parts", [{}, {"shop_facts": None, "agent_text": None}])
def test_a_message_without_the_parts_is_as_before(conn, shop, ada, thread, parts):
    msg_id = answer(shop, **parts)

    stored = properties(conn, msg_id)
    created_at = stored.pop("createdAt")
    assert stored == {"msgId": msg_id, "text": "Hi.", "role": "assistant", "threadId": THREAD}
    assert shop.read_thread(ada, thread_id=THREAD)[-1] == {
        "msgId": msg_id, "text": "Hi.", "role": "assistant", "createdAt": created_at,
        "authorId": AGENT, "displayName": None, "authorType": ["Agent"],
        "toolsUsed": [],
    }


@pytest.mark.parametrize(("facts", "words"), [
    ("cart: 2 × Pebble Mouse", "Anything else?"), ("cart: empty", ""), ("", "Só isso?"),
])
def test_the_parts_are_stored_and_read_back_exactly(conn, shop, ada, thread, facts, words):
    msg_id = answer(shop, shop_facts=facts, agent_text=words)

    row = shop.read_thread(ada, thread_id=THREAD)[-1]
    assert (row["msgId"], row["text"]) == (msg_id, "Hi.")
    assert (row["shopFacts"], row["agentText"]) == (facts, words)
    stored = properties(conn, msg_id)
    assert (stored["shopFacts"], stored["agentText"]) == (facts, words)


@pytest.mark.parametrize("parts", [{}, {"shop_facts": "f", "agent_text": "w"}])
def test_the_agents_cart_is_stored_and_read_back_with_or_without_the_parts(
        conn, shop, ada, thread, parts):
    msg_id = answer(shop, agent_cart="[]", **parts)

    row = shop.read_thread(ada, thread_id=THREAD)[-1]
    assert (row["msgId"], row["agentCart"]) == (msg_id, "[]")
    assert ("shopFacts" in row) is bool(parts)
    assert properties(conn, msg_id)["agentCart"] == "[]"


@pytest.mark.parametrize("parts", [{"shop_facts": "f"}, {"agent_text": "w"},
                                   {"shop_facts": "", "agent_text": None}])
def test_one_part_without_the_other_raises_and_writes_nothing(conn, shop, ada, thread, parts):
    before = graph_image(conn)

    with pytest.raises(ValueError, match="shop_facts and agent_text"):
        answer(shop, **parts)

    assert graph_image(conn) == before


def test_only_the_messages_that_have_the_parts_show_them(shop, ada):
    shop.post_message(ada, thread_id=THREAD, text="hello")
    answer(shop)
    answer(shop, shop_facts="f", agent_text="")
    shop.post_message(ada, thread_id=THREAD, text="thanks")

    rows = shop.read_thread(ada, thread_id=THREAD)

    assert ["shopFacts" in row for row in rows] == [False, False, True, False]
    assert ["agentText" in row for row in rows] == [False, False, True, False]


def test_the_page_and_the_search_never_see_the_parts(shop, ada):
    msg_id = answer(shop, shop_facts="zebrafacts", agent_text="zebrawords")

    seen = [shop.read_messages(ada, thread_id=THREAD, since=0, limit=50),
            shop.get_message(ada, msg_id=msg_id)]

    assert "zebra" not in repr(seen)
    assert shop.search_messages(ada, query="zebrafacts") == []
    assert shop.search_messages(ada, query="zebrawords") == []


def test_the_answers_still_start_from_indexes(conn, shop, ada):
    staged = StagedConnection(conn)
    svc = services_on(staged)
    svc.post_agent_answer(AGENT_CTX, thread_id=THREAD, text="1", shop_facts="", agent_text="")
    svc.post_agent_answer(AGENT_CTX, thread_id=THREAD, text="2", shop_facts="", agent_text="")
    svc.read_thread(ada, thread_id=THREAD)

    anchors = ("(t:Thread)", "(dup:Message)", "(ua:User)", "(aa:Agent)")
    assert_index_scans(plan_of(conn, staged, "write", 1), *anchors)
    assert_index_scans(plan_of(conn, staged, "write", 2), *anchors)
    reads = len([c for c in staged.sent if c[1] == "read"])
    assert_index_scans(plan_of(conn, staged, "read", reads), "(t:Thread)")
