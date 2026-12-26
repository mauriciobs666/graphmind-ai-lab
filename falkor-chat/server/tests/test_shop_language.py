"""The visitor's language and the shop's opener, live (cyber-storefront U3, graph note G5, G6)."""

from __future__ import annotations

import pytest
from shop_graph_helpers import (
    AGENT,
    WS,
    StagedConnection,
    assert_index_scans,
    click,
    graph_image,
    join_visitor,
    plan_of,
    raw,
    seed_products,
    services_on,
)

from falkorchat.config import CallContext
from falkorchat.repository import Repository
from falkorchat.services import Opener

THREAD = "ada-t1"
AGENT_CTX = CallContext(ws=WS, actor=AGENT)


@pytest.fixture()
def shop(conn, wf_repo):
    seed_products(conn)
    return services_on(conn)


@pytest.fixture()
def ada(conn, wf_repo, shop):
    ctx = join_visitor(wf_repo, "ada")
    click(shop, ctx, "o1", quantity=2)
    return ctx


def opener(language, msg_id=None):
    """Every part names its language, so a mix of two versions shows."""
    return Opener(
        text=f"text {language}", shop_facts=f"facts {language}", agent_text=f"words {language}",
        summary=msg_id and {"messageId": msg_id, "address": f"address {language}"},
    )


def agent_says(svc, text="text en", **parts):
    return svc.post_agent_answer(AGENT_CTX, thread_id=THREAD, text=text, **parts)["msgId"]


def visitor_says(svc, ctx, text="hello"):
    return svc.post_message(ctx, thread_id=THREAD, text=text)["msgId"]


def open_chat(svc, ctx):
    """An opener in English with its two parts and its summary, as checkout leaves it."""
    msg_id = agent_says(svc, shop_facts="facts en", agent_text="words en")
    assert svc.save_shown_summary(ctx, summary=opener("en", msg_id).summary)
    return msg_id


def stored(conn, visitor="ada"):
    """Language, summary, and `(msgId, text, shopFacts, agentText)` of every message."""
    [[language, summary]] = raw(
        conn, "MATCH (u:User {userId: $v}) OPTIONAL MATCH (k:Cart {customerId: $v}) "
              "RETURN u.language, k.shownSummary", {"v": visitor})
    messages = raw(conn, "MATCH (m:Message) RETURN m.msgId, m.text, m.shopFacts, m.agentText "
                         "ORDER BY m.createdAt")
    return language, summary, [tuple(m) for m in messages]


# ── reading language and lock ─────────────────────────────────────────────────

#: what is in the thread -> is the language locked; `opener` when the state names one
THREADS = {
    "empty": ([], False),
    "opener": (["agent"], False),
    "opener, answer": (["agent", "visitor"], True),
    "opener, answer, reply": (["agent", "visitor", "agent"], True),
    "visitor first": (["visitor"], True),
    "visitor first, reply": (["visitor", "agent"], True),
}
LOCKED = [name for name, (_who, locked) in THREADS.items() if locked]


def write_thread(svc, ctx, name):
    return [agent_says(svc) if who == "agent" else visitor_says(svc, ctx)
            for who in THREADS[name][0]]


@pytest.mark.parametrize("name", THREADS)
def test_the_language_is_locked_once_the_visitor_has_written(shop, ada, name):
    ids = write_thread(shop, ada, name)

    assert shop.language_state(ada, thread_id=THREAD) == {
        "language": "en", "locked": THREADS[name][1],
        "openerMsgId": ids[0] if name == "opener" else None, "sameVisit": True,
    }


def test_the_state_says_when_the_conversation_is_not_the_visitors(wf_repo, shop, ada):
    join_visitor(wf_repo, "bob")

    for thread_id in ("ada-t0", "bob-t1", None):
        assert shop.language_state(ada, thread_id=thread_id)["sameVisit"] is False


def test_nobody_has_no_language(conn, wf_repo, shop, ada):
    """An id that never joined, and a user without a token who names a thread."""
    wf_repo.ensure_user(WS, user_id="staff", display_name="Staff")
    raw(conn, "MATCH (u:User {userId: 'staff'}) SET u.threadId = 'staff-t1'")
    before = graph_image(conn)

    for actor in ("ghost", "staff"):
        ctx, thread_id = CallContext(ws=WS, actor=actor), f"{actor}-t1"
        assert shop.language_state(ctx, thread_id=thread_id) is None
        assert shop.set_language(
            ctx, thread_id=thread_id, language="es", opener=opener("es")
        ) == {"outcome": "no_visitor", "language": None, "openerMsgId": None}
        assert shop.rewrite_opener(ctx, thread_id=thread_id, opener=opener("es")) == {
            "outcome": "no_visitor", "openerMsgId": None}
    assert graph_image(conn) == before


# ── changing the language ─────────────────────────────────────────────────────


@pytest.mark.parametrize("given", [None, opener("es", "m1")])
def test_an_empty_conversation_changes_the_language_alone(conn, shop, ada, given):
    shop.save_shown_summary(ada, summary={"messageId": "m0"})

    assert shop.set_language(ada, thread_id=THREAD, language="es", opener=given) == {
        "outcome": "changed", "language": "es", "openerMsgId": None}

    assert stored(conn) == ("es", '{"messageId": "m0"}', [])


def test_an_opener_is_replaced_with_the_language_in_one_write(conn, shop, ada):
    msg_id = open_chat(shop, ada)
    [before] = shop.read_thread(ada, thread_id=THREAD)
    staged = StagedConnection(conn)

    answer = services_on(staged, now=9_000).set_language(
        ada, thread_id=THREAD, language="pt-BR", opener=opener("pt-BR", msg_id))

    assert answer == {"outcome": "changed", "language": "pt-BR", "openerMsgId": msg_id}
    assert len(staged.sent) == 1
    assert shop.language_state(ada, thread_id=THREAD)["language"] == "pt-BR"
    assert shop.get_shown_summary(ada) == {"messageId": msg_id, "address": "address pt-BR"}
    assert shop.read_thread(ada, thread_id=THREAD) == [
        {**before, "text": "text pt-BR", "shopFacts": "facts pt-BR", "agentText": "words pt-BR"}]
    assert raw(conn, "MATCH (t:Thread {threadId: $t}) RETURN t.updatedAt",
               {"t": THREAD}) == [[9_000]]


@pytest.mark.parametrize("change", [
    lambda svc, ctx, given: svc.set_language(
        ctx, thread_id=THREAD, language="es", opener=given),
    lambda svc, ctx, given: svc.rewrite_opener(ctx, thread_id=THREAD, opener=given),
], ids=["language", "opener"])
def test_a_new_opener_keeps_the_summary_usable_for_the_order(shop, ada, change):
    """Both write the summary in the same form as `save_shown_summary`."""
    msg_id = open_chat(shop, ada)
    cart = shop.get_cart(ada)
    line = {**cart["items"][0], "unitPrice": 19.99}
    summary = {"messageId": msg_id, "lines": [line], "address": "São João 1",
               **{key: cart[key] for key in ("subtotal", "shipping", "total")}}

    change(shop, ada, Opener(text="t", shop_facts="f", agent_text="w", summary=summary))

    shown = shop.get_shown_summary(ada)
    assert shown == summary
    assert shop.place_order(ada, shown=shown)["outcome"] == "placed"


@pytest.mark.parametrize("change", [
    lambda svc, ctx, given: svc.set_language(
        ctx, thread_id=THREAD, language="es", opener=given),
    lambda svc, ctx, given: svc.rewrite_opener(ctx, thread_id=THREAD, opener=given),
], ids=["language", "rewrite"])
def test_an_opener_without_a_summary_clears_the_old_one(conn, shop, ada, change):
    open_chat(shop, ada)

    change(shop, ada, Opener(text="Your cart is empty.", shop_facts="", agent_text="",
                             summary=None))

    _language, summary, [(_id, *parts)] = stored(conn)
    assert (summary, parts) == (None, ["Your cart is empty.", "", ""])


def test_an_opener_works_without_a_cart(conn, wf_repo, shop):
    bob = join_visitor(wf_repo, "bob")
    msg_id = shop.post_agent_answer(AGENT_CTX, thread_id="bob-t1", text="hi")["msgId"]

    assert shop.set_language(bob, thread_id="bob-t1", language="es", opener=opener("es", msg_id))[
        "outcome"] == "changed"
    assert shop.rewrite_opener(bob, thread_id="bob-t1", opener=opener("fr", msg_id))[
        "outcome"] == "rewritten"
    assert stored(conn, "bob") == ("es", None, [(msg_id, "text fr", "facts fr", "words fr")])


def test_an_opener_the_caller_did_not_know_of_is_not_left_in_the_old_language(conn, shop, ada):
    open_chat(shop, ada)
    before = graph_image(conn)

    assert shop.set_language(ada, thread_id=THREAD, language="es", opener=None) == {
        "outcome": "opener_text_missing", "language": "en", "openerMsgId": None}

    assert graph_image(conn) == before


@pytest.mark.parametrize("name", LOCKED)
def test_a_conversation_the_visitor_wrote_in_is_locked_for_both(conn, shop, ada, name):
    write_thread(shop, ada, name)
    shop.save_shown_summary(ada, summary={"messageId": "m0"})
    before = graph_image(conn)

    for given in (None, opener("es", "m1")):
        assert shop.set_language(ada, thread_id=THREAD, language="es", opener=given) == {
            "outcome": "locked", "language": "en", "openerMsgId": None}
    assert shop.rewrite_opener(ada, thread_id=THREAD, opener=opener("es", "m1")) == {
        "outcome": "locked", "openerMsgId": None}
    assert graph_image(conn) == before


@pytest.mark.parametrize("thread_id", ["ada-t0", "bob-t1", None])
def test_another_conversation_changes_nothing(conn, wf_repo, shop, ada, thread_id):
    """Bob's conversation holds an opener: nothing of his may change either."""
    join_visitor(wf_repo, "bob")
    shop.post_agent_answer(AGENT_CTX, thread_id="bob-t1", text="hi bob")
    open_chat(shop, ada)
    before = graph_image(conn)

    assert shop.set_language(
        ada, thread_id=thread_id, language="es", opener=opener("es", "m1")
    ) == {"outcome": "other_visit", "language": "en", "openerMsgId": None}
    assert shop.rewrite_opener(ada, thread_id=thread_id, opener=opener("es", "m1")) == {
        "outcome": "other_visit", "openerMsgId": None}
    assert graph_image(conn) == before


@pytest.mark.parametrize("language", [None, "", "  "])
def test_a_missing_language_raises_and_deletes_nothing(conn, shop, ada, language):
    before = graph_image(conn)

    with pytest.raises(ValueError, match="language"):
        shop.set_language(ada, thread_id=THREAD, language=language, opener=None)

    assert graph_image(conn) == before


# ── rewriting the opener ──────────────────────────────────────────────────────


def test_a_second_checkout_rewrites_the_opener(conn, shop, ada):
    msg_id = open_chat(shop, ada)
    [before] = shop.read_thread(ada, thread_id=THREAD)
    staged = StagedConnection(conn)

    answer = services_on(staged, now=9_000).rewrite_opener(
        ada, thread_id=THREAD, opener=opener("new", msg_id))

    assert answer == {"outcome": "rewritten", "openerMsgId": msg_id}
    assert len(staged.sent) == 1
    assert shop.get_shown_summary(ada) == {"messageId": msg_id, "address": "address new"}
    assert shop.read_thread(ada, thread_id=THREAD) == [
        {**before, "text": "text new", "shopFacts": "facts new", "agentText": "words new"}]
    assert stored(conn)[0] == "en"
    assert raw(conn, "MATCH (t:Thread {threadId: $t}) RETURN t.updatedAt",
               {"t": THREAD}) == [[9_000]]


def test_an_empty_conversation_has_no_opener_to_rewrite(conn, shop, ada):
    before = graph_image(conn)

    assert shop.rewrite_opener(ada, thread_id=THREAD, opener=opener("new", "m1")) == {
        "outcome": "no_opener", "openerMsgId": None}

    assert graph_image(conn) == before


@pytest.mark.parametrize("missing", ["text", "shop_facts", "agent_text"])
def test_an_opener_has_all_its_parts(missing):
    parts = {"text": "t", "shop_facts": "f", "agent_text": "w", "summary": None}
    with pytest.raises(ValueError, match=missing):
        Opener(**{**parts, missing: None})


# ── another writer just before the write ──────────────────────────────────────

CHANGES = {
    "language": lambda svc, ctx, given: svc.set_language(
        ctx, thread_id=THREAD, language="es", opener=given),
    "rewrite": lambda svc, ctx, given: svc.rewrite_opener(ctx, thread_id=THREAD, opener=given),
}


@pytest.mark.parametrize("change", CHANGES)
def test_the_visitors_first_message_at_the_last_moment_wins(conn, shop, ada, change):
    msg_id = open_chat(shop, ada)
    images = []

    def write():
        visitor_says(shop, ada, "yes")
        images.append(graph_image(conn))

    staged = StagedConnection(conn).before("write", 1, write)

    answer = CHANGES[change](services_on(staged), ada, opener("es", msg_id))

    staged.assert_all_steps_ran()
    assert answer["outcome"] == "locked"
    assert graph_image(conn) == images[0]


@pytest.mark.parametrize("change", CHANGES)
def test_a_reset_at_the_last_moment_wins(conn, shop, ada, change):
    msg_id = open_chat(shop, ada)
    images = []

    def reset():
        assert Repository(conn).reset_participant(
            WS, participant_id="ada", new_thread_id="ada-t2", thread_title="Shop", now=2000,
        )["scoped"] is True
        images.append(graph_image(conn))

    staged = StagedConnection(conn).before("write", 1, reset)

    answer = CHANGES[change](services_on(staged), ada, opener("es", msg_id))

    staged.assert_all_steps_ran()
    assert answer["outcome"] == "other_visit"
    assert graph_image(conn) == images[0]
    # the new conversation is unlocked again
    assert shop.set_language(ada, thread_id="ada-t2", language="es", opener=None)[
        "outcome"] == "changed"
    assert shop.rewrite_opener(ada, thread_id="ada-t2", opener=opener("es", msg_id))[
        "outcome"] == "no_opener"


def test_an_opener_at_the_last_moment_is_not_left_in_the_old_language(conn, shop, ada):
    staged = StagedConnection(conn).before("write", 1, lambda: open_chat(shop, ada))

    answer = services_on(staged).set_language(
        ada, thread_id=THREAD, language="es", opener=None)

    staged.assert_all_steps_ran()
    assert answer["outcome"] == "opener_text_missing"
    assert stored(conn)[0] == "en"


# ── plans, on the text the methods send ───────────────────────────────────────


def test_language_and_opener_start_from_indexes(conn, shop, ada):
    msg_id = open_chat(shop, ada)
    staged = StagedConnection(conn)
    svc = services_on(staged)
    svc.language_state(ada, thread_id=THREAD)
    svc.set_language(ada, thread_id=THREAD, language="es", opener=opener("es", msg_id))
    svc.rewrite_opener(ada, thread_id=THREAD, opener=opener("es", msg_id))

    assert_index_scans(plan_of(conn, staged, "read"), "(u:User)", "(t:Thread)")
    for number in (1, 2):
        assert_index_scans(
            plan_of(conn, staged, "write", number), "(u:User)", "(t:Thread)", "(cart:Cart)")
