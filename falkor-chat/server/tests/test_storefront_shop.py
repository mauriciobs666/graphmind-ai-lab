"""The storefront's cart clicks, language change, checkout and visit
(cyber-storefront U4, `docs/plans/cyber-storefront.md` §3.2 to §3.5).

Below HTTP: what is written, what the shop says, and what happens when something else gets
in between two calls. The routes' contracts are in `test_storefront_api.py`.
"""

from __future__ import annotations

import itertools
import threading
import time

import pytest
from redis import exceptions as redis_exceptions

import shop_graph_helpers as graph
from falkorchat import db
from falkorchat import executor as executor_module
from falkorchat.config import CallContext
from falkorchat.executor import WorkflowExecutor
from falkorchat.repository import Repository
from falkorchat.services import Services
from falkorchat.storefront import (
    CartEmptyError,
    DemoNotSeededError,
    LanguageLockedError,
    Storefront,
    TurnInProgressError,
    UnknownParticipantError,
    UnknownProductError,
    VisitResetError,
    visit_of,
)

AGENT, WS, LOCALES = graph.AGENT, graph.WS, graph.LOCALES
ADDRESS = "12 Rua das Flores"
#: One clock for every shop of a test: two processes share the wall clock too.
_TICKS = itertools.count(1_000_000)


@pytest.fixture()
def products(conn, wf_repo):
    """An empty `ws:test` with the demo agent, and four products in the throwaway catalogue."""
    graph.seed_products(conn)
    wf_repo.ensure_agent(WS, agent_id=AGENT, name="Demo agent", created_at=90)
    yield conn
    db.reference_graph(conn).query("MATCH (n) DETACH DELETE n")


class _Trigger:
    """Stands for the agent: records what each turn was given."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def maybe_trigger(self, ctx, **kwargs):
        self.calls.append(kwargs)
        return {"status": "waiting"}


def _shop(connection, **overrides) -> Storefront:
    services = Services(Repository(connection), clock=lambda: next(_TICKS))
    options = {
        "presenter_key": "k", "turn_workers": 1, "quiesce_s": 5.0, "ws": WS,
        "agent_id": AGENT, "locales": LOCALES, **overrides,
    }
    return Storefront(services, **options)


@pytest.fixture()
def shop(products):
    return _shop(products)


def _ctx(who) -> CallContext:
    return CallContext(ws=WS, actor=who.participant_id)


def _click(shop, who, op_id="c-1", *, product="pebble-mouse", op="add", quantity=1, visit=None):
    return shop.click_cart(
        who, op_id=op_id, visit=visit or visit_of(who.thread_id), product_id=product,
        op=op, quantity=quantity,
    )


def _say(shop, who, text="hello", *, thread_id=None):
    return shop._services.post_message(
        _ctx(who), thread_id=thread_id or who.thread_id, text=text, mentions=[AGENT],
    )


def _thread(shop, who, thread_id=None):
    return shop._services.read_thread(_ctx(who), thread_id=thread_id or who.thread_id)


def _summary(shop, who):
    return shop._services.get_shown_summary(_ctx(who))


def _staged(products, shop, stage):
    """`shop` again, on a connection whose calls `stage(staged)` has set steps around."""
    staged = graph.StagedConnection(products)
    stage(staged)
    return _shop(staged), staged


# ── the visit ────────────────────────────────────────────────────────────────


def test_a_visit_names_the_conversation_without_showing_it():
    visit = visit_of("th-p-1")
    assert visit == visit_of("th-p-1") != visit_of("th-p-2")
    assert "th-p-1" not in visit and "p-1" not in visit
    assert visit.isalnum() and visit.isascii() and len(visit) == 32


def test_the_state_names_language_lock_and_visit(shop):
    who = shop.join("Ada", "pt-BR")
    before = shop.get_state(_ctx(who), thread_id=who.thread_id)
    assert (before["language"], before["languageLocked"], before["visit"]) == (
        "pt-BR", False, visit_of(who.thread_id),
    )
    _say(shop, who)
    assert shop.get_state(_ctx(who), thread_id=who.thread_id)["languageLocked"] is True


def test_a_state_read_across_a_reset_reports_the_new_conversation(shop):
    who = shop.join("Ada", "en")
    _say(shop, who)
    new_thread = shop.reset_participant(who)["threadId"]
    state = shop.get_state(_ctx(who), thread_id=who.thread_id)
    assert state["visit"] == visit_of(new_thread)
    assert state["languageLocked"] is False


def test_a_state_takes_the_visit_before_the_cart(products, shop):
    """A reset between the two reads must give the old visit with the new, empty cart: the
    page's next click is then refused. The other order would let a click made on the old
    cart count in the new one."""
    who = shop.join("Ada", "en")
    _click(shop, who)
    staged_shop, staged = _staged(products, shop, lambda s: s.after(
        "read", 1, lambda: shop.reset_participant(who)))
    state = staged_shop.get_state(_ctx(who), thread_id=who.thread_id)
    staged.assert_all_steps_ran()
    assert (state["visit"], state["cart"]["items"]) == (visit_of(who.thread_id), [])


def test_the_state_of_a_visitor_who_is_gone_is_refused(shop, products):
    who = shop.join("Ada", "en")
    shop.reset_all()
    with pytest.raises(UnknownParticipantError):
        shop.get_state(_ctx(who), thread_id=who.thread_id)


# ── clicks ───────────────────────────────────────────────────────────────────


def test_a_click_changes_the_cart_once(shop, products):
    who = shop.join("Ada", "en")
    first = _click(shop, who, "c-1", quantity=2)
    again = _click(shop, who, "c-1", quantity=2)
    assert (first["applied"], again["applied"]) == (True, False)
    assert first == {
        "applied": True,
        "items": [{"productId": "pebble-mouse", "name": "Pebble Mouse", "price": 19.99,
                   "quantity": 2, "lineTotal": 39.98}],
        "subtotal": 39.98, "shipping": 15.0, "total": 54.98,
    }
    assert graph.cart_lines(products, who.participant_id) == {"pebble-mouse": 2}


def test_an_add_without_a_quantity_is_one_and_a_remove_without_one_is_the_line(shop, products):
    who = shop.join("Ada", "en")
    _click(shop, who, "c-1", quantity=None)
    assert graph.cart_lines(products, who.participant_id) == {"pebble-mouse": 1}
    _click(shop, who, "c-2", quantity=4)
    _click(shop, who, "c-3", op="remove", quantity=2)
    assert graph.cart_lines(products, who.participant_id) == {"pebble-mouse": 3}
    _click(shop, who, "c-4", op="remove", quantity=None)
    assert graph.cart_lines(products, who.participant_id) == {}


def test_a_click_from_an_older_visit_never_reaches_the_new_cart(shop, products):
    who = shop.join("Ada", "en")
    old = visit_of(who.thread_id)
    shop.reset_participant(who)
    # the credential is resolved again on every request, so the record names the new thread
    now = shop.resolve_token(f"Bearer {who.participant_id}.{who.token}")
    with pytest.raises(VisitResetError):
        _click(shop, now, visit=old)
    assert graph.cart_leftovers(products) == 1  # the profile that a reset writes back


def test_a_click_that_meets_a_reset_changes_nothing(shop, products):
    who = shop.join("Ada", "en")
    staged_shop, staged = _staged(products, shop, lambda s: s.before(
        "write", 1, lambda: shop.reset_participant(who)))
    with pytest.raises(VisitResetError):
        _click(staged_shop, who)
    staged.assert_all_steps_ran()
    assert graph.cart_lines(products, who.participant_id) == {}


def test_a_click_that_meets_reset_everyone_finds_no_visitor(shop, products):
    who = shop.join("Ada", "en")
    staged_shop, staged = _staged(products, shop, lambda s: s.before(
        "write", 1, shop.reset_all))
    with pytest.raises(UnknownParticipantError):
        _click(staged_shop, who)
    staged.assert_all_steps_ran()
    assert graph.cart_leftovers(products) == 0


def test_a_click_on_an_unknown_product_is_refused(shop, products):
    who = shop.join("Ada", "en")
    before = graph.graph_image(products)
    with pytest.raises(UnknownProductError):
        _click(shop, who, product="no-such-thing")
    assert graph.graph_image(products) == before


@pytest.mark.parametrize("error", [
    redis_exceptions.ConnectionError, redis_exceptions.TimeoutError,
])
def test_a_click_saved_without_an_answer_counts_once_when_sent_again(shop, products, error):
    who = shop.join("Ada", "en")
    staged_shop, staged = _staged(products, shop, lambda s: s.after(
        "write", 1, graph.raises(error)))
    with pytest.raises(error):
        _click(staged_shop, who)
    staged.assert_all_steps_ran()
    assert _click(shop, who)["applied"] is False
    assert graph.cart_lines(products, who.participant_id) == {"pebble-mouse": 1}


def test_a_click_whose_cart_read_fails_counts_once_when_sent_again(shop, products):
    who = shop.join("Ada", "en")
    staged_shop, staged = _staged(products, shop, lambda s: s.before(
        "read", 1, graph.raises(redis_exceptions.ConnectionError)))
    with pytest.raises(redis_exceptions.ConnectionError):
        _click(staged_shop, who)
    staged.assert_all_steps_ran()
    assert _click(shop, who)["applied"] is False
    assert graph.cart_lines(products, who.participant_id) == {"pebble-mouse": 1}


def test_a_click_works_while_a_turn_runs(shop, products):
    who = shop.join("Ada", "en")
    assert shop.reserve_turn(who.participant_id)
    assert _click(shop, who)["applied"] is True


# ── the language ─────────────────────────────────────────────────────────────


def test_the_language_changes_until_the_visitor_writes(shop):
    who = shop.join("Ada", "en")
    assert shop.change_language(who, "es") == "es"
    assert shop.change_language(who, "pt-BR") == "pt-BR"
    _say(shop, who)
    with pytest.raises(LanguageLockedError) as refused:
        shop.change_language(who, "es")
    assert refused.value.language == "pt-BR"
    assert shop.get_state(_ctx(who))["language"] == "pt-BR"


def test_a_reset_unlocks_the_language_and_keeps_it(shop):
    who = shop.join("Ada", "es")
    _say(shop, who)
    shop.reset_participant(who)
    state = shop.get_state(_ctx(who))
    assert (state["language"], state["languageLocked"]) == ("es", False)
    # `who` still names the old conversation; the change finds the new one by itself
    assert shop.change_language(who, "en") == "en"


def test_a_language_change_rewrites_the_opener_from_the_live_cart(shop):
    who = shop.join("Ada", "en")
    _click(shop, who, "c-1")
    opener = shop.checkout(who)
    _click(shop, who, "c-2", quantity=2)
    shop._services.save_profile(_ctx(who), delivery_address=ADDRESS)

    shop.change_language(who, "pt-BR")

    [row] = _thread(shop, who)
    question = f"Endereço de entrega: {ADDRESS}\nPosso finalizar este pedido?"
    assert row["msgId"] == opener["msgId"]
    assert row["text"] == (
        "Vamos concluir o seu pedido.\n\n"
        "Seu carrinho:\n- 3 × Pebble Mouse: $59.97 ($19.99 cada)\n"
        "Subtotal: $59.97\nFrete: $15.00\n"
        f"Total: $74.97\nFalta para o frete grátis: $90.03\n\n{question}"
    )
    assert (row["shopFacts"], row["agentText"]) == ("carrinho mostrado", question)
    summary = _summary(shop, who)
    assert summary["messageId"] == opener["msgId"]
    assert [line["quantity"] for line in summary["lines"]] == [3]
    assert (summary["total"], summary["address"]) == (74.97, ADDRESS)
    assert shop.get_state(_ctx(who))["languageLocked"] is False


def test_a_language_change_after_the_cart_was_emptied_says_so_and_clears_the_summary(shop):
    who = shop.join("Ada", "en")
    _click(shop, who, "c-1")
    shop.checkout(who)
    _click(shop, who, "c-2", op="remove", quantity=None)

    shop.change_language(who, "es")

    [row] = _thread(shop, who)
    assert (row["text"], row["shopFacts"], row["agentText"]) == (
        "Tu carrito está vacío.", "carrito vacío", "",
    )
    assert _summary(shop, who) is None


def test_a_language_change_books_the_turn_and_gives_it_back(shop, products):
    who = shop.join("Ada", "en")
    booking = shop.reserve_turn(who.participant_id)
    with pytest.raises(TurnInProgressError):
        shop.change_language(who, "es")
    shop.release_turn(who.participant_id, booking)

    seen = []
    staged_shop, staged = _staged(products, shop, lambda s: s.before(
        "write", 1, lambda: seen.append(staged_shop.turn_in_flight(who.participant_id))))
    staged_shop.change_language(who, "es")
    assert seen == [True]
    assert not staged_shop.turn_in_flight(who.participant_id)


def test_a_failed_language_change_gives_the_turn_back(shop, products):
    who = shop.join("Ada", "en")
    staged_shop, _ = _staged(products, shop, lambda s: s.before(
        "write", 1, graph.raises(redis_exceptions.TimeoutError)))
    with pytest.raises(redis_exceptions.TimeoutError):
        staged_shop.change_language(who, "es")
    assert not staged_shop.turn_in_flight(who.participant_id)


def test_a_language_change_that_meets_a_reset_tries_once_more(shop, products):
    who = shop.join("Ada", "en")
    _click(shop, who)
    shop.checkout(who)
    staged_shop, staged = _staged(products, shop, lambda s: s.before(
        "write", 1, lambda: shop.reset_participant(who)))
    assert staged_shop.change_language(who, "es") == "es"
    staged.assert_all_steps_ran()
    assert shop.get_state(_ctx(who))["language"] == "es"


def test_a_language_change_that_meets_an_opener_translates_it(shop, products):
    """Another server process posted the opener after this one had looked."""
    who = shop.join("Ada", "en")
    _click(shop, who)
    staged_shop, staged = _staged(products, shop, lambda s: s.before(
        "write", 1, lambda: shop.checkout(who)))
    assert staged_shop.change_language(who, "es") == "es"
    staged.assert_all_steps_ran()
    [row] = _thread(shop, who)
    assert row["text"].startswith("Vamos a completar tu pedido.\n\nTu carrito:")


def test_a_language_change_that_meets_the_first_message_is_refused(shop, products):
    who = shop.join("Ada", "en")
    staged_shop, staged = _staged(products, shop, lambda s: s.before(
        "write", 1, lambda: _say(shop, who)))
    with pytest.raises(LanguageLockedError) as refused:
        staged_shop.change_language(who, "es")
    staged.assert_all_steps_ran()
    assert refused.value.language == "en"


def test_a_language_change_gives_up_after_its_second_try(shop, products):
    who = shop.join("Ada", "en")

    def reset():
        shop.reset_participant(who)

    staged_shop, staged = _staged(products, shop, lambda s: s.before(
        "write", 1, reset).before("write", 2, reset))
    with pytest.raises(TurnInProgressError):
        staged_shop.change_language(who, "es")
    staged.assert_all_steps_ran()
    assert len(staged.writes()) == 2
    assert not staged_shop.turn_in_flight(who.participant_id)


@pytest.mark.parametrize("point", [("read", 1), ("write", 1)])
def test_a_language_change_of_a_visitor_who_is_gone_is_refused(shop, products, point):
    who = shop.join("Ada", "en")
    staged_shop, staged = _staged(products, shop, lambda s: s.before(*point, shop.reset_all))
    with pytest.raises(UnknownParticipantError):
        staged_shop.change_language(who, "es")
    staged.assert_all_steps_ran()


# ── checkout ─────────────────────────────────────────────────────────────────


def test_a_first_checkout_opens_the_conversation(shop):
    who = shop.join("Ada", "es")
    _click(shop, who, quantity=2)

    posted = shop.checkout(who)

    [row] = _thread(shop, who)
    question = "¿Cuál es tu dirección de entrega? Haré el pedido en cuanto la tenga."
    assert posted == {
        "msgId": row["msgId"], "threadId": who.thread_id, "authorId": AGENT,
        "text": row["text"], "role": "assistant", "createdAt": row["createdAt"],
        "mentions": [],
    }
    assert posted["text"] == (
        "Vamos a completar tu pedido.\n\n"
        "Tu carrito:\n- 2 × Pebble Mouse: $39.98 ($19.99 cada uno)\n"
        "Subtotal: $39.98\nEnvío: $15.00\n"
        f"Total: $54.98\nFalta para el envío gratis: $110.02\n\n{question}"
    )
    assert (row["shopFacts"], row["agentText"]) == ("carrito mostrado", question)
    assert _summary(shop, who) == {
        "messageId": row["msgId"],
        "lines": [{"productId": "pebble-mouse", "name": "Pebble Mouse", "quantity": 2,
                   "unitPrice": 19.99, "lineTotal": 39.98}],
        "subtotal": 39.98, "shipping": 15.0, "total": 54.98, "address": None,
    }
    assert shop.get_state(_ctx(who))["languageLocked"] is False


def test_the_summary_of_a_checkout_can_be_ordered(shop):
    who = shop.join("Ada", "en")
    _click(shop, who)
    shop.checkout(who)
    placed = shop._services.place_order(_ctx(who), shown=_summary(shop, who))
    assert (placed["outcome"], placed["order"]["total"]) == ("placed", 34.99)


def test_a_second_checkout_before_the_visitor_writes_rewrites_the_opener(shop):
    who = shop.join("Ada", "en")
    _click(shop, who, "c-1")
    first = shop.checkout(who)
    _click(shop, who, "c-2", product="coil-cable")

    second = shop.checkout(who)

    [row] = _thread(shop, who)
    assert second["msgId"] == first["msgId"] == row["msgId"]
    assert second["createdAt"] == first["createdAt"]
    assert second["text"] == row["text"] != first["text"]
    assert "1 × Coil Cable: $4.35" in second["text"]
    assert _summary(shop, who)["total"] == 39.34


def test_a_rewritten_opener_and_its_summary_are_one_write(shop, products):
    who = shop.join("Ada", "en")
    _click(shop, who, "c-1")
    shop.checkout(who)
    _click(shop, who, "c-2")
    staged_shop, staged = _staged(products, shop, lambda s: None)
    staged_shop.checkout(who)
    assert len(staged.writes()) == 1


def test_a_checkout_inside_a_conversation_posts_a_new_message(shop):
    who = shop.join("Ada", "en")
    _click(shop, who)
    opener = shop.checkout(who)
    _say(shop, who, "wait")

    posted = shop.checkout(who)

    rows = _thread(shop, who)
    assert [row["role"] for row in rows] == ["assistant", "user", "assistant"]
    assert posted["msgId"] == rows[-1]["msgId"] != opener["msgId"]
    assert posted["text"] == opener["text"]
    assert _summary(shop, who)["messageId"] == posted["msgId"]


def test_an_identical_last_message_is_not_posted_again(shop):
    who = shop.join("Ada", "en")
    _click(shop, who)
    _say(shop, who)
    first = shop.checkout(who)
    assert shop.checkout(who) == first
    assert len(_thread(shop, who)) == 2
    _click(shop, who, "c-2")
    assert shop.checkout(who)["msgId"] != first["msgId"]


def test_the_visitors_own_copy_of_the_text_is_not_the_shops_message(shop):
    who = shop.join("Ada", "en")
    _click(shop, who)
    _say(shop, who, shop.checkout(who)["text"])
    posted = shop.checkout(who)
    assert posted["authorId"] == AGENT
    assert len(_thread(shop, who)) == 3


def test_an_older_message_with_the_same_text_but_no_parts_is_not_reused(shop):
    who = shop.join("Ada", "en")
    _click(shop, who)
    text = shop.checkout(who)["text"]
    _say(shop, who)
    old = shop._services.post_agent_answer(
        CallContext(ws=WS, actor=AGENT), thread_id=who.thread_id, text=text)
    assert shop.checkout(who)["msgId"] != old["msgId"]


@pytest.mark.parametrize("error", [
    redis_exceptions.ConnectionError, redis_exceptions.TimeoutError,
])
def test_a_summary_that_cannot_be_stored_is_repaired_by_the_next_checkout(
    shop, products, error,
):
    who = shop.join("Ada", "en")
    _click(shop, who, "c-1")
    older = shop.checkout(who)
    _say(shop, who, "one more")
    _click(shop, who, "c-2")
    staged_shop, staged = _staged(products, shop, lambda s: s.before(
        "write", 2, graph.raises(error)))

    with pytest.raises(error):
        staged_shop.checkout(who)

    staged.assert_all_steps_ran()
    assert not staged_shop.turn_in_flight(who.participant_id)
    stands = _thread(shop, who)[-1]
    # the message stands, and the older summary names an older message, so it cannot count
    assert _summary(shop, who)["messageId"] == older["msgId"] != stands["msgId"]

    assert shop.checkout(who)["msgId"] == stands["msgId"]
    assert _summary(shop, who)["messageId"] == stands["msgId"]
    assert _summary(shop, who)["total"] == 54.98


@pytest.mark.parametrize(("wrote", "workspace_reads"), [(False, 4), (True, 5)])
def test_a_checkouts_message_and_summary_come_from_one_read_of_cart_and_address(
    shop, products, wrote, workspace_reads,
):
    """The visitor confirms the message and the order is placed on the summary. The cart and
    the address change before every read after the first cart read, so a second read of
    either would give a summary that differs from its message."""
    who = shop.join("Ada", "en")
    _click(shop, who, "c-1")
    shop._services.save_profile(_ctx(who), delivery_address="1 Old Street")
    shop.checkout(who)
    if wrote:
        _say(shop, who, "wait")
    changes = itertools.count(1)

    def change():
        number = next(changes)
        _click(shop, who, f"x-{number}")
        shop._services.save_profile(_ctx(who), delivery_address=f"{number} New Street")

    staged_shop, staged = _staged(products, shop, lambda s: [
        s.before("read", number, change) for number in range(3, workspace_reads + 1)])
    text = staged_shop.checkout(who)["text"]
    staged.assert_all_steps_ran()

    summary = _summary(shop, who)
    assert [line["quantity"] for line in summary["lines"]] == [1]
    assert "- 1 × Pebble Mouse:" in text
    assert summary["address"] == "1 New Street"  # changed before it was read
    assert "Delivery address: 1 New Street\n" in text


def test_a_checkout_after_the_openers_cart_was_emptied_changes_nothing(shop, products):
    who = shop.join("Ada", "en")
    _click(shop, who, "c-1")
    shop.checkout(who)
    _click(shop, who, "c-2", op="remove", quantity=None)
    before = graph.graph_image(products)
    with pytest.raises(CartEmptyError):
        shop.checkout(who)
    assert graph.graph_image(products) == before


@pytest.mark.parametrize("wrote", [False, True])
def test_a_checkout_of_an_empty_cart_says_nothing(shop, products, wrote):
    who = shop.join("Ada", "en")
    if wrote:
        _say(shop, who)
    before = graph.graph_image(products)
    with pytest.raises(CartEmptyError):
        shop.checkout(who)
    assert graph.graph_image(products) == before
    assert not shop.turn_in_flight(who.participant_id)


def test_a_checkout_while_the_agent_replies_is_refused(shop, products):
    who = shop.join("Ada", "en")
    _click(shop, who)
    booking = shop.reserve_turn(who.participant_id)
    before = graph.graph_image(products)
    with pytest.raises(TurnInProgressError):
        shop.checkout(who)
    assert graph.graph_image(products) == before
    assert shop.release_turn(who.participant_id, booking)


def test_a_checkout_books_the_turn_and_gives_it_back(shop, products):
    who = shop.join("Ada", "en")
    _click(shop, who)
    seen = []
    staged_shop, _ = _staged(products, shop, lambda s: s.before(
        "write", 1, lambda: seen.append(staged_shop.turn_in_flight(who.participant_id))))
    staged_shop.checkout(who)
    assert seen == [True]
    assert not staged_shop.turn_in_flight(who.participant_id)


def _last_turn(shop, who):
    return shop.turn_payload(who.participant_id)["lastTurn"]


@pytest.mark.parametrize("wrote", [False, True])
def test_a_checkout_ends_the_notice_of_a_turn_that_failed(shop, wrote, monkeypatch):
    """The page says "no reply came, send again" beside the shop's own question otherwise."""
    who = shop.join("Ada", "en")
    _click(shop, who, "c-1")
    shop.checkout(who)
    if wrote:
        _say(shop, who)
    shop._mark_turn_failed(who.participant_id)
    clear, booked = shop._clear_turn_failed, []
    monkeypatch.setattr(shop, "_clear_turn_failed", lambda participant_id: (
        booked.append(shop.turn_in_flight(participant_id)), clear(participant_id)))
    shop.checkout(who)
    assert _last_turn(shop, who) is None
    # while the checkout still holds the turn: afterwards the visitor's next turn could
    # already have failed, and its notice would be lost
    assert booked == [True]


@pytest.mark.parametrize("refused", [
    "cart_empty", "agent_replies", "summary_not_stored",
])
def test_a_checkout_that_is_refused_keeps_the_notice_of_a_failed_turn(
    shop, products, refused,
):
    who = shop.join("Ada", "en")
    _say(shop, who)
    expected = {
        "cart_empty": CartEmptyError, "agent_replies": TurnInProgressError,
        "summary_not_stored": redis_exceptions.ConnectionError,
    }[refused]
    if refused != "cart_empty":
        _click(shop, who)
    if refused == "summary_not_stored":
        shop, _ = _staged(products, shop, lambda s: s.before(
            "write", 2, graph.raises(redis_exceptions.ConnectionError)))
    if refused == "agent_replies":
        shop.reserve_turn(who.participant_id)
    shop._mark_turn_failed(who.participant_id)
    with pytest.raises(expected):
        shop.checkout(who)
    assert _last_turn(shop, who) == "failed"


def test_a_reset_waits_for_a_running_checkout(products, shop):
    who = shop.join("Ada", "en")
    _click(shop, who)
    done: list[str] = []
    resets: list[threading.Thread] = []

    def start_reset():
        thread = threading.Thread(target=lambda: (
            staged_shop.reset_participant(who), done.append("reset")))
        resets.append(thread)
        thread.start()
        thread.join(0.3)
        done.append("write")

    staged_shop, _ = _staged(products, shop, lambda s: s.before("write", 1, start_reset))
    staged_shop.checkout(who)
    resets[0].join(5)
    assert done == ["write", "reset"]
    state = shop.get_state(_ctx(who))
    assert (state["cart"]["items"], state["visit"] == visit_of(who.thread_id)) == ([], False)


def test_a_checkout_that_meets_the_first_message_posts_after_it(shop, products):
    """Another server process took the visitor's message after this one had looked."""
    who = shop.join("Ada", "en")
    _click(shop, who, "c-1")
    shop.checkout(who)
    _click(shop, who, "c-2")
    staged_shop, staged = _staged(products, shop, lambda s: s.before(
        "write", 1, lambda: _say(shop, who)))
    posted = staged_shop.checkout(who)
    staged.assert_all_steps_ran()
    rows = _thread(shop, who)
    assert [row["role"] for row in rows] == ["assistant", "user", "assistant"]
    assert (posted["msgId"], "2 × Pebble Mouse" in posted["text"]) == (rows[-1]["msgId"], True)


def test_a_checkout_that_meets_a_reset_finds_the_new_empty_cart(shop, products):
    who = shop.join("Ada", "en")
    _click(shop, who)
    shop.checkout(who)
    staged_shop, staged = _staged(products, shop, lambda s: s.before(
        "write", 1, lambda: shop.reset_participant(who)))
    with pytest.raises(CartEmptyError):
        staged_shop.checkout(who)
    staged.assert_all_steps_ran()


def test_a_checkout_whose_cart_goes_before_its_summary_is_stored_is_not_a_success(
    shop, products,
):
    who = shop.join("Ada", "en")
    _click(shop, who)
    _say(shop, who)
    staged_shop, staged = _staged(products, shop, lambda s: s.before(
        "write", 2, lambda: shop.reset_participant(who)))
    with pytest.raises(CartEmptyError):
        staged_shop.checkout(who)
    staged.assert_all_steps_ran()


def test_a_checkout_uses_the_language_of_now(shop):
    who = shop.join("Ada", "en")
    _click(shop, who)
    shop.change_language(who, "es")
    assert who.language == "en"  # the record is older than the change
    assert shop.checkout(who)["text"].startswith("Vamos a completar tu pedido.\n\nTu carrito:")


def test_a_checkout_without_the_demo_agent_is_the_operators_fault(shop, products):
    who = shop.join("Ada", "en")
    _click(shop, who)
    graph.raw(products, "MATCH (a:Agent {agentId: $a}) DETACH DELETE a", {"a": AGENT})
    with pytest.raises(DemoNotSeededError):
        shop.checkout(who)


# ── the agent's turn ─────────────────────────────────────────────────────────


def _turn(shop, who, posted):
    booking = shop.reserve_turn(who.participant_id)
    shop.start_turn(_ctx(who), who, posted, booking)
    deadline = time.monotonic() + 5
    while shop.turn_in_flight(who.participant_id):
        assert time.monotonic() < deadline, "the turn never ended"
        time.sleep(0.005)


def test_the_turn_gets_the_language_as_it_is_after_the_message(products):
    trigger = _Trigger()
    shop = _shop(products, trigger=trigger)
    who = shop.join("Ada", "en")
    shop.change_language(who, "pt-BR")  # after the request read its record
    _turn(shop, who, _say(shop, who))
    assert [call["run_ctx"] for call in trigger.calls] == [{"language": "pt-BR"}]


def test_a_language_read_that_fails_leaves_the_message_without_a_reply(products, shop):
    who = shop.join("Ada", "en")
    trigger = _Trigger()
    staged = graph.StagedConnection(products).before(
        "read", 1, graph.raises(redis_exceptions.ConnectionError))
    broken = _shop(staged, trigger=trigger)
    _turn(broken, who, _say(shop, who, "first"))

    staged.assert_all_steps_ran()
    assert trigger.calls == []
    state = broken.get_state(_ctx(who))
    assert state["turn"] == {"state": "idle", "queuePosition": 0, "lastTurn": "failed"}
    assert state["languageLocked"] is True
    assert [row["text"] for row in _thread(shop, who)] == ["first"]

    _turn(broken, who, _say(shop, who, "second"))
    assert [call["text"] for call in trigger.calls] == ["second"]
    assert broken.get_state(_ctx(who))["turn"]["lastTurn"] is None


def test_a_turn_of_a_visitor_who_is_gone_does_not_run(products):
    trigger = _Trigger()
    shop = _shop(products, trigger=trigger)
    who = shop.join("Ada", "en")
    posted = _say(shop, who)
    shop.reset_all()
    _turn(shop, who, posted)
    assert trigger.calls == []


# ── a conversation the shop opened reaches the model ─────────────────────────


@pytest.mark.parametrize("window", range(1, 8))
@pytest.mark.parametrize("language", LOCALES)
def test_an_opener_and_yes_make_a_valid_request(shop, monkeypatch, language, window):
    """The request starts on the visitor's side, alternates, and holds every message of the
    visitor that the window holds."""
    monkeypatch.setattr(executor_module, "THREAD_CONTEXT_WINDOW", window)
    who = shop.join("Ada", language)
    _click(shop, who)
    opener = shop.checkout(who)["text"]
    question = opener.split("\n\n")[-1]
    executor = WorkflowExecutor(shop._services, shop._repo)

    said: list[str] = []
    for text in ("yes", "and a cable", "no"):
        said.append(text)
        _say(shop, who, text)
        rows = executor._read_thread_context(_ctx(who), {"threadId": who.thread_id})
        sent = WorkflowExecutor._assemble_messages(
            {"systemPrompt": "p"}, {"language": language}, rows,
            human_speaker_label="Customer")
        roles = [message["role"] for message in sent]
        assert roles[0] == "system"
        assert roles[1:] == ["user", "assistant"] * (len(roles) // 2 - 1) + ["user"]
        visitor = "\n".join(m["content"] for m in sent if m["role"] == "user")
        in_window = [r["text"] for r in _thread(shop, who)[-window:] if r["role"] == "user"]
        assert text in in_window
        assert all(f"Customer: {message}" in visitor for message in in_window)
        if len(said) == 1 and window > 1:
            assert question in sent[2]["content"]
        shop._services.post_agent_answer(
            CallContext(ws=WS, actor=AGENT), thread_id=who.thread_id, text=f"answer to {text}")
