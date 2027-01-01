"""How the shop's agent takes a turn (`shop_turn.py`; `docs/plans/cyber-storefront.md` §3.2, §3.6,
method note §7.2).

Real services, tools, checks and graph; only the model is scripted. `Shop.turn` sends a
visitor's message and lets the scripted model answer, through the real executor loop, so what
is asserted is what the visitor sees and what the graph holds. The products and prices are
those of the shop's own catalogue file.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import pytest
import shop_graph_helpers as graph
from redis.exceptions import ConnectionError as RedisConnectionError

from falkorchat import db, pricing, shop_replies, shop_turn
from falkorchat.config import CallContext
from falkorchat.executor import WorkflowExecutor
from falkorchat.llm import ChatResult, ToolCall
from falkorchat.repository import Repository
from falkorchat.services import Services
from falkorchat.shop_checks import ShopChecks
from falkorchat.shop_turn import ShopTurnPolicy
from falkorchat.tools import build_builtin_registry

CATALOG = Path(__file__).resolve().parents[2] / "scripts" / "data" / "catalog.json"
LANGUAGES = ("en", "pt-BR", "es")
MOUSE, KEYBOARD, PAD = "wireless-mouse-pro", "mechanical-keyboard-k200", "gaming-mouse-pad-xl"
SSD, SPEAKER, HUB = "portable-ssd-1tb", "bluetooth-speaker-mini", "usb-c-hub-7-in-1"
NAMES = {p["productId"]: p["name"]
         for p in json.loads(CATALOG.read_text("utf-8"))["products"]}
IDS = {name: product_id for product_id, name in NAMES.items()}
ADDRESS = "12 Elm Street, Springfield, IL 62704"
TOOLS = ["post_message", "lookup_product_fact", "filter_products", "view_cart", "add_to_cart",
         "remove_from_cart", "clear_cart", "place_order", "view_order", "get_profile",
         "save_profile", "query_graph_data"]


# ── the shop under test ──────────────────────────────────────────────────────

def _seed_catalog(conn):
    rows = []
    for product in json.loads(CATALOG.read_text("utf-8"))["products"]:
        rows.append({
            **{k: product.get(k) for k in ("productId", "name", "category", "price", "badge",
                                           "featuredRank", "relatedIds")},
            "texts": [{"locale": locale, **{k: v for k, v in text.items() if k != "specs"},
                       "specs": json.dumps(text["specs"], ensure_ascii=False)}
                      for locale, text in product["text"].items()],
        })
    db.reference_graph(conn).query(
        "UNWIND $rows AS row "
        "CREATE (p:Product {productId: row.productId, name: row.name, "
        "  nameNormalized: toLower(row.name), category: row.category, "
        "  categoryNormalized: toLower(row.category), price: row.price}) "
        "SET p.badge = row.badge, p.relatedIds = row.relatedIds "
        "WITH p, row UNWIND row.texts AS tx "
        "CREATE (p)-[:HAS_TEXT]->(:ProductText {productTextId: row.productId + ':' + tx.locale, "
        "  productId: row.productId, locale: tx.locale, categoryLabel: tx.categoryLabel, "
        "  tagline: tx.tagline, description: tx.description, specs: tx.specs, "
        "  imageAlt: tx.imageAlt})", {"rows": rows})


@pytest.fixture(scope="module")
def checks():
    return ShopChecks.from_catalog(CATALOG, free_shipping_from=pricing.FREE_SHIPPING_FROM,
                                   shipping=pricing.SHIPPING_CHARGE)


class Record:
    """Keeps the policy's lines; the executor's own are pinned in `test_executor_turn_policy`."""

    def __init__(self):
        self.lines = []

    def write(self, line, **values):
        self.lines.append((line, values))

    def of(self, kind):
        return [values for line, values in self.lines if line == kind]


class Model:
    """Plays a script. A step is text (`post_message`), a list of calls, `Plain` text, an
    exception, or a function that is run first and returns such a step."""

    def __init__(self, steps):
        self.steps, self.requests = list(steps), []
        self._ids = itertools.count(1)

    def chat(self, messages, tools):
        self.requests.append([dict(m) for m in messages])
        step = self.steps.pop(0) if self.steps else Plain("")
        while callable(step):
            step = step()
        if isinstance(step, BaseException):
            raise step
        if isinstance(step, Plain):
            return ChatResult(text=step.text)
        calls = [("post_message", {"text": step})] if isinstance(step, str) else step
        return ChatResult(text="", tool_calls=[
            ToolCall(f"c{next(self._ids)}", name, arguments) for name, arguments in calls])


class Plain:
    def __init__(self, text):
        self.text = text


class Shop:
    """One visitor's conversation."""

    def __init__(self, conn, checks, language="en", *, visitor="ada", window=12):
        self.conn, self.language, self.window = conn, language, window
        self.repo = Repository(conn)
        self._ticks = itertools.count(1_000_000)
        self.ctx = graph.join_visitor(self.repo, visitor)
        self.thread = f"{visitor}-t1"
        self.services = Services(self.repo, clock=lambda: next(self._ticks))
        self.record = Record()
        self.checks = checks
        self.policy = ShopTurnPolicy(self.services, checks, record=self.record)
        self.model = None
        self._clicks = itertools.count(1)

    # what is around the agent

    def click(self, product_id, quantity=1, op="add"):
        out = graph.click(self.services, self.ctx, f"k{next(self._clicks)}", op, quantity,
                          product_id=product_id, thread_id=self.thread)
        assert out["outcome"] == "applied"

    def checkout(self):
        """The shop's own message with its summary, as `POST /checkout` makes it."""
        cart, address = self.services.get_cart(self.ctx), self.address
        reply = shop_replies.checkout_reply(cart, address, self.language)
        posted = self.services.post_agent_answer(
            CallContext(ws=graph.WS, actor=graph.AGENT), thread_id=self.thread, text=reply.text,
            shop_facts=reply.shop_facts, agent_text=reply.agent_text)
        assert self.services.save_shown_summary(self.ctx, summary=shop_replies.shown_summary(
            cart, address, posted["msgId"]))

    def save_address(self, address=ADDRESS):
        self.services.save_profile(self.ctx, delivery_address=address)

    # the turn

    def turn(self, message, *steps, max_iterations=8, llm=None):
        """Send `message`, play `steps`, return the texts the shop posted."""
        self.services.post_message(self.ctx, thread_id=self.thread, text=message)
        before = len(self.rows)
        self.model = Model(steps)
        executor = WorkflowExecutor(
            self.services, self.repo, llm=self.model, human_speaker_label="Customer",
            tool_registry=build_builtin_registry(
                self.services, agent_id=graph.AGENT,
                models=_QueryModel(self.model, llm)),
            turn_policy=self.policy, thread_window=self.window,
        )
        run_ctx = {"threadId": self.thread, "language": self.language}
        run = {"runId": "r1", "defKey": "salesperson", "defVersion": "v10",
               "ctx": json.dumps(run_ctx)}
        try:
            self.result = executor._run_agent_node(
                self.ctx, run, {"key": "assistant"},
                {"systemPrompt": "Sell.", "tools": TOOLS, "requiredTools": ["post_message"],
                 "maxIterations": max_iterations}, run_ctx)
        finally:
            self.posted = [row["text"] for row in self.rows[before:]]
        return self.posted

    def say(self, message, *steps, **options):
        """`turn` for a turn that posts exactly one message."""
        posted = self.turn(message, *steps, **options)
        assert len(posted) == 1, posted
        return posted[0]

    # what the graph holds

    @property
    def rows(self):
        return self.services.read_thread(self.ctx, thread_id=self.thread)

    @property
    def cart(self):
        return graph.cart_lines(self.conn, self.ctx.actor)

    @property
    def orders(self):
        rows = graph.raw(self.conn, "MATCH (:Customer {customerId: $v})-[:PLACED]->(o:Order) "
                                    "MATCH (o)-[:HAS_LINE]->(l:OrderLine) "
                                    "RETURN o.orderId, l.productId, l.quantity",
                         {"v": self.ctx.actor})
        found = {}
        for order_id, product_id, quantity in rows:
            found.setdefault(order_id, {})[product_id] = quantity
        return list(found.values())

    @property
    def address(self):
        return self.services.get_profile(self.ctx)["deliveryAddress"]

    @property
    def summary(self):
        return self.services.get_shown_summary(self.ctx)

    @property
    def context(self):
        content = self.model.requests[0][-1]["content"]
        return json.loads(content.split("CONTEXT:\n")[1])

    def told(self, request=-1):
        """What the last tool result of a request told the model."""
        return self.model.requests[request][-1]["content"]


class _QueryModel:
    """The gateway of `query_graph_data`: its own model call answers with `reply`."""

    def __init__(self, _chat, reply):
        self._reply = reply

    def llm(self, *_a, **_k):
        return self

    def complete(self, _messages):
        return self._reply


@pytest.fixture()
def catalogue(conn, wf_repo):
    _seed_catalog(conn)
    yield conn
    db.reference_graph(conn).query("MATCH (n) DETACH DELETE n")


@pytest.fixture()
def shop(catalogue, checks):
    return Shop(catalogue, checks)


def lookup(product_id):
    return [("lookup_product_fact", {"name": NAMES[product_id]})]


def add(product_id, quantity=None):
    more = {} if quantity is None else {"quantity": quantity}
    return [*lookup(product_id), ("add_to_cart", {"productId": product_id, **more})]


def remove(product_id, quantity=None):
    more = {} if quantity is None else {"quantity": quantity}
    return [*lookup(product_id), ("remove_from_cart", {"productId": product_id, **more})]


ORDER = [("place_order", {})]
VIEW = [("view_cart", {})]
CLEAR = [("clear_cart", {})]


def save(address):
    return [("save_profile", {"deliveryAddress": address})]


CART_MOUSE = ("Your cart:\n- 1 × Wireless Mouse Pro: $29.99\n"
              "Subtotal: $29.99\nShipping: $15.00\nTotal: $44.99\n"
              "Missing for free shipping: $120.01")
ASK_ADDRESS = "What is your delivery address? I will place the order once I have it."
ASK_ORDER = f"Delivery address: {ADDRESS}\nShall I place this order?"
ASK_AGAIN = "You already have 1 × Wireless Mouse Pro. Add 1 more?"
THANKS = "Thank you for your order! If you need anything else, just write."
RECEIPT_MOUSE = ("Order placed:\n- 1 × Wireless Mouse Pro: $29.99\nSubtotal: $29.99\n"
                 f"Shipping: $15.00\nTotal: $44.99\nDelivery address: {ADDRESS}\n{THANKS}")


# ── (a) the agent sees the cart ──────────────────────────────────────────────

def test_the_context_holds_the_cart_without_ids_and_amounts(shop):
    """Only the shop writes the amounts, so the agent does not get them to repeat."""
    shop.click(MOUSE, 2)
    shop.say("hi", "Hello!")
    assert shop.context == {
        "threadId": shop.thread, "language": "en",
        "cart": {"items": [{"name": "Wireless Mouse Pro", "quantity": 2}]},
    }


def test_the_context_of_an_empty_cart(shop):
    shop.say("hi", "Hello!")
    assert shop.context["cart"] == {"items": []}


@pytest.mark.parametrize(("address", "question"), [(None, ASK_ADDRESS), (ADDRESS, ASK_ORDER)])
def test_the_context_says_what_was_asked_about_the_order(shop, address, question):
    if address:
        shop.save_address()
    shop.click(MOUSE)
    shop.checkout()
    shop.say("Can I return it?", "Yes, within 7 days.")
    assert shop.context["pendingQuestion"] == question
    shop.say("ok", "Fine.")
    assert "pendingQuestion" not in shop.context      # another message of the agent came since


@pytest.mark.parametrize(("turns", "cut"), [(3, False), (4, True)])
def test_the_context_says_when_earlier_messages_are_not_shown(catalogue, checks, turns, cut):
    shop = Shop(catalogue, checks, window=4)
    for number in range(turns):
        shop.say(f"question {number}", "Sure.")
    assert ("earlierMessagesNotShown" in shop.context) is cut
    assert shop.context.get("earlierMessagesNotShown", True) is True


# ── what a cart change returns ───────────────────────────────────────────────

@pytest.mark.parametrize(("step", "head", "left"), [
    (add(PAD, 2), {"found": True, "productId": PAD, "name": NAMES[PAD], "price": 19.99,
                   "quantity": 2}, {MOUSE: 2, KEYBOARD: 1, PAD: 2}),
    (remove(MOUSE, 1), {"found": True, "removed": False, "productId": MOUSE,
                        "name": NAMES[MOUSE], "quantity": 1}, {MOUSE: 1, KEYBOARD: 1}),
    (remove(MOUSE), {"found": True, "removed": True, "productId": MOUSE,
                     "name": NAMES[MOUSE], "quantity": 0}, {KEYBOARD: 1}),
    (remove(PAD), {"found": True, "removed": False, "productId": PAD,
                   "name": NAMES[PAD]}, {MOUSE: 2, KEYBOARD: 1}),
    ([("clear_cart", {})], {"cleared": True}, {}),
], ids=["add", "less", "line", "not there", "clear"])
def test_a_cart_change_returns_the_cart_after_it_as_view_cart_does(shop, step, head, left):
    shop.click(MOUSE, 2)
    shop.click(KEYBOARD)
    shop.say("the mouse and the pad please", step, [("view_cart", {})], "Done.")
    changed, viewed = json.loads(shop.told(1)), json.loads(shop.told(2))
    assert {key: value for key, value in changed.items() if key not in ("cart", "note")} == head
    assert changed["cart"] == {key: value for key, value in viewed.items() if key != "note"}
    assert list(changed)[-1] == list(viewed)[-1] == "note"
    assert {line["productId"]: line["quantity"] for line in changed["cart"]["items"]} == left


@pytest.mark.parametrize("step", [add(PAD), remove(MOUSE)], ids=["add", "remove"])
def test_a_click_just_before_a_cart_change_is_in_the_cart_it_returns(shop, step):
    shop.click(MOUSE)

    def click_then(step):
        shop.click(SSD)
        return step
    shop.say("the mouse and the pad please", lambda: click_then(step), "Done.")
    names = [line["name"] for line in json.loads(shop.told(1))["cart"]["items"]]
    assert "Portable SSD 1TB" in names


def test_a_product_in_the_returned_cart_cannot_be_added_without_being_looked_up(shop):
    """The cart of an addition is no search result (K-058): an ID from it grounds nothing."""
    shop.click(MOUSE)
    shop.say("a pad", add(PAD), [("add_to_cart", {"productId": MOUSE})], "Done.")
    assert json.loads(shop.told(2))["held"] and shop.cart == {MOUSE: 1, PAD: 1}


# ── (a) what the visitor clicked since the agent's last reply ────────────────

def _note(shop):
    return shop.context.get("cartChangedByCustomer")


def _changes(shop):
    """What the note names, or `None` without a note."""
    note = _note(shop)
    return note and note.split("on the shop's page: ")[1].split(". ")[0]


def test_the_note_names_what_the_visitor_clicked_since_the_last_reply(shop):
    shop.click(MOUSE, 2)
    shop.click(KEYBOARD)
    shop.click(HUB, 3)
    shop.say("hi", "Hello!")
    assert _note(shop) is None                  # nothing was said before it
    shop.click(MOUSE, 1, "remove")
    shop.click(KEYBOARD, None, "remove")
    shop.click(HUB)
    shop.click(SSD, 2)
    shop.say("and now?", "You have it.")
    assert _changes(shop) == (
        "added 2 × Portable SSD 1TB; removed 1 × Mechanical Keyboard K200; "
        "changed Wireless Mouse Pro from 2 to 1; changed USB-C Hub 7-in-1 from 3 to 4")
    shop.say("thanks", "You're welcome.")
    assert _note(shop) is None                  # told once


def test_a_first_click_after_the_first_reply_is_named(shop):
    shop.say("hi", "Hello!")
    shop.click(MOUSE)
    shop.say("thanks", "You're welcome.")
    assert _changes(shop) == "added 1 × Wireless Mouse Pro"


def test_the_note_is_information_and_no_request(shop):
    shop.say("hi", "Hello!")
    shop.click(MOUSE)
    shop.say("thanks", "You're welcome.")
    note = _note(shop)
    assert note.startswith("Note from the shop: ")
    assert "not a request" in note and "do not add or remove anything because of it" in note
    assert note.endswith("do not correct or apologise for it because of such a change.")
    assert "mistake" not in note                # the shop does not know whether it was right
    # beside the visitor's message, not in it
    assert shop.model.requests[0][-1]["content"].split("CONTEXT:")[0].strip() == (
        "Customer: thanks")


def test_clicks_that_cancel_each_other_give_no_note(shop):
    shop.click(MOUSE)
    shop.say("hi", "Hello!")
    shop.click(SSD)
    shop.click(SSD, 1, "remove")
    shop.say("thanks", "You're welcome.")
    assert _note(shop) is None


@pytest.mark.parametrize("step", [
    add(PAD, 2), remove(MOUSE, 1), remove(MOUSE), [("clear_cart", {})]],
    ids=["add", "less", "line", "clear"])
def test_the_agents_own_change_is_not_the_visitors(shop, step):
    shop.click(MOUSE, 2)
    shop.say("the mouse and the pad please", step, "Done.")
    shop.say("thanks", "You're welcome.")
    assert _note(shop) is None
    shop.click(SSD)
    shop.say("thanks", "You're welcome.")       # the passing control
    assert _changes(shop) == "added 1 × Portable SSD 1TB"


def test_the_agents_change_and_a_click_after_it_are_told_apart(shop):
    shop.click(MOUSE)
    shop.say("a pad please", add(PAD, 2), "Done.")
    shop.click(PAD)
    shop.say("thanks", "You're welcome.")
    assert _changes(shop) == "changed Gaming Mouse Pad XL from 2 to 3"


def test_an_order_is_no_removal_by_the_visitor(shop):
    shop.save_address()
    shop.click(MOUSE, 2)
    shop.checkout()
    assert "Order placed" in shop.say("yes", ORDER, "Thanks!")
    shop.say("thanks", "You're welcome.")
    assert _note(shop) is None
    shop.click(SSD)
    shop.say("thanks", "You're welcome.")
    assert _changes(shop) == "added 1 × Portable SSD 1TB"


def _click(shop, *click):
    def step():
        shop.click(*click)
        return "You have a mouse."
    return step


def test_a_click_during_an_answer_that_never_saw_it_is_named_next_time(shop):
    """The agent's words are from before the click, so the next turn says so."""
    shop.click(MOUSE)
    shop.say("what do I have?", _click(shop, SSD))
    shop.say("thanks", "You're welcome.")
    assert _changes(shop) == "added 1 × Portable SSD 1TB"


def test_a_click_during_an_answer_is_named_next_time_also_when_a_tool_showed_it(shop):
    """A tool shows the cart, not who changed it, and earlier words may disagree with it."""
    shop.click(MOUSE)

    def click_and_look():
        shop.click(SSD)
        return [("view_cart", {})]
    shop.say("what do I have?", click_and_look, "A mouse and an SSD.")
    shop.say("thanks", "You're welcome.")
    assert _changes(shop) == "added 1 × Portable SSD 1TB"


@pytest.mark.parametrize(("click", "step", "named"), [
    ((MOUSE, 1), add(MOUSE), "changed Wireless Mouse Pro from 3 to 4"),
    ((MOUSE, 1, "remove"), add(MOUSE), "changed Wireless Mouse Pro from 3 to 2"),
    ((MOUSE, None, "remove"), remove(MOUSE), "removed 2 × Wireless Mouse Pro"),
    ((MOUSE, 1, "remove"), remove(MOUSE, 1), "removed 1 × Wireless Mouse Pro"),
    ((MOUSE, 1), remove(MOUSE), None),                      # the agent took that one out too
    ((SSD, 1), [("clear_cart", {})], None),
    ((SSD, 1), remove(MOUSE, 5), "added 1 × Portable SSD 1TB"),
    # a removal takes no more than there is, so the one put back afterwards is the agent's
    ((SSD, 1), [*remove(MOUSE, 5), *add(MOUSE)], "added 1 × Portable SSD 1TB"),
])
def test_a_click_and_a_change_of_the_agent_in_one_turn_are_told_apart(shop, click, step, named):
    shop.click(MOUSE, 2)

    def click_then():
        shop.click(*click)
        return step
    shop.say("about the mouse", click_then, "Done.")
    shop.say("thanks", "You're welcome.")
    assert _changes(shop) == named


def test_a_click_while_an_order_is_placed_is_named_and_the_order_is_not(shop):
    shop.save_address()
    shop.click(MOUSE, 2)
    shop.checkout()

    def click_after_the_order():
        shop.click(SSD)
        return "Thanks!"
    shop.say("yes", ORDER, click_after_the_order)
    shop.say("thanks", "You're welcome.")
    assert _changes(shop) == "added 1 × Portable SSD 1TB"


def test_after_a_checkout_the_shops_own_message_is_the_last_reply(shop):
    shop.click(MOUSE)
    shop.say("hi", "Hello!")
    shop.click(SSD)
    shop.checkout()                             # shows both
    shop.click(KEYBOARD)
    shop.say("wait", "Sure.")
    assert _changes(shop) == "added 1 × Mechanical Keyboard K200"


def test_messages_from_before_the_field_existed_give_no_note(shop, conn):
    shop.say("hi", "Hello!")
    graph.raw(conn, "MATCH (m:Message) SET m.agentCart = null RETURN 1", {})
    shop.click(MOUSE)
    shop.say("thanks", "You're welcome.")
    assert _note(shop) is None
    shop.click(SSD)
    shop.say("thanks", "You're welcome.")
    assert _changes(shop) == "added 1 × Portable SSD 1TB"


@pytest.mark.parametrize("stored", [
    "", "{", "[1]", '{"a": 1}', '{"lines": [{"name": "x"}]}'])
def test_a_stored_cart_that_cannot_be_read_gives_no_note(shop, conn, stored):
    shop.say("hi", "Hello!")
    graph.raw(conn, "MATCH (m:Message) WHERE m.role = 'assistant' SET m.agentCart = $s RETURN 1",
              {"s": stored})
    shop.click(MOUSE)
    assert shop.say("thanks", "You're welcome.") == "You're welcome."
    assert _note(shop) is None


def _told(shop):
    """The conversation as the last turn's model got it, without the prompt and CONTEXT."""
    turns = [m["content"] for m in shop.model.requests[0][1:]]
    return "\n\n".join(turns).split("\n\nCONTEXT:")[0].split("\n\n")


def _earlier(shop):
    """What each of the shop's lines on earlier clicks names, and the line below it."""
    told = _told(shop)
    return [(line.split("on the shop's page: ")[1].split(". ")[0], told[n + 1])
            for n, line in enumerate(told) if line.startswith("Shop (note, not from the customer)")]


def test_a_click_stays_known_where_it_happened(shop):
    shop.click(MOUSE, 2)
    shop.say("hi", "Hello!")
    shop.click(MOUSE, 1, "remove")
    shop.say("what now?", "One mouse.")
    assert _changes(shop) == "changed Wireless Mouse Pro from 2 to 1" and _earlier(shop) == []
    shop.say("a pad please", add(PAD), "Done.")
    assert _note(shop) is None
    assert _earlier(shop) == [
        ("changed Wireless Mouse Pro from 2 to 1", "Customer: what now?")]
    shop.click(SSD)
    shop.say("and now?", "More.")
    shop.say("thanks", "You're welcome.")
    assert _earlier(shop) == [
        ("changed Wireless Mouse Pro from 2 to 1", "Customer: what now?"),
        ("added 1 × Portable SSD 1TB", "Customer: and now?")]
    line = next(line for line in _told(shop) if line.startswith("Shop (note"))
    assert "This was information, not a request" in line and "mistake" not in line
    assert "do not correct or apologise for it because of such a change" in line
    assert "CONTEXT has the cart as it is now" in line


def test_only_clicks_are_named_later(shop):
    shop.save_address()
    shop.click(MOUSE, 2)
    shop.checkout()
    shop.say("yes", ORDER, "Thanks!")
    shop.say("a pad please", add(PAD), "Done.")
    shop.say("no pad", remove(PAD), "Done.")
    shop.say("thanks", "You're welcome.")
    assert _earlier(shop) == []
    shop.click(SSD)                             # the passing control
    shop.say("ok", "Fine.")
    shop.say("thanks again", "You're welcome!")
    assert _earlier(shop) == [("added 1 × Portable SSD 1TB", "Customer: ok")]


def test_a_click_is_named_once_for_a_turn_with_two_messages(shop):
    shop.say("hi", "Hello!")
    shop.click(MOUSE)
    assert len(shop.turn("a pad", [("post_message", {"text": "One moment."}), *add(PAD)],
                         "Done.")) == 2
    shop.say("thanks", "You're welcome.")
    assert _earlier(shop) == [("added 1 × Wireless Mouse Pro", "Customer: a pad")]


def test_an_earlier_failed_turn_has_no_line(shop):
    shop.say("hi", "Hello!")
    shop.click(MOUSE)
    with pytest.raises(RuntimeError):
        shop.turn("a pad please", RuntimeError("down"))
    shop.say("hello?", "Yes?")
    assert _note(shop) is None
    shop.say("thanks", "You're welcome.")
    assert _earlier(shop) == []


def test_a_later_message_of_the_visitor_does_not_move_the_line(shop):
    """The click was before the message that the reply answers."""
    shop.say("hi", "Hello!")
    shop.click(MOUSE)

    def another_message():
        shop.services.post_message(shop.ctx, thread_id=shop.thread, text="and quick")
        return "Yes?"
    shop.turn("a question", another_message)
    shop.say("thanks", "You're welcome.")
    assert _earlier(shop) == [("added 1 × Wireless Mouse Pro", "Customer: a question")]


def test_messages_without_the_clicks_give_no_earlier_line(shop, conn):
    shop.say("hi", "Hello!")
    shop.click(MOUSE)
    shop.say("and now?", "A mouse.")
    shop.say("thanks", "You're welcome.")
    assert len(_earlier(shop)) == 1             # the passing control
    for stored in (None, "", "{", "[1]", '"x"', '{"clicked": 1}', '{"lines": []}',
                   '{"lines": [], "clicked": ["x"]}'):
        graph.raw(conn, "MATCH (m:Message) WHERE m.role = 'assistant' "
                        "SET m.agentCart = $s RETURN 1", {"s": stored})
        shop.say("thanks", "You're welcome.")
        assert _earlier(shop) == []


def test_the_lines_do_not_count_as_messages_and_leave_with_theirs(catalogue, checks):
    shop = Shop(catalogue, checks, window=4)
    shop.say("one", "First.")
    shop.click(MOUSE)
    shop.say("two", "Second.")
    shop.say("three", "Third.")
    shop.say("four", "Fourth.")
    # three, Third., four and the one before them, so that Second. keeps its question
    assert [line for line in _told(shop) if line.startswith("Customer")] == [
        "Customer: two", "Customer: three", "Customer: four"]
    assert _earlier(shop) == [("added 1 × Wireless Mouse Pro", "Customer: two")]
    shop.say("five", "Fifth.")
    assert _told(shop)[0] == "Customer: three" and _earlier(shop) == []


def test_an_earlier_click_neither_names_a_product_nor_agrees_for_the_visitor(shop):
    shop.click(MOUSE)
    shop.say("hi", "Hello!")
    shop.click(MOUSE)
    shop.say("and now?", "Two of them.")
    shop.say("is it good?", add(MOUSE), "Yes.")
    assert _earlier(shop) and shop.cart == {MOUSE: 2}


def test_a_message_that_was_never_answered_leaves_no_note(shop):
    """That turn may have changed the cart, or still be at it: nobody can say who did what."""
    shop.say("hi", "Hello!")
    shop.click(MOUSE)
    shop.services.post_message(shop.ctx, thread_id=shop.thread, text="a pad please")
    shop.services.add_cart_item(shop.ctx, product_id=PAD, quantity=1)      # its turn, then lost
    shop.say("hello?", "Yes?")
    assert _note(shop) is None
    shop.click(SSD)
    shop.say("thanks", "You're welcome.")
    assert _changes(shop) == "added 1 × Portable SSD 1TB"


def test_the_agents_change_is_not_the_visitors_when_its_cart_was_not_read(shop, monkeypatch):
    real, broken = shop.services.get_cart, []

    def get_cart(ctx):
        if broken:
            broken.pop()
            raise RuntimeError("gone")
        return real(ctx)
    monkeypatch.setattr(shop.services, "get_cart", get_cart)

    def break_and_add():
        broken.append(1)
        return [("add_to_cart", {"productId": PAD})]
    text = shop.say("a pad please", lookup(PAD), break_and_add, "Done.")
    assert "cartNotRead" in shop.told(2) and "Added 1 × Gaming Mouse Pad XL" in text
    shop.say("thanks", "You're welcome.")
    assert _note(shop) is None


def test_an_addition_whose_answer_was_lost_is_not_the_visitors(shop, monkeypatch):
    real = shop.services.add_cart_item

    def add_and_lose(ctx, **kwargs):
        real(ctx, **kwargs)
        raise RedisConnectionError("lost")
    with monkeypatch.context() as patched, pytest.raises(RedisConnectionError):
        patched.setattr(shop.services, "add_cart_item", add_and_lose)
        shop.say("a pad please", add(PAD))
    assert shop.cart == {PAD: 1}
    shop.say("thanks", "You're welcome.")
    assert _note(shop) is None


def test_a_turn_that_fails_after_a_change_does_not_make_it_the_visitors(shop):
    with pytest.raises(RuntimeError):
        shop.say("a pad please", add(PAD), RuntimeError("model down"))
    shop.click(SSD)
    shop.say("thanks", "You're welcome.")
    assert _changes(shop) == "added 1 × Portable SSD 1TB"


def test_an_order_whose_answer_was_lost_is_not_the_visitors(shop, monkeypatch):
    shop.save_address()
    shop.click(MOUSE, 2)
    shop.checkout()
    real = shop.services.place_order

    def place_and_lose(ctx, **kwargs):
        real(ctx, **kwargs)
        raise RedisConnectionError("lost")
    with monkeypatch.context() as patched, pytest.raises(RedisConnectionError):
        patched.setattr(shop.services, "place_order", place_and_lose)
        shop.turn("yes", lookup(PAD), ORDER)
    assert shop.cart == {} and len(shop.orders) == 1
    assert shop.rows[-1]["role"] == "assistant"         # the looked-up product was posted
    shop.say("thanks", "You're welcome.")
    assert _note(shop) is None
    shop.click(SSD)                             # the passing control
    shop.say("thanks", "You're welcome.")
    assert _changes(shop) == "added 1 × Portable SSD 1TB"


def test_a_failed_turn_after_a_checkout_is_not_the_visitors(shop):
    shop.click(MOUSE)
    shop.checkout()
    with pytest.raises(RuntimeError):
        shop.turn("a pad please", RuntimeError("down"))
    shop.services.add_cart_item(shop.ctx, product_id=PAD, quantity=1)      # that turn's, lost
    shop.say("hello?", "Yes?")
    assert _note(shop) is None


def test_the_note_neither_names_a_product_nor_agrees_for_the_visitor(shop):
    """The guards read the visitor's words only: a click named in the note must not let the
    agent add more of that product, and a changed cart is shown again before an order."""
    shop.save_address()
    shop.click(PAD)
    shop.checkout()
    shop.click(MOUSE)
    text = shop.say("thanks", add(MOUSE), ORDER, "Ok.")
    assert _changes(shop) == "added 1 × Wireless Mouse Pro"
    assert shop.cart == {PAD: 1, MOUSE: 1} and shop.orders == []
    assert text.endswith(ASK_ORDER)


# ── (c) facts, then the agent's words, then one question; about the cart, the shop alone ──
# (`test_shop_alone.py` has every kind of turn with every kind of words.)

def test_an_addition_is_told_with_the_live_cart(shop):
    text = shop.say("Add a wireless mouse", add(MOUSE), "Good choice for long days.")
    assert text == f"Added 1 × Wireless Mouse Pro\n\n{CART_MOUSE}"
    row = shop.rows[-1]
    assert (row["shopFacts"], row["agentText"]) == ("Added 1 × Wireless Mouse Pro | cart shown", "")


@pytest.mark.parametrize(("language", "added", "removed", "left"), [
    ("en", "Added 2 × Portable SSD 1TB", "Removed 1 × Wireless Mouse Pro",
     "Removed Wireless Mouse Pro"),
    ("pt-BR", "Adicionado: 2 × Portable SSD 1TB", "Removido: 1 × Wireless Mouse Pro",
     "Removido: Wireless Mouse Pro"),
    ("es", "Agregado: 2 × Portable SSD 1TB", "Quitado: 1 × Wireless Mouse Pro",
     "Quitado: Wireless Mouse Pro"),
])
def test_what_changed_in_each_language(catalogue, checks, language, added, removed, left):
    shop = Shop(catalogue, checks, language)
    shop.click(MOUSE, 3)
    text = shop.say("x", add(SSD, 2), remove(MOUSE, 1), "Ok.")
    assert text.split("\n\n")[0] == f"{added}\n{removed}"
    assert shop.rows[-1]["shopFacts"].startswith(f"{added}; {removed} | ")
    assert shop.say("y", remove(MOUSE), "Ok.").startswith(f"{left}\n\n")
    assert shop.cart == {SSD: 2}


def test_removing_more_than_there_is_tells_what_was_removed(shop):
    shop.click(MOUSE, 2)
    assert shop.say("x", remove(MOUSE, 5), "Ok.").startswith("Removed 2 × Wireless Mouse Pro\n\n")


def test_removing_what_is_not_there_changes_nothing(shop):
    shop.click(SSD)
    text = shop.say("Take the mouse out", remove(MOUSE), "It was not in your cart.")
    assert text.startswith("Your cart:\n- 1 × Portable SSD 1TB") and "Removed" not in text


def test_an_emptied_cart(shop):
    shop.click(MOUSE)
    assert shop.say("Remove everything", CLEAR, "Done.") == (
        "Removed all products\n\nYour cart is empty.")
    assert shop.rows[-1]["shopFacts"] == "Removed all products | cart is empty"


def test_emptying_an_empty_cart_claims_no_change(shop):
    assert shop.say("Remove everything", CLEAR, "Done.") == "Your cart is empty."


def test_the_cart_is_the_one_at_posting_time(shop):
    """A click that lands after the agent's change is in the block."""
    text = shop.say("Add the SSD", add(SSD),
                    lambda: shop.click(MOUSE, 2) or "Here you go.")
    assert "- 2 × Wireless Mouse Pro: $59.98" in text and "Total: $169.97" in text


def test_a_list_shows_exact_names_and_prices(shop):
    text = shop.say("cheap?", [("filter_products", {"maxPrice": 35})], "The first is popular.")
    assert text == ("- Gaming Mouse Pad XL: $19.99\n- Wireless Charging Pad: $24.99\n"
                    "- Wireless Mouse Pro: $29.99\n- Laptop Stand Aluminum: $34.99\n\n"
                    "The first is popular.")
    assert shop.rows[-1]["shopFacts"] == (
        "Gaming Mouse Pad XL: $19.99, Wireless Charging Pad: $24.99, "
        "Wireless Mouse Pro: $29.99, Laptop Stand Aluminum: $34.99")


def test_a_list_is_left_out_when_the_agent_only_looked_something_up(shop):
    text = shop.say("Add the cheapest wireless mouse",
                    [("filter_products", {"maxPrice": 35}),
                     ("add_to_cart", {"productId": MOUSE})], "Done.")
    assert "Gaming Mouse Pad XL" not in text and "Added 1 × Wireless Mouse Pro" in text


def test_a_list_stays_when_the_change_was_to_another_product(shop):
    text = shop.say("Add the SSD and show me cheap things", add(SSD),
                    [("filter_products", {"maxPrice": 20})], "There.")
    assert "- Gaming Mouse Pad XL: $19.99" in text


def test_a_product_that_was_looked_up(shop):
    assert shop.say("How is the mouse?", lookup(MOUSE), "Quiet.") == (
        "Wireless Mouse Pro: $29.99\n\nQuiet.")


def test_a_product_appears_once_across_lists_and_lookups(shop):
    text = shop.say("x", [("filter_products", {"maxPrice": 25}), *lookup(PAD), *lookup(MOUSE)],
                    [("filter_products", {"maxPrice": 30})], "There.")
    assert text == ("- Gaming Mouse Pad XL: $19.99\n- Wireless Charging Pad: $24.99\n\n"
                    "- Wireless Mouse Pro: $29.99\n\nThere.")


def _query(**extra):
    return [("query_graph_data", {"question": "q", "dataset": "catalog", **extra})]


def _match(returns, filters=()):
    return json.dumps({"matches": [{"var": "p", "label": "Product", "filters": [
        {"property": p, "op": op, "value": v} for p, op, v in filters]}],
        "returns": returns})


def test_rows_that_name_products_are_a_list_with_catalogue_prices(shop):
    text = shop.say("Which audio?", _query(), "Two of them.",
                    llm=_match(["p.name"], [("category", "=", "Audio")]))
    assert sorted(text.split("\n\n")[0].splitlines()) == [
        "- Bluetooth Speaker Mini: $49.99", "- Noise Cancelling Headphones X3: $199.99"]


@pytest.mark.parametrize("reply", [
    _match(["count(p)"]), _match(["p.name"], [("category", "=", "Garden")]), "no json"])
def test_counts_and_misses_give_no_facts(shop, reply):
    assert shop.say("How many?", _query(), "Quite a few.", llm=reply) == "Quite a few."
    assert "shopFacts" not in shop.rows[-1]


@pytest.mark.parametrize("call", [
    ("filter_products", {"maxPrice": 1}), ("lookup_product_fact", {"name": "Toaster"}),
    ("save_profile", {"name": "Ada"})])
def test_results_that_show_nothing(shop, call):
    assert shop.say("x", [call], "All right.") == "All right."
    assert "shopFacts" not in shop.rows[-1]


def test_a_part_of_a_label_leads_to_the_category_and_its_list(catalogue, checks):
    """Recorded: asked for "Relógios", the agent denied a category the pages show. The first
    result now holds the label; it is no list for the visitor, the second one is."""
    shop = Shop(catalogue, checks, "pt-BR")
    text = shop.say("Quais relógios vocês têm?",
                    [("filter_products", {"category": "Relógios"})],
                    lambda: [("filter_products", {"category": next(
                        name for name in json.loads(shop.told())["categories"]
                        if "Relógios" in name)})],
                    "O primeiro é o mais barato.")
    wearables = shop.services.filter_products(
        shop.ctx, category="Wearables", min_price=None, max_price=None)
    assert len(wearables) == 2
    assert text == "\n".join(
        f"- {row['name']}: ${row['price']:.2f}" for row in wearables
    ) + "\n\nO primeiro é o mais barato."


def test_a_product_named_as_a_category_is_still_added(catalogue, checks):
    shop = Shop(catalogue, checks, "pt-BR")
    shop.say("Adicione o mouse sem fio",
             [("filter_products", {"category": "Mouse sem fio", "maxPrice": 100})],
             lambda: [("add_to_cart", {"productId": next(
                 row["productId"] for row in json.loads(shop.told())["catalog"]
                 if row["name"] == NAMES[MOUSE])})],
             "Pronto.")
    assert shop.cart == {MOUSE: 1}


def test_an_unknown_category_shows_the_visitor_no_list(catalogue, checks):
    shop = Shop(catalogue, checks, "pt-BR")
    assert shop.say("Vocês têm música?", [("filter_products", {"category": "Música"})],
                    "Posso ajudar com outra coisa.") == "Posso ajudar com outra coisa."
    assert "shopFacts" not in shop.rows[-1]


# ── the sections by the names of the page: the recorded turns again ──────────

PULSEIRAS = "em que seção ficam as pulseiras? quero gastar no máximo 100 dólares"
UNDER_100 = [("filter_products", {"maxPrice": 100})]
UNDER_100_LIST = """- Gaming Mouse Pad XL: $19.99
- Wireless Charging Pad: $24.99
- Wireless Mouse Pro: $29.99
- Laptop Stand Aluminum: $34.99
- USB-C Hub 7-in-1: $39.99
- Bluetooth Speaker Mini: $49.99
- Webcam HD 1080p: $59.99
- Fitness Tracker Band: $79.99
- Mechanical Keyboard K200: $89.99
- Smart Home Hub: $89.99"""


def _all_rows():
    """The inner model's answer that gave the recorded result: every product, no filter."""
    return _match(["p.name", "p.category"])


def test_the_recorded_question_about_bracelets(catalogue, checks):
    """pt8 of trial round 6's check: the results named "Wearables", so the agent said that
    the shop has no section for them; and the shop's list went on with five products above
    the visitor's limit."""
    shop = Shop(catalogue, checks, "pt-BR")
    words = ('As pulseiras ficam na seção "Relógios e pulseiras". Dentro do seu limite de $100 '
             "há a Fitness Tracker Band. Quer saber mais sobre ela?")
    text = shop.say(PULSEIRAS, UNDER_100, [("query_graph_data", {
        "dataset": "catalog", "question": "Which products are bracelets or wristbands "
        "(pulseiras), and what category are they in?"})], words, llm=_all_rows())
    assert text == f"{UNDER_100_LIST}\n\n{words}"
    first, second = (json.loads(m["content"]) for m in shop.model.requests[-1]
                     if m["role"] == "tool" and m["content"].startswith('{"items"'))
    names = {"Periféricos", "Acessórios", "Áudio", "Relógios e pulseiras", "Casa inteligente"}
    assert {row["category"] for row in first["items"]} == names
    assert {row["p.category"] for row in second["items"]} == names | {
        "Armazenamento", "Câmeras", "Monitores"}
    assert shop.record.of("check")[0]["faults"] == []


def test_the_recorded_question_about_home_automation(catalogue, checks):
    """es8: the agent could only say "Smart Home", a name that the Spanish pages do not have."""
    shop = Shop(catalogue, checks, "es")
    words = 'Los productos de domótica están en la sección "Hogar inteligente".'
    assert shop.say(
        "busco cosas de domótica, en qué sección están?",
        [("query_graph_data", {"dataset": "catalog", "question": "What distinct product "
          "categories exist in the catalog? List each category name, and any category that "
          "relates to home automation or smart home products."})],
        words, llm=_match(["p.category"])) == words
    assert sorted(row["p.category"] for row in json.loads(shop.told(1))["items"]) == [
        "Accesorios", "Almacenamiento", "Audio", "Cámaras", "Hogar inteligente", "Monitores",
        "Periféricos", "Relojes y pulseras"]


def _page_names(language):
    products = json.loads(CATALOG.read_text("utf-8"))["products"]
    return sorted({(p["text"][language]["categoryLabel"], p["name"]) for p in products})


@pytest.mark.parametrize("language", LANGUAGES)
def test_no_check_rejects_a_section_by_its_name(catalogue, checks, language):
    shown = {"en": 'It is in the "{0}" section.\n\nThe {0} section has it.\n\n- {0}\n\n'
                   "- **{0}**: {1}\n\n- {1} ({0})",
             "pt-BR": 'Fica na seção "{0}".\n\nA seção {0} tem.\n\n- {0}\n\n'
                      "- **{0}**: {1}\n\n- {1} ({0})",
             "es": 'Está en la sección "{0}".\n\nLa sección {0} lo tiene.\n\n- {0}\n\n'
                   "- **{0}**: {1}\n\n- {1} ({0})"}[language]
    for number, (label, name) in enumerate(_page_names(language)):
        shop = Shop(catalogue, checks, language, visitor=f"v{number}")
        words = shown.format(label, name)
        shop.say("?", _query(), words, llm=_all_rows())
        assert [c["faults"] for c in shop.record.of("check")] == [[]], label


WEARABLES = _match(["p.category"], [("category", "=", "Relógios e pulseiras")])


@pytest.mark.parametrize(("call", "inner"), [
    (("filter_products", {"category": "Wearables"}), None),
    (("filter_products", {"category": "relógio"}), None),
    (("filter_products", {"category": "Wearables", "maxPrice": 1}), None),
    (("lookup_product_fact", {"name": "Smartwatch Series 5"}), None),
    (("lookup_product_fact", {"name": "relógio"}), None),
    (*_query(), WEARABLES), (*_query(), _match(["max(p.category)"])), (*_query(), "no json"),
    (*_query(), _match(["p.name"], [("category", "=", "Wearables"), ("price", "<", 1)]))],
    ids=["search", "no category", "nothing cheap", "lookup", "no product", "query", "figure",
         "no query", "query of nothing cheap"])
def test_a_part_of_a_section_name_that_a_tool_gave_is_no_fault(catalogue, checks, call, inner):
    """The visitor asks for a part of the name, and the agent says it: "A seção Relógios"."""
    shop = Shop(catalogue, checks, "pt-BR")
    words = "A seção Relógios tem **pulseiras** também."
    assert words in shop.say("?", [call], words, llm=inner)
    assert shop.record.of("check")[0]["faults"] == []


@pytest.mark.parametrize(("calls", "inner"), [
    ([], None), ([("filter_products", {"category": "Áudio"})], None),
    ([("filter_products", {"maxPrice": 1})], None),
    (_query(), _match(["p.name"], [("category", "=", "Wearables")]))])
def test_the_same_words_out_of_nowhere_stay_a_fault(catalogue, checks, calls, inner):
    shop = Shop(catalogue, checks, "pt-BR")
    words = "A seção Relógios tem **pulseiras** também."
    shop.turn("?", *([calls] if calls else []), words, "Certo.", llm=inner)
    assert shop.record.of("check")[0]["faults"] != []


def test_a_name_in_a_result_allows_no_shortened_name(shop):
    """Only categories become text of the turn: a shortened product name stays a fault."""
    graph.raw(shop.conn, "CREATE (:Entity {entityId: 'e1', name: 'Wireless Mouse'})")
    shop.turn("?", _query(dataset="knowledge_base"), "The Wireless Mouse is quiet.",
              "It is quiet.", llm=json.dumps({"matches": [
                  {"var": "e", "label": "Entity", "filters": []}], "returns": ["e.name"]}))
    assert "Wireless Mouse" in shop.model.requests[1][-1]["content"]
    assert [f["check"] for f in shop.record.of("check")[0]["faults"]] == ["name"]


# ── a list keeps to the visitor's price limit (FR-16) ────────────────────────

ABOVE_100 = ["Portable SSD 1TB", "Action Camera 4K", "Noise Cancelling Headphones X3",
             "Smartwatch Series 5", "27-inch 4K Monitor"]


def _listed(text):
    return {line[2:].rsplit(": $", 1)[0] for line in text.splitlines() if line.startswith("- ")}


def _shown(shop, message, *calls, llm=None):
    """The products that the shop lists above the words of a turn with these calls."""
    return _listed(shop.say(message, *([call] for call in calls), "Here.", llm=llm))


def _search(**arguments):
    return "filter_products", arguments


def _priced(low=0, high=10_000):
    products = json.loads(CATALOG.read_text("utf-8"))["products"]
    return {p["name"] for p in products if low <= p["price"] <= high}


@pytest.mark.parametrize("query_first", [False, True])
@pytest.mark.parametrize(("bounds", "low", "high"), [
    ({"maxPrice": 100}, 0, 100), ({"minPrice": 100}, 100, 10_000),
    ({"minPrice": 49.99, "maxPrice": 199.99}, 49.99, 199.99),       # the limits themselves fit
    ({"maxPrice": "100", "minPrice": ""}, 0, 100)])
def test_every_list_of_the_turn_keeps_to_the_limit(shop, bounds, low, high, query_first):
    calls = [_search(**bounds), *_query()]
    assert _shown(shop, "x", *(reversed(calls) if query_first else calls), llm=_all_rows()) == (
        _priced(low, high))


def test_a_second_search_that_forgets_the_limit_keeps_to_it(catalogue, checks):
    """The limit went with a word that is no section, and the next search lost it (CT-1)."""
    for number, first in enumerate(["Relógios", "Wearables"]):
        shop = Shop(catalogue, checks, "pt-BR", visitor=f"v{number}")
        assert _shown(shop, "Quais relógios vocês têm até $100?",
                      _search(category=first, maxPrice=100),
                      _search(category="Relógios e pulseiras")) == {"Fitness Tracker Band"}


def test_a_limit_without_a_section_holds_for_each_section(shop):
    assert _shown(shop, "Up to $100, and which wearables?", _search(maxPrice=100),
                  _search(category="Wearables")) == _priced(high=100)


def test_a_limit_with_a_section_holds_for_a_query_over_the_whole_shop(shop):
    """A query says no section, so nothing tells that it is about something else."""
    assert _shown(shop, "A mouse up to $30?", _search(category="Peripherals", maxPrice=30),
                  *_query(), llm=_all_rows()) == _priced(high=30)


def test_a_limit_that_leaves_nothing_shows_no_list(shop):
    assert shop.say("Cameras under $100?", [_search(category="Cameras", maxPrice=100)],
                    [_search(category="Cameras")], "The one we have costs more.") == (
        "The one we have costs more.")


def test_a_limit_for_one_section_leaves_another_alone(shop):
    assert _shown(shop, "Peripherals under $30, and all your audio",
                  _search(category="Peripherals", maxPrice=30), _search(category="Audio")) == {
        "Gaming Mouse Pad XL", "Wireless Mouse Pro", "Bluetooth Speaker Mini",
        "Noise Cancelling Headphones X3"}


@pytest.mark.parametrize("audio_first", [False, True])
@pytest.mark.parametrize(("language", "cameras", "audio"), [
    ("en", "Cameras", "Audio"), ("pt-BR", "Câmeras", "Áudio"), ("pt-BR", "Cameras", "audio")])
def test_a_limit_that_emptied_one_section_leaves_another_alone(
        catalogue, checks, language, cameras, audio, audio_first):
    """"Cameras under $100, and all your audio": without cameras the limit held everywhere."""
    calls = [_search(category=cameras, maxPrice=100), _search(category=audio)]
    shop = Shop(catalogue, checks, language)
    assert _shown(shop, "x", *(reversed(calls) if audio_first else calls)) == {
        "Bluetooth Speaker Mini", "Noise Cancelling Headphones X3"}


@pytest.mark.parametrize("word", ["Câmeras", "Cameras", "cámaras"])
def test_a_limit_that_emptied_a_section_still_holds_for_it(catalogue, checks, word):
    """In whichever language the agent names the section."""
    for number, calls in enumerate([(word, "Câmeras"), ("Câmeras", word)]):
        shop = Shop(catalogue, checks, "pt-BR", visitor=f"v{number}")
        assert _shown(shop, "x", _search(category=calls[0], maxPrice=100),
                      _search(category=calls[1])) == set()


def test_two_ranges_in_one_message_both_count(shop):
    assert _shown(shop, "Anything under $25 or over $300?", _search(maxPrice=25),
                  _search(minPrice=300), *_query(), llm=_all_rows()) == (
        _priced(high=25) | _priced(low=300))


def test_two_ranges_of_searches_that_found_nothing_both_count(shop):
    assert _shown(shop, "Gadgets under $25 or over $300?",
                  _search(category="gadgets", maxPrice=25),
                  _search(category="gadgets", minPrice=300), *_query(), llm=_all_rows()) == (
        _priced(high=25) | _priced(low=300))


def test_a_corrected_search_shows_what_it_found(shop):
    """The agent asked for 10 where the visitor said 100: the second limit counts too."""
    assert _shown(shop, "under $100", _search(maxPrice=10), _search(maxPrice=100), *_query(),
                  llm=_all_rows()) == _priced(high=100)


@pytest.mark.parametrize(("message", "also"), [
    ("Up to $100, and what about the Smartwatch Series 5?", {"Smartwatch Series 5"}),
    ("up to $100, and the smartwatch  series 5?", {"Smartwatch Series 5"}),
    # A kind of product is no name: this visitor wants a smartwatch for at most $100.
    ("A smartwatch for at most $100", set())])
def test_a_product_that_the_visitor_names_is_shown_above_the_limit(shop, message, also):
    assert _shown(shop, message, _search(maxPrice=100), *_query(), llm=_all_rows()) == (
        _priced(high=100) | also)


def test_a_product_that_the_agent_looked_up_is_shown_above_the_limit(shop):
    text = shop.say("Up to $100. How is the Series 5?", UNDER_100, lookup("smartwatch-series-5"),
                    "It is a good one.")
    assert text == f"{UNDER_100_LIST}\n\nSmartwatch Series 5: $249.99\n\nIt is a good one."


def test_a_product_that_the_limit_hid_is_shown_with_its_price_once_it_is_looked_up(shop):
    first, second = shop.turn("Up to $100, please", [_search(maxPrice=100), *_query()], "Here.",
                              lookup("smartwatch-series-5"), "It is a good one.",
                              llm=_all_rows())
    assert "Smartwatch" not in first
    assert second == "Smartwatch Series 5: $249.99\n\nIt is a good one."


@pytest.mark.parametrize("bounds", [
    {}, {"minPrice": 0}, {"maxPrice": 0}, {"minPrice": "", "maxPrice": None},
    {"minPrice": 500, "maxPrice": 100}, {"maxPrice": "cheap"}, {"maxPrice": True}])
def test_what_is_no_limit_hides_nothing(shop, bounds):
    assert _shown(shop, "x", _search(**bounds), *_query(), llm=_all_rows()) == _priced()


def test_the_limit_holds_for_the_whole_turn_and_not_for_the_next(shop):
    first, second = shop.turn("under $30", [_search(maxPrice=30)], "First.", _query(), "Second.",
                              llm=_all_rows())
    assert _listed(first) == _priced(high=30)
    assert second == "Second."
    assert _shown(shop, "And everything?", *_query(), llm=_all_rows()) == _priced()


def test_the_agent_may_still_say_what_the_list_leaves_out(shop):
    """Its results are not cut: an average or the dearest product is about the whole shop."""
    words = "The next one up costs $109.99."
    text = shop.say("under $100?", UNDER_100, _query(), words, llm=_all_rows())
    assert text == f"{UNDER_100_LIST}\n\n{words}"
    assert len(json.loads(shop.told(2))["items"]) == 15
    assert shop.record.of("check")[0]["faults"] == []


@pytest.mark.parametrize(("returns", "words"), [
    (["count(p)"], "We have 15 products."), (["avg(p.price)"], "The average is $107.32.")])
def test_a_limit_leaves_counts_and_averages_alone(shop, returns, words):
    text = shop.say("under $100? and in all?", UNDER_100, _query(), words, llm=_match(returns))
    assert text == f"{UNDER_100_LIST}\n\n{words}"
    [[value]] = [row.values() for row in json.loads(shop.told(2))["items"]]
    assert value == 15 or round(value, 2) == 107.32


def test_a_product_already_shown_is_not_in_a_second_message(shop):
    _first, second = shop.turn("x", lookup(PAD), "This one.",
                               [("filter_products", {"maxPrice": 25})], "Or this.")
    assert second == "- Wireless Charging Pad: $24.99\n\nOr this."


@pytest.mark.parametrize("address", [ADDRESS, None])
@pytest.mark.parametrize("words", [
    "Sorry, I made a typing error. Agreed?", "The shop has no information about payment.",
    "Sure."])
def test_no_words_come_after_the_shops_question(shop, address, words):
    """Seen in a paid trial: the agent apologised for a typing error, in a message of its own,
    and the visitor's yes did not count any more."""
    if address:
        shop.save_address()
    shop.click(MOUSE)
    assert shop.say("Order it. Can I pay by card?", ORDER, "Sure.", words) == (
        f"{CART_MOUSE}\n\n{ASK_ORDER if address else ASK_ADDRESS}")
    if address:
        shop.say("yes", ORDER, "Thanks!")
    else:
        shop.say(ADDRESS, save(ADDRESS), ORDER, "Thanks!")
    assert shop.orders == [{MOUSE: 1}]


def test_a_faulty_question_after_the_shops_question_leaves_it_alone(shop):
    shop.save_address()
    shop.click(MOUSE)
    bad = "Do you also like the Gaming mouse pad XL?"
    first = shop.say("order, and is the pad good?", ORDER, lookup(PAD), "Yes, it is.", bad, bad)
    assert first.endswith(ASK_ORDER)


def test_no_words_come_after_the_question_about_more(shop):
    shop.click(MOUSE)
    text = shop.say("one more of those, with warranty?", add(MOUSE), "Ok.",
                    "It has a warranty of 2 years.")
    assert text == f"Wireless Mouse Pro: $29.99\n\n{ASK_AGAIN}"
    shop.say("yes", add(MOUSE), "Done.")
    assert shop.cart == {MOUSE: 2}


def test_a_cart_emptied_after_the_attempt_to_order_asks_nothing(shop):
    """The order question is not the latest any more (V-15)."""
    shop.save_address()
    shop.click(MOUSE)
    text = shop.say("order. no, empty it", ORDER, "Sure.", CLEAR, "Done.", "Anything else?")
    assert text == "Removed all products\n\nYour cart is empty."


def test_another_addition_after_a_held_one_does_not_ask_about_more(shop):
    shop.click(MOUSE)
    text = shop.say("one more of those, and the SSD", add(MOUSE), "Ok.", add(SSD),
                    "It is in.", "Anything else?")
    assert text.startswith("Added 1 × Portable SSD 1TB") and "?" not in text


@pytest.mark.parametrize("ending", ["Your address is saved.", None])
def test_an_address_saved_after_the_attempt_for_want_of_it_is_not_asked_for(shop, ending):
    """A yes to the last message orders, also when the agent said nothing more (V-15)."""
    shop.click(MOUSE)
    steps = [save(ADDRESS), *([ending] if ending else [])]
    text = shop.say(f"Order it, to {ADDRESS}", ORDER, "Sure.", *steps)
    assert text == f"{CART_MOUSE}\n\n{ASK_ORDER}"
    shop.say("yes", ORDER, "Thanks!")
    assert shop.orders == [{MOUSE: 1}]


def test_the_question_comes_below_the_facts_of_a_later_call(shop):
    """The message a yes answers shows the cart as it is, and asks."""
    shop.save_address()
    shop.click(MOUSE)
    text = shop.say(
        "I want to order. Is it quiet?", ORDER, "Sure.", lookup(PAD), "This one fits.")
    assert text == f"{CART_MOUSE}\n\nGaming Mouse Pad XL: $19.99\n\n{ASK_ORDER}"
    shop.say("yes", ORDER, "Thanks!")
    assert shop.orders == [{MOUSE: 1}]


def test_the_question_about_more_comes_below_the_facts_of_a_later_call(shop):
    shop.click(MOUSE)
    text = shop.say("one more of those", add(MOUSE), "Ok.", lookup(PAD), "Or this.")
    assert "Gaming Mouse Pad XL: $19.99" in text and text.endswith(ASK_AGAIN)
    shop.say("yes", add(MOUSE), "Done.")
    assert shop.cart == {MOUSE: 2}


def test_a_change_after_the_attempt_to_order_is_asked_about(shop):
    shop.save_address()
    shop.click(MOUSE)
    text = shop.say("order, and the SSD", ORDER, "Sure.", add(SSD), "Added.")
    assert text.startswith("Added 1 × Portable SSD 1TB") and text.endswith(ASK_ORDER)
    shop.say("yes", ORDER, "Thanks!")
    assert shop.orders == [{MOUSE: 1, SSD: 1}]


def test_a_turn_that_ends_quietly_after_the_question_says_no_more(shop):
    shop.save_address()
    shop.click(MOUSE)
    assert shop.say("order", ORDER, "Sure.", [("get_profile", {})], Plain("Done."))


@pytest.mark.parametrize(("address", "steps", "told"), [
    (ADDRESS, ORDER, "End your turn."), (None, ORDER, "end your turn"),
    (None, add(MOUSE), "do not ask it yourself")])
def test_the_agent_is_told_that_the_shop_asks(shop, address, steps, told):
    if address:
        shop.save_address()
    shop.click(MOUSE)
    shop.say("one more, or the order", steps, "Ok.")
    answer = json.loads(shop.told(1))
    assert answer["held"] and "the shop" in answer["reason"].lower()
    assert "asks" in answer["reason"] and told in answer["reason"]
    assert "address is saved" not in answer["reason"]


def test_a_repeated_message_is_not_posted_twice(shop):
    shop.say("hi", "Hello!", "Hello!")
    assert "not posted" in shop.told()


# ── placing an order (plan §3.2) ─────────────────────────────────────────────

def test_a_first_request_shows_the_cart_and_asks(shop):
    shop.save_address()
    shop.click(MOUSE)
    assert shop.say("I want to order. Is it quiet?", ORDER, "It is.") == (
        f"{CART_MOUSE}\n\n{ASK_ORDER}")
    row = shop.rows[-1]
    assert (row["shopFacts"], row["agentText"]) == ("cart shown", ASK_ORDER)
    assert shop.orders == [] and shop.cart == {MOUSE: 1}
    assert shop.summary["messageId"] == row["msgId"]
    assert (shop.summary["total"], shop.summary["address"]) == (44.99, ADDRESS)
    assert "No order was placed" in shop.told(1)


def test_a_first_request_without_an_address_asks_for_it(shop):
    shop.click(MOUSE)
    assert shop.say("I want to order. Is it quiet?", ORDER, "It is.") == (
        f"{CART_MOUSE}\n\n{ASK_ADDRESS}")
    assert shop.summary["address"] is None


@pytest.mark.parametrize(("language", "message", "question"), [
    ("en", f"I want to order. Deliver it to {ADDRESS}.", ASK_ORDER),
    ("pt-BR", "Quero fazer o pedido.", "Qual é o seu endereço de entrega? "
                                       "Faço o pedido assim que você me informar."),
    ("es", "Quiero hacer el pedido.", "¿Cuál es tu dirección de entrega? "
                                      "Haré el pedido en cuanto la tenga."),
])
@pytest.mark.parametrize("answer", ["called", "plain", "with a wrong name"])
def test_the_shops_question_stands_alone_below_a_plain_order(
        catalogue, checks, language, message, question, answer):
    shop = Shop(catalogue, checks, language)
    shop.click(MOUSE)
    save = [[("save_profile", {"deliveryAddress": ADDRESS})]] if ADDRESS in message else []
    words = {"called": "Your order is ready.", "plain": Plain("Your order is ready."),
             "with a wrong name": "The Wireless MOUSE Pro is ready."}[answer]
    text = shop.say(message, *save, ORDER, words)
    block = shop_replies.cart_block(shop.services.get_cart(shop.ctx), language)
    assert text == f"{block}\n\n{question}"
    assert (shop.rows[-1]["shopFacts"], shop.rows[-1]["agentText"]) == (
        shop_replies.TEXTS[language]["facts_cart"], question)
    assert not any("Not sent" in str(m["content"]) for m in shop.model.requests[-1])
    assert shop.summary["messageId"] == shop.rows[-1]["msgId"]


def test_a_plain_order_after_the_agents_plain_answer_stands_alone_and_can_be_agreed_to(shop):
    """S2.3 of the paid reading: "Your order is ready" was said of an order nobody had placed."""
    shop.save_address()
    shop.click(MOUSE)
    shop.checkout()
    shop.say("Can I return it?", "Yes. Would you like me to place the order now?")
    shop.click(SSD)
    text = shop.say("OK, place the order.", ORDER, "Thank you. Your order is ready.")
    assert "ready" not in text and text.endswith(ASK_ORDER)
    assert "Order placed" in shop.say("Yes, place it.", ORDER, "Thanks!")


@pytest.mark.parametrize("message", [
    "What is the total with shipping? I'd like to place my order.",
    "Can I return it? Then order it.", "I want to order a mouse.",
    "Place the order. My other question was about the warranty.",
])
def test_an_answer_beside_an_order_is_left_out(shop, message):
    shop.save_address()
    shop.click(MOUSE)
    assert shop.say(message, ORDER, "Here is my answer.") == f"{CART_MOUSE}\n\n{ASK_ORDER}"


@pytest.mark.parametrize("step", [
    add(PAD), lookup(PAD), remove(MOUSE, 1), [("filter_products", {"category": "Audio"})],
    [("query_graph_data", {"question": "q", "dataset": "catalog"})]])
def test_the_question_stands_alone_too_when_the_turn_did_something_else(shop, step):
    shop.save_address()
    shop.click(MOUSE, 2)
    text = shop.say("Place the order.", step, ORDER, "Here is my answer.", llm="{}")
    assert "Here is my answer." not in text and text.endswith(ASK_ORDER)
    assert "Your cart:" in text and shop.orders == []


def test_a_request_to_order_that_the_agent_did_not_pass_on_orders_nothing(shop):
    shop.click(MOUSE)
    assert shop.say("Place the order.", "Do you need anything else?") == (
        "Do you need anything else?")
    assert shop.orders == [] and shop.summary is None


def test_an_order_placed_after_a_held_one_is_all_there_is(shop):
    shop.click(MOUSE)
    shop.checkout()                             # it asks for the address
    text = shop.say(f"Place the order. My address is {ADDRESS}", ORDER,
                    [("save_profile", {"deliveryAddress": ADDRESS})], ORDER, "Thanks!")
    assert text == RECEIPT_MOUSE and shop.orders == [{MOUSE: 1}]


@pytest.mark.parametrize("offer", [
    "Yes. Would you like two of them in your order?", "Shall I look for a mouse pad too?"])
def test_a_yes_to_another_offer_of_the_agent_is_no_yes_to_the_order(shop, offer):
    shop.save_address()
    shop.click(MOUSE)
    shop.say("is it good?", offer)
    text = shop.say("Yes", ORDER, "I have not added the second one yet.")
    assert text == f"{CART_MOUSE}\n\n{ASK_ORDER}" and shop.orders == []


def test_a_rewrite_that_never_came_is_left_out_too(shop):
    shop.save_address()
    shop.click(MOUSE)
    text = shop.say("Place the order.", "It is ready. The Wireless MOUSE Pro too.", ORDER)
    assert text == f"{CART_MOUSE}\n\n{ASK_ORDER}"


def test_the_record_keeps_the_words_that_were_left_out(shop):
    shop.save_address()
    shop.click(MOUSE)
    shop.say("Place the order.", ORDER, "Almost there.")
    shop.say("Is it good? Place the order.", ORDER, "It is.", "Bye.")
    checks = shop.record.of("check")
    assert [(c["original"], c["leftOut"]) for c in checks] == [
        ("Almost there.", "Almost there."), ("It is.", "It is."), ("Bye.", "Bye.")]
    assert [(c["faults"], c["removedSentences"], c["cutEnd"]) for c in checks] == [
        ([], [], None)] * 3
    assert [reply["ownWords"] for reply in shop.record.of("reply")] == ["", ""]


def test_without_a_stored_summary_place_order_is_never_called(shop, monkeypatch):
    """`get_shown_summary` gives `None` when nothing was shown, and `place_order(shown=None)`
    orders the live cart without any confirmation. The two must never meet."""
    shop.save_address()
    shop.click(MOUSE)
    asked = []
    monkeypatch.setattr(shop.services, "place_order",
                        lambda ctx, **kwargs: asked.append(kwargs) or {"outcome": "empty"})
    assert shop.summary is None
    assert ASK_ORDER in shop.say("Yes, place the order", ORDER, "Sure.")
    assert asked == []


def test_a_yes_to_the_summary_orders_exactly_once(shop):
    shop.save_address()
    shop.click(MOUSE)
    shop.say("I want to order", ORDER, "Sure.")
    assert shop.say("yes", ORDER, ORDER, "Thank you!") == RECEIPT_MOUSE
    assert shop.orders == [{MOUSE: 1}] and shop.cart == {}
    assert shop.rows[-1]["shopFacts"] == "order placed, receipt shown"
    assert "already placed" in shop.told(2)


def test_the_service_gets_the_stored_summary_unchanged(shop, monkeypatch):
    shop.save_address()
    shop.click(MOUSE)
    shop.checkout()
    stored, place, seen = shop.summary, shop.services.place_order, []
    monkeypatch.setattr(shop.services, "place_order",
                        lambda ctx, **kwargs: seen.append(kwargs) or place(ctx, **kwargs))
    shop.say("yes", ORDER, "Thanks!")
    assert seen == [{"shown": stored}]


def test_the_shops_own_checkout_message_can_be_agreed_to(shop):
    shop.save_address()
    shop.click(MOUSE)
    shop.checkout()
    assert shop.say("yes", ORDER, "Thanks!").startswith("Order placed:")


def test_a_question_in_between_asks_again(shop):
    shop.save_address()
    shop.click(MOUSE)
    shop.checkout()
    shop.say("Can I return it?", "Yes, within 7 days.")
    assert shop.say("OK, place the order", ORDER, "Sure.").endswith(ASK_ORDER)
    assert shop.orders == []
    shop.say("yes", ORDER, "Thanks!")
    assert shop.orders == [{MOUSE: 1}]


@pytest.mark.parametrize("change", ["more", "other", "less"])
def test_a_cart_changed_since_the_summary_is_shown_again(shop, change):
    shop.save_address()
    shop.click(MOUSE, 2)
    shop.checkout()
    shop.click(*{"more": (MOUSE, 1), "other": (SSD, 1), "less": (MOUSE, 1, "remove")}[change])
    text = shop.say("yes", ORDER, "One moment.")
    total = {"more": "$104.97", "other": "$169.97", "less": "$44.99"}[change]
    assert text.endswith(ASK_ORDER) and f"Total: {total}" in text
    assert shop.orders == [] and shop.summary["messageId"] == shop.rows[-1]["msgId"]


def test_a_changed_price_is_shown_and_asked(shop):
    shop.save_address()
    shop.click(MOUSE)
    shop.checkout()
    graph.set_price(shop.conn, MOUSE, 31.5)
    text = shop.say("yes", ORDER, "One moment.")
    assert "Total: $46.50" in text and text.endswith(ASK_ORDER) and shop.orders == []


def test_a_price_that_changes_at_the_last_moment_is_shown_and_asked(shop, monkeypatch):
    """The policy still saw the old price; only the service sees the new one."""
    shop.save_address()
    shop.click(MOUSE)
    shop.checkout()
    place = shop.services.place_order

    def late(ctx, **kwargs):
        graph.set_price(shop.conn, MOUSE, 31.5)
        return place(ctx, **kwargs)
    monkeypatch.setattr(shop.services, "place_order", late)
    text = shop.say("yes", ORDER, "One moment.")
    assert "Total: $46.50" in text and text.endswith(ASK_ORDER) and shop.orders == []


def _no_order_is_tried(shop, monkeypatch):
    """The service would refuse too; the policy must not even ask it."""
    monkeypatch.setattr(shop.services, "place_order",
                        graph_raises(AssertionError("place_order was called")))


def test_a_changed_shipping_rule_is_shown_and_asked(shop, monkeypatch):
    shop.save_address()
    shop.click(MOUSE)
    shop.checkout()
    monkeypatch.setattr(pricing, "SHIPPING_CHARGE", 20)
    _no_order_is_tried(shop, monkeypatch)
    assert shop.say("yes", ORDER, "One moment.").endswith(ASK_ORDER)


def test_another_product_at_the_same_price_is_shown_and_asked(shop, monkeypatch):
    shop.save_address()
    shop.click(KEYBOARD)
    shop.checkout()
    shop.click("smart-home-hub")
    shop.click(KEYBOARD, op="remove")
    _no_order_is_tried(shop, monkeypatch)
    text = shop.say("yes", ORDER, "One moment.")
    assert "- 1 × Smart Home Hub: $89.99" in text and text.endswith(ASK_ORDER)


def test_a_missing_address_has_the_reason_the_reader_of_a_run_knows(shop):
    """`agent_record.NO_ADDRESS` in `salesperson/scripts/`: by it the reader finds the turn
    whose next message may order at once. Also for a second attempt in the same turn."""
    shop.click(MOUSE)
    state = shop.policy.start(shop.ctx, {"threadId": shop.thread}, [], window_cut=False)
    call = ToolCall("c1", "place_order", {})
    assert shop.policy.before_call(state, call).code == "address missing"
    assert shop.policy.compose(state, {"text": "Sure."}, can_retry=True) is None
    assert shop.policy.before_call(state, call).code == "address missing"
    shop.save_address()
    assert shop.policy.before_call(state, call).code == "not confirmed"


def test_an_empty_cart_cannot_be_ordered(shop):
    shop.save_address()
    assert shop.say("I want to order", ORDER, "Add something first.") == "Your cart is empty."
    assert shop.orders == []


@pytest.mark.parametrize(("message", "saved"), [
    (f"Deliver it to {ADDRESS}.", ADDRESS),
    ("deliver to 12 ELM street springfield IL-62704", ADDRESS),
])
def test_an_address_given_after_the_summary_places_the_order(shop, message, saved):
    shop.click(MOUSE)
    shop.checkout()
    text = shop.say(message, save(saved), ORDER, "Thanks!")
    assert text.startswith("Order placed:") and f"Delivery address: {saved}" in text


@pytest.mark.parametrize(("message", "saved"), [
    (f"Deliver it to {ADDRESS}.", "12 Elm Street, Springfield, IL 62740"),   # altered
    (f"Deliver it to {ADDRESS}.", "2 Elm Street"),                           # 12 is not 2
    ("Deliver it to 12 Elm Street 5", "12 Elm Street"[:-2]),                 # half a word
    ("yes", ADDRESS),                                                        # not said now
    ("my place", " - "),                                                     # nothing to compare
])
def test_another_address_than_the_visitor_wrote_is_shown_and_asked(shop, message, saved):
    shop.click(MOUSE)
    shop.checkout()
    text = shop.say(message, save(saved), ORDER, "One moment.")
    assert shop.orders == [] and "Order placed" not in text
    assert text.endswith(f"Delivery address: {' '.join(saved.split())}\nShall I place this order?")


def test_a_new_address_after_a_summary_with_another_one_is_shown_and_asked(shop):
    shop.save_address("1 Old Road")
    shop.click(MOUSE)
    shop.checkout()
    text = shop.say(f"Yes, but to {ADDRESS}", save(ADDRESS), ORDER, "One moment.")
    assert text.endswith(ASK_ORDER) and shop.orders == []


def test_an_address_without_an_open_question_is_shown_and_asked(shop):
    shop.click(MOUSE)
    text = shop.say(f"Order it to {ADDRESS}", save(ADDRESS), ORDER, "One moment.")
    assert text.endswith(ASK_ORDER) and shop.orders == []


def test_an_address_saved_after_the_attempt_changes_the_question(shop):
    shop.click(MOUSE)
    text = shop.say(f"Order it to {ADDRESS}", ORDER, save(ADDRESS), "One moment.")
    assert text.endswith(ASK_ORDER) and ASK_ADDRESS not in text


def test_a_second_attempt_in_the_same_turn_orders_nothing(shop):
    shop.save_address()
    shop.click(MOUSE)
    shop.checkout()
    shop.click(SSD)
    text = shop.say("yes", ORDER, "One moment.", ORDER)
    assert shop.orders == [] and text.count(ASK_ORDER) == 1 and text.endswith(ASK_ORDER)


def test_an_agent_that_talks_before_it_orders_asks_again(shop):
    """The summary counts only while its message is the agent's latest one."""
    shop.save_address()
    shop.click(MOUSE)
    shop.checkout()
    first, second = shop.turn("yes", "One moment, please.", ORDER, "There.")
    assert first == "One moment, please." and second.endswith(ASK_ORDER)
    assert shop.orders == []


# ── a clear no to the open question for the order holds `place_order` ─────────

def _checkout(shop):
    shop.checkout()


def _asked_in_the_chat(shop):
    shop.say("I want to order", ORDER, "Sure.")


def _asked_again_below_the_cart(shop):
    shop.checkout()
    shop.say("What do I have?", VIEW)


#: Every way the question can come to be open, each with and without an address on file.
OPEN_QUESTIONS = [_checkout, _asked_in_the_chat, _asked_again_below_the_cart]
NOES = {"en": "No, not yet.", "pt-BR": "Não, ainda não.", "es": "No, todavía no."}


def _open_question(shop, ask=_checkout, address=ADDRESS):
    if address:
        shop.save_address(address)
    shop.click(MOUSE)
    ask(shop)
    assert shop.summary["messageId"] == shop.rows[-1]["msgId"]


@pytest.mark.parametrize("language", LANGUAGES)
@pytest.mark.parametrize("address", [ADDRESS, None], ids=["address", "no address"])
@pytest.mark.parametrize("ask", OPEN_QUESTIONS)
def test_a_clear_no_holds_the_order_and_shows_the_cart_without_the_question(
        catalogue, checks, monkeypatch, ask, address, language):
    shop = Shop(catalogue, checks, language)
    _open_question(shop, ask, address)
    with monkeypatch.context() as patched:
        _no_order_is_tried(shop, patched)
        text = shop.say(NOES[language], ORDER, "Done.")
    assert text == shop_replies.cart_block(shop.services.get_cart(shop.ctx), language)
    told = json.loads(shop.told(1))
    assert told["held"] and "said no" in told["reason"] and "No order was placed" in told["reason"]
    assert (shop.cart, shop.orders) == ({MOUSE: 1}, [])
    [reply] = shop.record.of("reply")[-1:]
    assert (reply["question"], reply["alone"]) == (None, "acted")
    assert not reply["orderQuestionOpen"] and not reply["addressQuestionOpen"]
    assert shop.rows[-1]["agentText"] == ""
    # the question is closed: whatever comes next orders nothing by itself
    shop.say("Can I return it?", ORDER)
    assert shop.orders == []


def test_the_reason_a_no_is_recorded_with(shop):
    """`facts_blocks.owed` and `dry_run.REASONS` in `salesperson/scripts/` know it by this text."""
    _open_question(shop)
    state = shop.policy.start(
        shop.ctx, {"threadId": shop.thread}, [*shop.rows, {"role": "user", "text": "No.",
                                                           "msgId": "m"}], window_cut=False)
    assert shop.policy.before_call(state, ToolCall("c1", "place_order", {})).code == (
        "the visitor said no")


@pytest.mark.parametrize("steps", [
    [ORDER], [ORDER, ORDER], [VIEW, ORDER], [ORDER, VIEW], [[("get_profile", {})], ORDER],
    [ORDER, VIEW, ORDER]], ids=["once", "twice", "after a look", "before a look",
                                "after a look at the address", "around a look"])
def test_a_no_is_not_asked_again_whatever_else_is_called(shop, steps):
    _open_question(shop)
    text = shop.say("No.", *steps, "All right.")
    assert text.startswith(CART_MOUSE) and "Shall I place" not in text
    assert shop.orders == []


PROFILE = [("get_profile", {})]
#: A no with something else in it is no answer to the question for the order.
NO_AND_MORE = {"en": "No, what do I have in it?", "pt-BR": "Não, o que tem nele?",
               "es": "No, ¿qué tiene?"}


def _order_question(shop):
    return shop_replies.order_question(shop.address, shop.language)


@pytest.mark.parametrize("language", LANGUAGES)
@pytest.mark.parametrize("address", [ADDRESS, None], ids=["address", "no address"])
@pytest.mark.parametrize("look", [VIEW, PROFILE], ids=["cart", "address"])
def test_after_a_no_a_look_alone_does_not_bring_the_question_back(
        catalogue, checks, look, address, language):
    shop = Shop(catalogue, checks, language)
    _open_question(shop, address=address)
    shown = (shop_replies.cart_block(shop.services.get_cart(shop.ctx), language) if look is VIEW
             else shop_replies.address_block(address, language))
    assert shop.say(NOES[language], look, "Done.") == shown
    [reply] = shop.record.of("reply")
    assert (reply["question"], reply["alone"]) == (None, "looked")
    assert not reply["orderQuestionOpen"] and not reply["addressQuestionOpen"]
    # the question is closed: the next wish to order is asked about
    assert shop.say("OK, order it", ORDER).endswith(_order_question(shop))
    assert shop.orders == []


@pytest.mark.parametrize("language", LANGUAGES)
@pytest.mark.parametrize("address", [ADDRESS, None], ids=["address", "no address"])
@pytest.mark.parametrize("look", [VIEW, PROFILE], ids=["cart", "address"])
def test_a_look_brings_back_the_question_that_the_message_does_not_refuse(
        catalogue, checks, look, address, language):
    shop = Shop(catalogue, checks, language)
    _open_question(shop, address=address)
    assert shop.say(NO_AND_MORE[language], look, "Done.").endswith(_order_question(shop))


@pytest.mark.parametrize("language", LANGUAGES)
@pytest.mark.parametrize("steps", [[save("1 New Road")], [VIEW, save("1 New Road")]],
                         ids=["saved", "looked and saved"])
def test_an_address_saved_beside_a_no_is_followed_by_the_question(
        catalogue, checks, steps, language):
    shop = Shop(catalogue, checks, language)
    _open_question(shop)
    assert shop.say(NOES[language], *steps, "Done.").endswith(_order_question(shop))
    assert shop.address == "1 New Road"


def test_an_address_saved_beside_a_no_that_held_the_order_brings_no_question(shop):
    _open_question(shop)
    assert "Shall I place" not in shop.say("No.", save("1 New Road"), ORDER)
    assert shop.orders == []


def test_a_no_after_the_agent_said_something(shop):
    _open_question(shop)
    assert shop.turn("No.", "All right.", ORDER) == ["All right.", CART_MOUSE]
    assert shop.orders == []


def test_a_no_when_the_model_fails_after_it(shop):
    _open_question(shop)
    with pytest.raises(RuntimeError, match="model down"):
        shop.turn("No.", ORDER, RuntimeError("model down"))
    assert shop.posted == [CART_MOUSE]


def test_a_no_after_the_cart_changed_asks_for_nothing_either(shop):
    _open_question(shop)
    shop.click(MOUSE)
    assert "Shall I place" not in shop.say("No.", ORDER)
    assert shop.orders == []


def test_after_a_no_the_next_yes_is_shown_the_cart_and_the_one_after_orders(shop):
    _open_question(shop)
    shop.say("No, not yet.", ORDER)
    assert shop.say("OK, place it now", ORDER) == f"{CART_MOUSE}\n\n{ASK_ORDER}"
    assert shop.say("Yes.", ORDER) == RECEIPT_MOUSE
    assert shop.orders == [{MOUSE: 1}]


def test_after_a_no_a_new_checkout_orders_with_a_yes(shop):
    _open_question(shop)
    shop.say("No, not yet.", ORDER)
    shop.checkout()
    assert shop.say("Yes.", ORDER) == RECEIPT_MOUSE


def test_after_a_no_to_the_question_for_the_address_it_orders_after_a_new_checkout(shop):
    _open_question(shop, address=None)
    shop.say("No.", ORDER)
    shop.checkout()
    assert shop.say(f"{ADDRESS}", save(ADDRESS), ORDER) == RECEIPT_MOUSE


@pytest.mark.parametrize("message", [
    "Yes, please do.", "No problem, go ahead", "No, that's all, place the order",
    "Não, só isso, pode finalizar", "¿Por qué no? Adelante", "Ya no quiero nada más, adelante",
    "Não, finalize o pedido",
    # no agreement, and no clear no either: the agent alone tells, and it must not order here
    "Take one of them out."])
def test_every_other_message_leaves_the_order_to_the_agent(shop, message):
    _open_question(shop)
    assert shop.say(message, ORDER) == RECEIPT_MOUSE


def test_a_no_to_another_question_is_no_answer_about_the_order(shop):
    """As before: the shop shows the cart and asks."""
    shop.save_address()
    shop.click(MOUSE)
    assert shop.say("one more of these", add(MOUSE)).endswith(ASK_AGAIN)
    assert shop.say("No.", ORDER) == f"{CART_MOUSE}\n\n{ASK_ORDER}"


def test_a_no_after_another_message_of_the_agent_is_no_answer_about_the_order(shop):
    _open_question(shop)
    shop.say("Can I return it?", "Yes, within 7 days.")
    assert shop.say("No.", ORDER) == f"{CART_MOUSE}\n\n{ASK_ORDER}"


def test_a_no_with_an_emptied_cart_is_told_of_the_empty_cart(shop):
    _open_question(shop)
    shop.click(MOUSE, None, "remove")
    assert shop.say("No.", ORDER) == "Your cart is empty."


def test_what_is_left_in_the_cart_is_shown_after_the_receipt(shop, monkeypatch):
    """Something added at the very moment of the order stays in the cart."""
    shop.save_address()
    shop.click(MOUSE)
    shop.checkout()
    place = shop.services.place_order
    monkeypatch.setattr(shop.services, "place_order", lambda ctx, **kwargs: (
        shop.click(SSD) or place(ctx, **kwargs)))
    text = shop.say("yes", ORDER, "Thanks!")
    assert [b.splitlines()[0] for b in text.split("\n\n")] == ["Order placed:", "Your cart:"]


def test_an_addition_after_the_order(shop):
    shop.save_address()
    shop.click(MOUSE)
    shop.checkout()
    text = shop.say("yes, and then add the SSD", ORDER, add(SSD), "Both done.")
    assert [b.splitlines()[0] for b in text.split("\n\n")] == [
        "Order placed:", "Added 1 × Portable SSD 1TB", "Your cart:"]


@pytest.mark.parametrize("own", [
    "Shall I place the order?", "Do you want me to go ahead and place the order now?",
    "Would you like to confirm the order?", "It is quiet. **Shall I complete your order?**",
    f"Shall I place the order and send it to {ADDRESS}?", ASK_ORDER, "Where should I send it?"])
def test_the_agents_own_question_never_stands_beside_the_shops(shop, own):
    shop.save_address()
    shop.click(MOUSE)
    text = shop.say("I want to order. Is it quiet?", ORDER, own)
    assert text == f"{CART_MOUSE}\n\n{ASK_ORDER}"
    assert shop.summary["messageId"] == shop.rows[-1]["msgId"]


@pytest.mark.parametrize(("language", "own"), [
    ("en", f"This one goes to 5 Oak Ave, Boston, not {ADDRESS}. "
           "Shall I place the order and send it to this address?"),
    ("pt-BR", f"Este vai para 5 Oak Ave, Boston, e não para {ADDRESS}. "
              "Posso finalizar o pedido para este endereço?"),
    ("es", f"Este va a 5 Oak Ave, Boston, y no a {ADDRESS}. "
           "¿Confirmo el pedido a esta dirección?"),
    # the shop's own line, copied by the agent and then taken back
    ("en", f"Delivery address: {ADDRESS}\nThat is the old one. Shall I place this order?"),
    ("en", f"Delivery address: {ADDRESS}\nThat is the old one.\nShall I place this order?")])
def test_an_address_the_agent_speaks_against_is_still_shown_as_the_one_ordered_to(
    catalogue, checks, language, own,
):
    """V-19: the agent claims a change that it did not save, and a yes orders to the saved one."""
    shop = Shop(catalogue, checks, language)
    shop.save_address()
    shop.click(MOUSE)
    line = shop_replies.TEXTS[language]["address"].format(address=ADDRESS)
    text = shop.say("x", ORDER, own)
    assert "5 Oak Ave" not in text and "old one" not in text and text.count(line) == 1
    assert shop.summary["address"] == ADDRESS
    assert line in shop.say("x", ORDER, "Ok.")
    assert shop.orders == [{MOUSE: 1}]


@pytest.mark.parametrize(("language", "own"), [
    ("en", "Anything else before I place the order?"), ("en", "Would you like to order a hub too?"),
    ("en", "I will place the order."), ("pt-BR", "Quer mais alguma coisa antes do pedido?"),
    ("es", "¿Quieres algo más?"),
    # a yes to these is not a yes to the order (V-1)
    ("en", "Would you like to go ahead and pick a mouse pad?"),
    ("en", "Shall I go ahead and save that address for next time?"),
    ("en", "I can save that address for next time. Shall I go ahead?"),
    ("en", "Do you want to proceed with a keyboard?"),
    ("en", "Should the courier place it at the door?"),
    ("en", "Did the courier confirm the order?"),
    ("en", "Should I complete the order with a mouse pad?"),
    ("en", "Shall I place the order? Do you like the color?"),
    ("en", "Shall I place the order? It is also good for games."),
    ("pt-BR", "Posso seguir com um teclado?"),
    ("pt-BR", "Posso prosseguir e guardar o endereço para a próxima vez?"),
    ("pt-BR", "O entregador confirmou o pedido?"),
    ("pt-BR", "Posso finalizar o pedido com um teclado?"),
    ("pt-BR", "Posso fazer o pedido? Gostou da cor?"),
    ("es", "¿Procedo a guardar la dirección para la próxima vez?"),
    ("es", "¿Sigo adelante con un teclado?"),
    ("es", "¿El mensajero confirmó el pedido?"),
    ("es", "¿Completo el pedido con un teclado?"),
    ("es", "¿Hago el pedido? ¿Te gusta el color?")])
def test_other_words_do_not_replace_the_question(catalogue, checks, language, own):
    shop = Shop(catalogue, checks, language)
    shop.save_address()
    shop.click(MOUSE)
    text = shop.say("x", ORDER, own)
    cart = shop.services.get_cart(shop.ctx)
    assert text.endswith(shop_replies.checkout_reply(cart, ADDRESS, language).agent_text)


def test_an_address_for_a_cart_that_changed_meanwhile_is_shown_and_asked(shop):
    shop.click(MOUSE)
    shop.checkout()                                     # asks for the address
    shop.click(SSD)
    text = shop.say(f"Send it to {ADDRESS}", save(ADDRESS), ORDER, "Sure.")
    assert text.endswith(ASK_ORDER) and "Portable SSD 1TB" in text
    assert shop.orders == []


def test_the_summary_is_the_cart_of_the_message_although_a_click_came_between(shop, monkeypatch):
    shop.save_address()
    shop.click(MOUSE)
    post = shop.services.post_agent_answer

    def then_click(*args, **kwargs):
        posted = post(*args, **kwargs)
        shop.click(MOUSE, 2)
        return posted
    with monkeypatch.context() as patch:
        patch.setattr(shop.services, "post_agent_answer", then_click)
        assert shop.say("I want to order", ORDER, "Sure.").startswith(CART_MOUSE)
    assert [line["quantity"] for line in shop.summary["lines"]] == [1]
    assert shop.say("yes", ORDER, "Sure.").endswith(ASK_ORDER)
    assert shop.orders == []


def test_a_yes_to_the_question_about_more_orders_nothing(shop):
    shop.save_address()
    shop.click(MOUSE)
    shop.say("one more of those", add(MOUSE), "Ok.")
    assert shop.summary is None
    assert shop.say("yes", ORDER, "Ok.").endswith(ASK_ORDER)
    assert shop.orders == []


# ── the agent asks for the order itself: nothing is opened (plan §3.2, §3.6 d2) ──

RECORDED = json.loads((Path(__file__).parent / "data" / "shop-turns"
                       / "asked-without-place-order.json").read_text("utf-8"))["conversations"]
OWN_ASK = {"en": "Shall I place the order?", "pt-BR": "Quer que eu faça o pedido?",
           "es": "¿Quiere que haga el pedido?"}


@pytest.mark.parametrize("talk", RECORDED, ids=lambda talk: talk["language"])
def test_the_recorded_conversations_order_after_the_shops_own_question(catalogue, checks, talk):
    """The agent of the paid trials asked by itself and the visitor agreed. The shop shows cart
    and address and asks; the next yes orders."""
    shop = Shop(catalogue, checks, talk["language"])
    for turn in talk["turns"]:
        text = shop.say(turn["visitor"], *([tuple(call) for call in step] or Plain("")
                                           for step in turn["steps"]))
        assert shop.orders == []
    asks = shop_replies.TEXTS[talk["language"]]["ask_order"]
    assert text.endswith(asks) and shop.cart
    cart = shop.cart
    shop.say("sim / sí", ORDER)
    assert shop.orders == [cart] and shop.cart == {}


@pytest.mark.parametrize("language", LANGUAGES)
def test_a_yes_after_an_addition_and_the_agents_question_is_asked_about(
    catalogue, checks, language,
):
    """The agent's question is not shown, so the visitor agreed to no order."""
    shop, own = Shop(catalogue, checks, language), OWN_ASK[language]
    text = shop.say("x", save(ADDRESS), add(MOUSE, 2), own)
    cart = shop_replies.cart_block(shop.services.get_cart(shop.ctx), language)
    assert text.split("\n\n")[1:] == [cart, shop_replies.address_block(ADDRESS, language)]
    assert shop.summary is None
    assert shop.say("x", ORDER, "Ok.").endswith(shop_replies.TEXTS[language]["ask_order"])
    assert shop.orders == []
    shop.say("x", ORDER, "Ok.")
    assert shop.orders == [{MOUSE: 2}]


def test_the_agents_question_without_an_address_opens_nothing(shop):
    text = shop.say("I'll take it", add(MOUSE), OWN_ASK["en"])
    assert text == f"Added 1 × Wireless Mouse Pro\n\n{CART_MOUSE}" and shop.summary is None
    assert shop.say(f"yes, to {ADDRESS}", save(ADDRESS), ORDER, "Ok.").endswith(ASK_ORDER)
    assert shop.orders == []


NO_PLAIN_QUESTION = [
    ("en", "Would you like to see more products, or\nshall I place the order?"),
    ("en", "Would you like to see more products, or\n\nshall I place the order?"),
    ("en", "What would you like to do:\n1. See more products\n2. Place the order?"),
    ("en", "What would you like to do:\n1. See more products.\n2. Shall I place the order?"),
    ("en", "Options:\na. More products.\nb. Shall I place the order?"),
    ("en", "Option one: more products. Option two. Shall I place the order?"),
    ("en", "i. More products.\nii. Shall I place the order?"),
    ("en", "Option 1. More products. Option 2. Shall I place the order?"),
    ("en", "- More products\n- Shall I place the order?"),
    ("en", "* More products.\nShall I place the order?"),
    ("en", "1) More products.\nShall I place the order?"),
    ("en", "Would you like to see mouse pads... or... shall I place the order?"),
    ("en", "Would you like to see mouse pads… or… Shall I place the order?"),
    ("en", "There are mouse pads, hubs, etc. Shall I place the order?"),
    ("en", "Do you want to change the address before I\nconfirm the order?"),
    ("en", "No, place the order?"), ("en", "Later, shall I place the order?"),
    ("en", "I can show you pads. Or, shall I place the order?"),
    ("en", "I can show you pads. Shall I place the order?"),
    ("en", "I’ll show you some pads. Shall I place the order?"),
    ("en", "I will add a pad too. Shall I place the order?"),
    ("en", "Maybe a pad first. Shall I place the order?"),
    ("en", "More products or.\nShall I place the order?"),
    ("en", "There are pads… and hubs. Shall I place the order?"),
    ("en", "See more products.\nPlace the order?"),
    ("en", "More products\nIt is quiet.\nShall I place the order?"),
    ("en", "Or you see more products. Shall I place the order?"),
    ("en", "Let me know if you need a pad. Shall I place the order?"),
    ("en", "Would you like more products. Shall I place the order?"),
    ("en", "Your earlier order was sent. Do you want to confirm that order?"),
    ("en", "More products; shall I place the order?"),
    ("en", "More products: shall I place the order?"),
    ("en", "More products - shall I place the order?"),
    ("en", "More products — shall I place the order?"),
    ("en", "More products (shall I place the order?"),
    ("en", "More products (or not). (Shall I place the order?)"),
    ("en", "More products / shall I place the order?"),
    ("en", "More products?! Shall I place the order?"),
    ("en", "\"Shall I place the order?\""), ("en", "If you are done, shall I place the order?"),
    ("en", "Shall I place the order? 1. Yes. 2. More products."),
    ("pt-BR", "Quer ver mais produtos ou\nposso finalizar o pedido?"),
    ("pt-BR", "O que você prefere:\n1. Ver mais produtos\n2. Finalizar o pedido?"),
    ("pt-BR", "Quando terminar… posso finalizar o pedido?"),
    ("pt-BR", "Quer mudar o endereço antes que eu\nfinalize o pedido?"),
    ("pt-BR", "Posso mostrar mais produtos. Posso finalizar o pedido?"),
    ("pt-BR", "Se quiser, mostro mais produtos. Posso finalizar o pedido?"),
    ("pt-BR", "Adiciono também um hub. Posso finalizar o pedido?"),
    ("pt-BR", "Ou você vê mais produtos. Posso finalizar o pedido?"),
    ("pt-BR", "O outro pedido foi enviado. Quer confirmar esse pedido?"),
    ("pt-BR", "Ver mais; posso finalizar o pedido?"), ("pt-BR", "Depois, posso fazer o pedido?"),
    ("es", "¿Quieres ver más productos o\nconfirmo el pedido?"),
    ("es", "¿Quieres ver más productos o\n¿confirmo el pedido?"),
    ("es", "¿Quieres ver más productos o ¿confirmo el pedido?"),
    ("es", "¿Qué prefieres:\n1. Ver más productos\n2. Confirmar el pedido?"),
    ("es", "Cuando termines… ¿confirmo el pedido?"),
    ("es", "¿Quieres cambiar la dirección. ¿Confirmo el pedido?"),
    ("es", "¿Vemos más productos. ¿Confirmo el pedido?"),
    ("es", "Puedo mostrarte más productos. ¿Confirmo el pedido?"),
    ("es", "Si quieres, te muestro más. ¿Confirmo el pedido?"),
    ("es", "Agrego también un hub. ¿Confirmo el pedido?"),
    ("es", "O ves más productos. ¿Confirmo el pedido?"),
    ("es", "El otro pedido ya se envió. ¿Quieres confirmar ese pedido?"),
    ("es", "Ver más; ¿confirmo el pedido?"), ("es", "Luego, ¿confirmo el pedido?")]


@pytest.mark.parametrize(("language", "own"), [
    *NO_PLAIN_QUESTION, *((language, own) for language, own in OWN_ASK.items())])
def test_no_question_of_the_agent_opens_the_order(catalogue, checks, language, own):
    """V-1, V-17. Whatever it asked, plainly or not, the order it asked for is not in its words,
    and a yes only brings the shop's question."""
    shop = Shop(catalogue, checks, language)
    shop.save_address()
    shop.click(MOUSE)
    line = shop_replies.address_block(ADDRESS, language)        # it says "for your next order"
    text = shop.say("x", own).replace(line, "")
    assert not [word for word in ("order", "pedido", "compra") if word in text.casefold()], text
    assert shop.summary is None
    assert shop.say("x", ORDER, "Ok.").endswith(shop_replies.TEXTS[language]["ask_order"])
    assert shop.orders == []


@pytest.mark.parametrize(("language", "own"), [
    ("en", "Would you like to see more products, or\nshall I place the order?"),
    ("en", "What would you like to do:\n1. See more products\n2. Place the order?"),
    ("pt-BR", "Quer ver mais produtos ou\nposso finalizar o pedido?"),
    ("pt-BR", "Quando terminar… posso finalizar o pedido?"),
    ("es", "¿Quieres ver más productos o\nconfirmo el pedido?"),
    ("es", "Cuando termines… ¿confirmo el pedido?")])
def test_a_yes_to_an_either_or_question_over_lines_orders_nothing(
    catalogue, checks, language, own,
):
    shop = Shop(catalogue, checks, language)
    shop.save_address()
    shop.say("x", add(MOUSE), own)
    assert shop.say("x", ORDER, "Ok.").endswith(shop_replies.TEXTS[language]["ask_order"])
    assert shop.orders == []


@pytest.mark.parametrize(("language", "own", "left"), [
    ("en", "It is quiet. Shall I place the order?", "It is quiet."),
    ("pt-BR", "É silencioso. Quer que eu finalize o pedido agora?", "É silencioso."),
    ("es", "Es silencioso. ¿Desea que confirme el pedido?", "Es silencioso.")])
def test_an_answer_above_the_agents_question_stays(catalogue, checks, language, own, left):
    shop = Shop(catalogue, checks, language)
    shop.save_address()
    shop.click(MOUSE)
    assert shop.say("x", own) == left and shop.summary is None


@pytest.mark.parametrize("change", ["click", "price", "address"])
def test_what_changed_after_the_agents_question_is_shown_and_asked(shop, change):
    shop.save_address()
    shop.say("one mouse", add(MOUSE), OWN_ASK["en"])
    if change == "click":
        shop.click(MOUSE)
    elif change == "price":
        graph.set_price(shop.conn, MOUSE, 31.5)
    else:
        shop.save_address("1 Old Road")
    assert shop.say("yes", ORDER, "Ok.").endswith("Shall I place this order?")
    assert shop.orders == []


def test_the_agents_question_with_an_empty_cart_opens_nothing(shop):
    assert shop.say("hello", OWN_ASK["en"]) == "Your cart is empty."
    assert shop.summary is None


def test_the_agents_question_beside_an_order_opens_nothing(shop):
    """The visitor has just ordered: what is left in the cart was not asked for."""
    shop.save_address()
    shop.click(MOUSE)
    shop.checkout()
    shop.say("yes", ORDER, add(SSD), OWN_ASK["en"])
    assert shop.orders == [{MOUSE: 1}] and shop.summary is None
    assert shop.say("yes", ORDER, "Ok.").endswith(ASK_ORDER)
    assert shop.orders == [{MOUSE: 1}]


def test_after_a_lost_order_answer_nothing_is_said_or_asked(shop):
    shop.save_address()
    shop.click(MOUSE)
    shop.checkout()
    state = shop.policy.start(shop.ctx, {"threadId": shop.thread, "language": "en"},
                              shop.rows, window_cut=False)
    state.order_unknown = True
    assert shop.policy.compose(state, {"text": OWN_ASK["en"]}, can_retry=False) is None
    assert shop.policy.finish(state, failed=True) is None


def test_a_held_addition_is_asked_about_and_not_the_order(shop):
    """The shop's question comes last, so the yes is about the addition."""
    shop.save_address()
    shop.click(MOUSE)
    text = shop.say("hm", add(MOUSE), OWN_ASK["en"])
    assert text.endswith("You already have 1 × Wireless Mouse Pro. Add 1 more?")
    assert shop.summary is None


def test_the_agent_that_asked_itself_cannot_order_in_the_same_turn(shop):
    shop.save_address()
    text = shop.say("one mouse", add(MOUSE), OWN_ASK["en"], ORDER)
    assert text.endswith(ASK_ORDER) and shop.orders == []


def test_a_summary_that_cannot_be_stored_orders_nothing_later(shop, monkeypatch, caplog):
    shop.save_address()
    shop.click(MOUSE)
    shop.checkout()
    shop.click(SSD)
    with monkeypatch.context() as patch:
        patch.setattr(shop.services, "save_shown_summary",
                      graph_raises(RedisConnectionError("gone")))
        assert shop.say("yes", ORDER, "Sure.").endswith(ASK_ORDER)
    assert "summary" in caplog.text
    assert shop.say("yes", ORDER, "Sure.").endswith(ASK_ORDER)     # shown again, not ordered
    assert shop.orders == []


def graph_raises(error):
    def step(*_args, **_kwargs):
        raise error
    return step


# ── (b) an item already in the cart ──────────────────────────────────────────


def test_the_k085_case_is_held(shop):
    """The agent adds the mouse of the turn before again, beside what was asked for."""
    shop.say("Add 1 Wireless Mouse Pro to my cart.", add(MOUSE), "Done.")
    text = shop.say("Also add 1 Portable SSD 1TB.", [*add(MOUSE), *add(SSD)], "Done.")
    assert shop.cart == {MOUSE: 1, SSD: 1}
    assert "Added 1 × Portable SSD 1TB" in text and "already have" not in text
    assert "Do not add it" in shop.model.requests[1][-3]["content"]


def test_a_held_addition_alone_ends_with_the_shops_question(shop):
    shop.click(MOUSE)
    assert shop.say("one more of those please", add(MOUSE), "Sure.") == (
        f"Wireless Mouse Pro: $29.99\n\n{ASK_AGAIN}")
    assert shop.cart == {MOUSE: 1}


@pytest.mark.parametrize("steps", [(add(MOUSE), ORDER), (ORDER, add(MOUSE))])
def test_the_question_about_the_order_comes_before_the_one_about_more(shop, steps):
    shop.save_address()
    shop.click(MOUSE)
    text = shop.say("order those", *steps, "Sure.")
    assert text.endswith(ASK_ORDER) and "already have" not in text


@pytest.mark.parametrize(("language", "question"), [
    ("en", "You already have 1 × Wireless Mouse Pro. Add 2 more?"),
    ("pt-BR", "Você já tem 1 × Wireless Mouse Pro. Adiciono mais 2?"),
    ("es", "Ya tienes 1 × Wireless Mouse Pro. ¿Agrego 2 más?")])
def test_a_yes_to_the_shops_question_adds_it(catalogue, checks, language, question):
    shop = Shop(catalogue, checks, language)
    shop.click(MOUSE)
    assert shop.say("x", add(MOUSE, 2), "Ok.").endswith(f"\n\n{question}")
    shop.say("si", add(MOUSE, 2), "Ok.")
    assert shop.cart == {MOUSE: 3}


def test_one_yes_allows_one_addition(shop):
    shop.click(MOUSE)
    shop.say("one more of those", add(MOUSE), "Ok.")
    shop.say("yes", add(MOUSE), [("add_to_cart", {"productId": MOUSE, "quantity": 2})], "Ok.")
    assert shop.cart == {MOUSE: 2}


def test_a_yes_to_a_question_about_another_product_adds_nothing(shop):
    shop.click(MOUSE)
    shop.click(SSD)
    shop.say("one more of those", add(MOUSE), "Ok.")
    shop.say("yes", add(SSD), "Ok.")
    assert shop.cart == {MOUSE: 1, SSD: 1}


def test_a_yes_after_another_message_of_the_agent_adds_nothing(shop):
    shop.click(MOUSE)
    shop.say("one more of those", add(MOUSE), "Ok.")
    shop.say("how long is the warranty?", "Two years.")
    shop.say("yes", add(MOUSE), "Ok.")
    assert shop.cart == {MOUSE: 1}


@pytest.mark.parametrize(("message", "added"), [
    ("Add 1 more Wireless Mouse Pro", True),
    ("another MOUSE please", True),
    ("Add the Gaming Mouse Pad XL", False),            # the word belongs to another full name
    ("Add the gaming mouse pad xl and a mouse", True),
    ("the gaming pad for my mouse", True),             # the gap the plan accepts
    ("mousepads", False),                              # a whole word, not a part of one
    ("otro ratón", False),
])
def test_the_visitors_message_names_it(shop, message, added):
    shop.click(MOUSE)
    shop.say(message, add(MOUSE), "Ok.")
    assert shop.cart == {MOUSE: 2 if added else 1}


@pytest.mark.parametrize("message", [
    "Adiciona o teclado pro meu carrinho", "Quero o SSD pro meu pai"])
def test_the_portuguese_pro_names_no_product(shop, message):
    """"pro" means "para o" (V-6)."""
    shop.click(MOUSE)
    shop.say(message, add(MOUSE), "Ok.")
    assert shop.cart == {MOUSE: 1}


def test_short_words_and_numbers_do_not_name_a_product(shop):
    shop.click(HUB)                                     # USB-C Hub 7-in-1
    shop.say("C 7 in 1 please", add(HUB), "Ok.")
    assert shop.cart == {HUB: 1}
    shop.say("the usb one", add(HUB), "Ok.")
    assert shop.cart == {HUB: 2}


def test_a_product_taken_out_in_this_turn_can_be_put_back(shop):
    """An agent that sets a quantity by removing the line and adding it again must not lose it."""
    shop.click(MOUSE, 3)
    shop.say("make it two", remove(MOUSE), [("add_to_cart", {"productId": MOUSE, "quantity": 2})],
             "Two it is.")
    assert shop.cart == {MOUSE: 2}


@pytest.mark.parametrize("quantity", [0, -2, 1.5, "two", True])
def test_a_quantity_that_is_none_is_held(shop, quantity):
    shop.click(MOUSE, 2)
    shop.turn("x mouse", [("lookup_product_fact", {"name": NAMES[MOUSE]}),
                          ("add_to_cart", {"productId": MOUSE, "quantity": quantity}),
                          ("remove_from_cart", {"productId": MOUSE, "quantity": quantity})], "Ok.")
    assert shop.cart == {MOUSE: 2}


# ── (d) the checks on the agent's own words ──────────────────────────────────

BAD_NAME = "The Wireless mouse pro is quiet."
FALLBACK = "I could not answer that. Could you ask it another way?"


def test_a_fault_is_written_again_once(shop):
    text = shop.say("How is it?", lookup(MOUSE), f"{BAD_NAME} It lasts 70 days.",
                    "It is quiet. It lasts 70 days.")
    assert text == "Wireless Mouse Pro: $29.99\n\nIt is quiet. It lasts 70 days."
    note = shop.told(2)
    assert BAD_NAME in note and "Wireless mouse pro" in note and "70 days" not in note


def test_a_fault_in_a_plain_answer_is_written_again(shop):
    assert shop.say("How is it?", Plain(BAD_NAME), Plain("It is quiet.")) == "It is quiet."


def test_a_second_fault_is_cut_out(shop):
    text = shop.say("How is it?", lookup(MOUSE), BAD_NAME, f"Sure. {BAD_NAME} It lasts 70 days.")
    assert text.endswith("\n\nSure. It lasts 70 days.") and len(shop.model.requests) == 4


def test_a_fault_with_no_answer_left_is_cut_out(shop):
    assert shop.say("How is it?", f"{BAD_NAME} It lasts 70 days.", max_iterations=1) == (
        "It lasts 70 days.")


def test_no_rewrite_is_asked_for_when_none_can_come(shop):
    state = shop.policy.start(shop.ctx, {"threadId": shop.thread}, [], window_cut=False)
    assert shop.policy.compose(state, {"text": BAD_NAME}, can_retry=False).text == FALLBACK


@pytest.mark.parametrize("facts", [False, True])
def test_when_nothing_is_left(shop, facts):
    steps = [lookup(MOUSE)] if facts else []
    text = shop.say("How is it?", *steps, BAD_NAME, BAD_NAME)
    assert text == ("Wireless Mouse Pro: $29.99" if facts else FALLBACK)
    assert shop.rows[-1].get("agentText") == ("" if facts else None)


@pytest.mark.parametrize(("language", "text"), [
    ("en", FALLBACK), ("pt-BR", "Não consegui responder a isso. Pode perguntar de outro jeito?"),
    ("es", "No pude responder a eso. ¿Podrías preguntarlo de otra forma?")])
def test_an_agent_that_says_nothing_at_all(catalogue, checks, language, text):
    assert Shop(catalogue, checks, language).say("x", Plain("")) == text


WRONG_COUNT = "Tu carrito tiene 3 artículos en total, de 2 productos distintos."
RIGHT_COUNT = "Tu carrito tiene 4 artículos en total, de 3 productos distintos."


@pytest.fixture()
def shop_with_four(catalogue, checks):
    """The recorded cart: four items of three products."""
    shop = Shop(catalogue, checks, "es")
    for product_id, quantity in (("smart-home-hub", 2), ("bluetooth-speaker-mini", 1),
                                 ("webcam-hd-1080p", 1)):
        shop.click(product_id, quantity)
    return shop


@pytest.mark.parametrize("own", [WRONG_COUNT, RIGHT_COUNT, "El envío es gratis.",
                                 f"¡Listo! {RIGHT_COUNT} El envío es gratis."])
def test_counts_and_remarks_on_shipping_give_way_to_the_shops_cart(shop_with_four, own):
    """Right or wrong: nobody asks the agent to write them again."""
    text = shop_with_four.say("¿Cuántos artículos tengo?", own)
    assert text.startswith("Tu carrito:") and "2 × Smart Home Hub" in text
    assert text.endswith("Total: $289.96") and len(shop_with_four.model.requests) == 2
    assert [(c["leftOut"], c["faults"]) for c in shop_with_four.record.of("check")] == [(own, [])]


FREE = "Your order ships free."
@pytest.mark.parametrize("language", LANGUAGES)
def test_a_copy_of_the_shops_products_asks_for_no_rewrite(catalogue, checks, language):
    """None of it is the agent's to be judged."""
    shop = Shop(catalogue, checks, language)
    for steps, copied in (
            ([("filter_products", {"maxPrice": 30})], UNDER_30_LIST),
            (lookup(HUB), "USB-C Hub 7-in-1: $39.99")):
        assert shop.say("?", steps, f"{copied}\n\nOk.") == f"{copied}\n\nOk."
        assert shop.record.of("check")[-1]["faults"] == []


def test_a_heading_goes_with_its_list_also_right_above_other_words(shop):
    text = shop.say("quiet?", lookup(MOUSE),
                    "We have:\n- Wireless Mouse Pro: $29.99\nIt is quiet.")
    assert text == "Wireless Mouse Pro: $29.99\n\nIt is quiet."


COSTS = {"en": "It costs $5.", "pt-BR": "Custa $5.", "es": "Cuesta $5."}


@pytest.mark.parametrize(("language", "own"), [
    ("en", "Yes! {}"), ("en", "Yes, of course. {}"), ("en", "Sure!\n\n{}"),
    ("en", "{} That's because it is on sale."), ("en", "Yes! {} That means you save money."),
    ("en", "{} That's because it is on sale. That's why many choose it."),
    ("pt-BR", "Sim! {}"), ("pt-BR", "Claro! {} Isso porque está em oferta."),
    ("es", "¡Sí, claro! {}"), ("es", "**Sí.** {} Eso es porque está en oferta."),
])
def test_what_only_leans_on_a_cut_statement_goes_with_it(catalogue, checks, language, own):
    shop = Shop(catalogue, checks, language)
    own = own.format(COSTS[language])
    assert shop.say("?", lookup(MOUSE), own, own) == "Wireless Mouse Pro: $29.99"
    removed = shop.record.of("check")[-1]["removedSentences"]
    assert " ".join(removed) == " ".join(own.split())       # the record names them all


@pytest.mark.parametrize(("own", "left"), [
    (f"Yes, it is in stock. {COSTS['en']}", "Yes, it is in stock."),
    (f"Yes! It is quiet. {COSTS['en']}", "Yes! It is quiet."),
    (f"Done! {COSTS['en']} It is quiet.", "Done! It is quiet."),
    (f"{COSTS['en']} Because of its size it fits in a bag.",
     "Because of its size it fits in a bag."),
    (f"{COSTS['en']} It is quiet. That's because of its switches.",
     "It is quiet. That's because of its switches."),
    (f"Yes! {BAD_NAME}", "Yes!"),               # what it says is right, only the name is not
    ("Yes! It is quiet. That's because of its switches.",
     "Yes! It is quiet. That's because of its switches."),
])
def test_what_says_something_of_its_own_stays(shop, own, left):
    assert shop.say("?", lookup(MOUSE), own, own).split("\n\n")[1:] == [left]


#: Short answers to "is it …?", "do I have …?", "how much more …?" and "how many …?".
SHORT_ANSWERS = [(language, answer) for language, answers in {
    "en": ["Yes, it is!", "It is.", "It does!", "You bet!", "No problem!", "Yes! It is!",
           "No, it isn't.", "No, it isn’t.", "It is not.", "Not yet!", "Not at all.",
           "Yes, you do!", "You do!", "You have!", "Nothing!", "Nothing at all.", "None.",
           "Nothing more!", "Zero!", "None at all."],
    "pt-BR": ["É sim!", "Sim, é!", "É!", "Está sim!", "Não é.", "Não, não é.", "Ainda não!",
              "Tem sim!", "Tem!", "Sim, você tem!", "Nada!", "Nada mais!", "**Nada.**", "Zero!",
              "Nenhum!", "Nenhuma."],
    "es": ["Sí, lo es.", "¡Claro que sí!", "Así es.", "Sí, lo está.", "No lo es.",
           "No, no lo es.", "¡Todavía no!", "¡Aún no!", "Sí, lo tienes.", "¡Lo tienes!",
           "Sí, ya lo tienes.", "¡Nada!", "Nada más.", "¡Cero!", "¡Ninguno!", "Ninguna."],
}.items() for answer in answers]


@pytest.mark.parametrize(("language", "answer"), SHORT_ANSWERS)
def test_a_short_answer_goes_with_the_untrue_statement_after_it(
        catalogue, checks, language, answer):
    page = "Wireless Mouse Pro: $29.99"
    shop, own = Shop(catalogue, checks, language), f"{answer} {COSTS[language]}"
    assert shop.say("?", lookup(MOUSE), own, own) == page
    assert " ".join(shop.record.of("check")[-1]["removedSentences"]) == own
    right = own.replace("$5", "$29.99")
    assert shop.say("?", lookup(MOUSE), right) == f"{page}\n\n{right}"


@pytest.mark.parametrize("own", [
    "It is quiet.", "Nothing beats it!", "None of them is loud.", "It does fit.", "Zero noise!",
])
def test_a_short_sentence_that_says_something_stays_beside_an_untrue_one(shop, own):
    text = f"{own} {COSTS['en']}"
    assert shop.say("?", lookup(MOUSE), text, text) == f"Wireless Mouse Pro: $29.99\n\n{own}"


CHEAPEST = "Which item in my cart is the cheapest?"
WRONG_COMPARISON = "The mouse is the only item under $150."


@pytest.fixture()
def shop_with_three(catalogue, checks):
    """$29.99, $109.99 and $349.99."""
    shop = Shop(catalogue, checks)
    for product_id in (MOUSE, SSD, "27-inch-4k-monitor"):
        shop.click(product_id)
    return shop


def test_a_wrong_comparison_is_cut_out_without_a_rewrite(shop_with_three):
    right = "The cheapest is the mouse."
    text = shop_with_three.say(CHEAPEST, f"{right} It is the only item under $150.")
    assert text == right and len(shop_with_three.model.requests) == 2
    [check] = shop_with_three.record.of("check")
    assert [f["check"] for f in check["faults"]] == ["compare"]
    assert (check["rewrite"], check["removedSentences"]) == (
        None, ["It is the only item under $150."])


def test_a_wrong_comparison_beside_a_wrong_name_is_cut_after_the_rewrite(shop_with_three):
    """The rewrite is asked for because of the name, and told of nothing else."""
    text = shop_with_three.say(CHEAPEST, f"{BAD_NAME} {WRONG_COMPARISON}",
                               f"It is quiet. {WRONG_COMPARISON}")
    assert text == "It is quiet."
    assert BAD_NAME in shop_with_three.told(1) and "only item" not in shop_with_three.told(1)
    assert shop_with_three.record.of("check")[-1]["removedSentences"] == [WRONG_COMPARISON]


def test_when_only_a_wrong_comparison_is_left_the_shop_shows_the_cart(shop_with_three):
    """The cart with its prices answers a question that compares its items."""
    text = shop_with_three.say(CHEAPEST, WRONG_COMPARISON, WRONG_COMPARISON)
    assert text.startswith("Your cart:") and "1 × Wireless Mouse Pro: $29.99" in text
    assert text.endswith("Total: $489.97")


def test_a_comparison_is_held_against_the_cart_after_a_click_in_the_turn(shop_with_three):
    """With the SSD gone, the mouse is the only one; before, it was not."""
    shop = shop_with_three

    def after_a_click():
        shop.click(SSD, None, "remove")
        return WRONG_COMPARISON
    assert shop.say(CHEAPEST, after_a_click) == WRONG_COMPARISON
    assert [c["faults"] for c in shop.record.of("check")] == [[]]


def test_a_comparison_after_an_answer_with_another_product_is_left_alone(shop_with_three):
    """The visitor asks about the cart, but the turn also brought a product that is not in it."""
    text = shop_with_three.say(CHEAPEST, lookup("usb-c-hub-7-in-1"), WRONG_COMPARISON)
    assert text.endswith(WRONG_COMPARISON)


def _is_told_the_exact_names(shop, *calls):
    """Whether the agent that names products in everyday words after `calls` must write again."""
    shop.turn("?", *calls, "We have two options: a speaker and headphones.", "Which one?")
    fault = shop.record.of("check")[0]["faults"]
    return bool(fault) and fault[0]["check"] == "name"


UNDER_30 = [("filter_products", {"maxPrice": 30})]
UNDER_30_LIST = ("- Gaming Mouse Pad XL: $19.99\n- Wireless Charging Pad: $24.99\n"
                 "- Wireless Mouse Pro: $29.99")


@pytest.mark.parametrize(("language", "wrong", "right"), [
    ("en", "We have three options: a mouse pad, a charging pad and a mouse. Which one is it for?",
     "These all cost less than $30. Which one is it for?"),
    ("pt-BR", "Temos três opções: um mousepad, uma base de carregamento e um mouse. Qual é?",
     "Todos esses custam menos de $30. Qual é?"),
    ("es", "Tenemos tres opciones: una alfombrilla, una base de carga y un mouse. ¿Cuál es?",
     "Todos estos cuestan menos de $30. ¿Cuál es?"),
])
def test_products_found_in_everyday_words_are_written_again(
        catalogue, checks, language, wrong, right):
    shop = Shop(catalogue, checks, language)
    assert shop.say("$30?", UNDER_30, wrong, right) == f"{UNDER_30_LIST}\n\n{right}"
    told = shop.told(2)
    assert "exact names" in told and "in lower case" not in told
    first, second = shop.record.of("check")
    assert [f["check"] for f in first["faults"]] == ["name"] and first["rewrite"] == right
    assert second["faults"] == second["removedSentences"] == []


def test_products_named_twice_in_everyday_words_leave_the_shops_list(shop):
    wrong = "We have three options: a mouse pad, a charging pad and a mouse."
    text = shop.say("What is under $30?", UNDER_30, f"{wrong} Which one is it for?",
                    "I found a mouse pad, a charging pad and a mouse. Which one is it for?")
    assert text == f"{UNDER_30_LIST}\n\nWhich one is it for?"
    assert shop.record.of("check")[1]["removedSentences"] == [
        "I found a mouse pad, a charging pad and a mouse."]


def test_exact_names_and_kinds_of_goods_are_sent_at_once(shop):
    words = ("We have two for your desk: the Wireless Mouse Pro and the Gaming Mouse Pad XL. "
             "We also sell keyboards and webcams.")
    assert shop.say("What is under $30?", UNDER_30, words) == f"{UNDER_30_LIST}\n\n{words}"


def test_what_is_a_selection_of_products(catalogue, checks):
    def told(name, *calls):
        return _is_told_the_exact_names(Shop(catalogue, checks, visitor=name), *calls)
    assert told("a", [("filter_products", {"category": "Audio"})])
    assert told("b", [*lookup(SPEAKER), *lookup("noise-cancelling-headphones-x3")])
    # After a change the shop answers alone, so there is nothing to write again.
    assert not told("h", [("filter_products", {"category": "Audio"}), *add(SPEAKER)])
    # Only one product, twice the same, or one that is put in the cart: nothing to choose from.
    assert not told("c")
    assert not told("d", lookup(SPEAKER))
    assert not told("e", [*lookup(SPEAKER), *lookup(SPEAKER)])
    assert not told("f", [*add(SPEAKER), *lookup(MOUSE)])
    assert not told("g", [("filter_products", {"maxPrice": 1})])


def test_a_query_that_names_products_is_a_selection(shop):
    shop.turn("?", _query(), "We have one product: a mouse.", "Do you like it?",
              llm=_match(["p.name"], [("name", "=", NAMES[MOUSE])]))
    assert [f["found"] for f in shop.record.of("check")[0]["faults"]] == ["a mouse"]


def test_it_is_still_a_selection_in_a_second_message(shop):
    shop.turn("?", UNDER_30, "Look at these.", "We have one more idea: a mouse pad.", "Bye!")
    assert [bool(c["faults"]) for c in shop.record.of("check")] == [False, True, False]


def test_the_question_for_the_order_with_a_wrong_count_does_not_open_it(shop):
    shop.save_address()
    shop.click(MOUSE, 2)
    bad = "Your cart has 3 items, shall I place the order?"
    text = shop.say("I am ready", VIEW, bad, bad)
    assert bad not in text


def _is_not_written_again(shop, message, words, *steps, **options):
    assert shop.say(message, *steps, words, **options).endswith(words)
    assert len(shop.model.requests) == len(steps) + 2


def test_a_word_of_the_product_page_is_no_fault(shop):
    """Without the page text of the lookup, "Laptop size" would look like a product."""
    words = "The **Laptop size** is 11 to 16 inches."
    _is_not_written_again(shop, "Does mine fit?", words, lookup("laptop-stand-aluminum"))


def test_a_name_translated_into_the_language_of_the_turn_is_a_fault(catalogue, checks):
    """In an English turn "Teclado mecânico" is no word of the shop and passes."""
    shop = Shop(catalogue, checks, "pt-BR")
    bad = "Temos **Teclado mecânico** aqui."
    assert shop.say("oi", f"Claro. {bad}", f"Claro. {bad}") == "Claro."


def test_an_amount_the_visitor_wrote_is_no_fault(shop):
    _is_not_written_again(shop, "I have $40", "With $40 it fits your budget.")


def test_a_price_of_this_turns_results_is_no_fault(shop):
    _is_not_written_again(shop, "How much is it?", "It costs $29.99.", lookup(MOUSE))


@pytest.mark.parametrize(("returns", "words"), [
    (["max(p.price)"], "The answer is $349.99."),
    (["min(p.price)", "max(p.price)"], "Our prices go from $19.99 to $349.99."),
    (["avg(p.price)"], "On average a product costs $107.32.")])
def test_a_figure_from_the_catalogue_is_no_fault(shop, returns, words):
    """All of them count, not only the last one (V-2)."""
    _is_not_written_again(shop, "What do things cost?", words, _query(), llm=_match(returns))


@pytest.mark.parametrize(("returns", "bad"), [
    (["avg(p.price)"], "The Wireless Mouse Pro costs $107.32."),
    (["max(p.price)"], "The answer is $348.99."), (["count(p)"], "The answer is $15.01."),
    (["count(p)"], "It costs $30.")])
def test_a_figure_from_the_catalogue_allows_no_other_amount(shop, returns, bad):
    assert shop.say("What do things cost?", _query(), bad, bad, llm=_match(returns)) == FALLBACK


def test_an_average_beside_a_product_is_to_be_written_in_its_own_sentence(shop):
    """The check ties it to the product; the agent is told how to write it instead (V-11)."""
    joined = "The average price is $107.32, and the Wireless Mouse Pro costs $29.99."
    split = "The average price is $107.32. The Wireless Mouse Pro costs $29.99."
    assert shop.say("x", _query(), lookup(MOUSE), joined, split,
                    llm=_match(["avg(p.price)"])).endswith(split)
    told = shop.told(-2)
    assert "sentence of its own" in told and "without a product name" in told


def test_another_wrong_amount_says_nothing_about_averages(shop):
    shop.say("x", lookup(MOUSE), "It costs $5.", "It is quiet.")
    told = shop.told(-2)
    assert "$5" in told and "sentence of its own" not in told


def test_a_sentence_too_long_to_check_is_a_fault_like_the_others(shop):
    long = "Very" + " very" * 300 + " quiet."
    assert shop.say("How is it?", f"Yes. {long}") == "Yes."


@pytest.mark.parametrize(("steps", "question"), [
    ([lookup(SSD)], "Do you mean Portable SSD 1TB?"),
    ([[*lookup(SSD), *lookup(HUB), *lookup(PAD)]],
     "Do you mean Portable SSD 1TB, USB-C Hub 7-in-1 or Gaming Mouse Pad XL?"),
    ([[("filter_products", {})]], "Which product do you mean?"),
    ([], None),
], ids=["one", "three", "many", "none"])
def test_a_faulty_question_gives_way_to_the_shops(shop, steps, question):
    shop.save_address()
    shop.click(MOUSE)
    bad = "Do you like the Wireless mouse pro?"
    text = shop.say("one more of those", *steps, f"Sure. {bad}", f"Sure. {bad}")
    assert text.endswith(f"Sure.\n\n{question}" if question else "Sure.")
    assert text.count("?") == (1 if question else 0)
    assert shop.record.of("check")[-1]["replacedQuestion"] == question


def test_cutting_keeps_the_lines_of_a_list(shop):
    own = ("Some ideas:\n- something quiet\n- the Wireless mouse pro\n- something small\n\n"
           "The Portable SSD is fast. Tell me more.")
    assert shop.say("ideas?", own, own) == (
        "Some ideas:\n- something quiet\n- something small\n\nTell me more.")


def test_an_introduction_to_nothing_goes_too(shop):
    own = "Sure.\n\nThese are my favourites:\n- the Wireless mouse pro\n\nTell me more."
    assert shop.say("ideas?", own, own) == "Sure.\n\nTell me more."


# lines that repeat the shop's, and copied labels

def test_lines_that_repeat_the_facts_are_dropped_without_a_rewrite(shop):
    own = "Here it is:\n- **Wireless Mouse Pro: $29.99**\n\nIt is quiet."
    assert shop.say("quiet?", lookup(MOUSE), own) == "Wireless Mouse Pro: $29.99\n\nIt is quiet."
    assert len(shop.model.requests) == 3


@pytest.mark.parametrize("label", [
    "Shop (already shown to the customer): Added 1 × Portable SSD 1TB | cart shown",
    "shop (already shown): x", "- Shop (x): y", "**Shop (x)** y", "Assistant: Shop (x) y",
    "Assistente: shop (x)", "Asistente: **Shop (x)**", "2. Shop (x)"])
def test_a_copied_label_is_removed_without_a_rewrite(shop, label):
    assert shop.say("hi", f"{label}\nHello!") == "Hello!"
    assert len(shop.model.requests) == 2
    [check] = shop.record.of("check")
    assert (check["copiedLabels"], check["rewrite"]) == ([label], None)


def test_a_message_that_is_only_a_copied_label(shop):
    assert shop.say("hi", "Shop (already shown to the customer): cart shown") == FALLBACK


def test_a_message_without_text_shows_no_none(shop):
    empty = [("post_message", {"text": None})]
    assert shop.say("Add a mouse", add(MOUSE), empty) == (
        f"Added 1 × Wireless Mouse Pro\n\n{CART_MOUSE}")
    assert shop.say("hi", empty) == FALLBACK


def test_an_order_from_an_empty_cart_does_not_deny_the_earlier_one(shop):
    """An agent that calls it to look the order up must not be told that there is none (V-5)."""
    shop.save_address()
    shop.click(MOUSE)
    shop.checkout()
    shop.say("yes", ORDER, "Thanks!")
    shop.say("Did it go through?", ORDER, "Yes, it did.")
    told = shop.told(1)
    assert "This call placed no order" in told and "earlier order" in told


def test_a_line_about_a_shop_stays(shop):
    assert shop.say("hi", "The Shop (that is us) is open.") == "The Shop (that is us) is open."


# ── the end of a turn (plan §3.6 c) ──────────────────────────────────────────

DOWN = RuntimeError("model down")


def test_a_model_that_fails_after_a_change(shop):
    with pytest.raises(RuntimeError, match="model down"):
        shop.turn("Add a mouse", add(MOUSE), DOWN)
    assert shop.posted == [f"Added 1 × Wireless Mouse Pro\n\n{CART_MOUSE}"]
    assert shop.rows[-1]["agentText"] == ""


def test_a_model_that_fails_after_an_order(shop):
    shop.save_address()
    shop.click(MOUSE)
    shop.checkout()
    with pytest.raises(RuntimeError, match="model down"):
        shop.turn("yes", ORDER, DOWN)
    [text] = shop.posted
    assert text.startswith("Order placed:\n- 1 × Wireless Mouse Pro") and shop.orders


def test_a_model_that_fails_after_the_shop_has_to_ask(shop):
    shop.save_address()
    shop.click(MOUSE)
    with pytest.raises(RuntimeError):
        shop.turn("order", ORDER, DOWN)
    assert shop.posted == [f"{CART_MOUSE}\n\n{ASK_ORDER}"]
    shop.say("yes", ORDER, "Thanks!")
    assert shop.orders == [{MOUSE: 1}]


def test_a_model_that_fails_before_anything_happened(shop):
    with pytest.raises(RuntimeError):
        shop.turn("hi", DOWN)
    assert shop.posted == []            # the page shows its own notice


def test_a_model_that_fails_after_everything_was_posted(shop):
    with pytest.raises(RuntimeError):
        shop.turn("Add a mouse", add(MOUSE), "Done.", DOWN)
    assert len(shop.posted) == 1


def test_a_silent_agent_after_a_change(shop):
    assert shop.say("Add a mouse", add(MOUSE), Plain("")) == (
        f"Added 1 × Wireless Mouse Pro\n\n{CART_MOUSE}")


def test_an_agent_that_posts_first_and_changes_the_cart_afterwards(shop):
    first, second = shop.turn("Add a mouse", "One moment.", add(MOUSE), Plain("Done!"))
    assert (first, second) == (
        "One moment.", f"Added 1 × Wireless Mouse Pro\n\n{CART_MOUSE}")


def test_a_rewrite_that_never_comes_leaves_the_sound_sentences(shop):
    assert shop.say("How is it?", f"{BAD_NAME} It lasts 70 days.", Plain("")) == (
        "It lasts 70 days.")
    [check] = shop.record.of("check")
    assert (check["rewrite"], check["removedSentences"]) == ("", [BAD_NAME])


def test_a_lost_order_answer_says_nothing_about_the_order(shop, monkeypatch):
    shop.save_address()
    shop.click(MOUSE)
    shop.checkout()
    monkeypatch.setattr(shop.services, "place_order", graph_raises(RedisConnectionError("lost")))
    with pytest.raises(RedisConnectionError):
        shop.turn("yes", ORDER)
    assert shop.posted == []


def test_a_change_before_a_lost_order_answer_is_told_without_a_question(shop, monkeypatch):
    shop.save_address()
    shop.click(MOUSE)
    shop.checkout()
    monkeypatch.setattr(shop.services, "place_order", graph_raises(RedisConnectionError("lost")))
    with pytest.raises(RedisConnectionError):
        shop.turn("yes, and show me the cart", VIEW, ORDER)
    assert shop.posted == [CART_MOUSE]


def test_a_lost_order_answer_asks_nothing_about_the_cart_either(shop, monkeypatch):
    """The cart may be ordered by now, so "You already have 1 × …" may be false."""
    shop.save_address()
    shop.click(MOUSE)
    shop.checkout()
    monkeypatch.setattr(shop.services, "place_order", graph_raises(RedisConnectionError("lost")))
    with pytest.raises(RedisConnectionError):
        shop.turn("yes", add(MOUSE), ORDER)
    assert shop.posted == ["Wireless Mouse Pro: $29.99"]


CART_CHANGES = [
    ("add_to_cart", {"productId": MOUSE}, "Your cart:\n- 3 × Wireless Mouse Pro: $89.97"),
    ("remove_from_cart", {"productId": MOUSE, "quantity": 1}, CART_MOUSE),
    ("remove_from_cart", {"productId": MOUSE}, "Your cart is empty."),
    ("clear_cart", {}, "Your cart is empty.")]


@pytest.mark.parametrize(("name", "arguments", "shown"), CART_CHANGES)
def test_a_lost_answer_to_a_cart_change_shows_the_cart(
    shop, monkeypatch, name, arguments, shown,
):
    """The change is saved, so the visitor must see it, or asks for it again (V-7)."""
    shop.click(MOUSE, 2)
    service = {"add_to_cart": "add_cart_item",
               "remove_from_cart": "remove_cart_item"}.get(name, name)
    real = getattr(shop.services, service)

    def lost(*args, **kwargs):
        real(*args, **kwargs)
        raise RedisConnectionError("lost")
    monkeypatch.setattr(shop.services, service, lost)
    with pytest.raises(RedisConnectionError):
        shop.turn("the mouse", lookup(MOUSE), [(name, arguments)])
    assert len(shop.posted) == 1 and shown in shop.posted[0]


def test_a_failure_after_a_cart_change_was_answered_shows_the_cart_once(shop):
    with pytest.raises(RuntimeError, match="model down"):
        shop.turn("Add a mouse", add(MOUSE), "Sure.", DOWN)
    assert shop.posted == [f"Added 1 × Wireless Mouse Pro\n\n{CART_MOUSE}"]


def test_a_message_saved_with_its_answer_lost_is_not_posted_again(shop, monkeypatch):
    post = shop.services.post_agent_answer

    def lost(*args, **kwargs):
        post(*args, **kwargs)
        monkeypatch.setattr(shop.services, "post_agent_answer", post)
        raise RedisConnectionError("lost")
    monkeypatch.setattr(shop.services, "post_agent_answer", lost)
    shop.save_address()
    shop.click(MOUSE)
    with pytest.raises(RedisConnectionError):
        shop.turn("Is it quiet? Then order", ORDER, "Sure.")
    assert shop.posted == [f"{CART_MOUSE}\n\n{ASK_ORDER}"]
    assert shop.summary["messageId"] == shop.rows[-1]["msgId"]


def test_a_message_that_was_not_saved_is_made_up_for(shop, monkeypatch):
    post = shop.services.post_agent_answer

    def refused(*args, **kwargs):
        monkeypatch.setattr(shop.services, "post_agent_answer", post)
        raise RedisConnectionError("refused")
    monkeypatch.setattr(shop.services, "post_agent_answer", refused)
    with pytest.raises(RedisConnectionError):
        shop.turn("Add a mouse", add(MOUSE), "Sure.")
    assert shop.posted == [f"Added 1 × Wireless Mouse Pro\n\n{CART_MOUSE}"]


def test_an_older_message_with_the_same_text_is_not_taken_for_the_lost_one(shop, monkeypatch):
    shop.save_address()
    shop.click(MOUSE)
    first = shop.say("What is in my cart?", [("view_cart", {})], "Sure.")
    post = shop.services.post_agent_answer

    def refused(*args, **kwargs):
        monkeypatch.setattr(shop.services, "post_agent_answer", post)
        raise RedisConnectionError("refused")
    monkeypatch.setattr(shop.services, "post_agent_answer", refused)
    with pytest.raises(RedisConnectionError):
        shop.turn("Again, please", [("view_cart", {})], "Sure.")
    assert first == CART_MOUSE and shop.posted == [CART_MOUSE]


def test_a_failed_turn_posts_its_facts_and_not_the_words_it_was_to_write_again(shop):
    with pytest.raises(RuntimeError, match="model down"):
        shop.turn("How is it?", lookup(MOUSE), f"Sure. {BAD_NAME}", DOWN)
    assert shop.posted == ["Wireless Mouse Pro: $29.99"]
    assert [(c["rewrite"], c["removedSentences"]) for c in shop.record.of("check")] == [("", [])]


# ── two turns at once ────────────────────────────────────────────────────────

def test_the_policy_keeps_nothing_between_turns(catalogue, checks):
    ada, bob = Shop(catalogue, checks), Shop(catalogue, checks, "es", visitor="bob")
    bob.policy = ada.policy
    inner = []

    def bobs_turn():
        inner.append(bob.say("Agrega el SSD", add(SSD), "Listo."))
        return "Done."
    text = ada.say("Add a mouse", add(MOUSE), bobs_turn)
    assert text == f"Added 1 × Wireless Mouse Pro\n\n{CART_MOUSE}"
    assert inner[0].startswith("Agregado: 1 × Portable SSD 1TB\n\nTu carrito:\n- 1 × Portable")
    assert vars(ada.policy).keys() == vars(ShopTurnPolicy(None, checks)).keys()


# ── what the model gets back later, and what the visitor never sees ──────────

def test_the_model_gets_earlier_facts_as_the_shops_line(shop):
    """After a reply of the shop alone there are no words of the agent to give back."""
    shop.say("Add a mouse", add(MOUSE), "Done.")
    shop.say("is the pad good?", lookup(PAD), "It is.")
    shop.say("thanks", "You are welcome.")
    turns = shop.model.requests[0][1:]
    assert [m["role"] for m in turns] == ["user", "assistant", "user"]
    assert turns[0]["content"] == (
        "Customer: Add a mouse\n\nShop (already shown to the customer): "
        "Added 1 × Wireless Mouse Pro | cart shown\n\nCustomer: is the pad good?\n\n"
        "Shop (already shown to the customer): Gaming Mouse Pad XL: $19.99")
    assert turns[1]["content"].endswith(": It is.")
    assert "Your cart:" not in json.dumps(turns, ensure_ascii=False)


# ── recording (plan §3.10) ───────────────────────────────────────────────────

def test_the_policy_records_checks_and_replies(shop):
    page = "Wireless Mouse Pro: $29.99"
    shop.say("Is it quiet?", lookup(MOUSE), f"Sure. {BAD_NAME}", f"Ok. {BAD_NAME} In your cart.")
    first, second = shop.record.of("check")
    assert first["original"] == f"Sure. {BAD_NAME}"
    assert first["rewrite"] == f"Ok. {BAD_NAME} In your cart."
    assert first["removedSentences"] == [] and first["replacedQuestion"] is None
    assert [(f["check"], f["found"], f["sentence"]) for f in first["faults"]] == [
        ("name", "Wireless mouse pro", BAD_NAME)]
    assert (second["original"], second["rewrite"], second["removedSentences"]) == (
        f"Ok. {BAD_NAME} In your cart.", None, [BAD_NAME])
    assert [(c["about"], c["ask"], c["leftOut"], c["cutEnd"]) for c in (first, second)] == [
        (None, None, None, None), (None, None, None, "In your cart.")]
    assert shop.record.of("reply") == [{
        "replyId": shop.rows[-1]["msgId"], "facts": [page], "ownWords": "Ok.",
        "question": None, "alone": None, "orderQuestionOpen": False,
        "addressQuestionOpen": False,
        "removalQuestionOpen": False}]


@pytest.mark.parametrize(("address", "steps", "is_open"), [
    (ADDRESS, [ORDER, "Sure."], "order"),                       # the shop asks
    (ADDRESS, [VIEW, "Shall I place the order?"], None),        # the agent asks
    (None, [ORDER, "Sure."], "address"),
    (None, [ORDER, "Where should I send it?"], "address"),
    (None, [VIEW, "Shall I place the order?"], None),
    (ADDRESS, [add(MOUSE), "Sure."], None),                     # one more is asked about
    (ADDRESS, ["Hello."], None), (None, ["Hello."], None)])
def test_the_record_says_which_question_is_open(shop, address, steps, is_open):
    """`orderQuestionOpen`: a yes would order. `addressQuestionOpen`: an answer with the
    address would. So the reader of a run need not guess it from the words."""
    if address:
        shop.save_address()
    shop.click(MOUSE)
    shop.say("hm", *steps)
    [reply] = shop.record.of("reply")
    assert reply["orderQuestionOpen"] is (is_open == "order")
    assert reply["addressQuestionOpen"] is (is_open == "address")
    if address:
        shop.say("yes", ORDER, "Ok.")
    else:
        shop.say(f"to {ADDRESS}", save(ADDRESS), ORDER, "Ok.")
    assert (shop.orders != []) is (is_open is not None)


@pytest.mark.parametrize("address", [ADDRESS, None])
def test_the_record_calls_a_question_closed_when_its_summary_was_not_stored(
    shop, monkeypatch, address,
):
    if address:
        shop.save_address()
    shop.click(MOUSE)
    monkeypatch.setattr(shop.services, "save_shown_summary", lambda *_a, **_k: False)
    shop.say("I want to order. Is it quiet?", ORDER, "Sure.")
    [reply] = shop.record.of("reply")
    assert (reply["orderQuestionOpen"], reply["addressQuestionOpen"]) == (False, False)


def test_each_block_is_recorded_on_its_own(shop):
    shop.say("Add a mouse", add(MOUSE), "Sure.")
    assert shop.record.of("reply")[0]["facts"] == ["Added 1 × Wireless Mouse Pro", CART_MOUSE]


def test_the_state_for_the_record(shop):
    shop.save_address()
    shop.click(MOUSE)
    shop.checkout()
    shop.say("yes", ORDER, "Thanks!")
    shop.click(SSD)
    state = shop.policy.start(shop.ctx, {"threadId": shop.thread, "language": "en"}, shop.rows,
                              window_cut=False)
    snapshot = shop.policy.snapshot(state)
    assert snapshot["cart"]["total"] == 124.99 and snapshot["address"] == ADDRESS
    assert [o["total"] for o in snapshot["orders"]] == [44.99]


# ── every pair of result kinds, in every language (plan §5.2) ────────────────

#: kind -> (steps, words that show the fact, whether it asks for the order)
def _kinds():
    # Without a price: a limit would also hold for the list of "query".
    listed = [("filter_products", {"category": "Displays"})]
    return {
        "add": (add(SSD), ["1 × Portable SSD 1TB"], False),
        "remove": (remove(SPEAKER, 1), ["1 × Bluetooth Speaker Mini"], False),
        "clear": (CLEAR, [], False),
        "view": (VIEW, [], False),
        "order": (ORDER, [], True),
        "list": (listed, ["- 27-inch 4K Monitor: $349.99"], False),
        "lookup": (lookup(KEYBOARD), ["Mechanical Keyboard K200: $89.99"], False),
        "query": (_query(), ["- Smart Home Hub: $89.99"], False),
        "nothing": ([("get_profile", {})], [], False),
        "again": (add(SPEAKER), [], False),
        "address": (save(ADDRESS), [], False),
    }


PAIRS = [(a, b) for a in _kinds() for b in _kinds() if a != b]
OWN = {"en": "It is a good choice.", "pt-BR": "É uma boa escolha.", "es": "Es una buena opción."}
EMPTY = {"en": "Your cart is empty.", "pt-BR": "Seu carrinho está vazio.",
         "es": "Tu carrito está vacío."}
FAULTS = {
    "clean": "", "name": " Wireless mouse pro.", "amount": " $1,234.56!",
    "length": " Very" + " x" * 700,
    "question": " Wireless mouse pro?",
}


@pytest.mark.parametrize("language", LANGUAGES)
def test_every_pair_of_results(catalogue, checks, language):
    """Every ordered pair runs once; the languages, the kinds of fault, and whether the visitor
    had just been asked about the order, take turns. All facts are there and exact, and at most
    one question of the shop; the agent's words only beside mere products. An order asked for
    ends with a receipt or a question, or an empty cart."""
    first = LANGUAGES.index(language)
    for number, (one, two) in enumerate(PAIRS[first::len(LANGUAGES)]):
        turn = number + first
        fault, agreed = list(FAULTS)[turn % len(FAULTS)], bool(turn % 2)
        shop = Shop(catalogue, checks, language, visitor=f"v{number}")
        shop.click(SPEAKER, 2)
        if agreed:
            shop.save_address("1 Old Road")
            shop.checkout()
        kinds, own = _kinds(), OWN[language] + FAULTS[fault]
        text = shop.say("ok", kinds[one][0], kinds[two][0], own, own,
                        llm=_match(["p.name"], [("category", "=", "Smart Home")]))
        where, row = (one, two, fault, agreed, text), shop.rows[-1]
        emptied = "clear" in (one, two)
        blocks = text.split("\n\n")
        questions = [b for b in blocks if "?" in b]
        gone = one == "clear" or (one == "order" and shop.orders)
        for kind in (one, two):
            for fact in () if kind == "remove" and two == kind and gone else kinds[kind][1]:
                assert fact in text, where
        alone = {one, two} - {"list", "lookup", "query"}
        assert (OWN[language] in blocks) is not bool(alone), where
        assert not alone or row["agentText"] in ("", *questions, "\n\n".join(questions)), where
        assert not any(FAULTS[f].strip() in text for f in FAULTS if FAULTS[f]), where

        cart = shop.services.get_cart(shop.ctx)
        live = shop_replies.cart_block(cart, language)
        changed = {one, two} & {"add", "remove", "clear", "view", "order"}
        if changed and (cart["items"] or not shop.orders):
            assert text.count(live) == 1, where
        asked = shop_replies.TEXTS[language]["ask_order"] in text      # what was open stays so
        assert text.count("Subtotal") == (
            bool((changed or asked) and cart["items"]) + len(shop.orders)), where
        assert len(questions) <= 1 and text.count("?") == len(questions), where
        if "order" in (one, two):
            ends = bool(shop.orders) + (questions != []) + (EMPTY[language] in text)
            assert ends == 1, where
        if "again" in (one, two) and not {one, two} & {"add", "remove", "clear", "order"}:
            assert "1 × Bluetooth" in text or "2 × Bluetooth Speaker Mini" in questions[-1], where
        if "shopFacts" in row:
            assert row["text"].endswith(row["agentText"]), where
        assert emptied or shop.orders or shop.cart, where
        assert shop.cart.get(SPEAKER, 0) <= 2, where


def test_the_policy_module_names_no_product():
    """Nothing in the shop's rules may depend on one product of today's catalogue."""
    source = Path(shop_turn.__file__).read_text("utf-8")
    assert not [name for name in NAMES.values() if name in source]


# ── a check that fails ───────────────────────────────────────────────────────

FALLBACKS = {language: shop_replies.TEXTS[language]["fallback"] for language in LANGUAGES}


@pytest.fixture()
def broken(checks, monkeypatch):
    """Breaks the check for a text that holds the word "boom"."""
    check_reply = checks.check_reply

    def breaks(text, facts):
        if "boom" in text:
            raise TypeError("planted")
        return check_reply(text, facts)
    monkeypatch.setattr(checks, "check_reply", breaks)


@pytest.mark.parametrize("language", LANGUAGES)
def test_when_a_check_fails_the_visitor_reads_the_fixed_sentence(
        catalogue, checks, broken, caplog, language):
    shop = Shop(catalogue, checks, language)
    assert shop.say("hi", "boom") == FALLBACKS[language]
    (check,) = shop.record.of("check")
    assert check["error"] == "TypeError: planted"
    assert (check["original"], check["removedSentences"], check["faults"]) == ("boom", ["boom"], [])
    assert shop.record.of("reply")[0]["ownWords"] == FALLBACKS[language]
    (logged,) = [r for r in caplog.records if r.name == "falkorchat.shop_turn"]
    assert logged.levelname == "ERROR" and logged.exc_info[0] is TypeError


def test_when_a_check_fails_the_facts_are_shown_above_the_fixed_sentence(shop, broken):
    text = shop.say("How is the mouse?", lookup(MOUSE), "boom: it costs $1.")
    assert text == f"Wireless Mouse Pro: $29.99\n\n{FALLBACKS['en']}"
    assert shop.say("thanks", "You are welcome.") == "You are welcome."


def test_when_the_check_of_the_rewrite_fails_the_first_text_is_not_shown_either(shop, broken):
    assert shop.say("is it quiet?", BAD_NAME, "boom") == FALLBACKS["en"]
    first, second = shop.record.of("check")
    assert first["error"] is None and first["rewrite"] == "boom"
    assert second["error"] == "TypeError: planted"


def test_when_the_check_fails_at_the_end_of_the_turn(shop, checks, monkeypatch):
    """The rewrite never came, so the first text is checked again."""
    shop.click(MOUSE)
    check_reply, calls = checks.check_reply, []

    def breaks_the_second_time(text, facts):
        calls.append(text)
        if len(calls) > 1:
            raise RuntimeError("planted")
        return check_reply(text, facts)
    monkeypatch.setattr(checks, "check_reply", breaks_the_second_time)
    assert shop.say("is it?", f"It is quiet. {BAD_NAME}", Plain("")) == FALLBACKS["en"]
    (check,) = shop.record.of("check")
    assert check["error"] == "RuntimeError: planted" and check["rewrite"] == ""


def test_a_check_that_fails_after_an_answer_adds_no_fixed_sentence(shop, broken):
    assert shop.turn("hi", [("post_message", {"text": "Hello!"}),
                            ("post_message", {"text": "boom"})], Plain("")) == ["Hello!"]
    assert shop.record.of("check")[-1]["error"] == "TypeError: planted"


def test_a_question_that_was_not_checked_is_not_replaced_by_one_of_the_shop(shop, broken):
    text = shop.say("tell me about the pad", lookup(PAD), "boom, do you like it?")
    assert text == f"Gaming Mouse Pad XL: $19.99\n\n{FALLBACKS['en']}"
