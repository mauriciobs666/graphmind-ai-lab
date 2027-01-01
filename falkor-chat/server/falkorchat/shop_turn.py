"""How the shop's agent takes a turn: `ShopTurnPolicy`, the storefront's `executor.TurnPolicy`
(`docs/plans/cyber-storefront.md` §3.2 and §3.6; method note §7.2).

The agent decides what to do. Everything that has to be exact is the shop's: it shows names,
prices, cart and orders as facts blocks printed from the services' results, asks the questions a
yes will be held to, and holds the calls nobody asked for.

**A reply about the visitor's cart, order or address is the shop's alone** (`_alone`): facts
blocks and at most one question of the shop, posted once by `finish`. The agent's words are kept
for the record only. Any other reply is `facts blocks`, `the agent's words`, `at most one
question of the shop`, in this order, with a blank line between them. There `shop_topic` ends
the agent's words before the first sentence about cart, order or address, and `shop_checks`
tests what is left.

`ShopTurnPolicy` keeps nothing between turns. All of a turn is in its `_State`.
"""

from __future__ import annotations

import json
import logging
import math
import re
import unicodedata
from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from itertools import accumulate
from typing import Any, Literal

from .config import CallContext
from .executor import SHOP_LINE_START, Hold, Post, Retry
from .llm import ToolCall
from .querygen import expression_property
from .services import CATALOG_INDEX_LIMIT
from .shop_checks import LANGUAGES, Sentence, ShopChecks, TurnFacts, split_sentences
from .shop_refusals import (
    is_clear_refusal,
    is_clear_yes,
    leaves_all_in,
    says_both,
    wants_more,
    wants_something_out,
)
from .shop_replies import (
    TEXTS,
    add_question,
    address_block,
    cart_block,
    how_many_question,
    in_one_line,
    last_order_block,
    money,
    one_line,
    order_question,
    receipt_block,
    shown_summary,
    texts_of,
)
from .shop_topic import before_the_cart, is_mere_answer, only_the_lack, unaccented
from .tools import ORDER_CART_CHANGED, ORDER_CART_EMPTY, coerce_price_bound

_log = logging.getLogger(__name__)

#: More products than this are not listed in "Do you mean …?".
_MAX_NAMED = 5
#: So much of a wrong sentence is quoted back to the model.
_MAX_QUOTED = 300

#: The recorded reason of a `place_order` that ordered nothing for want of an address. The
#: run's reader knows it by this text (`agent_record.NO_ADDRESS` in `salesperson/scripts/`).
_ADDRESS_MISSING = "address missing"

#: The recorded reason of a `place_order` held for a clear no. The run's readers know it by this
#: text (`facts_blocks.SAID_NO` in `salesperson/scripts/`).
_REFUSED = "the visitor said no"

#: The recorded reason of a `place_order` held for the open question which product to take out.
#: The run's readers know it by this text (`facts_blocks.WHICH_OPEN`).
_WHICH_OPEN = "which one to remove is open"

#: Tools that only read the visitor's cart, latest order or address.
_LOOKS = frozenset({"view_cart", "view_order", "get_profile"})

#: What `post_message` can say beside its text (`ShopTurnPolicy.schemas`).
_ABOUT_CART = "cart_order_address"
_DECLARATIONS = {
    "about": {
        "type": "string", "enum": ["product", "shop", _ABOUT_CART],
        "description": (
            "What the message is about. `product`: products, search results, sections, or "
            "something the shop does not sell. `shop`: returns, warranty, shipping rules, a "
            "greeting, thanks, a \"no\", anything else. `cart_order_address`: the customer asked "
            "about their cart, its total, an order or their address, or the message speaks of one "
            "of them; then the shop writes the whole answer and `text` is not shown."),
    },
    "ask": {
        "type": "string", "enum": ["add", "which", "how_many", "address"],
        "description": (
            "A question the shop asks below the message in its own words, so do not write it "
            "in `text`. `add`: whether to add the products in `askProducts` to the cart. "
            "`which`: which of the products in `askProducts` the customer means. `how_many`: "
            "how many of each product in `askProducts`. `address`: which new delivery address "
            "to save. When there is nothing else to say, `text` is `\"\"`."),
    },
    "askProducts": {
        "type": "array", "items": {
            "type": "object", "required": ["productId"],
            "properties": {"productId": {"type": "string"},
                           "quantity": {"type": "integer", "minimum": 1}}},
        "description": (
            "Every product that `ask` is about. With `add`, each needs a `quantity`: how many to "
            "add, as the customer asked, 1 if they named none."),
    },
}

# ── what the model is told ───────────────────────────────────────────────────

_ALREADY_ORDERED = (
    "The order was already placed in this turn, and the customer sees it. "
    "Do not call place_order again."
)
_NOTHING_TO_ORDER = (
    "This call placed no order: the cart is empty. The shop tells the customer so, with their "
    "latest order if there is one. This says nothing about an earlier order. End your turn."
)
_NO_ADDRESS = (
    "No order was placed: there is no delivery address. If the customer has given one in this "
    "message, save it with save_profile and call place_order again. Otherwise end your turn: the "
    "shop shows the customer the cart and asks for the address."
)
_ASK_FIRST = (
    "No order was placed yet. The shop shows the customer the cart with the total and the "
    "address, and asks whether to place this order. End your turn. Call place_order again after "
    "the customer has agreed, in the next turn."
)
_SAID_NO = (
    "No order was placed: the customer said no when the shop asked about this order. The shop "
    "shows them the cart and does not ask again. End your turn. Call place_order again only "
    "when a later message of the customer asks for the order."
)
_WHICH_FIRST = (
    "No order was placed: the customer asked to take something out of the cart and has not said "
    "which product they mean. The shop asks them again. End your turn. If this message does say "
    "it, call remove_from_cart instead. Call place_order again only when a later message of the "
    "customer asks for the order."
)
_ALREADY_IN_CART = (
    "Not added: {name} was already in the cart before this message, and the message does not "
    "name it. Do not add it, unless the customer asks for more of it. If nothing else changes "
    "in the cart, the shop asks the customer whether to add more, so do not ask it yourself."
)
# It stands in the CONTEXT block, never in the visitor's message, which the guards read.
_CLICKED = (
    "Note from the shop: since you began your last reply, the customer changed the cart on the "
    "shop's page: {changes}. This is information, not a request: do not add or remove anything "
    "because of it. What you said about the cart before was about the cart as it was then: do "
    "not correct or apologise for it because of such a change."
)
# The same for the clicks before an earlier message. It begins like the executor's `SHOP_LABEL`,
# so a visitor cannot write such a line and the agent's copy of one is removed.
_CLICKED_EARLIER = (
    "Shop (note, not from the customer): since you began the reply before this, the customer "
    "changed the cart on the shop's page: {changes}. This was information, not a request: do "
    "not add or remove anything because of it. What you said about the cart before was about the "
    "cart as it was then: do not correct or apologise for it because of such a change. "
    "CONTEXT has the cart as it is now."
)
_BAD_QUANTITY = "`quantity` must be a whole number of 1 or more. Correct it and call again."
# The check takes every amount in a sentence with one product for a price of that product.
_FIGURE_ALONE = (
    "- An average, a highest or a lowest price goes in a sentence of its own, without a product "
    "name."
)
_REWRITE = (
    "Not sent. This is the shop's automatic check, not the customer. The customer has not seen "
    "your message. What is wrong in it:\n{faults}\n"
    "Write the whole message again without these mistakes."
)
_REWRITE_WORDS = (
    " Copy product names exactly from the catalog, and use only prices that the tools returned. "
    "The shop already shows names and prices above your words, so you can say \"it\" instead."
)
_SAID_YES = (
    "Not sent. This is the shop's automatic check, not the customer. The customer has not seen "
    "your message. They have just said yes when the shop asked whether to add {products} to the "
    "cart. Add exactly that now with `add_to_cart`, do not ask again, and end your turn."
)
_NO_NUMBER = (
    "`askProducts` needs a `quantity` for {name}, a whole number of 1 or more: how many to add, "
    "as the customer asked, 1 if they named none.")
_THEY_WROTE = (
    " The customer's message says {written}. Read all of it: they may have corrected themselves.")
_OTHER_NUMBER = (
    "`askProducts` offers {quantity} × {name}, but the customer's message says {written}. Read all "
    "of it: they may have corrected themselves. Give the `quantity` that they want in the end, "
    "also if it is {quantity}.")

# ── reading the agent's words ────────────────────────────────────────────────

_COPIED_LABEL = re.compile(SHOP_LINE_START, re.IGNORECASE)
_MARKS = re.compile(r"[*_`~]+")
_LIST_MARK = re.compile(r"^\s*(?:[-+•‣–—>]|\d{1,2}[.)])\s+")
# The kinds of fault that the agent may correct; a sentence with another one is left out.
_REWRITABLE = frozenset({"name", "amount"})
#: The kinds of fault in an offer; they have no sentence, and the run's readers know them by these
#: words. A number is wrong or missing …
_QUANTITY = "quantity"
#: … the visitor has just said yes to the same offer …
_AGREED = "agreed"
#: … or the agent added the product in this turn, so it is not offered.
_ADDED = "added"
# Those that make the statement untrue, and with it a short answer before it ("Yes, it is!").
_UNTRUE = frozenset({"amount", "count", "compare", "shipping"})
_LEANS_BACK = re.compile(
    r"[\W_]*(?:(?:that|this|it)(?:'s| is) (?:because|why)|(?:that|this) means"
    r"|because (?:it|you|the)"
    r"|(?:isso|isto) (?:e |acontece )?porque|e porque|isso (?:quer dizer|significa)|e por isso"
    r"|(?:eso|esto) (?:es )?porque|es porque|(?:eso|esto) (?:quiere decir|significa)"
    r"|(?:y )?(?:es )?por eso)\b")
# A number just before a product's name, and none that is a price, a part of a word or of another
# number.
_NUMBER_BEFORE = r"(?:(?<![\w.,$€£-])(?<![$€£] )(?P<number>[1-9]\d{0,5})(?: ?[x×])? +)?"
_QUESTION_END = re.compile(r"\?[\s*_`~\"'”’»)\]]*$")

def _tokens(text: str) -> list[str]:
    """The words and numbers of `text`, ignoring case, spacing and punctuation."""
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())


def _name_words(name: str) -> set[str]:
    """The words of a product's name that can stand for it. "Pro" cannot: Portuguese says it for
    "para o"."""
    return set(re.findall(r"[^\W\d_]{3,}", unaccented(name))) - {"pro"}


def _contains(text: str, part: str) -> bool:
    """Whether the words of `part` stand in `text` one after the other. An empty `part`
    never does, and "2 Elm" is not in "12 Elm"."""
    words, wanted = _tokens(text), _tokens(part)
    return bool(wanted) and any(
        words[i:i + len(wanted)] == wanted for i in range(len(words) - len(wanted) + 1)
    )


def _categories(answer: dict[str, Any]) -> list[str]:
    """The categories that a tool's answer names: the agent may say them, or a part of one
    ("the Relógios section"), like any words of the answer."""
    rows = [row for row in (answer, *(answer.get("items") or [])) if isinstance(row, dict)]
    return [*(answer.get("categories") or []), *dict.fromkeys(
        value for row in rows for key, value in row.items()
        if isinstance(value, str)
        and "category" in (key, expression_property(key)))]


def _price_limit(arguments: dict[str, Any]) -> tuple[float, float] | None:
    """The lowest and highest price that the arguments of `filter_products` ask for. `None`
    without a limit: a bound of 0, one that is no number, or a range that holds no price."""
    low, high = (
        bound if type(bound) in (int, float) and bound > 0 else None
        for bound in (coerce_price_bound(arguments.get(key)) for key in ("minPrice", "maxPrice")))
    if low is None and high is None:
        return None
    low, high = low or 0, math.inf if high is None else high
    return (low, high) if low <= high else None


def _plain_line(line: str) -> str:
    """A line without its list mark, bold marks and spacing, to compare it with a fact."""
    text = _LIST_MARK.sub("", _MARKS.sub("", line))
    text = re.sub(r"(?<=\d)\s*[x×]\s+", " × ", text, flags=re.IGNORECASE)
    return one_line(text).casefold()


def _cart_quantities(lines: Any) -> dict[str, tuple[str, int]]:
    """Name and quantity of each product in the lines of a cart."""
    return {line["productId"]: (line["name"], line["quantity"]) for line in lines}


def _stored_cart(cart: dict[str, tuple[str, int]], clicked: str,
                 which: _OpenWhich | None = None) -> str:
    """What is stored with a reply: the cart in `lines`, and in `clicked` what the visitor
    changed before the turn, if anything. Two such carts differ by the agent's own changes as
    well, so the clicks cannot be worked out from them later. In `which`, the question which
    product to take out, if the reply leaves it open."""
    return json.dumps(
        {"lines": [{"productId": key, "name": name, "quantity": quantity}
                   for key, (name, quantity) in cart.items() if quantity > 0],
         **({"clicked": clicked} if clicked else {}),
         **({"which": {"question": which.question, "products": list(which.quantities),
                       **({"wished": True} if which.wished else {})}}
            if which else {})},
        ensure_ascii=False, separators=(",", ":"))


def _earlier_clicks(thread_msgs: list[dict[str, Any]]) -> dict[str, str]:
    """The shop's line for each earlier turn that began after clicks, by the id of the message
    it belongs before: the visitor's first one since the reply before. A turn without a reply
    stored nothing, so it has no line."""
    notes, first = {}, None
    for message in thread_msgs:
        if message.get("role") != "assistant":
            first = first or message
            continue
        try:
            stored = json.loads(message.get("agentCart") or "{}")
        except ValueError:
            stored = None
        clicked = stored.get("clicked") if isinstance(stored, dict) else None
        if clicked and isinstance(clicked, str):
            notes[(first or message)["msgId"]] = _CLICKED_EARLIER.format(changes=clicked)
        first = None
    return notes


def _changes_between(before: dict[str, tuple[str, int]], now: dict[str, tuple[str, int]]) -> str:
    """What turns one cart into the other, in words; empty when they are the same."""
    return "; ".join([
        *(f"added {quantity} × {name}"
          for key, (name, quantity) in now.items() if key not in before),
        *(f"removed {quantity} × {name}"
          for key, (name, quantity) in before.items() if key not in now),
        *(f"changed {name} from {before[key][1]} to {quantity}"
          for key, (name, quantity) in now.items()
          if key in before and before[key][1] != quantity)])


# ── the answer to a question of the shop ─────────────────────────────────────

_POSITIONS = (
    (0, r"\b(?:first|1st|former|primeir[oa]|primer[oa]?)\b"),
    (1, r"\b(?:second|2nd|latter|segund[oa])\b"),
    (2, r"\b(?:third|3rd|terceir[oa]|tercer[oa]?)\b"),
    (-1, r"\b(?:last|ultim[oa])\b"),
)
_ALL = r"\b(?:both|all|ambos|ambas|(?:os|los) (?:dois|dos)|(?:as|las) (?:duas|dos)|todos|todas)\b"


def _chosen(names: list[str], answer: str) -> set[str]:
    """Those of `names` that `answer` picks after "Do you mean A or B?": by a word that only
    this one has ("the Pro"), by its place, or all. After "Do you mean A?" it is that one."""
    if len(names) == 1:
        return set(names)
    text = unaccented(answer)
    if re.search(_ALL, text):
        return set(names)
    said = set(re.findall(r"\w+", text))
    words = [set(re.findall(r"\w+", unaccented(name))) for name in names]
    return {name for name, own in zip(names, words, strict=True)
            if said & {word for word in own if sum(word in other for other in words) == 1}
            } | {names[place] for place, pattern in _POSITIONS
                 if place < len(names) and re.search(pattern, text)}


def _is_quantity(value: Any) -> bool:
    """Whether the agent can add so many: the one rule for `add_to_cart` and for an offer. There
    is no highest number."""
    return type(value) is int and value >= 1


def _asked_products(value: Any) -> dict[str, set[Any]]:
    """The product ids in `askProducts`, in their order, each with the right numbers given for it.
    None is among them for a wrong or missing one."""
    found: dict[str, set[Any]] = {}
    for item in value if isinstance(value, list) else [value]:
        item = {"productId": item} if isinstance(item, str) else item
        if isinstance(item, dict) and isinstance(item.get("productId"), str):
            quantity = item.get("quantity")
            found.setdefault(item["productId"], set()).add(
                quantity if _is_quantity(quantity) else None)
    return found


def _json(result: str) -> dict[str, Any]:
    """A tool's JSON answer, or `{}` for one in words."""
    try:
        value = json.loads(result)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def _declaring(schema: dict[str, Any]) -> dict[str, Any]:
    function = schema["function"]
    parameters = function["parameters"]
    return {**schema, "function": {**function, "parameters": {
        **parameters, "properties": {**parameters["properties"], **_DECLARATIONS}}}}


# ── the state of one turn ────────────────────────────────────────────────────

@dataclass(frozen=True)
class _OpenWhich:
    """The shop's question which product to take out, not answered so far."""

    question: str
    #: How many the cart had then of each product it can mean. With fewer it is answered.
    quantities: dict[str, int]
    #: He asked in words for something to be taken out. Else an addition has answered it, too.
    wished: bool = False


@dataclass
class _Draft:
    """A message on its way: what `posted` needs once it is sent."""

    post: Post
    own: str
    question: str | None
    facts: list[str]
    lines: set[str]
    products: set[str]
    #: Set when the message asks to confirm this cart, or for the missing address.
    asks_for: dict[str, Any] | None
    address: str | None
    #: Why the shop wrote it alone (`ShopTurnPolicy._alone`).
    alone: str | None
    open_which: _OpenWhich | None       # the question which product to take out waits for an answer


@dataclass
class _Check:
    """The check of one message, until its line can be recorded (plan §3.10)."""

    original: str
    #: What the agent declared, as it wrote it.
    about: Any = None
    ask: Any = None
    ask_products: Any = None
    faults: list[dict[str, str]] = field(default_factory=list)
    copied: list[str] = field(default_factory=list)
    #: All the agent's words, when the reply shows none of them …
    left_out: str | None = None
    #: … or the end that speaks of cart, order or address, when it shows the rest.
    cut_end: str | None = None
    #: The words that `_before_the_cart` left, for `finish`.
    own: str = ""
    #: What was raised, when the check itself failed; then none of the words are shown.
    error: str | None = None


@dataclass(frozen=True)
class _Ask:
    """A question that the agent has the shop ask, with the known ones of its products."""

    kind: Literal["add", "which", "how_many", "address"]
    products: list[dict[str, Any]]
    #: How many of each to add, by product; only with `add`.
    numbers: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class _Limit:
    """A price limit of the visitor, as the agent gave it to `filter_products`: for the
    products of one category if that search was in one that exists, else for all."""

    low: float
    high: float
    category: str | None


@dataclass(frozen=True)
class _List:
    """Products a tool returned; `category` as in `_Limit`."""

    products: list[dict[str, Any]]
    category: str | None = None


@dataclass
class _State:
    ctx: CallContext
    thread_id: str | None
    language: str
    message: str                        # the visitor's
    message_id: str | None
    window_cut: bool
    start_cart: dict[str, Any]
    summary: dict[str, Any] | None      # what a yes in this turn agrees to
    agreed_again: set[str] = field(default_factory=set)  # products the shop asked about
    catalog: list[dict[str, Any]] | None = None
    clicked: str = ""                   # what the visitor changed since the agent's last reply
    notes: dict[str, str] = field(default_factory=dict)     # the same for earlier turns
    #: The cart at the start with the agent's own changes and nothing else. What the live cart
    #: has beyond it, the visitor clicked.
    without_clicks: dict[str, tuple[str, int]] = field(default_factory=dict)

    # what the tools did, and is not posted yet
    changes: list[str] = field(default_factory=list)
    receipts: list[tuple[dict[str, Any], str | None]] = field(default_factory=list)
    lists: list[_List] = field(default_factory=list)
    looked_up: list[dict[str, Any]] = field(default_factory=list)
    show_cart: bool = False
    #: Beside an empty cart, show the latest order if any, but not if this turn emptied it.
    order_if_empty: bool = False
    show_order: bool = False            # the latest order, or that there is none
    show_address: bool = False          # the address on file, or that there is none
    address_saved: bool = False
    ask_order: bool = False
    #: The additions held (`_before_add`): the cart's line and how many, by product.
    ask_again: dict[str, tuple[dict[str, Any], int]] = field(default_factory=dict)
    #: A `place_order` was held because the visitor said no to the open question for the order.
    refused: bool = False
    #: "Which one?" for something to take out, open when the visitor wrote his message …
    open_which: _OpenWhich | None = None
    which_first: bool = False           # … and a `place_order` was held for it
    which_due: bool = False             # the same, and nothing was posted since
    which_asked: _OpenWhich | None = None       # the same, asked in this turn

    # who writes the reply (`_alone`)
    acted: bool = False
    declared: bool = False              # a message was declared to be about cart, order, address
    nothing_left: bool = False          # a message had no other words
    called: set[str] = field(default_factory=set)       # the tools the agent called

    # the whole turn
    changed: set[str] = field(default_factory=set)      # products whose cart line changed
    fewer: set[str] = field(default_factory=set)        # … of which the agent took any out
    added: set[str] = field(default_factory=set)        # those of them that the agent added
    taken_out: set[str] = field(default_factory=set)
    cleared: set[str] = field(default_factory=set)      # what the cart held before a clear
    results: dict[str, dict[str, Any]] = field(default_factory=dict)
    limits: list[_Limit] = field(default_factory=list)
    selected: bool = False              # a tool returned a list of products
    product_result: bool = False        # a product tool returned something
    looked_at: set[str] = field(default_factory=set)    # products looked up one by one
    product_texts: list[str] = field(default_factory=list)
    figures: set[float] = field(default_factory=set)    # averages, highest and lowest prices
    orders: list[dict[str, Any]] = field(default_factory=list)
    order_address: str | None = None
    order_unknown: bool = False         # `place_order` ran and has not answered
    cart_unknown: bool = False          # the same for a call that changes the cart

    ask: _Ask | None = None             # the agent's latest question that can be asked
    ask_shown: bool = False             # it is in the latest message
    #: How many of a product the agent said last, in an offer without a fault or in a held call.
    said_numbers: dict[str, int] = field(default_factory=dict)
    #: Numbers of an offer that are not those of the visitor's message, once the agent was told.
    doubted: set[tuple[str, int]] = field(default_factory=set)

    #: The shop's question that the visitor's whole message says yes to, if nothing was clicked
    #: since: the message before his, if it has no other question. Else empty.
    said_yes_to: str = ""
    said_both: bool = False             # … with "both", which fits an offer of two only
    yes_told: bool = False              # the agent was told so, which it is once in a turn

    # what was posted
    sending: _Draft | None = None
    posted_ids: set[str] = field(default_factory=set)
    said: set[str] = field(default_factory=set)
    shown_lines: set[str] = field(default_factory=set)
    shown_products: set[str] = field(default_factory=set)

    # the one rewrite
    rewrite_used: bool = False
    rewriting: _Check | None = None


class ShopTurnPolicy:
    """The storefront's rules for a turn. One object serves all turns.

    `record` is where a measured run keeps the checks and the replies
    (`turn_record.TurnRecorder`); `None` keeps nothing."""

    def __init__(self, services: Any, checks: ShopChecks, *, record: Any = None) -> None:
        self._services = services
        self._checks = checks
        self._record = record

    # ── the start: what the agent sees (§3.6 a) ──

    def start(
        self, ctx: CallContext, run_ctx: dict[str, Any], thread_msgs: list[dict[str, Any]],
        *, window_cut: bool,
    ) -> _State:
        visitors = [m for m in thread_msgs if m.get("role") != "assistant"]
        agents = [m for m in thread_msgs if m.get("role") == "assistant"]
        asked = visitors[-1] if visitors else {}
        latest = agents[-1] if agents else {}
        cart = self._services.get_cart(ctx)
        summary = self._services.get_shown_summary(ctx)
        if summary is None or not latest or summary["messageId"] != latest.get("msgId"):
            summary = None      # not the agent's latest message, so no yes can mean it
        earlier = thread_msgs[:thread_msgs.index(asked)] if asked in thread_msgs else []
        before = earlier[-1] if earlier else None
        clicked = self._clicked_since(before, summary, cart)
        question, said = (before or {}).get("text") or "", asked.get("text") or ""
        both = says_both(said)
        return _State(
            ctx=ctx, thread_id=run_ctx.get("threadId"), language=run_ctx.get("language") or "en",
            message=asked.get("text") or "", message_id=asked.get("msgId"),
            window_cut=window_cut, start_cart=cart, summary=summary,
            agreed_again=self._asked_about(
                cart, latest.get("text") or "", asked.get("text") or ""),
            clicked=clicked or "",
            said_yes_to=question if (clicked == "" and question.count("?") == 1
                                     and (both or is_clear_yes(said))) else "",
            said_both=both,
            open_which=self._open_which(earlier, said),
            notes=_earlier_clicks(thread_msgs),
            without_clicks=_cart_quantities(cart["items"]),
        )

    @staticmethod
    def _clicked_since(
        before: dict[str, Any] | None, summary: dict[str, Any] | None, cart: dict[str, Any],
    ) -> str | None:
        """What the visitor changed in the cart since the agent's last reply, in words; empty
        for nothing, and `None` when nobody can say.

        A reply holds the cart of its turn's start with the agent's own changes (`agentCart`),
        so a click during that turn counts too, and an order is no removal. A message of
        `POST /checkout` holds none: there it is the summary it showed. If the message before
        the visitor's is not the agent's, a turn failed or still runs, and what differs may be
        the agent's doing."""
        if before is None or before.get("role") != "assistant":
            return None
        try:
            stored = before.get("agentCart")
            shown = json.loads(stored) if stored is not None else summary
            lines = None if shown is None else shown["lines"]
            return None if lines is None else _changes_between(
                _cart_quantities(lines), _cart_quantities(cart["items"]))
        except (ValueError, KeyError, TypeError):
            _log.exception("the cart stored with a reply could not be read")
            return None

    @staticmethod
    def _asked_about(cart: dict[str, Any], text: str, answer: str) -> set[str]:
        """The products of the cart for which `text`, the agent's latest message, ends in a
        question of the shop that `answer` settles: whether to add more, how many (of one
        product or of several), or which of some products, if the answer picks this one. In any
        language, with any numbers."""
        def ending(question: str, **parts: str) -> re.Match[str] | None:
            pattern = re.escape(question)
            for name, part in parts.items():
                pattern = pattern.replace(re.escape(f"{{{name}}}"), part)
            return re.search(rf"(?:^|\n){pattern}\s*\Z", text)

        def among(items: str, item: str, last: str) -> bool:
            return bool(re.search(
                rf"(?:^|, |{re.escape(last)}){item}(?:, |{re.escape(last)}|$)", items))
        found = set()
        for texts in TEXTS.values():
            which = ending(texts["ask_which"], names="(?P<names>.+)")
            picked = _chosen(re.split(f", |{re.escape(texts['or'])}", which["names"]),
                             answer) if which else set()
            more = ending(texts["ask_add_more"], have=".+", products="(?P<products>.+)")
            each = ending(texts["ask_how_many_each"], names="(?P<names>.+)")
            for line in cart["items"]:
                name = re.escape(line["name"])
                if (line["name"] in picked or ending(texts["ask_how_many"], name=name)
                        or ending(texts["ask_again"], name=name, have=r"\d+", quantity=r"\d+")
                        or more and among(more["products"], re.escape(texts["more"]).replace(
                            r"\{quantity\}", r"\d+").replace(r"\{name\}", name), texts["and"])
                        or each and among(each["names"], name, texts["and"])):
                    found.add(line["productId"])
        return found

    @staticmethod
    def _open_which(earlier: list[dict[str, Any]], answer: str) -> _OpenWhich | None:
        """The question which product to take out that the agent's last reply left open, unless
        a message of the visitor since, `answer` or one whose turn failed, leaves all in the cart.
        Who names one of the products leaves not all in. Messages of `POST /checkout` may stand
        between: they store no cart."""
        since = [answer]
        for message in reversed(earlier):
            if message.get("role") != "assistant":
                since.append(message.get("text") or "")
                continue
            if message.get("agentCart") is None:
                continue
            try:
                stored = json.loads(message["agentCart"])
                which, lines = stored.get("which"), _cart_quantities(stored["lines"])
                if which is None:
                    return None
                named = set().union(*(_name_words(lines[key][0]) for key in which["products"]))
                if any(leaves_all_in(text) and named.isdisjoint(
                        re.findall(r"\w+", unaccented(text))) for text in since):
                    return None
                return _OpenWhich(
                    which["question"], {key: lines[key][1] for key in which["products"]},
                    which.get("wished", False))
            except (ValueError, KeyError, TypeError, AttributeError):
                _log.exception("the question stored with a reply could not be read")
                return None
        return None

    @staticmethod
    def _asks_which_to_remove(state: _State, kind: str | None, question: str | None,
                              cart: dict[str, tuple[str, int]]) -> _OpenWhich | None:
        """The question which product to take out, if this reply asks it or an earlier one of
        this turn did, and the agent took nothing out that it can mean; what it added after the
        question closes it unless the wish was in words. "Which one?" can be about something else,
        so one of these must hold: it asks again about products of the open one, and the cart has
        as many of them as then; the agent declared that the message is about the cart (§3.6 d1),
        all that it names is in there, and the visitor does not want more; or his message has a
        word for taking out. After an order was held for it, it is open no more: one question
        holds one order."""
        found, named = state.which_asked, None
        if kind == "which":
            named = list(state.open_which.quantities)
        elif kind == "ask" and (state.ask.kind == "which"
                                or state.ask.kind == "how_many" and not state.ask.products):
            named = [product["productId"] for product in state.ask.products]
        elif kind is None and question:             # the shop's, in place of a faulty one
            named = list(state.results)
        if named is not None:
            ids = {key for key in named or cart if cart.get(key, ("", 0))[1] > 0}
            again = (state.open_which is not None and ids <= set(state.open_which.quantities)
                     and all(cart.get(key, ("", 0))[1] >= quantity for key, quantity
                             in state.open_which.quantities.items()))
            declared = (state.declared and ids.issuperset(named)
                        and not wants_more(state.message))
            wished = wants_something_out(state.message)
            found = _OpenWhich(question, {key: cart[key][1] for key in cart if key in ids},
                               wished or again and state.open_which.wished
                               ) if ids and (again or declared or wished) else None
        if found is None or state.which_first:
            return None
        answers = state.changed if named is None and not found.wished else state.fewer
        return found if answers.isdisjoint(found.quantities) else None

    @staticmethod
    def _which_to_remove(state: _State, cart: dict[str, Any]) -> str | None:
        """That question, while the cart has as many as then of every product it can mean, and
        the agent took none of them out. One added answers it only if he had not asked in words
        for something to be taken out: then that wish stays."""
        if state.open_which is None or not state.open_which.quantities.keys().isdisjoint(
                state.fewer if state.open_which.wished else state.changed):
            return None
        now = {line["productId"]: line["quantity"] for line in cart["items"]}
        return None if any(now.get(key, 0) < quantity for key, quantity
                           in state.open_which.quantities.items()) else state.open_which.question

    def context(self, state: _State) -> dict[str, Any]:
        """What the cart holds, what the visitor changed in it by clicking since the agent's
        last reply, the open question, and whether the window cut the thread. No ids: the cart
        must not authorise a write (K-058). No amounts: only the shop writes about them."""
        shown: dict[str, Any] = {"cart": {"items": [
            {"name": line["name"], "quantity": line["quantity"]}
            for line in state.start_cart["items"]]}}
        if state.clicked:
            shown["cartChangedByCustomer"] = _CLICKED.format(changes=state.clicked)
        if state.summary is not None:
            shown["pendingQuestion"] = order_question(state.summary["address"], state.language)
        if state.window_cut:
            shown["earlierMessagesNotShown"] = True
        return shown

    def notes(self, state: _State) -> dict[str, str]:
        """What the visitor changed by clicking before earlier messages, where it happened."""
        return state.notes

    def schemas(self, state: _State, offered: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """`post_message` with what the agent declares about its message (§3.6 d1). None of it
        is required, because refusing a message for want of it would cost a call; only an offer
        without its numbers is worth one (`_wrong_numbers`)."""
        return [_declaring(schema) if schema["function"]["name"] == "post_message" else schema
                for schema in offered]

    # ── tool calls (§3.2, §3.6 b) ──

    def before_call(self, state: _State, call: ToolCall) -> Hold | dict[str, Any] | None:
        state.called.add(call.name)
        if call.name == "place_order":
            return self._before_order(state)
        if call.name in ("add_to_cart", "remove_from_cart"):
            quantity = call.arguments.get("quantity")
            if quantity is not None and not _is_quantity(quantity):
                return Hold(_BAD_QUANTITY, "quantity")
        if call.name == "add_to_cart":
            held = self._before_add(state, call.arguments)
            if held is not None:
                return held
        if call.name == "clear_cart":
            cart = self._services.get_cart(state.ctx)
            state.cleared = {line["productId"] for line in cart["items"]}
        if call.name in ("add_to_cart", "remove_from_cart", "clear_cart"):
            state.cart_unknown = True
        return None

    def _before_order(self, state: _State) -> Hold | dict[str, Any]:
        """The rules of §3.2. The one way out that lets the call run returns the summary the
        visitor agreed to: `place_order(shown=None)` would order without any confirmation."""
        state.acted = True
        if state.orders:
            return Hold(_ALREADY_ORDERED, "already placed in this turn")
        cart = self._services.get_cart(state.ctx)
        address = self._address(state)
        if not cart["items"]:
            state.show_cart = state.order_if_empty = True
            state.ask_order = False
            return Hold(_NOTHING_TO_ORDER, "cart is empty")
        if state.summary is not None and is_clear_refusal(state.message):
            state.show_cart = state.refused = True
            return Hold(_SAID_NO, _REFUSED)
        if self._which_to_remove(state, cart):
            state.which_first = state.which_due = True
            return Hold(_WHICH_FIRST, _WHICH_OPEN)
        if address is not None and self._agreed(state, cart, address):
            state.ask_order = False
            state.order_address, state.order_unknown = address, True
            return {"shown": state.summary}
        state.show_cart = state.ask_order = True
        if address is None:
            return Hold(_NO_ADDRESS, _ADDRESS_MISSING)
        return Hold(_ASK_FIRST, "not confirmed")

    @staticmethod
    def _same(summary: dict[str, Any], cart: dict[str, Any], address: str | None) -> bool:
        """Whether `summary` shows exactly this cart, with today's prices, and address."""
        def compared(shown: dict[str, Any]) -> tuple[Any, ...]:
            lines = sorted(shown["lines"], key=lambda line: line["productId"])
            return lines, shown["subtotal"], shown["shipping"], shown["total"], shown["address"]
        now = shown_summary(cart, address, summary["messageId"])
        return now is not None and compared(summary) == compared(now)

    def _agreed(self, state: _State, cart: dict[str, Any], address: str) -> bool:
        """Whether the visitor's message can agree to an order of `cart` to `address`: both
        are what the agent's latest message showed. An address that was missing there may
        come from the message itself, word for word."""
        summary = state.summary
        if summary is None or state.posted_ids:
            return False
        if self._same(summary, cart, address):
            return True
        return (summary["address"] is None and self._same(summary, cart, None)
                and _contains(state.message, address))

    def _before_add(self, state: _State, arguments: dict[str, Any]) -> Hold | None:
        """Hold more of a product that was in the cart before this message, unless the visitor
        named it, or agreed to the shop's question about it, or it was taken out since."""
        product_id = arguments.get("productId")
        line = next((line for line in state.start_cart["items"]
                     if line["productId"] == product_id), None)
        if (line is None or product_id in state.taken_out or product_id in state.agreed_again
                or self._names(state, line["name"])):
            return None
        state.acted = True
        # Without a number it takes none back that the agent gave; alone it means 1.
        quantity = arguments.get("quantity") or state.said_numbers.get(product_id, 1)
        state.said_numbers[product_id] = quantity
        state.ask_again[product_id] = line, quantity
        if state.ask is not None and product_id in state.ask.numbers:
            state.ask.numbers[product_id] = quantity
        return Hold(_ALREADY_IN_CART.format(name=line["name"]), "already in the cart")

    def _names(self, state: _State, name: str) -> bool:
        """Whether the visitor's message has a word of `name` of three letters or more, apart
        from the full names of other products."""
        rest = unaccented(state.message)
        for other in sorted((p["name"] for p in self._catalog(state)), key=len, reverse=True):
            if other != name:
                words = map(re.escape, re.findall(r"\w+", unaccented(other)))
                rest = re.sub(rf"\b{r'[\W_]+'.join(words)}\b", " ", rest)
        return not _name_words(name).isdisjoint(re.findall(r"\w+", rest))

    def after_call(self, state: _State, call: ToolCall, result: str) -> None:
        state.cart_unknown = False
        answer = _json(result)
        handler = {
            "add_to_cart": self._added, "remove_from_cart": self._removed,
            "clear_cart": self._cleared, "view_cart": self._viewed,
            "view_order": self._viewed_order, "get_profile": self._viewed_address,
            "save_profile": self._saved, "place_order": self._ordered,
            "lookup_product_fact": self._looked_up,
            "filter_products": self._listed, "query_graph_data": self._queried,
        }.get(call.name)
        if handler is not None:
            handler(state, call.arguments, answer, result)
        state.product_texts += _categories(answer)

    @staticmethod
    def _count_own(state: _State, line: dict[str, Any], change: int | None) -> None:
        """Count a change of the agent to the product of `line`; `None`: it took all out."""
        _name, had = state.without_clicks.get(line["productId"], ("", 0))
        state.without_clicks[line["productId"]] = (
            line["name"], 0 if change is None else max(had + change, 0))

    def _added(self, state: _State, arguments: dict[str, Any], answer: dict[str, Any],
               _result: str) -> None:
        if not answer.get("found"):
            return
        self._change(state, answer["productId"], texts_of(state.language)["added"].format(
            quantity=arguments.get("quantity") or 1, name=answer["name"]))
        self._count_own(state, answer, arguments.get("quantity") or 1)
        state.added.add(answer["productId"])
        state.agreed_again.discard(answer["productId"])     # one yes, one addition

    def _removed(self, state: _State, arguments: dict[str, Any], answer: dict[str, Any],
                 _result: str) -> None:
        if not answer.get("found"):
            return
        if "quantity" not in answer:        # it was not in the cart: that is all to show
            state.acted = state.show_cart = True
            return
        texts, left, asked = texts_of(state.language), answer["quantity"], arguments.get("quantity")
        state.fewer.add(answer["productId"])
        if left <= 0:
            state.taken_out.add(answer["productId"])
            state.added.discard(answer["productId"])
        self._count_own(state, answer, None if asked is None else -asked)
        # `left` is below zero by as much as was asked for in excess.
        self._change(state, answer["productId"], (
            texts["removed_line"].format(name=answer["name"]) if asked is None
            else texts["removed"].format(quantity=asked + min(left, 0), name=answer["name"])))

    def _cleared(self, state: _State, _arguments: Any, _answer: Any, _result: str) -> None:
        state.acted = state.show_cart = True
        state.without_clicks = {}
        if state.cleared:
            self._settle(state, state.cleared)
            state.changes.append(texts_of(state.language)["cleared"])
            state.changed |= state.cleared
            state.fewer |= state.cleared
            state.taken_out |= state.cleared
            state.added -= state.cleared

    def _change(self, state: _State, product_id: str, line: str) -> None:
        state.changes.append(line)
        state.changed.add(product_id)
        state.acted = state.show_cart = True
        self._settle(state, {product_id})

    @staticmethod
    def _settle(state: _State, changed: set[str]) -> None:
        """What the agent asked about these products before it changed them is answered. Of an
        offer the other products stay."""
        ask = state.ask
        if ask is None or changed.isdisjoint(product["productId"] for product in ask.products):
            return
        left = [product for product in ask.products if product["productId"] not in changed]
        state.ask = replace(ask, products=left) if left and ask.kind == "add" else None

    def _viewed(self, state: _State, _arguments: Any, _answer: Any, _result: str) -> None:
        state.show_cart = state.order_if_empty = True

    def _viewed_order(self, state: _State, _arguments: Any, _answer: Any, _result: str) -> None:
        state.show_order = True

    def _viewed_address(self, state: _State, _arguments: Any, _answer: Any,
                        _result: str) -> None:
        state.show_address = True

    def _saved(self, state: _State, arguments: dict[str, Any], _answer: Any,
               _result: str) -> None:
        if str(arguments.get("deliveryAddress") or "").strip():     # a name alone shows nothing
            state.acted = state.address_saved = True
            if state.ask is not None and state.ask.kind == "address":
                state.ask = None

    def _ordered(self, state: _State, _arguments: Any, answer: dict[str, Any],
                 result: str) -> None:
        state.order_unknown = False
        if answer:
            state.orders.append(answer)
            for line in answer["lines"]:
                self._count_own(state, line, -line["quantity"])
            state.receipts.append((answer, state.order_address))
            state.show_cart = True      # shown only if something is left in it
            state.ask_order, state.ask_again = False, {}
        else:
            assert result.startswith((ORDER_CART_CHANGED, ORDER_CART_EMPTY))
            # An empty cart is only shown.
            state.show_cart = state.order_if_empty = state.ask_order = True

    def _looked_up(self, state: _State, _arguments: Any, answer: dict[str, Any],
                   _result: str) -> None:
        if not answer.get("found"):
            return
        state.product_result = True
        self._keep_products(state, [answer])
        state.looked_up.append(answer)
        state.looked_at.add(answer["productId"])
        state.product_texts += [
            str(answer[key]) for key in ("tagline", "description")
            if answer.get(key)
        ]
        state.product_texts += [f"{spec['label']}: {spec['value']}"
                                for spec in answer.get("specs") or []]

    def _listed(self, state: _State, arguments: dict[str, Any], answer: dict[str, Any],
                _result: str) -> None:
        products = answer.get("items") or []
        # The answer names the category itself when it exists and nothing in it fits.
        by_category = products and str(arguments.get("category") or "").strip()
        category = products[0]["category"] if by_category else answer.get("category")
        prices = _price_limit(arguments)
        if prices is not None:
            state.limits.append(_Limit(*prices, category))
        if products:
            state.product_result = True
            self._keep_products(state, products)
            state.lists.append(_List(products, category))
            state.selected = True

    def _queried(self, state: _State, _arguments: Any, answer: dict[str, Any],
                 _result: str) -> None:
        """Rows that name products become a list with the catalogue's names and prices. The
        agent may also say their amounts. A whole number is none: prices and averages come as
        decimals, counts do not."""
        rows = answer.get("items")
        if not isinstance(rows, list) or not rows:
            return
        state.product_result = True
        state.figures |= {value for row in rows if isinstance(row, dict)
                          for value in row.values() if type(value) is float}
        named = {key.casefold(): product for product in self._catalog(state)
                 for key in (product["name"], product["productId"])}
        products = [
            named[value.casefold()] for row in rows if isinstance(row, dict)
            for value in row.values() if isinstance(value, str) and value.casefold() in named
        ]
        if products:
            self._keep_products(state, products)
            state.lists.append(_List(products))
            state.selected = True

    @staticmethod
    def _keep_products(state: _State, products: Iterable[dict[str, Any]]) -> None:
        for product in products:
            state.results.setdefault(product["productId"], product)

    @staticmethod
    def _within_limits(state: _State, listed: _List) -> list[dict[str, Any]]:
        """The products of `listed` that the visitor's price limit allows (FR-16), and those
        he calls by their full name. A list keeps to the limits of the whole turn, except
        those for another category. Several limits add up: "under $25 or over $300"."""
        limits = [limit for limit in state.limits
                  if None in (limit.category, listed.category)
                  or limit.category == listed.category]
        return [product for product in listed.products
                if not limits
                or any(limit.low <= product["price"] <= limit.high for limit in limits)
                or _contains(state.message, product["name"])]

    # ── writing a message (§3.6 c, d) ──

    @staticmethod
    def _alone(state: _State) -> str | None:
        """Why the shop writes this turn's reply without the agent's words, or `None`. The
        first that holds, for the whole turn: what the agent declares can silence it and never
        lets it speak."""
        if state.acted or state.cart_unknown or state.order_unknown:
            return "acted"
        if state.declared:
            return "declared"
        if state.called & _LOOKS:
            return "looked"
        return "nothing left" if state.nothing_left else None

    def compose(self, state: _State, arguments: dict[str, Any], *,
                can_retry: bool) -> Post | Retry | None:
        """The message with the agent's words, or `None` when the shop writes the reply alone;
        then `finish` posts it, with everything the turn did."""
        text = arguments.get("text")
        check = _Check("" if text is None else str(text),
                       about=arguments.get("about"), ask=arguments.get("ask"),
                       ask_products=arguments.get("askProducts"))
        previous, state.rewriting = state.rewriting, None
        if previous is not None:
            previous.cut_end = previous.left_out = None     # nothing of that message was shown
            self._write_check(previous, rewrite=check.original)
        check.faults = self._declare(
            state, arguments, can_retry=can_retry and not state.rewrite_used)
        words, check.copied = self._without_copied_labels(check.original)
        if self._alone(state) is not None:
            if wrong := self._to_correct(state, check, can_retry=can_retry):
                return self._ask_rewrite(state, check, wrong)
            return self._keep_back(check, words)
        cart = self._services.get_cart(state.ctx)
        try:
            own = self._before_the_cart(state, check, words)
        except Exception as exc:  # noqa: BLE001 — whatever it is, nobody knows what they are about
            _log.exception("the topic of the agent's words is unknown; they are not shown")
            check.error = f"{type(exc).__name__}: {exc}"
            return self._message(state, cart, words, [], check, rewrite=None)
        if own is None:
            if wrong := self._to_correct(state, check, can_retry=can_retry):
                state.nothing_left = False      # the message written again has other words
                return self._ask_rewrite(state, check, wrong)
            return self._keep_back(check, words)
        check.own = own
        sentences, check.error = self._check_words(state, own, cart)
        check.faults += [
            {"sentence": s.text, "check": f.check, "found": f.found, "message": f.message}
            for s in sentences for f in s.faults]
        if wrong := self._to_correct(state, check, can_retry=can_retry):
            return self._ask_rewrite(state, check, wrong)
        return self._message(state, cart, own, sentences, check, rewrite=None)

    @staticmethod
    def _to_correct(state: _State, check: _Check, *, can_retry: bool) -> list[dict[str, Any]]:
        """The faults for which the message goes back to the agent. One that was agreed to goes
        first and alone, because the agent then adds instead of writing, and it does not use up
        the one rewrite: neither costs the visitor the other."""
        agreed = [f for f in check.faults if f["check"] == _AGREED]
        if agreed and can_retry and not state.yes_told:
            return agreed
        return [f for f in check.faults if f["check"] in _REWRITABLE | {_QUANTITY}
                ] if can_retry and not state.rewrite_used else []

    @staticmethod
    def _ask_rewrite(state: _State, check: _Check, wrong: list[dict[str, Any]]) -> Retry:
        """The message goes back to the agent, and why."""
        state.rewriting = check
        if wrong[0]["check"] == _AGREED:
            state.yes_told = True
            return Retry(wrong[0]["message"])
        state.rewrite_used = True
        faults = [f"- \"{f['sentence'][:_MAX_QUOTED]}\": {f['message']}" if f["sentence"]
                  else f"- {f['message']}" for f in wrong]
        if state.figures and any(f["check"] == "amount" for f in wrong):
            faults.append(_FIGURE_ALONE)
        in_words = any(f["check"] in _REWRITABLE for f in wrong)
        return Retry(_REWRITE.format(faults="\n".join(faults)) + _REWRITE_WORDS * in_words)

    def _declare(self, state: _State, arguments: dict[str, Any], *,
                 can_retry: bool) -> list[dict[str, Any]]:
        """Keep what the agent says about its message (§3.6 d1), and return what is wrong in an
        offer. A value that is not offered counts as none, and a product that the shop does not
        have is left out, as is one that needs no offer (`_just_added`). An offer with a wrong
        number is none: unless the agent says it right after all, the shop asks how many, because
        it must not guess."""
        state.declared = state.declared or arguments.get("about") == _ABOUT_CART
        kind = arguments.get("ask")
        if kind not in ("add", "which", "how_many", "address"):
            return []
        known = {product["productId"]: product for product in self._catalog(state)}
        given = {product_id: numbers for product_id, numbers in _asked_products(
            arguments.get("askProducts")).items() if product_id in known}
        if kind != "add":
            state.ask, state.ask_shown = _Ask(
                kind, [known[product_id] for product_id in given]), False
            return []
        others = self._just_added(state, given) if state.added else []
        products = [known[product_id] for product_id in given if product_id not in others]
        others = [{"sentence": "", "check": _ADDED, "found": known[product_id]["name"],
                   "message": "not offered: the agent added it in this turn"}
                  for product_id in others]
        others += self._agreed_to(state, {p["productId"]: given[p["productId"]] for p in products})
        faults = self._wrong_numbers(state, products, given, can_retry=can_retry)
        if faults:
            state.ask, state.ask_shown = _Ask("how_many", products), False
        elif products:
            numbers = {p["productId"]: min(given[p["productId"]]) for p in products}
            state.ask, state.ask_shown = _Ask("add", products, numbers), False
            state.said_numbers |= numbers
        return others + faults

    def _offered(self, state: _State) -> dict[str, int]:
        """What the question that the visitor has just said yes to offers, by product, in any
        language."""
        ids = {p["name"]: p["productId"] for p in self._catalog(state)} if state.said_yes_to else {}
        if not ids:
            return {}
        name = f"(?:{'|'.join(map(re.escape, sorted(ids, key=len, reverse=True)))})"

        def pattern(text: str, **parts: str) -> str:
            text = re.escape(text)
            for key, part in parts.items():
                text = text.replace(re.escape(f"{{{key}}}"), part)
            return text
        for texts in TEXTS.values():
            new = rf"[1-9]\d* × {name}"
            more = pattern(texts["more"], quantity=r"[1-9]\d*", name=name)
            also = rf"(?:, |{re.escape(texts['and'])})"
            for question in (
                pattern(texts["ask_add"].replace("{quantity} × {name}", "{products}"),
                        products=f"(?P<products>{new}(?:{also}{new})*)"),
                pattern(texts["ask_add_more"], have=".+",
                        products=f"(?P<products>(?:{more}|{new})(?:{also}(?:{more}|{new}))*)"),
                pattern(texts["ask_again"], have=r"\d+", name=f"(?P<name>{name})",
                        quantity=r"(?P<quantity>\d+)"),
            ):
                match = re.search(rf"(?:^|\n){question}\s*\Z", state.said_yes_to)
                if match and "name" in match.groupdict():
                    return {} if state.said_both else {ids[match["name"]]: int(match["quantity"])}
                if match:
                    items = pattern(texts["more"], quantity=r"(\d+)", name=f"({name})")
                    found = re.findall(rf"{items}|(\d+) × ({name})", match["products"])
                    return {} if state.said_both and len(found) != 2 else {
                        ids[a or b]: int(m or n) for m, a, n, b in found}
        return {}

    def _just_added(self, state: _State, given: dict[str, set[Any]]) -> list[str]:
        """The products of an offer that the agent added in this turn. A yes would add them
        twice, so they are not offered, unless with the offer the cart has no more than the
        visitor is known to want: what he said yes to, or the number before the name in his
        message, of several the lowest. If he wrote none, nobody can say that one is missing;
        he sees the cart and can."""
        cart = {line["productId"]: line["quantity"]
                for line in self._services.get_cart(state.ctx)["items"]}
        before = {line["productId"]: line["quantity"] for line in state.start_cart["items"]}
        names = {p["productId"]: p["name"] for p in self._catalog(state)}
        in_message, agreed = self._written_numbers(state), self._offered(state)

        def wanted(key: str) -> int:
            if key in agreed:
                return before.get(key, 0) + agreed[key]
            return min(in_message.get(names[key], {0}))
        return [key for key, numbers in given.items() if key in state.added
                and cart.get(key, 0) + max((n for n in numbers if n), default=1) > wanted(key)]

    def _agreed_to(self, state: _State, given: dict[str, set[Any]]) -> list[dict[str, Any]]:
        """The fault of an offer that asks again for what the visitor has just said yes to: a
        product of it, with the same number or none, and none with another number. The agent is
        told all that is left of the yes: what neither it nor a click has changed since. Not once it
        has asked something else, how many above all: then the number
        that he agreed to may be the wrong one."""
        if not state.said_yes_to or (state.ask is not None and state.ask.kind != "add"):
            return []
        cart = {line["productId"]: line["quantity"]
                for line in self._services.get_cart(state.ctx)["items"]}
        before = {line["productId"]: line["quantity"] for line in state.start_cart["items"]}
        left = {key: number for key, number in self._offered(state).items()
                if key not in state.changed and cart.get(key, 0) == before.get(key, 0)}
        again = [key for key in given if key in left]
        if not again or any(not given[key] <= {left[key], None} for key in again):
            return []
        names = {p["productId"]: p["name"] for p in self._catalog(state)}
        texts = texts_of("en")
        products = in_one_line([
            (texts["more"] if key in before else "{quantity} × {name}").format(
                quantity=number, name=names[key]) for key, number in left.items()], texts["and"])
        return [{"sentence": "", "check": _AGREED,
                 "found": in_one_line([names[key] for key in left], texts["and"]),
                 "message": _SAID_YES.format(products=products)}]

    def _wrong_numbers(self, state: _State, products: list[dict[str, Any]],
                       given: dict[str, set[Any]], *, can_retry: bool) -> list[dict[str, Any]]:
        """The products of an offer without one right number, or with another one than stands
        before their name in the visitor's message. That one the agent may insist on, by saying
        it again: the message can also speak of others than it wants. Of a product in the cart it
        may name the total, so nothing is compared there."""
        in_cart = {line["productId"] for line in self._services.get_cart(state.ctx)["items"]}
        in_message = self._written_numbers(state)
        faults = []
        for product in products:
            key, name = product["productId"], product["name"]
            says = set() if key in in_cart else in_message.get(name, set())
            written = in_one_line([f"{number} × {name}" for number in sorted(says)], " and ")
            [quantity, *others] = given[key]
            if others or quantity is None:
                message = _NO_NUMBER.format(name=name) + (
                    _THEY_WROTE.format(written=written) if says else "")
            elif says and quantity not in says and (key, quantity) not in state.doubted:
                message = _OTHER_NUMBER.format(quantity=quantity, name=name, written=written)
                if can_retry:
                    state.doubted.add((key, quantity))
            else:
                continue
            faults.append({"sentence": "", "check": _QUANTITY, "found": name, "message": message})
        return faults

    def _written_numbers(self, state: _State) -> dict[str, set[int]]:
        """The numbers that stand just before the full name of a product in the visitor's
        message, as in "2 <name>" or "2x <name>", by that name. The names are read from left to
        right, the longest first, so a number at the end of one is not taken for the next."""
        names = {unaccented(p["name"]): p["name"] for p in self._catalog(state)}
        any_name = "|".join(map(re.escape, sorted(names, key=len, reverse=True)))
        found: dict[str, set[int]] = {}
        for match in re.finditer(rf"{_NUMBER_BEFORE}(?<!\w)(?P<name>{any_name})(?=s?\b)",
                                 unaccented(state.message)) if names else ():
            if match["number"]:
                found.setdefault(names[match["name"]], set()).add(int(match["number"]))
        return found

    def _keep_back(self, check: _Check, own: str) -> None:
        """The shop writes the reply alone: keep the agent's words for the record only."""
        check.left_out, check.cut_end = own.strip() or None, None
        self._write_check(check, rewrite=None)

    def _before_the_cart(self, state: _State, check: _Check, own: str) -> str | None:
        """`own` up to the first sentence about the visitor's cart, order or address, or `None`
        when the shop has to answer instead: nothing is left, and what was cut was a statement,
        or there is neither a product nor a question to show in its place. Of "The shop has none,
        so I can't add one to your cart." the first half stays."""
        written, sentences, ends, shown = split_sentences(own), [], {}, ""
        for n, sentence in enumerate(written):
            said, span = sentence.text, own[sentence.start:sentence.end]
            if (lack := only_the_lack(said)) is not None:
                span, (said, ends[n]) = span.replace(said, lack[0], 1), lack
            sentences.append(Sentence(said, len(shown), len(shown) + len(span)))
            shown += span
        kept, cut = before_the_cart(
            [s.text for s in sentences], product_result=state.product_result,
            declared_product=check.about == "product", shortened=ends)
        gone = [end for n, end in ends.items() if n < kept]
        if kept == len(sentences):
            check.cut_end = "\n".join(gone) or None
            return shown
        gone.append(own[written[kept].start:].strip())
        rest = self._cut(shown, sentences, [n >= kept for n in range(len(sentences))])
        cart = state.start_cart         # only what is asked about a product can depend on it
        if not rest and (cut == "statement" or not (
                self._facts(state, cart)[0] or self._agents_question(state, cart))):
            state.nothing_left = True
            return None
        check.left_out, check.cut_end = (
            (None, "\n".join(gone)) if rest else (own.strip(), None))
        return rest

    def _message(
        self, state: _State, cart: dict[str, Any], own: str, sentences: list[Sentence],
        check: _Check | None, *, rewrite: str | None, only_facts: bool = False,
    ) -> Post | None:
        """The message from the facts not yet posted, the sound sentences of `own` and the
        shop's question. `None` when the turn has nothing new to say."""
        cut = self._to_cut(sentences)
        removed = [s.text for s, goes in zip(sentences, cut, strict=True) if goes]
        unchecked = check is not None and check.error is not None
        if unchecked:
            # Nobody knows whether the words are right. A message posted before is an answer.
            removed, own = [own], "" if state.posted_ids else texts_of(state.language)["fallback"]
        lost_question = not unchecked and any(_QUESTION_END.search(text) for text in removed)
        own = self._cut(own, sentences, cut) if removed and not unchecked else own
        own = self._without_lines(own, self._shown(state, cart))
        if own in state.said:
            own = ""
        address, alone = self._address(state), self._alone(state)
        kind, question = self._question(state, cart, address)
        replaced = None
        if lost_question:
            question = replaced = question or self._which_product(state)
        if kind in ("order", "address"):
            state.show_cart = True          # a yes orders what stands above the question
        elif not (own or question or state.posted_ids or only_facts) and any(
                fault.of_cart for s in sentences for fault in s.faults):
            # The agent was wrong about the cart, or about its shipping: the shop's own cart
            # answers the question, unless there are other facts.
            state.show_cart = not self._facts(state, cart)[0]
        blocks, shorts, products = self._facts(state, cart, address, kind)
        if check is not None:
            self._write_check(check, rewrite=rewrite, removed=removed, replaced=replaced)
        if (kind == "ask" and state.ask_shown and not (blocks or own)
                or only_facts and alone is None and not blocks):
            return None         # the question is asked already; or nothing was done

        parts = [*blocks, *([own] if own else []), *([question] if question else [])]
        if not parts:
            if state.posted_ids or only_facts:
                return None
            own = texts_of(state.language)["fallback"]
            parts = [own]
        words = "\n\n".join(part for part in (own, question) if part)
        # After a change whose answer was lost, only the live cart can say whether it was made.
        own_cart = (_cart_quantities(cart["items"]) if state.cart_unknown or state.order_unknown
                    else state.without_clicks)
        which = self._asks_which_to_remove(state, kind, question, own_cart)
        post = Post("\n\n".join(parts), *((" | ".join(shorts), words) if blocks
                                          else (None, None)),
                    agent_cart=_stored_cart(
                        own_cart, "" if state.posted_ids else state.clicked, which))
        state.sending = _Draft(
            post=post, own=own, question=question, facts=blocks,
            lines={_plain_line(line) for block in blocks for line in block.splitlines()},
            products=products, address=address, alone=alone,
            asks_for=cart if kind in ("order", "address") else None, open_which=which,
        )
        return post

    def _facts(self, state: _State, cart: dict[str, Any], address: str | None = None,
               kind: str | None = None) -> tuple[list[str], list[str], set[str]]:
        """The blocks not yet posted, their short forms for the model (method note §7.2), and
        the products whose price they show. `address` is the one on file, and `kind` that of the
        question below: the question for the order shows the address itself."""
        texts, blocks, shorts = texts_of(state.language), [], []
        for order, sent_to in state.receipts:
            blocks.append(receipt_block(order, sent_to, state.language))
            shorts.append(texts["facts_receipt"])
        if not state.orders and (
                state.show_order or state.order_if_empty and not cart["items"]
                and not state.changed and "clear_cart" not in state.called):
            latest = self._services.get_current_order(state.ctx)
            if latest is not None or state.show_order:
                blocks.append(last_order_block(latest, state.language))
                shorts.append(texts["facts_last_order" if latest else "facts_no_order"])
        if state.show_cart and (cart["items"] or not state.receipts):
            if state.changes:
                blocks.append("\n".join(state.changes))
                shorts.append("; ".join(state.changes))
            blocks.append(cart_block(cart, state.language))
            shorts.append(texts["facts_cart" if cart["items"] else "facts_empty"])
        said = kind == "order" or any(
            one_line(address) == one_line(sent_to) for _order, sent_to in state.receipts)
        if not said and (state.show_address or state.address_saved):
            blocks.append(address_block(address, state.language))
            shorts.append(texts["facts_no_address" if address is None else
                                "facts_address_saved" if state.address_saved else
                                "facts_address"])

        shown: set[str] = set()
        def new(products: list[dict[str, Any]]) -> list[dict[str, Any]]:
            fresh = []
            for product in products:
                if product["productId"] not in shown | state.shown_products:
                    shown.add(product["productId"])
                    fresh.append(product)
            return fresh

        for listed in state.lists:
            if state.changed.isdisjoint(product["productId"] for product in listed.products):
                self._add_products(
                    new(self._within_limits(state, listed)), "- ", blocks, shorts)
        self._add_products(
            new([p for p in state.looked_up if p["productId"] not in state.changed]),
            "", blocks, shorts)
        return blocks, shorts, shown

    @staticmethod
    def _add_products(products: list[dict[str, Any]], mark: str, blocks: list[str],
                      shorts: list[str]) -> None:
        if products:
            lines = [f"{product['name']}: {money(product['price'])}" for product in products]
            blocks.append("\n".join(f"{mark}{line}" for line in lines))
            shorts.append(", ".join(lines))

    def _question(self, state: _State, cart: dict[str, Any], address: str | None
                  ) -> tuple[str | None, str | None]:
        """What the shop has to ask, and its kind. The first that applies: what the last
        `place_order` calls for, which can be the open question which product to take out; the held
        additions, if nothing else happened to the cart, with what the agent offers to add; the
        agent's question; the open question which product to take out, if the reply shows the cart
        or the address, or an address was saved; and likewise the question for the order that was
        open when the turn began, if the agent saved an address, often the one asked for, or
        looked. A clear no has answered both: then no look brings them back, and an address the
        second only if no order was held for the no."""
        if state.order_unknown:
            return None, None
        order = "address" if address is None else "order", order_question(address, state.language)
        if state.ask_order and cart["items"]:
            return order
        which = self._which_to_remove(state, cart)
        if which and state.which_first:
            return "which", which
        if state.which_due and not state.orders:
            # a click has answered it meanwhile, or the agent took something out
            state.show_cart = True
            return order if cart["items"] else (None, None)
        if self._held(state, cart):
            return "again", self._add_question(state, cart)
        asked = self._agents_question(state, cart)
        if asked:
            return "ask", asked
        if which and not state.orders and not is_clear_refusal(state.message) and (
                state.show_cart or state.show_address or state.address_saved
                or state.called & {"view_cart", "get_profile"}):
            return "which", which
        if (state.summary is not None and not state.refused and cart["items"] and not state.orders
                and (state.address_saved or state.called & {"view_cart", "get_profile"}
                     and not is_clear_refusal(state.message))):
            return order
        return None, None

    @staticmethod
    def _held(state: _State, cart: dict[str, Any]) -> list[dict[str, Any]]:
        """The products of the held additions that the shop asks about: those still in the
        cart, if nothing else happened to it."""
        if state.changed or state.orders:
            return []
        in_cart = {line["productId"] for line in cart["items"]}
        return [line for key, (line, _quantity) in state.ask_again.items() if key in in_cart]

    def _add_question(self, state: _State, cart: dict[str, Any]) -> str:
        """One question for the held additions and for what the agent offers to add, each
        product once. For one that is both, the number that the agent said last counts
        (`_before_add`): it was told that the held call added nothing."""
        offer = state.ask if state.ask and state.ask.kind == "add" else _Ask("add", [])
        return add_question(
            [*(line for line in self._held(state, cart)
               if line["productId"] not in offer.numbers), *offer.products],
            {**{key: quantity for key, (_line, quantity) in state.ask_again.items()},
             **offer.numbers}, cart, state.language)

    def _agents_question(self, state: _State, cart: dict[str, Any]) -> str | None:
        """The question that the agent chose, in the shop's words (§3.6 d1)."""
        if state.ask is None:
            return None
        texts, products = texts_of(state.language), state.ask.products
        if state.ask.kind == "address":
            return texts["ask_new_address"]
        if state.ask.kind == "which" or not products:
            return self._which_of([product["name"] for product in products], texts)
        if state.ask.kind == "how_many":
            return how_many_question([product["name"] for product in products], state.language)
        return self._add_question(state, cart)

    @staticmethod
    def _which_of(names: list[str], texts: dict[str, str]) -> str:
        if not names or len(names) > _MAX_NAMED:
            return texts["ask_which_any"]
        return texts["ask_which"].format(names=in_one_line(names, texts["or"]))

    def _which_product(self, state: _State) -> str | None:
        """In place of a faulty question, when the shop has none of its own to ask."""
        names = [product["name"] for product in state.results.values()]
        return self._which_of(names, texts_of(state.language)) if names else None

    @staticmethod
    def _without_copied_labels(text: str) -> tuple[str, list[str]]:
        """`text` without lines that begin like the shop's own (method note §7.2)."""
        kept, copied = [], []
        for line in text.splitlines(keepends=True):
            if _COPIED_LABEL.match(line.lstrip()):
                copied.append(line.strip())
            else:
                kept.append(line)
        return "".join(kept), copied

    def _shown(self, state: _State, cart: dict[str, Any]) -> set[str]:
        """The lines that the shop shows in this turn, in the form of `_plain_line`."""
        blocks, _shorts, _products = self._facts(state, cart)
        return state.shown_lines | {
            _plain_line(line) for block in blocks for line in block.splitlines()}

    def _check_words(
        self, state: _State, own: str, cart: dict[str, Any],
    ) -> tuple[list[Sentence], str | None]:
        """The sentences of `own` with their faults. The lines that only repeat the shop's are
        read with the rest, so that a list is judged as a whole; they are not posted, so a fault
        of their own does not count. If the check itself fails: no sentences, and what was
        raised. A broken check must not cost the visitor the answer."""
        gone = self._repeats(own, self._shown(state, cart))
        starts = list(accumulate((len(line) for line in own.splitlines(keepends=True)), initial=0))
        facts = self._turn_facts(state, cart)
        try:
            checked = self._checks.check_reply(own, facts)
        except Exception as exc:  # noqa: BLE001 — whatever it is, the words stay unchecked
            _log.exception("the check of the agent's words failed; they are not shown")
            return [], f"{type(exc).__name__}: {exc}"
        sentences = []
        for s in checked:
            whole = own[s.start:s.end]
            first = s.start + len(whole) - len(whole.lstrip())
            in_shops = bisect_right(starts, first) - 1 in gone
            sentences.append(replace(s, faults=()) if in_shops else s)
        return sentences, None

    @staticmethod
    def _repeats(own: str, facts: set[str]) -> set[int]:
        """The numbers of the lines of `own` that are in `facts`, and of a heading with nothing
        left under it."""
        lines = own.splitlines()
        plain = [_plain_line(line) for line in lines]
        gone = {n for n, text in enumerate(plain) if text and text in facts}
        in_list = [n in gone or bool(_LIST_MARK.match(_MARKS.sub("", line)))
                   for n, line in enumerate(lines)]
        heading, lost = None, False     # the last line with words that stays; if one below it went
        for n, text in enumerate([*plain, None]):
            if n in gone:
                lost = True
            elif text != "":
                if lost and heading is not None and (text is None or not in_list[n]) and (
                        lines[heading].rstrip(" *_`~").endswith(":")):
                    gone.add(heading)
                heading, lost = n, False
        return gone

    @classmethod
    def _without_lines(cls, own: str, facts: set[str]) -> str:
        """`own` without the lines that `_repeats` finds."""
        gone = cls._repeats(own, facts)
        kept = [line for n, line in enumerate(own.splitlines()) if n not in gone]
        return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()

    @staticmethod
    def _to_cut(sentences: list[Sentence]) -> list[bool]:
        """Which sentences go: the faulty ones, and those beside them that say nothing without
        them: a mere yes, no or nothing before an untrue statement, which would repeat it, and
        a "That's because …" after any."""
        cut = [bool(s.faults) for s in sentences]
        for n, sentence in enumerate(sentences):
            if any(fault.check in _UNTRUE for fault in sentence.faults):
                for before in range(n - 1, -1, -1):         # "Yes! It is!"
                    if not is_mere_answer(sentences[before].text):
                        break
                    cut[before] = True
            if n and cut[n - 1] and _LEANS_BACK.match(unaccented(sentence.text)):
                cut[n] = True
        return cut

    @staticmethod
    def _cut(own: str, sentences: list[Sentence], cut: list[bool]) -> str:
        """`own` without the sentences to `cut`. The lines and paragraphs of the rest stay, and
        a heading goes with the last thing under it."""
        kept: list[tuple[str, str]] = []      # (white space before, sentence)
        gap, lost = "", False
        for sentence, goes in zip(sentences, cut, strict=True):
            whole = own[sentence.start:sentence.end]
            core = whole.strip()
            before = whole[:len(whole) - len(whole.lstrip())]
            after = whole[len(whole.rstrip()):] if core else ""
            gap = max(gap, before, key=lambda g: g.count("\n"))
            if goes or not core:
                lost = lost or goes
            else:
                if lost and "\n\n" in gap and kept and kept[-1][1].endswith(":"):
                    gap = max(gap, kept.pop()[0], key=lambda g: g.count("\n"))
                kept.append((gap, core))
                gap, lost = "", False
            gap = max(gap, after, key=lambda g: g.count("\n"))
        if lost and kept and kept[-1][1].endswith(":"):
            kept.pop()
        return "".join((space or " ") + core for space, core in kept).strip()

    def _turn_facts(self, state: _State, cart: dict[str, Any]) -> TurnFacts:
        """What the agent's words are held against. The latest order counts as known: the
        visitor may ask about it."""
        latest = self._services.get_current_order(state.ctx)
        return TurnFacts(
            language=state.language if state.language in LANGUAGES else "en",
            visitor_message=state.message, product_texts=tuple(state.product_texts),
            # Each figure needs a name of its own: the check keeps one price per name.
            prices=tuple([{"name": p["name"], "price": p["price"]}
                          for p in state.results.values()]
                         + [{"name": f"figure {n}", "price": value}
                            for n, value in enumerate(sorted(state.figures))]),
            cart=cart, orders=(latest,) if latest else (),
            selection=state.selected or len(state.looked_at) > 1,
        )

    # ── after a message, and at the end (§3.6 c) ──

    def posted(self, state: _State, post: Post, msg_id: str) -> None:
        """The facts of `post` are shown now. Then what it asks to confirm is stored; if that
        fails, the older summary names an older message, so a yes shows the cart again."""
        draft = state.sending
        assert draft is not None and draft.post is post
        state.sending = None
        state.changes, state.receipts, state.lists, state.looked_up = [], [], [], []
        state.show_cart = state.order_if_empty = state.show_order = False
        state.show_address = state.address_saved = False
        state.ask_order = state.which_due = False
        state.ask_again, state.ask_shown = {}, state.ask is not None
        state.which_asked = draft.open_which
        state.posted_ids.add(msg_id)
        state.shown_products |= draft.products
        state.shown_lines |= draft.lines
        if draft.own:
            state.said.add(draft.own)
        stored = False
        if draft.asks_for is not None:
            summary = shown_summary(draft.asks_for, draft.address, msg_id)
            try:
                stored = self._services.save_shown_summary(state.ctx, summary=summary)
            except Exception:  # noqa: BLE001 — the message stands
                _log.exception("the summary shown in message %s was not stored", msg_id)
            else:
                if not stored:
                    _log.error("no cart for the summary shown in message %s", msg_id)
        if self._record is not None:
            self._record.write(
                "reply", replyId=msg_id, facts=draft.facts, ownWords=draft.own,
                question=draft.question, alone=draft.alone,
                # This message shows the cart, and a yes orders it, or an answer
                # with the missing address does.
                orderQuestionOpen=bool(stored) and draft.address is not None,
                addressQuestionOpen=bool(stored) and draft.address is None,
                removalQuestionOpen=draft.open_which is not None)

    def finish(self, state: _State, *, failed: bool) -> Post | None:
        """The shop's own reply, if this turn's is the shop's alone; else the facts not posted
        yet, with the question if one is due. It can run again after it, or its post, failed. A
        turn that did not fail also says something when
        it has not: the sound part of a message whose rewrite never came, else the fixed
        sentence."""
        if state.sending is not None and self._find_lost_post(state, state.sending):
            return None         # its error ended the turn, so nothing came after it
        check = state.rewriting         # dropped once it is recorded: this can start over
        own, sentences = "", []
        cart, alone = self._services.get_cart(state.ctx), self._alone(state)
        if failed:
            # The change may be saved: the visitor sees the cart, or would ask for it again.
            state.show_cart = state.show_cart or state.cart_unknown
        if check is not None:
            if alone is not None:
                check.left_out = self._without_copied_labels(check.original)[0].strip()
            if alone is not None or failed:
                check.cut_end = None        # the reply shows none of it
            else:
                own = check.own
                sentences, check.error = self._check_words(state, own, cart)
        if alone in ("declared", "nothing left") and not state.called & _LOOKS:
            self._answer_unasked(state, cart)
        post = self._message(state, cart, own, sentences, check, rewrite="", only_facts=failed)
        state.rewriting = None
        return post

    def _answer_unasked(self, state: _State, cart: dict[str, Any]) -> None:
        """The reply is the shop's, and the agent looked at nothing the shop could show: its
        question is the whole reply, with the address on file if it asks for another; else
        whatever there is of the latest order, the cart and the address."""
        on_file = self._address(state) is not None
        if not state.ask_shown and self._agents_question(state, cart) is not None:
            state.show_address = on_file and state.ask.kind == "address"
            return
        state.show_order = self._services.get_current_order(state.ctx) is not None
        state.show_cart = bool(cart["items"]) or not state.show_order
        state.show_address = on_file

    def _find_lost_post(self, state: _State, draft: _Draft) -> bool:
        """Whether `draft` was saved although its answer was lost. Then it is in the thread
        after the visitor's, and must not be posted again."""
        rows = self._services.read_thread(state.ctx, thread_id=state.thread_id)
        ids = [row["msgId"] for row in rows]
        since = ids.index(state.message_id) + 1 if state.message_id in ids else 0
        for row in rows[since:]:
            if (row.get("role") == "assistant" and row["text"] == draft.post.text
                    and row["msgId"] not in state.posted_ids):
                self.posted(state, draft.post, row["msgId"])
                return True
        return False

    # ── recording (§3.10) ──

    def snapshot(self, state: _State) -> dict[str, Any]:
        """Cart, orders and address now. The services give the latest order only."""
        latest = self._services.get_current_order(state.ctx)
        return {"cart": self._services.get_cart(state.ctx),
                "orders": [latest] if latest else [], "address": self._address(state)}

    def _write_check(self, check: _Check, *, rewrite: str | None,
                     removed: Iterable[str] = (), replaced: str | None = None) -> None:
        if self._record is not None:
            self._record.write(
                "check", original=check.original, faults=check.faults, rewrite=rewrite,
                removedSentences=list(removed), copiedLabels=check.copied,
                replacedQuestion=replaced, about=check.about, ask=check.ask,
                askProducts=check.ask_products,
                leftOut=check.left_out, cutEnd=check.cut_end, error=check.error)

    # ── small reads ──

    def _address(self, state: _State) -> str | None:
        address = self._services.get_profile(state.ctx)["deliveryAddress"]
        return address if address and address.strip() else None

    def _catalog(self, state: _State) -> list[dict[str, Any]]:
        """Every product with its price; read once per turn, when first needed."""
        if state.catalog is None:
            state.catalog = self._services.filter_products(
                state.ctx, category=None, min_price=None, max_price=None,
                limit=CATALOG_INDEX_LIMIT)
        return state.catalog
