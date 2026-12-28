"""How the shop's agent takes a turn: `ShopTurnPolicy`, the storefront's `executor.TurnPolicy`
(`docs/plans/cyber-storefront.md` §3.2 and §3.6; method note §7.2).

The agent decides what to do and says it in its own words. Everything that has to be exact is
the shop's: it shows names, prices, cart and orders as facts blocks above the agent's words,
asks the questions a yes will be held to, and holds the calls nobody asked for. The checks of
`shop_checks` run on the agent's words only; the blocks are exact because they are printed
from the services' results.

A reply is `facts blocks`, `the agent's words`, `at most one question of the shop`, in this
order, with a blank line between them.

`ShopTurnPolicy` keeps nothing between turns. All of a turn is in its `_State`.
"""

from __future__ import annotations

import json
import logging
import math
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from .config import CallContext
from .executor import SHOP_LINE_START, Hold, Post, Retry
from .llm import ToolCall
from .querygen import expression_property
from .services import CATALOG_INDEX_LIMIT
from .shop_checks import LANGUAGES, Sentence, ShopChecks, TurnFacts
from .shop_replies import (
    TEXTS,
    cart_block,
    checkout_reply,
    money,
    shown_summary,
    texts_of,
)
from .tools import ORDER_CART_CHANGED, ORDER_CART_EMPTY, coerce_price_bound

_log = logging.getLogger(__name__)

#: More products than this are not listed in "Do you mean …?".
_MAX_NAMED = 5
#: So much of a wrong sentence is quoted back to the model.
_MAX_QUOTED = 300

#: The recorded reason of a `place_order` that ordered nothing for want of an address. The
#: run's reader knows it by this text (`agent_record.NO_ADDRESS` in `salesperson/scripts/`).
_ADDRESS_MISSING = "address missing"

# ── what the model is told ───────────────────────────────────────────────────

_ALREADY_ORDERED = (
    "The order was already placed in this turn, and the customer sees it. "
    "Do not call place_order again."
)
_NOTHING_TO_ORDER = (
    "This call placed no order: the cart is empty, and the shop tells the customer so. It says "
    "nothing about an earlier order. Help the customer choose a product."
)
_JUST_ASKED = (
    "No order was placed. The customer was just asked and has not answered yet. "
    "End your turn and wait for the answer."
)
_NO_ADDRESS = (
    "No order was placed: there is no delivery address. The shop shows the customer the cart "
    "and asks for the address below your words, so do not ask for it or write about it. If the "
    "customer has given an address, save it with save_profile."
)
_ASK_FIRST = (
    "No order was placed yet. The shop shows the customer the cart with the total and the "
    "address, and asks whether to place this order, below your words. So do not ask it and do not "
    "write about it: say something short, answer anything else they asked, and end your turn. "
    "Call place_order again after the customer has agreed, in the next turn."
)
_ALREADY_IN_CART = (
    "Not added: {name} was already in the cart before this message, and the message does not "
    "name it. Do not add it, unless the customer asks for more of it. If nothing else changes "
    "in the cart, the shop asks the customer below your words whether to add more, so do not ask "
    "it yourself."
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
    "Write the whole message again without these mistakes. Copy product names exactly from the "
    "catalog, and use only prices and totals that the tools returned. The shop already shows "
    "names, prices and the cart above your words, so you can say \"it\" instead."
)

# ── reading the agent's words ────────────────────────────────────────────────

_COPIED_LABEL = re.compile(SHOP_LINE_START, re.IGNORECASE)
_MARKS = re.compile(r"[*_`~]+")
_LIST_MARK = re.compile(r"^\s*(?:[-+•‣–—>]|\d{1,2}[.)])\s+")
_QUESTION_END = re.compile(r"\?[\s*_`~\"'”’»)\]]*$")

# The agent's own question for the order counts as the shop's only in one of these forms, on
# text without accents and capitals (`asks_to_order`). A question that is missed is asked twice;
# one taken for the shop's by mistake makes a yes to something else an order. So the list is
# closed: the whole sentence asks for this order and for nothing else, naming it ("Shall I go
# ahead?" and "that order" may be about anything said before). `_HERE` is the saved address.
_HERE = "\ue000"
_ORDER_QUESTIONS = {
    "en": (
        r"(?:(?:great|perfect|ok|okay|so), )?",
        [r"(?:(?:shall|should|may|can) (?:i|we)|(?:do|would) you (?:want|like) me to"
         r"|(?:do you want|would you like|are you ready) to)"
         r" (?:go ahead and |now )?(?:place|submit|complete|confirm|finali[sz]e)"],
        r"(?:the|this|your) order(?: now| for you)?(?: and (?:send|ship|deliver) it)?"
        rf"(?: to (?:this address|{_HERE}))?"),
    "pt-BR": (
        r"(?:(?:otimo|perfeito|certo|entao|pronto|ok), )?",
        [r"(?:posso|podemos|devo|(?:voce )?(?:quer|deseja)) (?:ja )?"
         r"(?:fazer|fechar|confirmar|finalizar|concluir)",
         r"(?:quer|deseja|gostaria) que eu (?:ja )?(?:faca|feche|confirme|finalize|conclua)",
         r"(?:ja )?(?:faco|fecho|confirmo|finalizo|concluo)", r"(?:voce )?confirma"],
        r"(?:o|este|seu|o seu) pedido(?: agora| para voce)?"
        r"(?: e (?:envio|envie|enviar|mando|mande|mandar|entregar))?"
        rf"(?: (?:para|em) (?:este endereco|{_HERE}))?"),
    "es": (
        r"(?:(?:perfecto|genial|listo|bien|entonces|ok), )?",
        [r"(?:(?:puedo|podemos|debo|quieres|quiere|deseas|desea)"
         r"|confirmas? que (?:quieres|quiere|deseas|desea)) (?:ya )?"
         r"(?:hacer|realizar|confirmar|finalizar|completar)",
         r"(?:quieres|quiere|deseas|desea|te gustaria) que (?:ya )?"
         r"(?:haga|realice|confirme|finalice|complete)",
         r"(?:ya )?(?:hago|realizo|confirmo|finalizo|completo)", r"confirmas?"],
        r"(?:el|este|tu|su) pedido(?: ahora| por ti)?(?: y lo (?:envio|envie|mando|mande))?"
        rf"(?: a (?:esta direccion|{_HERE}))?"),
}
_ASKS_TO_ORDER = {
    language: re.compile(rf"(?P<before>.*?){well}¿?(?:{'|'.join(asks)}) {order}\?\s*",
                         re.DOTALL)
    for language, (well, asks, order) in _ORDER_QUESTIONS.items()
}
# The mark of a list item or an option: "-", "2.", "b)", "iii.". With one of them, or "etc.", at
# its end, a line is not finished.
_NUMBER = r"(?:\w|\d\d|[ivx]{2,4})"
_ITEM = re.compile(rf"[-+*•‣–—>#(]|{_NUMBER}[.)]\s")
_UNFINISHED = re.compile(rf"[^\w$]*(?:{_NUMBER}|etc)[.!]")
# Words that offer or ask something else, for which the yes may be meant.
_OFFERS = {
    "en": r"\b(?:i|we) (?:can|could|will|would)\b|\b(?:i|we)'(?:d|ll)\b"
          r"|\byou (?:can|could|may|need|prefer)\b"
          r"|\b(?:do|would|did|are|have) you\b|\bif you\b|\byou'd (?:like|rather|prefer)\b"
          r"|\b(?:shall|should) (?:i|we)\b|\b(?:let me know|tell me)\b"
          r"|\bfeel free\b|\b(?:how|what) about\b|\balternatively\b|\botherwise\b|\binstead\b"
          r"|\b(?:options?|maybe|perhaps|happy to|want|suggest|recommend|reply|say)\b"
          r"|(?:^|[.!]\s+|\n\s*)or\b|\bor[.!]",
    "pt-BR": r"\b(?:posso|podemos|poderia|podia|quer|quiser|deseja|desejar|gostaria|prefere"
             r"|preferir|caso)\b|\bse (?:voce|precisar)\b|\bvoce pode\b|\bque tal\b"
             r"|\bme (?:diga|avise|fale)\b|\be so (?:me )?(?:avisar|dizer|pedir|falar)\b"
             r"|\b(?:fique a vontade|opcao|opcoes|talvez|vou|adiciono|coloco|incluo|mostro|sugiro"
             r"|recomendo|responda)\b|(?:^|[.!]\s+|\n\s*)ou\b|\bou[.!]",
    "es": r"\b(?:puedo|podemos|podria|puedes|puede|quieres|quiere|deseas|desea|prefieres"
          r"|prefiere|gustaria|necesitas|necesita)\b|\bsi (?:lo|te|le|gustas|gusta)\b"
          r"|\b(?:dime|digame|avisame|aviseme)\b|\bque tal\b"
          r"|\b(?:opcion|opciones|tal vez|quizas?|voy a|agrego|anado|pongo|muestro|sugiero"
          r"|recomiendo|responde)\b"
          r"|(?:^|[.!]\s+|\n\s*)o\b",
}
# Words that make a sentence about the address something else than the question for it.
_NOT_THE_QUESTION = {
    "en": r"\b(?:before|after|else|too|also|more|another|other|add|remove|change|cancel)\b",
    "pt-BR": r"\b(?:antes|depois|mais|outr\w+|tambem|adicion\w+|remov\w+|mud\w+|alter\w+"
             r"|cancel\w+)\b",
    "es": r"\b(?:antes|despues|mas|otr\w+|tambien|agreg\w+|anad\w+|quit\w+|cambi\w+"
          r"|cancel\w+)\b",
}
_ASKS_ADDRESS = {
    "en": (r"\bwhere\b.*\b(?:send|ship|deliver)|\baddress\b",
           r"\b(?:tell|give|send|share|provide|need|let me know|type|enter)\b.*\baddress\b"),
    "pt-BR": (r"\bonde\b.*\b(?:entreg|envi|mand)\w*|\bendereco\b",
              r"\b(?:diga|informe|passe|mande|envie|preciso|compartilhe|escreva)\b.*\bendereco\b"),
    "es": (r"\bdonde\b.*\b(?:entreg|envi|mand)\w*|\bdireccion\b",
           r"\b(?:dime|dame|indica\w*|pasame|envia\w*|necesito|comparte|escribe)\b"
           r".*\bdireccion\b"),
}


def _fold(text: str) -> str:
    """Lower case without accents."""
    decomposed = unicodedata.normalize("NFD", text.casefold())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def asks_to_order(own: str, language: str, address: str | None) -> bool:
    """Whether a yes to the agent's words `own` can only mean this order: they end in one of
    the plain questions for it, and all before that is finished sentences without another
    question or an offer. `own` is without the lines that the shop shows itself."""
    language = language if language in TEXTS else "en"
    text = _MARKS.sub("", re.sub(r"(?m)^\s*\*\s", "- ", _fold(own))).replace("’", "'")
    if address:
        text = text.replace(_fold(_one_line(address)), _HERE)
        shown = _fold(texts_of(language)["address"]).format(address=_HERE)
        text = "\n".join(line for line in text.splitlines() if line.strip() != shown)
    found = _ASKS_TO_ORDER[language].fullmatch(text)
    if found is None:
        return False
    before = found["before"]
    if re.search(r"[?¿؟？…]|\.\.", before) or re.search(_OFFERS[language], before):
        return False
    return all(line[-1] in ".!" and not _ITEM.match(line)
               and not _UNFINISHED.fullmatch(line.split()[-1])
               for line in map(str.strip, before.splitlines()) if line)


def _tokens(text: str) -> list[str]:
    """The words and numbers of `text`, ignoring case, spacing and punctuation."""
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())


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


def _one_line(text: str | None) -> str:
    return " ".join((text or "").split())


def _plain_line(line: str) -> str:
    """A line without its list mark, bold marks and spacing, to compare it with a fact."""
    text = _LIST_MARK.sub("", _MARKS.sub("", line))
    text = re.sub(r"(?<=\d)\s*[x×]\s+", " × ", text, flags=re.IGNORECASE)
    return _one_line(text).casefold()


def _json(result: str) -> dict[str, Any]:
    """A tool's JSON answer, or `{}` for one in words."""
    try:
        value = json.loads(result)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


# ── the state of one turn ────────────────────────────────────────────────────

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
    #: Set when it asks whether to add more.
    asks_again: tuple[dict[str, Any], int] | None
    address: str | None


@dataclass
class _Check:
    """The check of one message, until its line can be recorded (plan §3.10)."""

    original: str
    faults: list[dict[str, str]]
    copied: list[str]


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

    # what the tools did, and is not posted yet
    changes: list[str] = field(default_factory=list)
    receipts: list[tuple[dict[str, Any], str | None]] = field(default_factory=list)
    lists: list[_List] = field(default_factory=list)
    looked_up: list[dict[str, Any]] = field(default_factory=list)
    show_cart: bool = False
    ask_order: bool = False
    ask_again: tuple[dict[str, Any], int] | None = None

    # the whole turn
    changed: set[str] = field(default_factory=set)      # products whose cart line changed
    taken_out: set[str] = field(default_factory=set)
    cleared: set[str] = field(default_factory=set)      # what the cart held before a clear
    results: dict[str, dict[str, Any]] = field(default_factory=dict)
    limits: list[_Limit] = field(default_factory=list)
    selected: bool = False              # a tool returned a list of products
    looked_at: set[str] = field(default_factory=set)    # products looked up one by one
    product_texts: list[str] = field(default_factory=list)
    figures: set[float] = field(default_factory=set)    # averages, highest and lowest prices
    orders: list[dict[str, Any]] = field(default_factory=list)
    order_address: str | None = None
    order_unknown: bool = False         # `place_order` ran and has not answered
    cart_unknown: bool = False          # the same for a call that changes the cart

    # what was posted
    sending: _Draft | None = None
    asked: dict[str, Any] | None = None
    asked_again: set[str] = field(default_factory=set)
    open_again: tuple[dict[str, Any], int] | None = None    # the last question about more
    open: str | None = None     # what the latest message asks: "order" (or the address), "again"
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
        return _State(
            ctx=ctx, thread_id=run_ctx.get("threadId"), language=run_ctx.get("language") or "en",
            message=asked.get("text") or "", message_id=asked.get("msgId"),
            window_cut=window_cut, start_cart=cart, summary=summary,
            agreed_again=self._asked_about(cart, latest.get("text") or ""),
        )

    @staticmethod
    def _asked_about(cart: dict[str, Any], text: str) -> set[str]:
        """The products of the cart for which `text` ends in the shop's own question about
        adding more, in any language and with any numbers."""
        found = set()
        for line in cart["items"]:
            for texts in TEXTS.values():
                pattern = re.escape(texts["ask_again"].format(
                    have="HAVE", name=line["name"], quantity="QUANTITY"))
                pattern = pattern.replace("HAVE", r"\d+").replace("QUANTITY", r"\d+")
                if re.search(rf"(?:^|\n){pattern}\s*\Z", text):
                    found.add(line["productId"])
        return found

    def context(self, state: _State) -> dict[str, Any]:
        """The cart in words, the open question and whether the window cut the thread. No
        ids: the cart must not authorise a write (K-058)."""
        cart = state.start_cart
        shown: dict[str, Any] = {"cart": {
            "items": [{"name": line["name"], "quantity": line["quantity"]}
                      for line in cart["items"]],
            **{key: money(cart[key]) for key in ("subtotal", "shipping", "total")},
        }}
        if state.summary is not None:
            shown["pendingQuestion"] = checkout_reply(
                {**state.summary, "items": state.summary["lines"]},
                state.summary["address"], state.language,
            ).agent_text
        if state.window_cut:
            shown["earlierMessagesNotShown"] = True
        return shown

    # ── tool calls (§3.2, §3.6 b) ──

    def before_call(self, state: _State, call: ToolCall) -> Hold | dict[str, Any] | None:
        if call.name == "place_order":
            return self._before_order(state)
        if call.name in ("add_to_cart", "remove_from_cart"):
            quantity = call.arguments.get("quantity")
            if quantity is not None and (type(quantity) is not int or quantity < 1):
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
        if state.orders:
            return Hold(_ALREADY_ORDERED, "already placed in this turn")
        cart = self._services.get_cart(state.ctx)
        address = self._address(state)
        if not cart["items"]:
            state.show_cart, state.ask_order = True, False
            return Hold(_NOTHING_TO_ORDER, "cart is empty")
        if state.asked is not None and self._same(state.asked, cart, address):
            return Hold(_JUST_ASKED, _ADDRESS_MISSING if address is None else "just asked")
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
        if product_id not in state.asked_again:
            state.ask_again = (line, arguments.get("quantity") or 1)
        return Hold(_ALREADY_IN_CART.format(name=line["name"]), "already in the cart")

    def _names(self, state: _State, name: str) -> bool:
        """Whether the visitor's message has a word of `name` of three letters or more, apart
        from the full names of other products. "Pro" is none: Portuguese says it for "para o"."""
        rest = _fold(state.message)
        for other in sorted((p["name"] for p in self._catalog(state)), key=len, reverse=True):
            if other != name:
                words = map(re.escape, re.findall(r"\w+", _fold(other)))
                rest = re.sub(rf"\b{r'[\W_]+'.join(words)}\b", " ", rest)
        letters = re.compile(r"[^\W\d_]{3,}")
        words = set(letters.findall(_fold(name))) - {"pro"}
        return not words.isdisjoint(re.findall(r"\w+", rest))

    def after_call(self, state: _State, call: ToolCall, result: str) -> None:
        state.cart_unknown = False
        answer = _json(result)
        handler = {
            "add_to_cart": self._added, "remove_from_cart": self._removed,
            "clear_cart": self._cleared, "view_cart": self._viewed,
            "place_order": self._ordered, "lookup_product_fact": self._looked_up,
            "filter_products": self._listed, "query_graph_data": self._queried,
        }.get(call.name)
        if handler is not None:
            handler(state, call.arguments, answer, result)
        state.product_texts += _categories(answer)

    def _added(self, state: _State, arguments: dict[str, Any], answer: dict[str, Any],
               _result: str) -> None:
        if not answer.get("found"):
            return
        self._change(state, answer["productId"], texts_of(state.language)["added"].format(
            quantity=arguments.get("quantity") or 1, name=answer["name"]))
        state.agreed_again.discard(answer["productId"])     # one yes, one addition

    def _removed(self, state: _State, arguments: dict[str, Any], answer: dict[str, Any],
                 _result: str) -> None:
        if not answer.get("found") or "quantity" not in answer:     # it was not in the cart
            return
        texts, left, asked = texts_of(state.language), answer["quantity"], arguments.get("quantity")
        if left <= 0:
            state.taken_out.add(answer["productId"])
        # `left` is below zero by as much as was asked for in excess.
        self._change(state, answer["productId"], (
            texts["removed_line"].format(name=answer["name"]) if asked is None
            else texts["removed"].format(quantity=asked + min(left, 0), name=answer["name"])))

    def _cleared(self, state: _State, _arguments: Any, _answer: Any, _result: str) -> None:
        state.show_cart = True
        if state.cleared:
            state.changes.append(texts_of(state.language)["cleared"])
            state.changed |= state.cleared
            state.taken_out |= state.cleared

    @staticmethod
    def _change(state: _State, product_id: str, line: str) -> None:
        state.changes.append(line)
        state.changed.add(product_id)
        state.show_cart = True

    def _viewed(self, state: _State, _arguments: Any, _answer: Any, _result: str) -> None:
        state.show_cart = True

    def _ordered(self, state: _State, _arguments: Any, answer: dict[str, Any],
                 result: str) -> None:
        state.order_unknown = False
        if answer:
            state.orders.append(answer)
            state.receipts.append((answer, state.order_address))
            state.show_cart = True      # shown only if something is left in it
            state.ask_order, state.ask_again = False, None
        else:
            assert result in (ORDER_CART_CHANGED, ORDER_CART_EMPTY)
            state.show_cart = state.ask_order = True    # an empty cart is only shown

    def _looked_up(self, state: _State, _arguments: Any, answer: dict[str, Any],
                   _result: str) -> None:
        if not answer.get("found"):
            return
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

    def compose(self, state: _State, text: str, *, can_retry: bool) -> Post | Retry | None:
        original = "" if text is None else str(text)
        previous, state.rewriting = state.rewriting, None
        if previous is not None:
            self._write_check(previous, rewrite=original)
        cart = self._services.get_cart(state.ctx)
        own, copied = self._without_copied_labels(original)
        own = self._without_facts(state, own, cart)
        sentences = self._checks.check_reply(own, self._turn_facts(state, cart))
        check = _Check(original, [
            {"sentence": s.text, "check": f.check, "found": f.found, "message": f.message}
            for s in sentences for f in s.faults], copied)
        if check.faults and can_retry and not state.rewrite_used:
            state.rewrite_used, state.rewriting = True, check
            faults = [f"- \"{f['sentence'][:_MAX_QUOTED]}\": {f['message']}" for f in check.faults]
            if state.figures and any(f["check"] == "amount" for f in check.faults):
                faults.append(_FIGURE_ALONE)
            return Retry(_REWRITE.format(faults="\n".join(faults)))
        return self._message(state, cart, own, sentences, check, rewrite=None)

    def _message(
        self, state: _State, cart: dict[str, Any], own: str, sentences: list[Sentence],
        check: _Check | None, *, rewrite: str | None, only_facts: bool = False,
    ) -> Post | None:
        """The message from the facts not yet posted, the sound sentences of `own` and the
        shop's question. `None` when the turn has nothing new to say."""
        removed = [s.text for s in sentences if s.faults]
        lost_question = any(_QUESTION_END.search(text) for text in removed)
        own = self._cut(own, sentences) if removed else own.strip()
        if own in state.said:
            own = ""
        address = self._address(state)
        blocks, shorts, products = self._facts(state, cart)
        kind, question = self._question(state, cart, address)
        if question is None and state.open and not state.orders:
            # The visitor answers the latest message, so that one must hold the shop's question.
            moved = state.open == "order" and state.asked["address"] != address
            if blocks or own or moved:
                if state.open == "order":
                    state.show_cart = state.ask_order = True
                else:
                    state.ask_again = state.open_again
                blocks, shorts, products = self._facts(state, cart)
                kind, question = self._question(state, cart, address)
            else:
                lost_question = False       # nothing takes its place: the shop has just asked
        # Not beside an order of this turn: the visitor did not ask for what is left in the cart.
        if question is None and cart["items"] and not state.orders and not state.order_unknown:
            shown = cart_block(cart, state.language).splitlines()
            words = self._without_lines(own, state.shown_lines | set(map(_plain_line, shown)))
            if asks_to_order(words, state.language, address):
                # The agent asks by itself. A yes may only order what this message shows.
                own, state.show_cart, state.ask_order = words, True, True
                blocks, shorts, products = self._facts(state, cart)
                kind, question = self._question(state, cart, address)
        # What takes the place of a faulty question is the shop's own: a yes must answer that.
        if question is not None and not lost_question and kind in ("order", "address") and (
                self._asks(kind, own, state.language, address)):
            # The address in the agent's words may be there as the one not to use. Only the shop's
            # whole question, copied at the end, shows it as clearly as the shop's own line.
            question = None if kind == "address" or own.endswith(question) else (
                texts_of(state.language)["address"].format(address=_one_line(address)))
        replaced = None
        if lost_question:
            question = replaced = question or self._which_product(state)
        if not (blocks or own or question or state.posted_ids or only_facts) and any(
                fault.of_cart for s in sentences for fault in s.faults):
            # The agent was wrong about the cart twice: the shop's own answers the question.
            state.show_cart = True
            blocks, shorts, products = self._facts(state, cart)
        if check is not None:
            self._write_check(check, rewrite=rewrite, removed=removed, replaced=replaced)

        parts = [*blocks, *([own] if own else []), *([question] if question else [])]
        if not parts:
            if state.posted_ids or only_facts:
                return None
            own = texts_of(state.language)["fallback"]
            parts = [own]
        words = "\n\n".join(part for part in (own, question) if part)
        post = Post("\n\n".join(parts), *((" | ".join(shorts), words) if blocks
                                          else (None, None)))
        state.sending = _Draft(
            post=post, own=own, question=question, facts=blocks,
            lines={_plain_line(line) for block in blocks for line in block.splitlines()},
            products=products, address=address,
            asks_for=cart if kind in ("order", "address") else None,
            asks_again=state.ask_again if kind == "again" else None,
        )
        return post

    def _facts(self, state: _State, cart: dict[str, Any]
               ) -> tuple[list[str], list[str], set[str]]:
        """The blocks not yet posted, their short forms for the model (method note §7.2), and
        the products whose price they show."""
        texts, blocks, shorts = texts_of(state.language), [], []
        for order, address in state.receipts:
            lines = order["lines"]
            amounts = cart_block({**order, "items": lines}, state.language).splitlines()[1:]
            blocks.append("\n".join([
                texts["receipt"], *amounts,
                texts["address"].format(address=_one_line(address))]))
            shorts.append(texts["facts_receipt"].format(
                lines=", ".join(f"{line['quantity']} × {line['name']}" for line in lines),
                total=money(order["total"])))
        if state.show_cart and (cart["items"] or not state.receipts):
            if state.changes:
                blocks.append("\n".join(state.changes))
                shorts.append("; ".join(state.changes))
            reply = checkout_reply(cart, None, state.language)
            blocks.append(cart_block(cart, state.language))
            shorts.append(reply.shop_facts)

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
        """What the shop has to ask, and its kind: the last `place_order` result first, then a
        held addition, if nothing else happened to the cart."""
        if state.order_unknown:
            return None, None
        if state.ask_order and cart["items"]:
            return ("address" if address is None else "order",
                    checkout_reply(cart, address, state.language).agent_text)
        if state.ask_again and not state.changed and not state.orders:
            line, quantity = state.ask_again
            have = next((item["quantity"] for item in cart["items"]
                         if item["productId"] == line["productId"]), 0)
            if have:
                return "again", texts_of(state.language)["ask_again"].format(
                    have=have, name=line["name"], quantity=quantity)
        return None, None

    @staticmethod
    def _which_product(state: _State) -> str | None:
        """In place of a faulty question, when the shop has none of its own to ask."""
        settled = {line["name"] for order in state.orders for line in order["lines"]}
        names = [product["name"] for product_id, product in state.results.items()
                 if product_id not in state.changed and product["name"] not in settled]
        texts = texts_of(state.language)
        if not names:
            return None
        if len(names) > _MAX_NAMED:
            return texts["ask_which_any"]
        listed = ", ".join(names[:-1])
        return texts["ask_which"].format(
            names=f"{listed}{texts['or']}{names[-1]}" if listed else names[-1])

    @staticmethod
    def _asks(kind: str, own: str, language: str, address: str | None) -> bool:
        """Whether the agent's own words already ask what the shop is about to ask: for the
        order (`asks_to_order`) or for the address. A plain sentence may follow the question
        for the address, because no yes can answer that one."""
        if kind == "order":
            return asks_to_order(own, language, address)
        language = language if language in TEXTS else "en"
        text = _MARKS.sub("", _fold(own))
        question, request = _ASKS_ADDRESS[language]
        for sentence in reversed(re.split(r"(?<=[.!?…])\s+|\n+", text)):
            asking = "?" in sentence
            if not re.search(_NOT_THE_QUESTION[language], sentence) and re.search(
                    question if asking else request, sentence):
                return True
            if asking:
                return False
        return False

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

    def _without_facts(self, state: _State, own: str, cart: dict[str, Any]) -> str:
        """`own` without lines that only repeat a line the shop shows."""
        blocks, _shorts, _products = self._facts(state, cart)
        return self._without_lines(own, state.shown_lines | {
            _plain_line(line) for block in blocks for line in block.splitlines()})

    @staticmethod
    def _without_lines(own: str, facts: set[str]) -> str:
        """`own` without the lines in `facts`, nor a heading with nothing left under it."""
        kept: list[str] = []
        dropped = False         # since the last line that was kept
        for line in [*own.splitlines(), ""]:
            plain = _plain_line(line)
            if plain and plain in facts:
                dropped = True
                continue
            if not plain and dropped and kept and kept[-1].rstrip(" *_`~").endswith(":"):
                kept.pop()
            dropped = False
            kept.append(line)
        return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()

    @staticmethod
    def _cut(own: str, sentences: list[Sentence]) -> str:
        """`own` without its faulty sentences. The lines and paragraphs of the rest stay, and
        a heading goes with the last thing under it."""
        kept: list[tuple[str, str]] = []      # (white space before, sentence)
        gap, lost = "", False
        for sentence in sentences:
            whole = own[sentence.start:sentence.end]
            core = whole.strip()
            before = whole[:len(whole) - len(whole.lstrip())]
            after = whole[len(whole.rstrip()):] if core else ""
            gap = max(gap, before, key=lambda g: g.count("\n"))
            if sentence.faults or not core:
                lost = lost or bool(sentence.faults)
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
        """What the agent's words are held against. The latest order counts as known also
        when it is not of this turn: the visitor may ask about it."""
        orders = state.orders
        if not orders:
            latest = self._services.get_current_order(state.ctx)
            orders = [latest] if latest else []
        return TurnFacts(
            language=state.language if state.language in LANGUAGES else "en",
            visitor_message=state.message, product_texts=tuple(state.product_texts),
            # Each figure needs a name of its own: the check keeps one price per name.
            prices=tuple([{"name": p["name"], "price": p["price"]}
                          for p in state.results.values()]
                         + [{"name": f"figure {n}", "price": value}
                            for n, value in enumerate(sorted(state.figures))]),
            cart=cart, orders=tuple(orders),
            cart_shown=state.show_cart and not (state.lists or state.looked_up),
            # What was only looked up to change the cart is no answer about the shop.
            selection=state.selected or len(state.looked_at - state.changed) > 1,
        )

    # ── after a message, and at the end (§3.6 c) ──

    def posted(self, state: _State, post: Post, msg_id: str) -> None:
        """The facts of `post` are shown now. Then what it asks to confirm is stored; if that
        fails, the older summary names an older message, so a yes shows the cart again."""
        draft = state.sending
        assert draft is not None and draft.post is post
        state.sending = None
        state.changes, state.receipts, state.lists, state.looked_up = [], [], [], []
        state.show_cart = state.ask_order = False
        if state.ask_again is not None:
            state.asked_again.add(state.ask_again[0]["productId"])
            state.ask_again = None
        state.open_again = draft.asks_again
        state.open = "order" if draft.asks_for else "again" if draft.asks_again else None
        state.posted_ids.add(msg_id)
        state.shown_products |= draft.products
        state.shown_lines |= draft.lines
        if draft.own:
            state.said.add(draft.own)
        stored = False
        if draft.asks_for is not None:
            state.asked = shown_summary(draft.asks_for, draft.address, msg_id)
            try:
                stored = self._services.save_shown_summary(state.ctx, summary=state.asked)
            except Exception:  # noqa: BLE001 — the message stands
                _log.exception("the summary shown in message %s was not stored", msg_id)
            else:
                if not stored:
                    _log.error("no cart for the summary shown in message %s", msg_id)
        if self._record is not None:
            self._record.write(
                "reply", replyId=msg_id, facts=draft.facts, ownWords=draft.own,
                question=draft.question,
                # Whoever asked: this message shows the cart, and a yes orders it, or an answer
                # with the missing address does.
                orderQuestionOpen=bool(stored) and draft.address is not None,
                addressQuestionOpen=bool(stored) and draft.address is None)

    def finish(self, state: _State, *, failed: bool) -> Post | None:
        """The facts not posted yet, with the question if one is due. A turn that did not
        fail also says something when it has not: the sound part of a message whose rewrite
        never came, else the fixed sentence."""
        if state.sending is not None:
            self._find_lost_post(state, state.sending)
        check, state.rewriting = state.rewriting, None
        own, sentences = "", []
        cart = self._services.get_cart(state.ctx)
        if failed:
            # The change may be saved: the visitor sees the cart, or would ask for it again.
            state.show_cart = state.show_cart or state.cart_unknown
            if check is not None:
                self._write_check(check, rewrite="")
                check = None
        elif check is not None:
            own = self._without_facts(state, self._without_copied_labels(check.original)[0],
                                      cart)
            sentences = self._checks.check_reply(own, self._turn_facts(state, cart))
        return self._message(state, cart, own, sentences, check, rewrite="",
                             only_facts=failed)

    def _find_lost_post(self, state: _State, draft: _Draft) -> None:
        """A message can be saved although its answer was lost. Then it is in the thread after
        the visitor's, and must not be posted again."""
        rows = self._services.read_thread(state.ctx, thread_id=state.thread_id)
        ids = [row["msgId"] for row in rows]
        since = ids.index(state.message_id) + 1 if state.message_id in ids else 0
        for row in rows[since:]:
            if (row.get("role") == "assistant" and row["text"] == draft.post.text
                    and row["msgId"] not in state.posted_ids):
                self.posted(state, draft.post, row["msgId"])
                return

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
                replacedQuestion=replaced)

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
