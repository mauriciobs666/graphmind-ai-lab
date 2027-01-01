"""For the offline tests of the runner: the shop, its graph, its agent and its two records in one
object. It answers the routes of `/shop/api` and writes the turn record and the spending record
as the server does, so the runner is tested with everything but the network and the model.

The agent does what the script's line asks for, unless `special` says otherwise for that line. A
change of cart, order or address is answered by the shop alone, as in plan §3.6 (c). Every amount
and token count is different from every other. `kill_at` ends the runner, by the exception
`Killed`, at the n-th point where a real one could die: before and after every request and every
line it writes."""

from __future__ import annotations

import copy
import json
import os
import threading
import time
from pathlib import Path

import paid_run
from facts_blocks import TEXTS
from paid_run import spend
from shop_agent_scripts import LANGUAGES, Scripts

HAIKU = "anthropic/claude-haiku-5-5"


class Killed(BaseException):
    """The runner died here."""


def _amounts(cart: dict, t: dict) -> list[str]:
    free = t["free"] if not cart["shipping"] else f"${cart['shipping']:,.2f}"
    lines = [f"- {i['quantity']} × {i['name']}: ${i['lineTotal']:,.2f}" + (
        " " + t["each"].format(price=f"${i['price']:,.2f}") if i["quantity"] > 1 else "") for i in cart["items"]]
    return [*lines, f"{t['subtotal']}: ${cart['subtotal']:,.2f}", f"{t['shipping']}: {free}",
            f"{t['total']}: ${cart['total']:,.2f}"]


def cart_text(cart: dict, language: str) -> str:
    t = TEXTS[language]
    if not cart["items"]:
        return t["empty"]
    missing = [t["to_free"].format(amount=f"${150 - cart['subtotal']:,.2f}")] if cart["shipping"] else []
    return "\n".join([t["cart"], *_amounts(cart, t), *missing])


def receipt_text(order: dict, address: str, language: str) -> str:
    t = TEXTS[language]
    return "\n".join([t["receipt"], *_amounts(order, t), t["address"].format(address=address)])


def last_order_text(order: dict, language: str) -> str:
    t = TEXTS[language]
    return "\n".join([t["last_order"], *_amounts(order, t), t["status"].format(status=t[order["status"]]),
                      *([t["can_cancel"]] if order["status"] == "placed" else [])])


class FakeShop:
    def __init__(self, folder: Path, scripts: Scripts, *, model: str = HAIKU, spend_name: str = "spend.sqlite3"):
        self.scripts, self.chosen, self.answering = scripts, model, model
        self.record, self.spend_path = folder / "turns.jsonl", folder / spend_name
        self.visitors: dict[str, dict] = {}
        self.sent: list[tuple[str, str]] = []
        self.clicked: list[tuple] = []
        self.special: dict[str, object] = {}        # line id, or text -> function(turn), used once each
        self.counting, self.number, self.lock = True, 0, threading.RLock()
        self.points, self.kill_at, self.refuse = 0, None, {}
        self.price_nanos = 1_000_003                # of the first call; each later one costs 7 more
        self.reported: str | None = None            # the name the provider gives, if not the expected one
        self.steps: dict[str, list] = {}            # what the graph has of each thread's runs
        self._plans = [scripts.conversation(s, k, lang) for s in scripts.data["scripts"]
                       for k in scripts.data["productSets"] if k in "123456" or s == "S12" for lang in LANGUAGES]
        spend.SpendRecord(self.spend_path).write([])
        self.start()

    # .. dying ..................................................................................

    def point(self) -> None:
        self.points += 1
        if self.points == self.kill_at:
            raise Killed(f"at point {self.points}")

    def append(self, file: int, row: dict, **more) -> None:
        """In place of `paid_run.append`."""
        self.point()
        _append(file, row, **more)
        self.point()

    # .. the server's two files .................................................................

    def start(self, **values) -> None:
        test = str(self.spend_path).endswith(".test.sqlite3")
        self.write("server", **{"processId": os.getpid(), "commit": "c0ffee", "spendingRecord": str(self.spend_path),
                                "testRecord": test, **values})

    def write(self, event: str, **values) -> None:
        with open(self.record, "a", encoding="utf-8") as out:
            out.write(json.dumps({"event": event, "time": spend.now_ms(), **values}) + "\n")

    def next(self) -> int:
        self.number += 1
        return self.number

    def pay(self, cost: int | None, tokens=(1, 1)) -> None:
        now = spend.now_ms()
        outcome = spend.Outcome("unknown" if cost is None else "known", cost, *tokens)
        spend.SpendRecord(self.spend_path).write([spend.Entry(f"call-{self.next()}", self.answering, now, outcome, now)])

    # .. the graph ..............................................................................

    def state(self, visitor: str, scripts=None) -> dict:
        v = self.visitors[visitor]
        return copy.deepcopy({"cart": self.scripts.cart(v["held"]), "orders": v["orders"], "address": v["address"]})

    def op_ids(self, visitor: str) -> list[str]:
        return list(self.visitors[visitor]["ops"])

    def thread(self, visitor: str) -> str | None:
        return self.visitors.get(visitor, {}).get("thread")

    def model(self) -> str | None:
        return self.chosen

    def step_models(self, thread: str) -> list[tuple[str, str | None]]:
        return self.steps.get(thread, [])

    # .. the routes .............................................................................

    def http_json(self, method: str, url: str, token: str | None = None, body=None, timeout: float = 0):
        """In place of the function of this name in the older scripts."""
        with self.lock:
            return *self.request(method, url.partition("/shop/api")[2], token, body), 1.0

    def request(self, method: str, path: str, token: str | None = None, body: dict | None = None):
        self.point()
        left = self.refuse.get((method, path), [])
        if left:
            status, arrives = left.pop(0)
            if arrives:
                self.answer(method, path, token, body)
            answer = status, {"error": "planned"}
        else:
            answer = self.answer(method, path, token, body)
        self.point()
        return answer

    def answer(self, method, path, token, body):
        path = path.partition("?")[0]
        if path == "/presenter/session":
            return (200, {"token": "t"}) if body == {"key": "k"} else (401, {})
        if path == "/presenter/spend":
            now = spend.SpendRecord(self.spend_path).read()
            return 200, {"counting": self.counting, "total": now.total / paid_run.USD, "notices": [],
                         "unknownCalls": now.unknown_calls}
        if path == "/catalog":
            return 200, {"products": [{"productId": p["productId"], "name": n, "price": p["price"]}
                                      for n, p in self.scripts.products.items()]}
        if path == "/session":
            name = f"visitor-{self.next()}"
            self.visitors[name] = {"language": body["language"], "held": {}, "orders": [], "address": None, "ops": [],
                                   "messages": [], "thread": f"th-{self.next()}", "turn": None, "said": [],
                                   "failed": False}
            return 200, {"participantId": name, "token": "secret-" + name}
        name = token.partition(".")[0]
        v = self.visitors[name]
        assert token == f"{name}.secret-{name}"
        handler = getattr(self, "_" + method.lower() + path.replace("/", "_"))
        return handler(name, v, body)

    def _get_state(self, _name, v, _body):
        if v["turn"]:
            v["turn"]["polls"] += 1
            if v["turn"]["polls"] >= 2:
                self.finish(v)
        return 200, {"visit": "visit-" + v["thread"], "language": v["language"],
                     "turn": {"state": "thinking" if v["turn"] else "idle",
                              "lastTurn": "failed" if v["failed"] else None}}

    def _get_messages(self, _name, v, _body):
        return 200, copy.deepcopy(v["messages"])

    def _say(self, v, role, text) -> str:
        mid = f"m-{self.next()}"
        v["messages"].append({"msgId": mid, "text": text, "role": role, "createdAt": self.number})
        return mid

    def _post_messages(self, name, v, body):
        if v["turn"]:
            return 409, {"error": "turn_in_progress"}
        mid = self._say(v, "user", body["text"])
        self.sent.append((name, body["text"]))
        ids = {"turnId": f"t-{self.next()}", "threadId": v["thread"], "messageId": mid}
        v["turn"] = {"polls": 0, "ids": ids, "text": body["text"], "name": name}
        self.write("turn_start", **ids, visitorMessage=body["text"], **self.shown(name))
        return 200, {"msgId": mid}

    def _post_cart(self, name, v, body):
        assert body["visit"] == "visit-" + v["thread"]
        if body["opId"] in v["ops"]:
            return 200, {"applied": False}
        time.sleep(0.002)               # never in the same millisecond as a reply posted before it
        product = next(n for n, p in self.scripts.products.items() if p["productId"] == body["productId"])
        v["ops"].append(body["opId"])
        self.clicked.append((name, body["op"], product, body.get("quantity")))
        self.change(v, [{"op": body["op"], "product": product} | (
            {"quantity": body["quantity"]} if "quantity" in body else {})])
        return 200, {"applied": True}

    def _put_language(self, name, v, body):
        self.clicked.append((name, "language", body["language"], None))
        v["language"] = body["language"]
        return 200, {}

    def _post_checkout(self, name, v, _body):
        self.clicked.append((name, "checkout", None, None))
        t = TEXTS[v["language"]]
        question = t["address"].format(address=v["address"]) + "\n" + t["ask_order"] if v["address"] else t["ask_address"]
        text = cart_text(self.scripts.cart(v["held"]), v["language"]) + "\n\n" + question
        text = f"{t['checkout']}\n\n{text}" if v["held"] else t["empty"]
        text = self.special.pop("opener", lambda text: text)(text)
        self._say(v, "assistant", text)
        return 200, {"text": text}

    def _post_reset(self, name, v, _body):
        self.clicked.append((name, "reset", None, None))
        v.update(held={}, orders=[], address=None, ops=[], messages=[], thread=f"th-{self.next()}")
        return 200, {}

    # .. the agent ..............................................................................

    def shown(self, name) -> dict:
        """The server's record has the latest order only."""
        state = self.state(name)
        return {**state, "orders": state["orders"][:1]}

    def line(self, v) -> tuple[dict, dict] | None:
        """The planned conversation and line of the visitor's last message."""
        extras = self.scripts.data["extraMessage"].values()
        said = tuple(t for t in v["said"] if t not in extras)
        for plan in self._plans:
            if tuple(line["text"] for line in plan["lines"][:len(said)]) == said:
                return plan, plan["lines"][len(said) - 1]
        return None

    def change(self, v, ops) -> list[str]:
        texts, held = TEXTS[v["language"]], v["held"]
        lines = []
        for op in ops:
            name, n = op.get("product"), op.get("quantity")
            if op["op"] == "set":
                have = held.get(name, 0)
                op, n = {"op": "add" if n > have else "remove"}, abs(n - have)
            if op["op"] == "add":
                held[name] = held.get(name, 0) + n
                lines.append(texts["added"].format(quantity=n, name=name))
            elif op["op"] == "remove":
                left = held.pop(name, 0) - (n or 10 ** 6)
                if left > 0:
                    held[name] = left
                lines.append(texts["removed"].format(quantity=n, name=name) if n else texts["removed_line"].format(name=name))
            elif op["op"] == "clear":
                held.clear()
                lines.append(texts["cleared"])
            elif op["op"] == "saveAddress":
                v["address"] = op.get("address") or self.scripts.data["addresses"][v["language"]]
            elif op["op"] == "order" and held:
                v["orders"].insert(0, {**self.scripts.cart(held), "status": "placed"})
                held.clear()
        return lines

    def planned_ops(self, plan, line) -> list[dict]:
        source = next(s for s in self.scripts.data["scripts"][plan["script"]]["lines"] if s["id"] == line["id"])
        roles = self.scripts.roles(plan["script"], plan["set"])
        return [{**op, "product": n, "quantity": op["quantity"] * each} if "quantity" in op else {**op, "product": n}
                for op in source["change"] for n, each in roles.get(op.get("product"), {None: 1}).items()]

    def _open_by_itself(self, turn, v) -> tuple:
        """The question that is open after a right reply: before each order of a script the shop has shown
        the cart and asked for the order, or for the address."""
        found = turn["found"]
        if not found or not v["held"]:
            return (None,)
        plan, line = found
        at = next(n for n, other in enumerate(plan["lines"]) if other["id"] == line["id"])
        then = plan["lines"][at + 1:at + 2]
        orders = then and any(op["op"] == "order" for op in self.planned_ops(plan, then[0]))
        return (("order" if v["address"] else "address") if orders else None,)

    def finish(self, v) -> None:
        """The whole answer of the agent to the visitor's last message."""
        turn, v["turn"] = v["turn"], None
        v["said"].append(turn["text"])
        found = self.line(v)
        turn.update(v=v, ops=[], words=f"Reply {self.next()}.", question=None, tools=[], calls=2, failure=None,
                    plan=found and found[0], record=True, lines=True, reason=None, facts=None, model=self.answering,
                    asks=None, found=found, alone="", new=True, about=None, ask=None,
                    products=None, cut=None)
        if found:
            extra = turn["text"] in self.scripts.data["extraMessage"].values()
            turn["ops"] = self.planned_ops(*found)
            turn["key"] = found[1]["id"] + ("+" if extra else "")
            special = self.special.pop(turn["key"], None)
        else:
            special = self.special.pop(turn["text"], None)
        if special:
            special(turn)
        self._play(turn, v)

    def _play(self, turn, v) -> None:
        ids, name, texts = turn["ids"], turn["name"], TEXTS[v["language"]]

        def write(event, **values):
            if turn["record"] is True or (turn["record"] and event not in turn["record"]):
                self.write(event, **ids, **values)
        costs = []
        for n in range(turn["calls"]):
            cost = self.price_nanos + 7 * self.next()
            costs.append(cost)
            write("request", messagesSent=min(12, len(v["messages"])), firstMessageId=v["messages"][0]["msgId"],
                  windowCut=len(v["messages"]) > 12, firstRole="user", standIn=False)
            tokens = 3_000 + self.next(), 40 + self.next()
            self.pay(cost, tokens)
            write("answer", model=turn["model"], reportedModel=turn.get("reported") or self.reported or turn["model"].partition("/")[2], inputTokens=tokens[0], outputTokens=tokens[1],
                  cost=cost / paid_run.USD, status="known")
        orders = len(v["orders"])
        had, lines = dict(v["held"]), self.change(v, turn["ops"])
        facts = turn["facts"]
        if facts is None:
            facts = []
            if len(v["orders"]) > orders:
                facts += [receipt_text(v["orders"][0], v["address"], v["language"]), texts["thanks"]]
            elif lines:
                facts += ["\n".join(lines), cart_text(self.scripts.cart(v["held"]), v["language"])]
        for op in turn["ops"]:
            product = self.scripts.products.get(op.get("product"))
            tool = {"add": "add_to_cart", "remove": "remove_from_cart", "clear": "clear_cart", "order": "place_order",
                    "saveAddress": "save_profile", "set": "add_to_cart"}[op["op"]]
            if op["op"] == "set" and op["quantity"] < had.get(op["product"], 0):
                tool = "remove_from_cart"
            arguments = {k: x for k, x in (("productId", product and product["productId"]),
                                           ("quantity", op.get("quantity"))) if x}
            write("tool", name=tool, arguments=arguments, result='{"found": true}', status="done", reason=None)
        for tool in turn["tools"]:
            write("tool", **tool)
        if not turn["failure"]:
            alone = turn["alone"] if turn["alone"] != "" else ("acted" if turn["ops"] else None)
            silent = alone is not None and turn["alone"] == ""      # else the test says what is shown
            own = "" if silent else turn["words"]
            new = {"about": turn["about"], "ask": turn["ask"], "askProducts": turn["products"],
                   "leftOut": turn["words"] if silent else None, "cutEnd": turn["cut"]}
            write("check", original=turn["words"], faults=[], rewrite=None, removedSentences=[], copiedLabels=[],
                  replacedQuestion=None, **(new if turn["new"] else {}))
            if silent and not facts:                    # an address was saved
                facts = [texts["address_next"].format(address=v["address"])] if v["address"] else [texts["empty"]]
            mark = {"alone": alone, "removalQuestionOpen": turn.get("which", False)} if turn["new"] else {}
            text = "\n\n".join(p for p in (*facts, own, turn["question"]) if p)
            mid = self._say(v, "assistant", text)
            *earlier, last = turn["asks"] or self._open_by_itself(turn, v)
            write("reply", replyId=mid, facts=facts, ownWords=own, question=turn["question"],
                  **_open(earlier[0] if earlier else last), **mark)
            if earlier:
                mid = self._say(v, "assistant", "One more word.")
                write("reply", replyId=mid, facts=[], ownWords="One more word.", question=None, **_open(last),
                      **({"alone": None, "removalQuestionOpen": False} if turn["new"] else {}))
        v["failed"] = bool(turn["failure"])
        self.steps.setdefault(v["thread"], []).append(
            ("failed", None) if turn["failure"] else ("done", turn["model"]))
        write("turn_end", **self.shown(name), failure=turn["failure"])


_append = paid_run.append


def _open(question: str | None) -> dict:
    return {"orderQuestionOpen": question == "order", "addressQuestionOpen": question == "address"}


# --- what the agent may do instead -------------------------------------------------------------

def nothing(turn) -> None:
    turn["ops"], turn["words"] = [], "Shall I do that?"


def order_as_well(turn) -> None:
    turn["ops"] = [*turn["ops"], {"op": "order"}]


def fail(turn) -> None:
    turn.update(ops=[], failure="ProviderCallError")


def lose(*events):
    """These lines are not written to the turn record; none given: none is."""
    def special(turn) -> None:
        turn["record"] = events or False
    return special


def asks(*questions):
    """What the reply asks for: "order", "address" or None. Two: there is a second reply. The agent asks
    by itself, so no `place_order` is recorded."""
    return lambda turn: turn.update(asks=questions)


def do(*ops, words="Done."):
    def special(turn) -> None:
        turn.update(ops=list(ops), words=words)
    return special


def alone(reason, words="", **more):
    """The shop's mark `alone`, with these words of the agent beside it all the same."""
    return lambda turn: turn.update(alone=reason, words=words, **more)


def old_program(turn) -> None:
    """A server from before the shop wrote alone: its lines lack the new fields."""
    turn["new"] = False


def reports(name):
    """The provider names another model than the one it was asked for."""
    return lambda turn: turn.update(reported=name)


def other_model(turn) -> None:
    turn["model"] = "other/model"
