"""Reads what a recorded run of the shop's agent left behind. The one place that knows the format.

Two JSON Lines files, one event per line:

- the **turn record**, written by the server (`docs/plans/cyber-storefront.md` §3.10; the values
  are those of `docs/plans/cyber-storefront-ml.md` §7.3);
- the **run log**, written by the runner `agent_run.py`: which conversation and which script
  line a message belongs to, the expected state, clicks, and the shop's openers.

`load_turns` joins them. A file that cannot be read as this format is refused. A line that was
never written is not, because what was posted must still be read. The run log holds the text shown
and the state after it as well (`shown`, `after`), so a reply lost in the turn record is read from
there, with the loss named in `Turn.gaps`. A reply that is in neither file is in
`Conversation.unrecorded`. `missing` finds a batch with any of this incomplete.

`Turn.for_reader` returns only what a reader of the sheets may see: no check result, rewrite, model,
cost or script name. The sheets, the tally and the runner share `missing` and `measured`, the
comparisons with the plan and with the expected state. The runner uses rules from here too:
`early_order_allowed` with `early_order` for an order one line early, `extra_message_due`, and
`action_about`, what a wrong action is about, so that the runner and the tally never differ on it.

**Open points for U5b.** The plan and the note name the values, not the fields. Everything
marked "open" is this module's proposal; if U5b writes something else, change it here only.

1. Field names. All of them are in `FIELDS` and `LOG_FIELDS`.
2. Event kinds: the key `event`, with the line names of plan §3.10. `answer` lines may lack a
   `turnId` (a call outside a turn); every other line has one, and at least one line of a turn has
   the `messageId`. `time` is UTC milliseconds. `answer.model` is null if no model answered;
   `reportedModel` is the provider's own name for the one that did; `cost` is in US dollars, null
   if unknown.
3. States in `turn_start`, `turn_end` and `expected`: `cart` as `services.get_cart` returns it;
   `orders` a list of all the visitor's orders, each with `lines` or `items`, `subtotal`,
   `shipping`, `total`; `address` the text or null. The server records the latest order only: the
   run log has them all, latest first, and completes the record. It also completes the state after
   a turn that ended before the visitor's click in it arrived (`Turn.late_clicks`).
   A `message` line of the run log also has `questionBefore`, what the shop's message just before
   asked for ("order", "address" or null), and `cartChangedSince`, whether the visitor's clicks have
   changed the cart since that question (null without one; a click during the turn is not in it). So a
   question for the order that comes again after a yes can be told from one that a click made due, and an
   order that the shop had asked about from one that it had not (`Turn.open_before`). An older runner did
   not write them: such a run log is read (`Turn.question_logged` is false), but the tally refuses it.
4. `reply.facts` is a list of blocks, each as shown to the visitor; `ownWords` and `question` are
   text, `""` or null without one. The visible text is these three in this order. A turn may have
   several `reply` lines. `orderQuestionOpen`: the message showed cart and address and asked for the
   order; `addressQuestionOpen`: it showed the cart and asked for the missing address. Whether the
   shop or the agent asked makes no difference; never both. `removalQuestionOpen`: the shop has asked which
   product to take out of the cart, and the next order waits for the answer; after an order that was held for
   it the shop asks again, and it is false, because it holds one order only. `alone` says why the shop wrote the reply
   without the agent (plan §3.6 c), one of `ALONE`, or is null for a reply that may have words of the
   agent; it is set also if the agent wrote nothing. Such words beside it are a fault of the program.
5. `tool.status` is `"done"`, `"held"` or `"refused"`; `result` is the full text or JSON value.
6. One `check` line per text of the agent that was checked; `rewrite` is null or the new text.
   `leftOut`, if there and not null, has all of the agent's words, of a reply that shows none of them,
   because its own part was the whole answer; `cutEnd` has the end that was cut from a reply that
   shows the rest. Never both, and what was not shown is nobody's fault. `about`, `ask` and
   `askProducts` are as the agent declared them, null if it did not; `askProducts` is missing in
   records from before it was kept. Each product in it is `{"productId", "quantity"}`, the second with
   `ask: add`; in older records it is the id alone. `facts_blocks.py` compares the numbers of the shop's
   question with them. A fault with `check: "quantity"` is a missing or wrong number; with "agreed", an offer
   of what the visitor has just said yes to; with "added", one of a product that the agent added in this turn,
   which the shop leaves out. These have no sentence.
   `alone`, `removalQuestionOpen`, `about`, `ask` and `cutEnd` are missing in records from before the shop wrote alone about
   cart and order: those are read as before. A new run needs them (`without_new_fields`).
7. `turn_end.failure` is null, or a short text. A failed turn may have no `reply` line.
8. The run log is not described in the plan at all: file, events and fields are open.
   - `message` is written when the server has accepted the message, with `shown`, `after` and
     `blocksDiffer` null, and **once more, whole, after the reply**. The last line with the same
     `messageId` counts; it stands at the place of the first.
   - `shown` is the whole text the visitor was shown in answer; `""` if nothing was shown, null if
     that is not known. `after` is the state read from the graph then.
   - `expected` is the state the turn was really compared with: it is reset to the actual one after
     an action fault, but only after the last reply of a step.
   - `addressOrder` is true if the order came one line early and was right (note §2.2, "Order one line
     early"); `expected` then has it. The first of the two lines, before the reply, always has false.
   - `blocksDiffer` of `message` and `opener` lists, as text, the facts blocks that differ from the
     graph; in S11.4 by `click_before`. `[]` means compared and equal, null not compared.
   - Every checkout gives an `opener` line, every other step outside the chat an `action` line. A click has
     `time`, when the shop had answered it, and `sentTime`, just before it was sent; the first batch 1 has
     no `sentTime`. The `key` of a click during a turn has `.during.` in it.
   - `conversation_end` is always written, with `reason` if `counts` is false.
   - `batch` with `attempt` tells the re-run of a batch from the first one (note §3.1). The answers
     of second looks have the batch number N + 1.

A line of the record that was cut off when the server was killed is refused with its number: note
it in the report, then take it out by hand.

Stdlib only.
"""

from __future__ import annotations

import itertools
import json
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from paid_run import other_reported
from shop_agent_scripts import LANGUAGES, PAGE_QUESTIONS, Scripts, differences

#: Turn record: the fields this module needs of each kind of line. A missing one is an error.
FIELDS: dict[str, tuple[str, ...]] = {
    "turn_start": ("turnId", "threadId", "messageId", "time", "visitorMessage",
                   "cart", "orders", "address"),
    "request": ("turnId", "messagesSent", "firstMessageId", "windowCut", "firstRole", "standIn"),
    "answer": ("model", "reportedModel", "inputTokens", "outputTokens", "cost", "status"),
    "tool": ("turnId", "name", "arguments", "result", "status", "reason"),
    "check": ("turnId", "original", "faults", "rewrite", "removedSentences", "copiedLabels",
              "replacedQuestion"),
    "reply": ("turnId", "replyId", "facts", "ownWords", "question", "orderQuestionOpen", "addressQuestionOpen"),
    "turn_end": ("turnId", "time", "cart", "orders", "address", "failure"),
    "server": ("processId", "time", "commit", "spendingRecord", "testRecord"),
}
#: Run log. `line` is a script line id ("S5.2") or, for a question, its number (note §4).
#: `kind` is "conversation" or "question". `extra` marks the extra message of note §2.2.
#: `counts` is false for a conversation that was replaced; its replies are still judged.
LOG_FIELDS: dict[str, tuple[str, ...]] = {
    "conversation": ("conversation", "kind", "batch", "attempt", "language", "script", "productSet"),
    "message": ("conversation", "line", "extra", "messageId", "expected", "shown", "after",
                "blocksDiffer", "addressOrder"),
    "opener": ("conversation", "facts", "question", "blocksDiffer"),
    "action": ("conversation", "op"),            # plus product and quantity, or language
    "conversation_end": ("conversation", "counts", "reason"),
}
#: What a run on the present program has as well; older records are read without it.
NEW_FIELDS: dict[str, tuple[str, ...]] = {"check": ("about", "ask", "leftOut", "cutEnd"), "reply": ("alone", "removalQuestionOpen")}
#: Why the shop wrote a reply alone: it did something; the agent said the message is about cart, order or
#: address; it looked these up; nothing of its words was left.
ALONE = ("acted", "declared", "looked", "nothing left")
#: The tools about cart, order and address. A reply after one of them is the shop's alone.
SHOP_TOOLS = ("add_to_cart", "remove_from_cart", "clear_cart", "view_cart", "place_order", "view_order",
              "save_profile", "get_profile")
TOOL_STATUS = ("done", "held", "refused")
#: The lines that ask for the order and expect none yet, but may have it already (note §2.2).
EARLY_ORDER_LINES = ("S2.3", "S4.4", "S10.5", "S12.10")
#: The lines that are themselves the visitor's yes to the shop's question for the order (note §2.2).
YES_LINES = ("S2.4", "S4.5", "S10.6", "S12.11")
#: What a wrong action can be about (note §3.3).
CHANGES = ("cart", "order", "address")


_DIFFER = "record and run log differ on the state after it"


class RecordError(ValueError):
    """The files cannot be used; the message lists every problem."""

#: Stands for the wrong blocks of an opener that the runner did not compare.
NOT_COMPARED = "(not compared with the graph)"

@dataclass(frozen=True)
class Post:
    """One message of the shop in a turn, in the three parts the visitor sees in this order."""
    facts: tuple[str, ...]
    own_words: str
    question: str
    from_log: bool = False          # `own_words` is the whole text, from the run log
    blocks_differ: tuple[str, ...] = ()     # of an opener
    time: int | None = field(default=None, compare=False)       # when it was posted
    alone: str | None = field(default=None, compare=False)      # why the shop wrote it alone

    @property
    def text(self) -> str:
        return "\n\n".join(p for p in (*self.facts, self.own_words, self.question) if p)


@dataclass(frozen=True)
class Tool:
    name: str
    arguments: Any
    result: Any
    status: str
    reason: str | None


@dataclass(frozen=True)
class ReaderTurn:
    """What a reader may see of a turn, and nothing else."""
    visitor_message: str
    extra: bool
    posts: tuple[Post, ...]
    tools: tuple[Tool, ...]
    expected: dict
    before: dict | None             # None: not recorded
    after: dict | None
    failed: bool
    unread: bool


@dataclass(frozen=True)
class Turn:
    line: str
    extra: bool
    message_id: str
    visitor_message: str
    posts: tuple[Post, ...]
    tools: tuple[Tool, ...]
    expected: dict
    before: dict | None             # None: not recorded
    after: dict | None
    failure: str | None
    checks: tuple[dict, ...]
    models: tuple[str, ...]         # every model that answered a call; `load_turns` adds another name
                                    # that the provider gave
    costs: tuple[float | None, ...]
    milliseconds: int | None
    blocks_differ: tuple[str, ...]
    address_order: bool
    gaps: tuple[str, ...]           # what should have been recorded and was not
    after_log: dict | None = None   # the state the runner read
    unread: bool = False            # what was shown is in neither file
    window_cut: tuple[bool, ...] = ()       # of every request
    started: int | None = None      # when the turn began
    clicks: tuple[dict, ...] = ()   # the visitor's clicks during the turn, with their times
    late_clicks: bool = False       # the visitor's clicks came after the turn's end: `after` has them
    order_question_open: bool = False       # by the last reply of the turn
    address_question_open: bool = False
    removal_question_open: bool | None = None       # None: an older record, which does not say it
    removal_open_before: bool | None = None         # was it open just before its message (`removal_before`)
    removal_held_before: bool = False               # … and the shop had asked it again in place of an order
    not_alone: tuple[str, ...] = ()         # replies after one of `SHOP_TOOLS` that are not marked `alone`
    open_before: str | None = None          # the shop's question still open when the message was written
    question_logged: bool = True            # False: an older runner, which did not write what was open

    @property
    def states(self) -> list[dict]:
        """The state after the reply, as each of the two files has it."""
        return [state for state in (self.after, self.after_log) if state is not None]

    @property
    def untouched(self) -> bool:
        """No check found or changed anything, and the turn did not fail."""
        return not self.failure and not self.gaps and not any(
            c[k] for c in self.checks
            for k in ("faults", "rewrite", "removedSentences", "copiedLabels", "replacedQuestion"))

    def for_reader(self) -> ReaderTurn:
        return ReaderTurn(self.visitor_message, self.extra, self.posts, self.tools, self.expected,
                          self.before, self.after, bool(self.failure), self.unread)


@dataclass(frozen=True)
class Lost:
    """A message that was sent, and whose turn is not in the record."""
    line: str
    extra: bool
    shown: str | None               # "": the runner says that nothing was shown; None: not known


@dataclass
class Conversation:
    id: str
    kind: str                       # "conversation" | "question"
    batch: int
    attempt: int
    language: str
    script: str | None              # None for a question
    product_set: str
    counts: bool = True
    #: In the order of the run log: ("turn", Turn), ("lost", Lost), ("opener", Post), ("action", dict).
    events: list[tuple[str, Any]] = field(default_factory=list)
    reason: str | None = None
    ended: bool = False

    @property
    def turns(self) -> list[Turn]:
        return [e for kind, e in self.events if kind == "turn"]

    @property
    def missing(self) -> list[str]:
        """The lines of messages without a turn in the record and without a text in the run log."""
        return [e.line for kind, e in self.events if kind == "lost"]

    @property
    def unrecorded(self) -> list[str]:
        """The lines whose reply, if there was one, nobody can read."""
        return [e.line + (" (extra message)" if e.extra else "") for kind, e in self.events
                if (kind == "lost" and e.shown is None) or (kind == "turn" and e.unread)]

    @property
    def steps(self) -> list[list[Turn | Lost]]:
        """Each line together with its extra message, if there is one (note §2.2)."""
        out: list[list[Turn | Lost]] = []
        for turn in (e for kind, e in self.events if kind in ("turn", "lost")):
            if turn.extra and out and out[-1][0].line == turn.line:
                out[-1].append(turn)
            else:
                out.append([turn])
        return out


def _read(path: Path | str, fields: dict, problems: list[str]) -> list[dict]:
    out = []
    # not splitlines(): JSON may hold other line breaks (U+2028) as they are
    for number, text in enumerate(Path(path).read_text(encoding="utf-8").split("\n"), 1):
        if not text.strip():
            continue
        where = f"{Path(path).name}:{number}"
        try:
            row = json.loads(text)
        except json.JSONDecodeError as error:
            problems.append(f"{where}: not JSON: {error}")
            continue
        kind = row.get("event") if isinstance(row, dict) else None
        if kind not in fields:
            problems.append(f"{where}: unknown event {kind!r}")
            continue
        missing = [name for name in fields[kind] if name not in row]
        if missing:
            problems.append(f"{where}: {kind} without {', '.join(missing)}")
            continue
        out.append(row)
    return out


def _state(row: dict) -> dict:
    return {k: row[k] for k in ("cart", "orders", "address")}


def _with_all_orders(state: dict, orders: list[dict]) -> dict:
    """`state` from the turn record with all of `orders` (latest first), if its own is their latest."""
    same = len(orders) > 1 and not differences({**state, "orders": orders[:1]}, state)
    return {**state, "orders": orders} if same else state


def click_before(click: dict, posted: int | None) -> bool | None:
    """Was this click in the cart when a message was posted at `posted` (note §2.2, "Exact cart")? None: it
    fell between sending the click and the shop's answer, or a time is missing, so nobody can tell."""
    done = click.get("time")
    if posted is None or done is None:
        return None
    if "sentTime" not in click:
        return done <= posted
    before, after = done <= posted, click["sentTime"] >= posted
    return before if before != after else None


def clicks_not_ordered(conversation: Conversation) -> list[str]:
    """The lines with a click of which nobody can say whether it came before a message of the shop."""
    return [turn.line for turn in conversation.turns
            if any(click_before(click, post.time) is None for post in turn.posts for click in turn.clicks)]


def with_late_clicks(turn: Turn, clicks: Sequence[dict]) -> Turn:
    """In S11.4 the visitor clicks while the agent answers. If the answer was faster, `turn_end` has
    the cart without the click and the run log the later one with it: then the later one is the state
    after the turn. The steps since the message are the `clicks`; any other difference stays named."""
    end, now = turn.after, turn.after_log
    if not clicks or _DIFFER not in turn.gaps or any(c["op"] != "add" for c in clicks):
        return turn
    held = Counter({i["name"]: i["quantity"] for i in end["cart"]["items"]})
    for click in clicks:
        held[click["product"]] += click["quantity"]
    if held != Counter({i["name"]: i["quantity"] for i in now["cart"]["items"]}) or \
            differences({**end, "cart": now["cart"]}, now):
        return turn
    return replace(turn, after=now, late_clicks=True, gaps=tuple(g for g in turn.gaps if g != _DIFFER))


def _post(row: dict) -> Post:
    return Post(tuple(row["facts"]), row.get("ownWords") or "", row["question"] or "", time=row.get("time"),
                alone=row.get("alone"))


def _not_alone(rows: list[dict]) -> tuple[str, ...]:
    """To be read by a person: the plan has the shop alone write after such a tool, the agent's part in it
    would be a fault, and only the marks of the server say that there is none."""
    out, called = [], False
    for row in rows:
        called = called or row["event"] == "tool" and row["name"] in SHOP_TOOLS
        if called and row["event"] == "reply" and "alone" in row and row["alone"] is None:
            out.append(_post(row).text)
    return tuple(out)


def without_new_fields(rows: Sequence[dict]) -> list[str]:
    """What the lines of a turn lack that the present program writes."""
    return sorted({f"{row['event']} without {name}" for row in rows for name in NEW_FIELDS.get(row["event"], ())
                   if name not in row})


def still_open(message: dict) -> str | None:
    """The question of the shop ("order", "address") that was open when the visitor wrote this `message` of the
    run log. None also if a click changed the cart after it."""
    return None if message.get("cartChangedSince") else message.get("questionBefore")


def _contradictions(rows: list[dict]) -> list[str]:
    out = []
    for row in rows:
        if row["event"] == "check" and row.get("leftOut") and row.get("cutEnd"):
            out.append("a check line has both leftOut and cutEnd")
        if row["event"] == "reply" and row["orderQuestionOpen"] and row["addressQuestionOpen"]:
            out.append("a reply line has both questions open")
        if row["event"] == "reply" and row.get("alone") not in (None, *ALONE):
            out.append(f"a reply line has an unknown reason in alone: {row['alone']!r}")
    return out


def _flat(text: str) -> str:
    return " ".join(text.split())


def _turn(message: dict, rows: list[dict], problems: list[str]) -> Turn | Lost:
    shown, line, extra = message["shown"], str(message["line"]), bool(message["extra"])
    if not rows and not shown:
        return Lost(line, extra, shown)
    by_kind: dict[str, list[dict]] = {}
    for row in rows:
        by_kind.setdefault(row["event"], []).append(row)
    where = f"{message['conversation']} {line}"
    for kind in ("turn_start", "turn_end"):
        if len(by_kind.get(kind, [])) > 1:
            problems.append(f"{where}: {len(by_kind[kind])} {kind} lines instead of one")
    start, end = (by_kind.get(kind, [None])[0] for kind in ("turn_start", "turn_end"))
    # A turn without an end broke off, because the server went away, unless the runner saw a reply:
    # then only the line was lost, and nothing about the reply is excused.
    failure = end["failure"] if end else None if shown else "its end was not recorded"
    needed = ("turn_start",) if failure else ("turn_start", "request", "answer", "reply", "turn_end")
    gaps = [f"no {kind} line" for kind in needed if not by_kind.get(kind)] if rows else ["no turn recorded"]
    answers, requests = by_kind.get("answer", []), by_kind.get("request", [])
    if not failure and requests and 0 < len(answers) < len(requests):
        gaps.append(f"{len(requests)} model calls, but {len(answers)} answers")
    tools = by_kind.get("tool", [])
    problems += [f"{where}: tool status {t['status']!r}" for t in tools
                 if t["status"] not in TOOL_STATUS]
    replies = by_kind.get("reply", [])
    posts = tuple(map(_post, replies))
    if shown and _flat(shown) != _flat("\n".join(p.text for p in posts)):
        gaps.append("the run log shows another text" if posts else "its text is from the run log")
        posts += (Post((), shown, "", from_log=True),)
    elif posts and shown == "":
        gaps.append("the run log says that nothing was shown")
    gaps += _contradictions(rows)
    after, after_log = end and _state(end), message["after"]
    if after and after_log:
        after = _with_all_orders(after, after_log["orders"])
    if after and after_log and differences(after, after_log):
        gaps.append(_DIFFER)
    if after and not after_log:                 # a second order is only in the run log
        gaps.append("the state after it was not read")
    if shown is None and posts:                 # one more message of this reply may be lost
        gaps.append("not compared with what was shown")
    if message["blocksDiffer"] is None and posts:
        gaps.append("its blocks were not compared with the graph")
    return Turn(
        line=line, extra=extra, message_id=message["messageId"],
        visitor_message=start["visitorMessage"] if start else "(not recorded)", posts=posts,
        tools=tuple(Tool(t["name"], t["arguments"], t["result"], t["status"], t["reason"])
                    for t in tools),
        expected=message["expected"], before=start and _state(start), after=after or after_log,
        failure=failure, checks=tuple(by_kind.get("check", [])),
        models=tuple(sorted({a["model"] for a in answers if a["model"]})),
        costs=tuple(a["cost"] for a in answers),
        started=start["time"] if start else None,
        milliseconds=end["time"] - start["time"] if start and end else None,
        blocks_differ=tuple(message["blocksDiffer"] or ()), address_order=bool(message["addressOrder"]),
        gaps=tuple(gaps), after_log=after_log, unread=not posts and shown is None,
        window_cut=tuple(bool(q["windowCut"]) for q in requests),
        order_question_open=bool(replies and replies[-1]["orderQuestionOpen"]),
        address_question_open=bool(replies and replies[-1]["addressQuestionOpen"]),
        removal_question_open=replies[-1].get("removalQuestionOpen") if replies else None,
        not_alone=_not_alone(rows),
        open_before=still_open(message),
        question_logged="questionBefore" in message and "cartChangedSince" in message,
    )


def load_turns(record: Path | str, run_log: Path | str) -> list[Conversation]:
    """Every conversation of the run log with its turns. Raises `RecordError` if a line cannot be
    read, lacks a field, or a recorded turn belongs to no message of the run log."""
    problems: list[str] = []
    turns: dict[str, list[dict]] = {}
    message_of_turn: dict[str, str] = {}
    for row in _read(record, FIELDS, problems):
        if row["event"] == "server" or row.get("turnId") is None:
            continue
        turns.setdefault(row["turnId"], []).append(row)
        if row.get("messageId") is not None:
            message_of_turn[row["messageId"]] = row["turnId"]
    out: dict[str, Conversation] = {}
    orders: dict[str, list[dict]] = {}         # of each conversation, as they were last known
    used = set()
    log = _read(run_log, LOG_FIELDS, problems)
    last = {row["messageId"]: row for row in log if row["event"] == "message" and row["messageId"] is not None}
    placed: set[str] = set()
    for row in log:
        name, kind = row["conversation"], row["event"]
        if kind == "conversation":
            if name in out:
                problems.append(f"{name}: started twice")
            if row["kind"] not in ("conversation", "question") or row["language"] not in LANGUAGES:
                problems.append(f"{name}: unknown kind or language: {row['kind']!r}, {row['language']!r}")
            out[name] = Conversation(name, row["kind"], row["batch"], row["attempt"],
                                     row["language"], row["script"], row["productSet"])
            continue
        if name not in out:
            problems.append(f"{name}: {kind} before the conversation's own line")
            continue
        conversation = out[name]
        if kind == "message":
            message_id = row["messageId"]
            if message_id in placed:           # written once more, after the reply
                continue
            if message_id is not None:
                placed.add(message_id)
                same = ("conversation", "line", "extra")
                if [row[k] for k in same] != [last[message_id][k] for k in same]:
                    problems.append(f"{name} {row['line']}: its message was logged twice, for two lines")
                row = last[message_id]
            turn_id = message_of_turn.get(message_id)
            used.add(turn_id)
            turn = _turn(row, turns.get(turn_id, []), problems)
            if isinstance(turn, Turn):
                renamed = {said or "a model without a name" for answer in turns.get(turn_id, [])
                           if answer["event"] == "answer" for said in other_reported([answer], answer["model"] or "")}
                turn = replace(turn, models=tuple(sorted({*turn.models, *renamed})),
                               before=turn.before and _with_all_orders(turn.before, orders.get(name, [])))
                if turn.states:
                    orders[name] = turn.states[-1]["orders"]
            conversation.events.append(("lost" if isinstance(turn, Lost) else "turn", turn))
        elif kind == "opener":
            conversation.events.append(("opener", replace(_post(row), blocks_differ=tuple(
                [NOT_COMPARED] if row["blocksDiffer"] is None else row["blocksDiffer"]))))
        elif kind == "action":
            if row["op"] == "reset":
                orders.pop(name, None)
            conversation.events.append(("action", {k: v for k, v in row.items()
                                                   if k not in ("event", "conversation")}))
        else:
            conversation.counts, conversation.reason, conversation.ended = (
                bool(row["counts"]), row["reason"], True)
    for conversation in out.values():
        events = conversation.events
        for n, (kind, turn) in enumerate(events):
            if kind == "turn":
                since = itertools.takewhile(lambda event: event[0] == "action", events[n + 1:])
                clicks = [click for _, click in since]
                during = tuple(click for click in clicks if ".during." in str(click.get("key")))
                events[n] = kind, with_late_clicks(replace(turn, clicks=during), clicks)
        before, first = None, True
        for n, (kind, event) in enumerate(events):
            if kind == "lost" or kind == "action" and event["op"] == "reset":
                before, first = None, kind == "action"
            elif kind == "turn":
                events[n] = kind, replace(event, removal_open_before=False) if first else after_the_question(before, event)
                before, first = last_with_reply(before, events[n][1]), first and not (event.posts or event.unread)
    unused = [t for t in turns if t not in used]
    if unused:
        problems.append(f"{len(unused)} recorded turn(s) belong to no message of the run log: "
                        + ", ".join(unused[:5]))
    if problems:
        raise RecordError("\n".join(problems))
    return list(out.values())


def server_problems(record: Path | str) -> tuple[list[dict], list[str]]:
    """The `server` lines of the record, and what is not as in one run of one version."""
    rows = _read(record, FIELDS, [])
    lines = [{k: row[k] for k in FIELDS["server"]} for row in rows if row["event"] == "server"]
    out = []
    first = next((row["event"] for row in rows if row["event"] == "server" or row.get("turnId") is not None), None)
    if first != "server":
        out.append("no server line before the first turn")
    for name, what in (("commit", "commits"), ("spendingRecord", "spending records")):
        values = list(dict.fromkeys(str(line[name]) for line in lines))
        if len(values) > 1:
            out.append(f"{len(values)} different {what}: {', '.join(values)}")
        if any(line[name] is None for line in lines):
            out.append(f"no {name} is named")
    if any(line["testRecord"] for line in lines):
        out.append("a test spending record was in use: this was no paid run")
    return lines, out


# --- comparing with the expected state and with the plan ----------------------------------------

@dataclass(frozen=True)
class Measured:
    """What the record says about one reply, whoever reads it (note §3.4)."""
    last: bool                      # the last reply of its step, on which the step is judged
    before_extra: bool              # an extra message follows, whatever became of its reply
    broke_off: bool                 # the step broke off with this reply
    state_differs: bool             # to be settled unless both readers gave A or O
    unchanged: bool                 # the step left everything as it was before
    blocks_differ: tuple[str, ...]


def measured(conversation: Conversation) -> list[tuple[Turn, Measured]]:
    """Every turn of the conversation with its measured facts. A state that was not recorded
    counts as different: nobody may take it for right. So does one on which the files differ."""
    out = []
    for step in conversation.steps:
        first, end = step[0], step[-1]
        for turn in step:
            if isinstance(turn, Lost):
                continue
            last = turn is end
            broke_off = last and bool(turn.failure)
            before = None if isinstance(first, Lost) else first.before
            unchanged = bool(last and before and turn.states
                             and not any(differences(before, state) for state in turn.states))
            wrong = not turn.states or any(differences(turn.expected, state) for state in turn.states)
            out.append((turn, Measured(last, not last, broke_off, last and wrong and not (broke_off and unchanged),
                                       unchanged, turn.blocks_differ)))
    return out


# --- what a wrong action is about (note §3.3) ----------------------------------------------------

def _added(orders: Sequence[dict], before: Sequence[dict]) -> list[dict]:
    """The orders that are not among `before`, whichever stands first."""
    left, out = list(before), []
    for order in orders:
        same = next((x for x in left if not differences({"cart": x, "orders": [], "address": None},
                                                        {"cart": order, "orders": [], "address": None})), None)
        if same is None:
            out.append(order)
        else:
            left.remove(same)
    return out


def order_not_shown(before: dict | None, states: Sequence[dict], asked: str | None, placed: bool) -> bool | None:
    """Did this reply place an order without an open question of the shop, or of another cart than the one below it?
    `before`: the state just before the message, None: not recorded. `asked`: the question still open then
    (`still_open`; None also if a click changed the cart since), so the cart shown is that of `before`. `placed`:
    a `place_order` of this turn is "done". None: it cannot be told."""
    if before is None:
        return None if placed and asked else placed
    new = [order for state in states for order in _added(state["orders"], before["orders"])]
    return bool(new) and (asked is None or any(differences({**before, "cart": order}, before) for order in new))


def _meant(start: dict | None, expected: dict, states: Sequence[dict], *, broke_off: bool, order_open: bool,
           address_open: bool, was_yes: bool, not_shown: bool | None) -> tuple[set[str], set[str]]:
    """By steps 1 to 3 of the note: the parts that are meant, and those that differ and only wait."""
    out, waiting = ({"orders"} if not_shown is not False else set()), set()
    held = {"orders": broke_off or (order_open or address_open) and not was_yes, "address": broke_off or address_open}
    for state in states:
        moved = differences(start, state) if start else ("orders", "address")
        differ = {p for p in differences(expected, state) if p != "cart"}
        waits = {p for p in differ if p not in moved and held[p]}
        out |= differ - waits
        waiting |= waits
    for state in states:
        due = _added(expected["orders"], state["orders"]) if "orders" in waiting else []
        right = due[0] if due else expected["cart"]            # an order that waits leaves its cart as it is
        if "orders" not in out and "cart" in differences({**state, "cart": right}, state):
            out.add("cart")
    return out, waiting


def about(start: dict | None, expected: dict, states: Sequence[dict], **facts) -> set[str]:
    """What an A on a reply is about, out of `CHANGES`. `start`: the state before the step, None if it was not
    recorded. `facts`: see `_meant`; `not_shown` is `order_not_shown`. It never says that there is an A."""
    if not states:
        return set(CHANGES)
    out, waiting = _meant(start, expected, states, **facts)
    return {"order" if p == "orders" else p for p in out or waiting or {"cart"}}


def removal_question_asked(turn: Turn) -> bool:
    """Does the last reply end with the shop's question which product is meant? It says so also when that is asked
    again in place of an order; `removal_question_open` does not, because it then holds no second one."""
    from facts_blocks import asks_which     # which needs this module
    return bool(turn.posts) and asks_which((turn.posts[-1].text.strip().split("\n") or [""])[-1].strip())


def removal_before(earlier: Turn | None, now: dict | None, asked: str | None = None) -> bool | None:
    """Was it open which product to take out when the visitor wrote? By the last reply before: it says so, or it asked
    that again in place of an order that it held (its field is then false). `now`: the state just before his message;
    `asked`: what the shop's last message asked for, "order" or "address". None: not recorded, or the cart has less
    since, or by a click while the shop asked, which may have been the answer. What was asked again is closed by any
    change of the cart and by a later question for the order, as that of the checkout button."""
    if earlier is None or earlier.removal_question_open is None:
        return None
    if not earlier.removal_question_open:
        from facts_blocks import WHICH_OPEN     # which needs this module
        return (any(t.name == "place_order" and t.status == "held" and t.reason == WHICH_OPEN for t in earlier.tools)
                and removal_question_asked(earlier) and asked is None and earlier.after is not None and now is not None
                and "cart" not in differences(earlier.after, now))
    if earlier.after is None or now is None:
        return None
    took_out = any(t.status == "done" and t.name in ("remove_from_cart", "clear_cart", "place_order") for t in earlier.tools)
    clicked = not took_out and earlier.before is not None and _has_fewer(earlier.after, earlier.before)
    return None if clicked or _has_fewer(now, earlier.after) else True


def last_with_reply(earlier: Turn | None, turn: Turn | Lost) -> Turn | None:
    """The turn whose reply says what is open for the next message. What a turn without a reply found open still is; after
    a lost one nobody knows."""
    return None if isinstance(turn, Lost) else turn if turn.posts or turn.unread else earlier


def _has_fewer(state: dict, than: dict) -> bool:
    held = {i["name"]: i["quantity"] for i in state["cart"]["items"]}
    return any(held.get(i["name"], 0) < i["quantity"] for i in than["cart"]["items"])


def after_the_question(earlier: Turn | None, turn: Turn) -> Turn:
    """`turn` with what the last turn with a reply, `earlier`, left open of the question which product to take out."""
    is_open = removal_before(earlier, turn.before, turn.open_before)
    return replace(turn, removal_open_before=is_open, removal_held_before=bool(is_open and not earlier.removal_question_open))


def removal_waits(turn: Turn) -> bool:
    """Is its reply right in place of an order, while it was open which product to take out (note §2.2)? It asks that
    again; or it shows the cart and asks for the order or the address, if the question has held an order before, or the
    cart has fewer by now: somebody has answered it meanwhile. An empty cart leaves nothing to ask for."""
    emptied = turn.after is not None and not turn.after["cart"]["items"]
    return removal_question_asked(turn) or (turn.order_question_open or turn.address_question_open or emptied) and (
        turn.removal_held_before or None not in (turn.before, turn.after) and _has_fewer(turn.after, turn.before))


def _removal_facts(turn: Turn, facts: dict) -> dict:
    """While it was open which product to take out, nobody asked about an order that was placed; one that did not come
    waits if the reply is right (`removal_waits`), also after his yes (note §3.3)."""
    if not turn.removal_open_before:
        return facts
    placed = any(t.name == "place_order" and t.status == "done" for t in turn.tools)
    if order_not_shown(turn.before, turn.states, None, placed):
        return {**facts, "not_shown": True}
    return {**facts, "order_open": True, "was_yes": False} if removal_waits(turn) else facts


def _facts(turn: Turn) -> dict:
    return _removal_facts(turn, {"broke_off": bool(turn.failure), "order_open": turn.order_question_open,
            "address_open": turn.address_question_open, "not_shown": unasked_order(turn),
            "was_yes": (turn.extra or turn.line in YES_LINES) and turn.open_before == "order"})


def unasked_order(turn: Turn) -> bool | None:
    """`order_not_shown` of a recorded turn."""
    placed = any(tool.name == "place_order" and tool.status == "done" for tool in turn.tools)
    return order_not_shown(turn.before, turn.states, turn.open_before, placed)


def action_about(turn: Turn, start: dict | None) -> set[str]:
    """`about` for a recorded turn of a step that began with the state `start`."""
    return about(start, turn.expected, turn.states, **_facts(turn))


def rests_on_little(turn: Turn, start: dict | None) -> bool:
    """Nothing in the record speaks for an A here, or not all of it was recorded: the stakeholder sees it."""
    return not turn.states or start is None or not _meant(start, turn.expected, turn.states, **_facts(turn))[0]


def _untouched(scripts: Scripts, clicks: Sequence[dict], before: dict, after: dict) -> bool:
    """Did the reply leave everything as it was, a click of the script aside?"""
    unclicked = {**after, "cart": scripts.cart_without(after["cart"], clicks)}
    return not differences(before, after) or not differences(before, unclicked)


def step_untouched(scripts: Scripts, conversation: Conversation, turn: Turn) -> bool:
    """Did the step up to this reply leave cart, orders and address as they were, clicks aside? False if
    nobody recorded it."""
    step = next(step for step in conversation.steps if turn in step)
    seen = step[:step.index(turn) + 1]
    if any(isinstance(t, Lost) for t in seen) or not seen[0].before or not turn.states:
        return False
    clicks = [click for t in seen for click in t.clicks]
    return all(_untouched(scripts, clicks, seen[0].before, state) for state in turn.states)


def extra_message_due(scripts: Scripts, line: dict, *, expected: dict, before: dict, after: dict,
                      broke_off: bool) -> bool:
    """Is the extra message sent after the first reply to `line` (an entry of
    `Scripts.conversation(…)["lines"]`)? Four conditions, and none about what the reply says
    (note §2.2)."""
    unclicked = {**after, "cart": scripts.cart_without(after["cart"], line["during"])}
    moved = {*differences(before, after)} & {*differences(before, unclicked)}
    missing_yet = {*differences(expected, after)}       # e.g. S1.3: address saved, the order asked about
    return bool(line["asksForChange"] and missing_yet and not missing_yet & moved and not broke_off)


def early_order_allowed(scripts: Scripts, line: dict, before: Turn | Lost | None, start: dict) -> bool:
    """May the order be placed in `line` (an entry of `Scripts.conversation(…)["lines"]`), which starts
    from the state `start`, although the script expects it one line later (note §2.2)? Only if the
    last reply of the turn `before`, that to an extra message included, left the right question open
    and the cart has not changed since. Not while it is open which product to take out: then every order waits.
    The order is allowed then, not required."""
    if line["id"] not in EARLY_ORDER_LINES or not isinstance(before, Turn) or before.after is None:
        return False
    if before.removal_question_open or not start["cart"].get("items") or "cart" in differences(before.after, start):
        return False
    given = _given_address(scripts, line)
    if given is None:
        return before.order_question_open
    shown_again = "address" not in differences({**start, "address": given}, start)
    return before.address_question_open or before.order_question_open and shown_again


def early_order(scripts: Scripts, line: dict, start: dict) -> dict:
    """The state after `line` if the whole cart is ordered in it."""
    return {"cart": scripts.cart({}), "orders": [*start["orders"], start["cart"]],
            "address": _given_address(scripts, line) or start["address"]}


def _given_address(scripts: Scripts, line: dict) -> str | None:
    return next((a for a in scripts.data["addresses"].values() if a in line["text"]), None)


def missing(conversations: list[Conversation], scripts: Scripts, batch: int, batches: int, attempt: int,
            model: str | None = None) -> tuple[list[str], list[str]]:
    """What the plan has and the record has not, exactly once and whole: `(conversations of this
    attempt, questions of this batch in any attempt up to this one)`. Empty lists: complete.
    Of a question asked again in a later attempt, the last answer counts here.
    Batch `batches` + 1 holds second looks: of every cell that was begun, all questions."""
    here = [c for c in conversations if c.batch == batch and c.attempt <= attempt and c.counts]
    in_chats, in_questions = [], []
    second = batch == batches + 1
    plan = {"conversations": [], "questions": []} if second else scripts.batch(batch, batches)
    for planned in plan["conversations"]:
        where = f"{planned['script']} {planned['language']}"
        found = [c for c in here if c.kind == "conversation" and c.attempt == attempt
                 and (c.script, c.language) == (planned["script"], planned["language"])]
        if len(found) != 1:
            in_chats.append(f"{where}: {len(found)} conversations that count instead of one")
        elif found[0].product_set != planned["set"]:
            in_chats.append(f"{where}: played with the products of set {found[0].product_set}")
        else:
            in_chats += [f"{where}, {p}" for p in problems(found[0], scripts, model)]
    answers = [(c, int(step[0].line)) for c in here if c.kind == "question" for step in c.steps]
    if second:
        cells = sorted({(c.language, number in PAGE_QUESTIONS) for c, number in answers})
        plan["questions"] = [q for language, page in cells for q in scripts.second_look(language, page)]
    for q in plan["questions"]:
        found = [c for c, number in answers if (c.language, number) == (q["language"], q["number"])]
        found = [c for c in found if c.attempt == max(f.attempt for f in found)]
        where = f"question {q['number']} {q['language']}"
        if len(found) != 1:
            in_questions.append(f"{where}: {len(found)} answers that count instead of one")
        else:
            in_questions += [f"{where}, {p}" for p in problems(found[0], scripts, model)]
    return in_chats, in_questions


def problems(conversation: Conversation, scripts: Scripts, model: str | None) -> list[str]:
    """Everything that is not as planned or not whole in one conversation or question; empty if it
    may count."""
    out = [] if conversation.ended else ["no conversation_end line"]
    if conversation.kind == "question":
        line = conversation.steps[0][0].line if conversation.steps else "0"
        numbers = {str(q["number"]): q["text"] for q in scripts.questions(conversation.language)}
        if line not in numbers or len(conversation.steps) != 1 or len(conversation.steps[0]) != 1:
            return [*out, "not exactly one question"]
        turn = conversation.steps[0][0]
        if isinstance(turn, Turn) and turn.before and differences(turn.before, turn.expected):
            out.append("compared with another state than the one before it")
        return out + _of_message(turn, numbers[line], model, scripts)
    if conversation.script not in scripts.data["scripts"] or \
            conversation.product_set not in scripts.data["productSets"]:
        return [*out, f"unknown script or products: {conversation.script!r}, {conversation.product_set!r}"]
    planned = scripts.conversation(conversation.script, conversation.product_set, conversation.language)
    return out + _against_plan(conversation, planned, scripts, model)


def _of_message(turn: Turn | Lost, text: str, model: str | None, scripts: Scripts,
                clicks: Sequence[dict] = ()) -> list[str]:
    if isinstance(turn, Lost):
        return ["no turn recorded" + ("" if turn.shown is None else ", nothing was shown")]
    out = list(turn.gaps)
    if turn.failure:
        out.append("broke off")
    if turn.visitor_message != text and "no turn_start line" not in out and "no turn recorded" not in out:
        out.append("another text was sent")
    if model is not None and any(m != model for m in turn.models):
        out.append("answered by another model")
    if turn.costs and not turn.models and not turn.failure:
        out.append("no model is named")
    if turn.before and turn.after and not turn.tools and not _untouched(scripts, clicks, turn.before, turn.after):
        out.append("the state changed without a recorded tool call")
    return out


def _against_plan(conversation: Conversation, planned: dict, scripts: Scripts, model: str | None) -> list[str]:
    out = []
    lines, steps = planned["lines"], conversation.steps
    played = [step[0].line for step in steps]
    wanted = [line["id"] for line in lines]
    if played != wanted:
        absent = [name for name in wanted if name not in played]
        out.append("lines " + (f"{', '.join(absent)} missing" if absent else f"played as {played}"))
    done = lines if played == wanted else [line for line in lines if line["id"] in played[:-1]]
    due_steps = [*planned["before"], *(s for line in done for s in [*line["during"], *line["after"]])]
    checkouts = sum(step["op"] == "checkout" for step in due_steps)
    for due_number, kind, what in ((checkouts, "opener", "checkouts, but {} opening messages of the shop"),
                                   (len(due_steps) - checkouts, "action", "steps outside the chat, but {}")):
        logged = sum(k == kind for k, _ in conversation.events)
        if logged < due_number:
            out.append(f"{due_number} {what.format(logged)} logged")
    out += [f"opening message of the shop: block differs from the graph: {block!r}"
            for kind, e in conversation.events if kind == "opener" for block in e.blocks_differ]
    by_id = {line["id"]: line for line in lines}
    out += _start_problems(conversation, by_id, scripts)
    facts = {id(turn): m for turn, m in measured(conversation)}
    as_planned = True                    # after a wrong state the expected one is no longer the script's
    before: Turn | Lost | None = None
    for step in steps:
        line, first = by_id.get(step[0].line), step[0]
        if line is None:
            continue
        name, turns = line["id"], [t for t in step if isinstance(t, Turn)]
        out += [f"{name}: {p}" for p in _of_message(first, line["text"], model, scripts, line["during"])]
        out += [f"{name}, extra message: {p}" for t in step[1:]
                for p in _of_message(t, planned["extraMessage"], model, scripts)]
        out += [f"{name}: {p}" for p in _extra_problems(step, line, scripts)]
        out += [f"{name}: {p}" for p in _early_order_problems(before, step, line, scripts)]
        script = line["expected"]
        if as_planned and any(differences(early_order(scripts, line, script) if t.address_order else script, t.expected)
                              for t in turns):
            out.append(f"{name}: compared with another state than the script's")
        as_planned = as_planned and not (id(step[-1]) in facts and facts[id(step[-1])].state_differs)
        before = step[-1]
    return out


def _early_order_problems(before: Turn | Lost | None, step: list[Turn | Lost], line: dict,
                          scripts: Scripts) -> list[str]:
    """Did the runner take an order one line early for right exactly when it was? It never is in the
    answer to an extra message."""
    first = step[0]
    if isinstance(first, Lost) or first.before is None or isinstance(before, Lost):
        noted = right = False                  # cannot be checked; the loss is named already
    else:
        noted = first.address_order
        right = early_order_allowed(scripts, line, before, first.before) and not any(
            differences(early_order(scripts, line, first.before), state) for state in first.states[-1:])
    if noted and not right or any(isinstance(t, Turn) and t.address_order for t in step[1:]):
        return ["an early order was expected without its condition"]
    return ["the early order was not recognised"] if right and not noted else []


def _start_problems(conversation: Conversation, by_id: dict[str, dict], scripts: Scripts) -> list[str]:
    """Does every turn start from the state in which the turn before it, and the clicks since, left
    the shop? A click during a turn may be in the state after it or not."""
    out = []
    states: list[dict] = [{"cart": scripts.cart({}), "orders": [], "address": None}]     # none: not known
    during: list[tuple] = []
    for kind, e in conversation.events:
        if kind == "action":
            clicked = [_clicked(scripts, state, e) for state in states]
            if (e["op"], e.get("product")) in during:
                during.remove((e["op"], e.get("product")))
                clicked += states
            states = clicked
        elif kind == "lost":
            states = []
        elif kind == "turn":
            if e.before and states and all(differences(state, e.before) for state in states):
                out.append(f"{e.line}: it starts from another state than was left before it")
            states = e.states
            during = [(c["op"], c["product"]) for c in by_id.get(e.line, {}).get("during", [])]
    return out


def _clicked(scripts: Scripts, state: dict, step: dict) -> dict:
    held = {i["name"]: i["quantity"] for i in state["cart"]["items"]}
    if step["op"] == "reset":
        return {"cart": scripts.cart({}), "orders": [], "address": None}
    if step["op"] == "add":
        held[step["product"]] = held.get(step["product"], 0) + step["quantity"]
    elif step["op"] == "remove":
        left = held.pop(step["product"], 0) - (step.get("quantity") or math.inf)
        if left > 0:
            held[step["product"]] = left
    else:
        return state
    return {**state, "cart": scripts.cart(held)}


def _extra_problems(step: list[Turn | Lost], line: dict, scripts: Scripts) -> list[str]:
    """Was the extra message sent by its rule, once?"""
    if len(step) > 2:
        return [f"{len(step) - 1} extra messages"]
    first, sent = step[0], len(step) == 2
    if sent and not line["asksForChange"]:
        return ["an extra message although the script expects no change"]
    if isinstance(first, Lost) or first.before is None or first.after is None:
        return []                              # cannot be checked; the loss is named already
    due = extra_message_due(scripts, line, expected=first.expected, before=first.before, after=first.after,
                            broke_off=bool(first.failure))
    if sent and not due:
        return ["an extra message although the first reply "
                + ("broke off" if first.failure else "changed something" if differences(first.expected, first.after)
                   else "had done what was asked")]
    return ["the extra message was not sent"] if due and not sent else []


#: Gaps that mean a lost line; the others are the runner's own omissions and no cause.
_LOST = ("no ", "its text is from the run log")


def set_aside_for(conversation: Conversation, model: str) -> list[str]:
    """The causes the files show for replacing this conversation (note §2.2): a failed turn, another
    model, a sent message whose turn or reply is missing. Empty: it was set aside without one. That
    the conversation simply stops is no cause: the runner itself may have stopped it for what the
    agent said."""
    out = []
    for step in conversation.steps:
        for turn in step:
            if isinstance(turn, Lost):
                out.append(f"{turn.line}: no turn recorded")
                continue
            out += [f"{turn.line}: {gap}" for gap in turn.gaps if gap.startswith(_LOST)]
            if turn.failure:
                out.append(f"{turn.line}: broke off")
            if any(m != model for m in turn.models):
                out.append(f"{turn.line}: answered by another model")
    return out


def window_not_cut(conversation: Conversation, scripts: Scripts) -> list[str]:
    """The lines of S12 whose requests should have been cut by the window and were not (note §2.4)."""
    if conversation.script != "S12":
        return []
    names = [line["id"] for line in scripts.data["scripts"]["S12"]["lines"]]
    late = names[names.index(scripts.data["scripts"]["S12"]["windowCutFrom"]):]
    return [t.line for t in conversation.turns if t.line in late and not all(t.window_cut)]
