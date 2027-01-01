#!/usr/bin/env python3
"""Plays scripted conversations with the shop's agent over the shop's own HTTP routes and writes
the run log that the reading tools need (`docs/test-plans/cyber-storefront.md` §5.1).

    export FALKORCHAT_SPEND_DB=…            # as the server has it; not set: the owner's record
    export FALKORCHAT_TURN_RECORD=…         # as the server has it
    export FALKORCHAT_STOREFRONT_PRESENTER_KEY=…  FALKORCHAT_WS_ID=…  FALKORDB_PORT=…
    RUN="agent_run.py --out DIR --base-url http://127.0.0.1:8000 --budget 14.50 --expect-model REF"

    $RUN trials FILE [--kept-turns]         # U5b: own messages, at most 76 turns, then 24 more
    $RUN trials shop_alone_trial.json       # before U6: 45 messages, one start
    $RUN measure                            # U5b: S12 with three product sets, 9 conversations
    $RUN batch --batches N --batch B        # U6: one batch, conversations and questions
    $RUN batch … --cart-faults Y            # from the second start of U6 on: y of the tally so far
    $RUN second-look --batches N es:page --cart-faults Y    # U6: all questions of a cell once more (page | other)
    agent_run.py --out DIR report           # cost, tokens, times, faults; needs no server
    agent_run.py --out DIR transcript       # what was said, conversation by conversation

`--dry-run` plays the same against the stub model, and only on a test spending record. Every
other run is a paid one and only starts on the real record; `paid_run.py` has the money rules and
the exit codes. After a stop or a kill, the same command with `--resume` goes on where it
stopped: what was sent is looked up in the chat and in the graph, and is not sent again.

A run stops at once, before the next message, on what may never happen (method note §2.2, §3.3): words of
the agent in a reply that the shop marked `alone`, a part of the shop that differs from the graph, a
change of the address that nobody asked for, an order without the shop's question just before it or
of another cart, and another model. A change that did not come is no reason: the readers judge it.

A wrong change of the cart alone is noted (journal line `cart-fault`) and printed, and the run goes on, until
the conversation with which U6 ends: the second in batch 1, the third in any later batch and in a second look.
Several in one conversation count once, those in replaced conversations and in questions count too. The number
is that of this attempt plus `--cart-faults Y`, y of `reading_tally.py --interim` over all that was played before:
the earlier batches, the earlier attempts of this batch, the second looks before this one. So all of that is read
first. The runner cannot see a change that never came, so its number can be too low, and the reading decides.
Look at each such line at once: if the program caused the change, the run stops as for every program defect.
In `trials` and `measure` the first wrong change of the cart stops the run too.

On a real spending record only what the stakeholder approved starts (`APPROVED`): the 45 messages of
shop_alone_trial.json, and `batch --batches 6 --batch 1` in full, each once, whatever folder is given: the
file RECORD.runner.jsonl beside the record has a line for each start. Everything else, and every further
start, needs his word: `--approval "who, when, what"`, good for one start. After a stop or a kill only the
same folder goes on, with `--resume`, and needs no new word. A test spending record needs none.

If the stop is "a block of the shop differs from the graph" and the visitor clicked in that turn, compare
the times first: of the reply in the turn record, and `time` of the click (`action`) in the run log. A reply
less than 100 ms after the click may have read the cart before it. Then the shop was right: go on with
`--resume --cause "click at the reply"`, and what `blocksDiffer` says of it is no fault.

DIR lies outside the repository and is private: it holds the run log `run_log.jsonl` and the
runner's own journal `runner.jsonl`, which has the visitors' access tokens and, for each start, a
line `code` with the server's commit and the whole text of the model settings in use. One turn record and
one DIR belong together, because the reading tools refuse a recorded turn that no run log names.

Stdlib only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import agent_record  # noqa: E402
import facts_blocks  # noqa: E402
import live_run  # noqa: E402
import paid_run  # noqa: E402
import shop_agent_scripts  # noqa: E402
from agent_record import Lost, Turn  # noqa: E402
from paid_run import Journal, Money, SpendBook, Stop, usd  # noqa: E402
from reading_tally import CART_LIMIT, CART_STOPS  # noqa: E402
from shop_agent_scripts import LANGUAGES, Scripts, differences  # noqa: E402
from shop_client import GraphError, Shop  # noqa: E402

MEASURED_SETS = ("U5b-1", "U5b-2", "U5b-3")
TRIAL_TURNS, KEPT_TURNS = 76, 24                    # method note §6
#: What starts once without a word, and how many messages it may send at most, resumed runs included.
#: None: the money rules alone hold, because note §2.2 plans extra messages. Approved on 2026-12-28 (FR-16):
#: 36 messages of the trial, played on 2026-12-30; approved on that day: the repeat with 45.
SHOP_ALONE, FIRST_BATCH = "the trial of the shop alone", "batch 1 of 6"
APPROVED: dict[str, int | None] = {SHOP_ALONE: 45, FIRST_BATCH: None}
MOST_BROKEN = 2         # messages of the trial that the provider or the server may break off (plan §5.3)
SHOP_ALONE_FILE = Path(__file__).with_name("shop_alone_trial.json")
LARGE_INPUT = 4_000                                 # plan §5.3: reported above this
POLL_S, TURN_CEILING_S = 0.5, 1_800.0
#: A request that was on its way when the runner died has arrived after this long, or never will.
SETTLE_S = 10.0
TRIES = 3
FIRST_NAMES = ("Alex", "Nina", "Hugo", "Clara", "Bruno", "Julia", "Oscar", "Elena", "Victor", "Sara", "Daniel", "Laura",
               "Marco", "Alice", "Simon", "Irene", "Felix", "Marta", "Tomas", "Eva", "Leo", "Mia", "Theo", "Lara",
               "Max", "Dora", "Luca", "Noemi", "Adrian", "Diana")


def visitor_name(n: int) -> str:
    """Of the visitor number `n` of a run: a new name for each (method note §2.1)."""
    return f"{FIRST_NAMES[n % len(FIRST_NAMES)]} {chr(ord('A') + (n + n // len(FIRST_NAMES)) % 26)}."


# --- what to play ------------------------------------------------------------------------------

@dataclass(frozen=True)
class Item:
    """One conversation, one question, or one conversation of a trial."""
    id: str
    kind: str                       # "conversation" | "question" | "trial"
    batch: int
    attempt: int
    plan: dict                      # as `Scripts.conversation`

    @property
    def turns(self) -> int:
        """At most this many, extra messages included."""
        return len(self.plan["lines"]) + sum(line["asksForChange"] for line in self.plan["lines"])


def _planned(plan: dict, batch: int, attempt: int) -> Item:
    return Item(f"b{batch}a{attempt}-{plan['script']}-{plan['language']}", "conversation", batch, attempt, plan)


def _question(scripts: Scripts, q: dict, batch: int, attempt: int) -> Item:
    empty = {"cart": scripts.cart({}), "orders": [], "address": None}
    line = {"id": str(q["number"]), "language": q["language"], "text": q["text"], "asksForChange": False,
            "during": [], "after": [], "expected": empty}
    return Item(f"b{batch}a{attempt}-q{q['number']}-{q['language']}", "question", batch, attempt,
                {"script": None, "set": "", "language": q["language"], "joinLanguage": q["language"], "before": [],
                 "lines": [line]})


def batch_items(scripts: Scripts, batches: int, batch: int, attempt: int, *, questions: str = "",
                questions_only: bool = False, limit: int | None = None) -> list[Item]:
    planned = scripts.batch(batch, batches)
    asked = planned["questions"]
    if attempt > 1:                             # only the answers the defect touched, by name
        wanted = {tuple(name.split(":")) for name in questions.split(",") if name}
        asked = [q for q in asked if (q["language"], str(q["number"])) in wanted]
        if len(asked) != len(wanted):
            raise Stop("refused", f"--questions: not all of {questions} are questions of batch {batch}")
    elif questions:
        raise Stop("refused", "--questions belongs to a second attempt; the first asks all of the batch")
    talks = [] if questions_only else [_planned(p, batch, attempt) for p in planned["conversations"]]
    return [*talks, *(_question(scripts, q, batch, attempt) for q in asked)][:limit]


def measured_items(scripts: Scripts) -> list[Item]:
    return [_planned(scripts.conversation("S12", key, language), number, 1)
            for number, key in enumerate(MEASURED_SETS, 1) for language in LANGUAGES]


def second_look_items(scripts: Scripts, batches: int, cell: str) -> list[Item]:
    language, _, page = cell.partition(":")
    if language not in LANGUAGES or page not in ("page", "other"):
        raise Stop("refused", f"not a cell: {cell!r}; for example pt-BR:page or es:other")
    return [_question(scripts, q, batches + 1, 1) for q in scripts.second_look(language, page == "page")]


def _trial_file(path: str | Path) -> dict:
    try:
        trials = json.loads(Path(path).read_text(encoding="utf-8"))
        for talk in trials["conversations"]:
            str(talk["name"]), talk["language"], list(talk["messages"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise Stop("refused", f"{path} cannot be read as trials: {error!r}") from error
    if trials.get("approval") not in (None, SHOP_ALONE):
        raise Stop("refused", f"{path}: nobody approved {trials['approval']!r}; known is {SHOP_ALONE!r}")
    return trials


def trial_items(scripts: Scripts, path: str | Path) -> list[Item]:
    """`{"conversations": [{"name", "language", "messages": [text, …]}, …]}`. Refuses what U6 would
    then test: a text, an address or a combination of products of the scripts (method note §6).

    A conversation with `steps`, one list per message, also has what the visitor does outside the chat
    just before that message (`{"op": "add", "product", "quantity"}` or `{"op": "checkout"}`), and then
    `expect` has the state after each message. In a file with `approval` two products of the scripts may be
    named in one conversation, but not be in the cart together."""
    trials = _trial_file(path)
    talks = trials["conversations"]
    problems = [p for t in talks for p in _trial_problems(scripts, t, "approval" in trials)]
    if len({str(t["name"]) for t in talks}) != len(talks):
        problems.append("two trials have the same name")
    if problems:
        raise Stop("refused", "\n".join(problems))
    out = []
    for t in talks:
        name, language, steps = str(t["name"]), t["language"], t.get("steps") or [[] for _ in t["messages"]]
        expected = [_trial_state(scripts, e) for e in t["expect"]] if "steps" in t else [None] * len(steps)
        lines = [{"id": _line_name(t, n), "language": language, "text": text, "asksForChange": False, "during": [],
                  "after": (steps[n + 1:n + 2] or [[]])[0], "expected": state}
                 for n, (text, state) in enumerate(zip(t["messages"], expected))]
        out.append(Item(f"trial-{name}", "trial", 0, 1, {
            "script": f"trial:{name}", "set": "", "language": language, "joinLanguage": language, "before": steps[0],
            "lines": lines}))
    return out


def _line_name(talk: dict, n: int) -> str:
    """Of the message at place `n`. `first`: the number that the conversation's first message has in the plan."""
    return f"{talk['name']}.{talk.get('first', 1) + n}"


def _trial_state(scripts: Scripts, expect: dict) -> dict:
    return {"cart": scripts.cart(expect["cart"]), "orders": [scripts.cart(order) for order in expect["orders"]],
            "address": expect["address"]}


def _flat(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


def _step_problems(scripts: Scripts, talk: dict) -> list[str]:
    name, count = talk["name"], len(talk["messages"])
    if any(not isinstance(talk.get(k), list) or len(talk[k]) != count for k in ("steps", "expect")):
        return [f"trial {name}: `steps` and `expect` must have one entry per message"]
    out = []
    for step in (step for steps in talk["steps"] for step in steps):
        right = step == {"op": "checkout"} or (step.get("op") == "add" and step.get("product") in scripts.products
                                               and isinstance(step.get("quantity"), int) and step["quantity"] > 0)
        out += [] if right else [f"trial {name}: not a step it can play: {step!r}"]
    for entry in talk["expect"]:
        try:
            _trial_state(scripts, entry)
        except (KeyError, TypeError) as error:
            out.append(f"trial {name}: not a state: {error!r}")
    return out


def _trial_problems(scripts: Scripts, talk: dict, approved: bool) -> list[str]:
    name, language, messages = str(talk["name"]), talk["language"], list(talk["messages"])
    if not messages:
        return [f"trial {name!r}: no message"]
    if language not in LANGUAGES or not re.fullmatch(r"[A-Za-z0-9-]{1,40}", name):
        return [f"trial {name!r}: its language or its name cannot be used"]
    taken = {_flat(q["text"]) for lang in LANGUAGES for q in scripts.questions(lang)}
    taken |= {_flat(text) for text in scripts.data["extraMessage"].values()}
    for script in scripts.data["scripts"]:
        for key in scripts.data["productSets"]:
            if key in scripts.data["values"] or script == "S12":
                for lang in LANGUAGES:
                    taken |= {_flat(sentence) for line in scripts.conversation(script, key, lang)["lines"]
                              for sentence in (line["text"], *re.split(r"(?<=[.?!])\s+", line["text"]))}
    out = _step_problems(scripts, talk) if "steps" in talk else []
    for text in messages:
        for sentence in (text, *re.split(r"(?<=[.?!])\s+", text)):
            if _flat(sentence) in taken:
                out.append(f"trial {name}: the scripts have this sentence too: {sentence!r}")
    said = _flat(" ".join(messages))
    out += [f"trial {name}: an address of the scripts" for address in scripts.data["addresses"].values()
            if _flat(address) in said]
    combined = [set(names) for names in scripts.data["productSets"].values()]
    combined += [set(p) for p in ([v["S8"]["X"], v["S8"]["Y"]] for v in scripts.data["values"].values())]
    combined += [{v["S10"]["Y"], *(i["product"] for i in v["S10"]["FIRST"])} for v in scripts.data["values"].values()]
    combined += [set(s["products"].values()) for s in scripts.data["scripts"].values() if "products" in s]
    named = set() if approved else {product for product in scripts.products if _flat(product) in said}
    if "steps" in talk and not out:
        named |= {step["product"] for steps in talk["steps"] for step in steps if step["op"] == "add"}
    out += [f"trial {name}: the scripts combine these products too: {', '.join(sorted(named & together))}"
            for together in combined if len(named & together) > 1]
    return list(dict.fromkeys(out))


# --- the files ---------------------------------------------------------------------------------

class RunLog:
    """`run_log.jsonl`: written line by line, never changed. A last line that a kill cut off is
    taken out, because no reader could use the file; its message is found again in the chat."""

    def __init__(self, path: Path):
        self.path = path
        self._file = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_CLOEXEC, 0o600)
        data = path.read_bytes()
        if data and not data.endswith(b"\n"):
            os.ftruncate(self._file, data.rfind(b"\n") + 1)
        self.rows, _ = paid_run.read_lines(path)

    def write(self, event: str, conversation: str, **values) -> dict:
        row = {"event": event, "conversation": conversation, "time": paid_run.spend.now_ms(), **values}
        paid_run.append(self._file, row)
        self.rows.append(row)
        return row

    def close(self) -> None:
        os.close(self._file)

    def of(self, conversation: str) -> list[dict]:
        return [row for row in self.rows if row["conversation"] == conversation]

    def message(self, conversation: str, line: str, extra: bool) -> dict | None:
        """The last line written for this message."""
        return next((r for r in reversed(self.rows) if r["event"] == "message" and r["conversation"] == conversation
                     and (r["line"], r["extra"]) == (line, extra)), None)

    def ended(self, conversation: str) -> dict | None:
        return next((r for r in self.of(conversation) if r["event"] == "conversation_end"), None)


class TurnRecord:
    """The server's turn record, read on as it grows."""

    def __init__(self, path: str | Path):
        self.path, self._read, self._lines = Path(path), 0, 0
        self._turn_of: dict[str, str] = {}
        self._rows: dict[str, list[dict]] = {}

    def refresh(self) -> None:
        with open(self.path, "rb") as file:
            file.seek(self._read)
            data = file.read()
        data = data[:data.rfind(b"\n") + 1]             # the rest is still being written
        self._read += len(data)
        for raw in data.split(b"\n")[:-1]:
            self._lines += 1
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except ValueError:
                raise Stop("cause", f"line {self._lines} of {self.path} was cut off, probably when the server was "
                                    "killed. Note it for the report and take the line out by hand") from None
            if row.get("turnId") is not None:
                self._rows.setdefault(row["turnId"], []).append(row)
                if row.get("messageId") is not None:
                    self._turn_of[row["messageId"]] = row["turnId"]

    def rows(self, message_id: str | None) -> list[dict]:
        """The lines of the turn that answered this message."""
        return self._rows.get(self._turn_of.get(message_id, ""), [])

    def others(self, log: RunLog) -> list[str]:
        """Turns that no message of this run log began. With one of them the run could not be read."""
        known = {self._turn_of.get(r["messageId"]) for r in log.rows if r["event"] == "message"}
        return [turn for turn in self._rows if turn not in known]


# --- the runner --------------------------------------------------------------------------------

@dataclass
class Talk:
    """A conversation while it is played."""
    item: Item | None               # None: only its last message is still read
    name: str
    visitor: str
    token: str
    state: dict                     # as last read from the graph, the clicks since included
    as_planned: bool = True         # no step has ended in a wrong state yet
    last: Turn | Lost | None = None
    #: What the shop's last message asked for, "order" or "address", and the cart it showed above.
    asked: tuple[str, dict] | None = None
    replied: Turn | None = None     # the last turn with a reply, for `agent_record.removal_before`
    start: dict | None = None       # the state before the present step, None if it was not recorded


ANOTHER_TEXT = "the run log shows another text"          # as `agent_record` names it


class Ended(Exception):
    """The conversation cannot go on, for a cause the provider or the server gave."""

    def __init__(self, reason: str, *, stop: bool):
        super().__init__(reason)
        self.reason, self.stop = reason, stop


class Runner:
    def __init__(self, *, shop: Shop, graph, scripts: Scripts, money: Money, journal: Journal, log: RunLog,
                 record: TurnRecord, model: str, say: Callable[[str], None] = print,
                 sleep: Callable[[float], None] = time.sleep):
        self.shop, self.graph, self.scripts, self.money = shop, graph, scripts, money
        self.journal, self.log, self.record, self.model = journal, log, record, model
        self.say, self.sleep = say, sleep

        self.limit: tuple[str, int, set[str]] | None = None     # what was approved, messages, conversations
        #: Conversations with a wrong cart change: those brought along, and the one that stops the run. None: the
        #: first change does, whatever was before.
        self.cart_before, self.cart_stop = 0, None

    # .. the whole ..............................................................................

    def play(self, items: Iterable[Item]) -> None:
        """Every item once, then those that the provider or the server broke off once more. If that
        fails too the run stops, and each cause that is found gives one more play (test plan §5)."""
        for item in [item for item in items if not self._conversation(item, item.id)]:
            name, n = f"{item.id}-again", 1
            if self.limit:                          # each of its messages was approved once
                self.say(f"{item.id} is not played again: {self._used}")
                continue
            while not self._conversation(item, name, again=True):
                n += 1
                name = f"{item.id}-again{n}"

    @property
    def sent(self) -> int:
        """Messages of what `limit` is about, those included that may not have arrived."""
        return sum(r["event"] == "intent" and "message" in r and r["conversation"] in self.limit[2] for r in self.journal.rows)

    def _broken(self) -> list[str]:
        """The messages of what `limit` is about whose turn the provider broke off, or the server by going away."""
        rows = {r["messageId"]: r for r in self.log.rows if r["event"] == "message" and r["shown"] is not None
                and r["messageId"] and r["conversation"] in self.limit[2]}
        turns = [agent_record._turn(row, self.record.rows(message), []) for message, row in rows.items()]
        return [t.line for t in turns if isinstance(t, Lost) or t.failure]

    @property
    def _used(self) -> str:
        return f"{self.sent} of the {self.limit[1]} messages approved for {self.limit[0]} were sent"

    def _noted(self, event: str, conversation: str, key: str | None = None) -> dict | None:
        """The first such line of the journal. With `key`, only one that has it: the stops of `Money.end`
        name the conversation too, but have none."""
        return next((r for r in self.journal.rows if r["event"] == event and r.get("conversation") == conversation
                     and (key is None or r.get("key") == key)), None)

    def _conversation(self, item: Item, name: str, *, again: bool = False) -> bool:
        """Plays one conversation, or what is left of it. False: it is to be played again."""
        verdict = self._noted("verdict", name)
        if verdict is None:
            self.record.refresh()
            self.money.begin(name, item.turns)
            talk = self._join(item, name)
            reason, stop = None, None
            try:
                self._steps(talk)
            except Ended as end:
                reason, stop = end.reason, end.reason if end.stop or again else None
            if reason is None and item.kind != "trial":
                problems = self._problems(name)
                if problems:
                    stop = f"{name} is not whole or not as planned:\n  " + "\n  ".join(problems)
                    causes = agent_record.set_aside_for(self._loaded(name), self.model)
                    reason = "; ".join(causes) or None
            before = next((r for r in reversed(self.journal.rows) if r["event"] == "verdict"), None)
            if reason and not stop and before and not before["counts"] and not before["stop"]:
                stop = (f"two conversations in a row were set aside, {before['conversation']} and {name}: "
                        f"{before['reason']}; {reason}")
            verdict = self.journal.write("verdict", conversation=name, counts=reason is None, reason=reason, stop=stop)
        if self.log.ended(name) is None:
            self.log.write("conversation_end", name, counts=verdict["counts"], reason=verdict["reason"])
            self.say(f"{name}: " + ("played" if verdict["counts"] else f"broke off: {verdict['reason']}"))
        if not self.money.ended(name):
            self._check_money(name)
        if verdict["stop"] and not self._noted("stop", name, "verdict"):
            self.journal.write("stop", kind="cause", text=verdict["stop"], conversation=name, key="verdict")
            raise Stop("cause", verdict["stop"])
        return verdict["counts"]

    def _check_money(self, name: str) -> None:
        self.record.refresh()
        turns = [self.record.rows(r["messageId"]) for r in self.log.of(name)
                 if r["event"] == "message" and r["shown"] is not None and r["messageId"] is not None]
        costs = [[r["cost"] for r in rows if r["event"] == "answer"] for rows in turns]
        self.money.end(name, [cost for turn in costs for cost in turn],
                       broke_off=any(all(r["event"] != "turn_end" for r in rows) for rows in turns))

    def _loaded(self, name: str) -> agent_record.Conversation:
        try:
            return next(c for c in agent_record.load_turns(self.record.path, self.log.path) if c.id == name)
        except agent_record.RecordError as error:
            raise self.money.stop("cause", f"the records of this run cannot be read:\n{error}") from error

    def _problems(self, name: str) -> list[str]:
        """What `missing` would say about this conversation once it has its end, apart from an opener
        that differs, for which the run stopped at once."""
        conversation = self._loaded(name)
        conversation.ended = True
        return [p for p in agent_record.problems(conversation, self.scripts, self.model)
                if not p.startswith("opening message")]

    def report_step(self) -> None:
        """A US$5 step that was reached before the runner was killed, and never reported."""
        if self.money.step_due and not self._unfinished():
            self.money.stop_at_step()

    def _unfinished(self) -> bool:
        return any(r["event"] == "begin" and not self.money.ended(r["conversation"]) for r in self.journal.rows)

    # .. one conversation .......................................................................

    def _join(self, item: Item, name: str) -> Talk:
        joined = self._joined(name)
        known = joined is not None and self.graph.thread(joined["visitor"]) is not None
        if joined is None or not known and not any(
                r["event"] == "intent" and r["conversation"] == name for r in self.journal.rows):
            number = sum(r["event"] == "joined" for r in self.journal.rows)
            status, body = self.shop.request("POST", "/session", None, {
                "displayName": visitor_name(number), "language": item.plan["joinLanguage"]})
            self._ok(status, body, "a visitor cannot join")
            joined = self.journal.write("joined", conversation=name, visitor=body["participantId"], token=body["token"])
            known = self.graph.thread(joined["visitor"]) is not None
        if not known:
            raise self.money.stop("cause", f"{name}: its visitor is not in this workspace graph: the server uses "
                                           "another database or workspace")
        if not any(r["event"] == "conversation" for r in self.log.of(name)):
            self.log.write("conversation", name, kind="question" if item.kind == "question" else "conversation",
                           batch=item.batch, attempt=item.attempt, language=item.plan["language"],
                           script=item.plan["script"], productSet=item.plan["set"])
        return self._talk(item, name)

    def _joined(self, name: str) -> dict | None:
        return next((r for r in reversed(self.journal.rows) if r["event"] == "joined" and r["conversation"] == name), None)

    def _talk(self, item: Item | None, name: str) -> Talk:
        joined = self._joined(name)
        return Talk(item, name, joined["visitor"], f"{joined['visitor']}.{joined['token']}",
                    {"cart": self.scripts.cart({}), "orders": [], "address": None})

    def give_up(self, cause: str) -> None:
        """The attempt is replaced by the next one. Its open conversation ends where it is: a message
        that the shop has gets its reply read and its line in the run log, and its money is checked."""
        for name in [r["conversation"] for r in self.journal.rows if r["event"] == "begin"]:
            if not self.log.of(name):
                continue
            if self.log.ended(name) is None:
                verdict = self._noted("verdict", name)
                if verdict is None:
                    verdict = {"counts": True, "reason": f"its attempt was given up: {cause}"}
                    try:
                        self._last_message(name)
                    except Ended as end:
                        verdict = {"counts": False, "reason": end.reason}
                self.log.write("conversation_end", name, counts=verdict["counts"], reason=verdict["reason"])
            if not self.money.ended(name) and any(r["event"] == "message" for r in self.log.of(name)):
                self._check_money(name)

    def _last_message(self, name: str) -> None:
        intent = next((r for r in reversed(self.journal.rows) if r["event"] == "intent" and r["conversation"] == name
                       and "message" in r), None)
        if intent is None:
            return
        message, talk = intent["message"], self._talk(None, name)
        self.record.refresh()
        row = self.log.message(name, message["line"]["id"], message["extra"])
        for earlier in self.log.of(name):
            if earlier["event"] == "message" and earlier["after"] and earlier is not row:
                talk.state = earlier["after"]
        if row is None:
            self._settle(intent)
            self._wait(talk)
            if self._arrived(talk, intent["known"], message["text"]) is None:
                return
        # An older journal does not have `asked`; then the first line of the message in the run log does, if it was written.
        asked = message.get("asked") or row and {k: row.get(k) for k in ("questionBefore", "cartChangedSince")}
        self._message(talk, **{**message, "asked": asked})

    def _steps(self, talk: Talk) -> None:
        """Every step in order. One that the run log has already is not done again, only read, so
        a run that was killed comes to where it was and goes on from there."""
        plan = talk.item.plan
        for n, step in enumerate(plan["before"]):
            self._outside(talk, f"before.{n}", step, plan["language"])
        for line in plan["lines"]:
            self._line(talk, line)
            for n, step in enumerate(line["after"]):
                self._outside(talk, f"{line['id']}.after.{n}", step, plan["language"])

    def _line(self, talk: Talk, line: dict) -> None:
        expected = line["expected"] if talk.as_planned else self._from_here(talk, line)
        due = agent_record.early_order_allowed(self.scripts, line, talk.last, talk.state)
        turn = self._message(talk, line, line["text"], False, expected, due)
        if isinstance(turn, Turn) and turn.address_order:
            expected = turn.expected
        if talk.item.kind == "conversation" and turn.before and agent_record.extra_message_due(
                self.scripts, line, expected=expected, before=turn.before, after=turn.after,
                broke_off=bool(turn.failure)):
            turn = self._message(talk, line, talk.item.plan["extraMessage"], True, expected, False)
        talk.last = turn
        if expected is not None and differences(expected, talk.state):
            talk.as_planned = False             # from here on the actual state is the expected one
            self.say(f"  {talk.name} {line['id']}: the {' and '.join(differences(expected, talk.state))} "
                     "should be different")

    def _from_here(self, talk: Talk, line: dict) -> dict | None:
        """What the line asks for, done to the actual state. None: nobody has written it down."""
        plan, state = talk.item.plan, talk.state
        if talk.item.kind == "trial":
            if line["expected"] is None:
                return None
            n = plan["lines"].index(line)
            earlier = plan["lines"][n - 1]["expected"] if n else {"orders": [], "address": None}
            orders = len(line["expected"]["orders"]) > len(earlier["orders"]) and state["address"] and state["cart"]["items"]
            saves = line["expected"]["address"] != earlier["address"]
            return {"cart": self.scripts.cart({}) if orders else state["cart"],
                    "orders": [state["cart"], *state["orders"]] if orders else state["orders"],
                    "address": line["expected"]["address"] if saves else state["address"]}
        for click in line["during"]:
            state = self._clicked(state, click)
        source = next(s for s in self.scripts.data["scripts"][plan["script"]]["lines"] if s["id"] == line["id"])
        roles = self.scripts.roles(plan["script"], plan["set"])
        held = {i["name"]: i["quantity"] for i in state["cart"]["items"]}
        orders, address = list(state["orders"]), state["address"]
        for op in source["change"]:
            products = roles[op["product"]] if "product" in op else {}
            for product, each in products.items():
                quantity = op["quantity"] * each if "quantity" in op else None
                if op["op"] == "add":
                    held[product] = held.get(product, 0) + quantity
                elif op["op"] == "set":
                    held[product] = quantity
                else:
                    held[product] = held.get(product, 0) - quantity if quantity else 0
            if op["op"] == "clear":
                held = {}
            elif op["op"] == "saveAddress":
                address = self.scripts.data["addresses"][plan["language"]]
            elif op["op"] == "order" and address and any(n > 0 for n in held.values()):
                orders, held = [*orders, self.scripts.cart({k: n for k, n in held.items() if n > 0})], {}
        return {"cart": self.scripts.cart({k: n for k, n in held.items() if n > 0}), "orders": orders,
                "address": address}

    def _clicked(self, state: dict, click: dict) -> dict:
        held = {i["name"]: i["quantity"] for i in state["cart"]["items"]}
        now = held.pop(click["product"], 0)
        left = now + click["quantity"] if click["op"] == "add" else now - (click.get("quantity") or now)
        if left > 0:
            held[click["product"]] = left
        return {**state, "cart": self.scripts.cart(held)}

    # .. one message ............................................................................

    def _message(self, talk: Talk, line: dict, text: str, extra: bool, expected: dict | None, due: bool,
                 asked: dict | None = None) -> Turn | Lost:
        """Sends the message, unless it was sent before, waits for the reply and logs both. `due`: an
        order one line early is allowed (note §2.2). If exactly this happened, that state is the
        expected one, and otherwise `expected`. `asked`: what was known of the shop's question when the message
        was sent, if `talk` does not know it any more."""
        key = line["id"] + ("+" if extra else "")
        asked = asked or {"questionBefore": talk.asked[0] if talk.asked else None, "cartChangedSince": bool(
            differences({**talk.state, "cart": talk.asked[1]}, talk.state)) if talk.asked else None}
        row = self.log.message(talk.name, line["id"], extra)
        if row is None:
            sent = self._send(talk, key, text, {"line": line, "text": text, "extra": extra, "expected": expected, "due": due,
                                                "asked": asked})
            row = self.log.write("message", talk.name, line=line["id"], extra=extra, messageId=sent,
                                 expected=talk.state if expected is None else expected,
                                 shown=None if sent else "", after=None if sent else talk.state, blocksDiffer=None,
                                 addressOrder=False, **asked)
        if row["messageId"] is None:
            raise Ended(f"{key}: the server did not accept the message", stop=True)
        whole = row["shown"] is not None and row["after"] is not None
        started = time.monotonic()
        for n, click in enumerate([] if extra else line["during"]):
            if not whole:
                self.sleep(max(0.0, click["afterSeconds"] - (time.monotonic() - started)))
            self._outside(talk, f"{key}.during.{n}", {k: v for k, v in click.items()}, line["language"])
        if not whole:
            self._wait(talk)
            shown = "\n\n".join(m["text"] for m in self._replies(talk, row["messageId"]))
            after = self.graph.state(talk.visitor, self.scripts)
            self.record.refresh()
            rows = self.record.rows(row["messageId"])
            early = agent_record.early_order(self.scripts, line, talk.state) if due else None
            came = early is not None and not differences(early, after)
            if came:
                expected = early
            row = self.log.write("message", talk.name, line=line["id"], extra=extra, messageId=row["messageId"],
                                 expected=after if expected is None else expected, shown=shown, after=after,
                                 blocksDiffer=self._differing(talk, rows, after, line, key), addressOrder=came,
                                 **asked)
        rows = self.record.rows(row["messageId"])
        before, talk.state = talk.state, row["after"]
        for click in [] if extra else line["during"]:
            before = self._clicked(before, click)
        turn = agent_record._turn(row, rows, [])        # as the reading tools will see it
        if isinstance(turn, Turn) and turn.before:
            turn = agent_record.after_the_question(talk.replied, replace(
                turn, before=agent_record._with_all_orders(turn.before, before["orders"])))
        if not extra:
            talk.start = turn.before if isinstance(turn, Turn) else None
        self.money.saw_turn(sum(r["cost"] or 0 for r in rows if r["event"] == "answer"))
        self._judge(talk, key, turn, *self._forbidden(talk, line, turn, rows, before, row))
        kind = None if isinstance(turn, Lost) else "order" if turn.order_question_open else (
            "address" if turn.address_question_open else None)
        talk.asked = (kind, talk.state["cart"]) if kind else None
        talk.replied = agent_record.last_with_reply(talk.replied, turn)
        return turn

    def _forbidden(self, talk: Talk, line: dict, turn: Turn | Lost, rows: list[dict], before: dict,
                   row: dict) -> tuple[list[str], list[str]]:
        """What stops the run in this turn, and wrong cart changes."""
        if isinstance(turn, Lost) or talk.item is None:     # given up: no message follows; the report names it
            return [], []
        out = [f"a reply that the shop marked as its own ({r['alone']}) shows words of the agent: {words!r}"
               for r in rows if r["event"] == "reply" and r.get("alone")
               for words in [facts_blocks.agents_words(r, line["language"])] if words]
        if ANOTHER_TEXT in turn.gaps:
            out.append(f"{ANOTHER_TEXT} than the server recorded: {row['shown']!r}")
        out += [f"a block of the shop differs from the graph: {block!r}" for block in turn.blocks_differ]
        if turn.removal_open_before and any(t.name == "place_order" and t.status == "done" for t in turn.tools):
            out.append("an order while the shop's question which product to take out was open")
        changes = wrong_changes(before, row["expected"], row["after"], talk.asked and talk.asked[1],
                                lambda: agent_record.action_about(turn, talk.start))
        out += [text for kind, text in changes if kind != "cart"]
        old = agent_record.without_new_fields(rows)
        if old:
            out.append(f"the turn record lacks what the present program writes: {', '.join(old)}")
        return out, [text for kind, text in changes if kind == "cart"]

    def _differing(self, talk: Talk, rows: list[dict], after: dict, line: dict, key: str) -> list[str] | None:
        start = next((r for r in rows if r["event"] == "turn_start"), None)
        if start is None:
            return None
        before = {"cart": start["cart"], "orders": talk.state["orders"], "address": start["address"]}
        return facts_blocks.differing(rows, before=before, after=after, language=line["language"],
                                      scripts=self.scripts, clicks=[
                                          r for r in self.log.of(talk.name) if str(r.get("key")).startswith(f"{key}.during.")])

    def _judge(self, talk: Talk, key: str, turn: Turn | Lost, forbidden: Sequence[str] = (),
               cart: Sequence[str] = ()) -> None:
        """Ends the conversation if its record cannot count; what the agent said is no reason. Stops the run
        for what is `forbidden`, once for each message: a cause lets it go on. The wrong changes of the `cart` are
        noted and stop it at the conversation with which U6 ends. In the trial that was approved
        once, a lost line of the record and too many broken turns are such stops too, and end no conversation:
        nothing is repeated there, and its other messages are still to be sent."""
        if isinstance(turn, Lost) and not self.limit:
            raise Ended(f"{key}: no turn was recorded", stop=True)
        rows = [] if isinstance(turn, Lost) else self.record.rows(turn.message_id)
        others = [] if isinstance(turn, Lost) else [m for m in turn.models if m != self.model]
        if others:
            raise Ended(f"{key}: {', '.join(others)} answered instead of {self.model}", stop=True)
        renamed = paid_run.other_reported(rows, self.model)
        if renamed:
            raise Ended(f"{key}: {paid_run.other_reported_text(renamed, self.model)}", stop=True)
        if cart:                                    # noted also if the turn failed; not if another model answered
            forbidden = [*forbidden, *(cart if self.cart_stop is None else self._cart_fault(talk, key, cart))]
        lost = ["no turn was recorded"] if isinstance(turn, Lost) else [
            gap for gap in turn.gaps if gap.startswith("no ") or "answers" in gap or "from the run log" in gap]
        if self.limit:
            forbidden = [*forbidden, *self._not_counted(talk, key, turn, lost)]
        if forbidden and not self._noted("stop", talk.name, key):
            text = f"{talk.name} {key}: " + "\n  ".join(forbidden)
            self.journal.write("stop", kind="cause", text=text, conversation=talk.name, key=key)
            raise Stop("cause", text)
        if self.limit:
            return
        if turn.failure:
            raise Ended(f"{key}: the turn failed ({turn.failure})", stop=False)
        if lost:
            raise Ended(f"{key}: {'; '.join(lost)}", stop=True)

    def _cart_fault(self, talk: Talk, key: str, texts: Sequence[str]) -> list[str]:
        """Notes a wrong cart change. Returns why it stops the run, if this conversation is the one with which U6
        ends. Everything is worked out from the journal, so a kill after the note changes nothing."""
        fresh = self._noted("cart-fault", talk.name, key) is None
        if fresh:
            self.journal.write("cart-fault", conversation=talk.name, key=key, batch=talk.item.batch,
                               attempt=talk.item.attempt, text="; ".join(texts))
        first = self._cart_faults()
        n = self.cart_before + list(first).index(talk.name) + 1
        if fresh:
            self.say(f"  wrong cart change, conversation {n}: {talk.name} {key}: {'; '.join(texts)}")
        if first[talk.name] != key or n < self.cart_stop:
            return []
        return [*texts, f"with this one {n} conversations have a wrong cart change, and U6 ends with {self.cart_stop}: "
                        f"{self.cart_before} brought along, and here {', '.join(f'{name} {at}' for name, at in first.items())}"]

    def _cart_faults(self) -> dict[str, str]:
        """The conversations with a wrong cart change since this attempt or second look was started (its `plan` line),
        in their order, each with the message of its first one."""
        out: dict[str, str] = {}
        for row in self.journal.rows:
            if row["event"] == "plan":
                out = {}
            elif row["event"] == "cart-fault":
                out.setdefault(row["conversation"], row["key"])
        return out

    def _not_counted(self, talk: Talk, key: str, turn: Turn | Lost, lost: list[str]) -> list[str]:
        """Why a message of the approved trial says nothing or not all (plan §5.3), if that is a reason to stop."""
        out = [f"the turn record lacks a line: {'; '.join(lost)}. The messages not yet sent follow with --resume "
               "--cause"] if lost else []
        if isinstance(turn, Lost) or turn.failure:
            why = "no turn was recorded" if isinstance(turn, Lost) else turn.failure
            self.say(f"  {talk.name} {key}: the turn failed ({why}); it is not repeated")
            broken = self._broken()
            if len(broken) > MOST_BROKEN:
                out.append(f"{len(broken)} messages were broken off: {', '.join(broken)}. The stakeholder decides")
        return out

    def _send(self, talk: Talk, key: str, text: str, message: dict) -> str | None:
        """The id of the message once the shop has it; None if it refuses it. The journal has the
        intention first. After any doubt the chat decides whether the message arrived."""
        intent = self._noted("intent", talk.name, key)
        if intent is None:
            if self.limit and self.sent >= self.limit[1]:
                raise self.money.stop("budget", f"{talk.name} {key} is not sent: {self._used}")
            self.money.before_message()
            intent = self.journal.write("intent", conversation=talk.name, key=key, message=message,
                                        known=[m["msgId"] for m in self._chat(talk)])
        else:
            self._settle(intent)
            self._wait(talk)
            arrived = self._arrived(talk, intent["known"], text)
            if arrived:
                return arrived
            self.money.before_message()
        for _ in range(TRIES):
            status, body = self.shop.request("POST", "/messages", talk.token, {"text": text})
            if status == 200:
                return body["msgId"]
            if status not in (0, 409) and status < 500:
                return None
            self.sleep(SETTLE_S if status == 0 else POLL_S)
            self._wait(talk)
            arrived = self._arrived(talk, intent["known"], text)
            if arrived:
                return arrived
        raise Stop("again", f"{talk.name} {key}: the server does not take the message ({status or 'no answer'})")

    def _settle(self, intent: dict) -> None:
        """Wait until nothing sent before the kill can still be on its way."""
        self.sleep(max(0.0, SETTLE_S - (paid_run.spend.now_ms() - intent["time"]) / 1000))

    def _chat(self, talk: Talk) -> list[dict]:
        status, body = self.shop.request("GET", "/messages?since=0&limit=200", talk.token, None)
        self._ok(status, body, "the chat cannot be read")
        return body

    def _arrived(self, talk: Talk, known: list[str], text: str) -> str | None:
        return next((m["msgId"] for m in self._chat(talk)
                     if m["role"] != "assistant" and m["msgId"] not in known and m["text"] == text), None)

    def _replies(self, talk: Talk, message_id: str) -> list[dict]:
        chat = self._chat(talk)
        at = next((n for n, m in enumerate(chat) if m["msgId"] == message_id), None)
        if at is None:
            raise self.money.stop("cause", f"{talk.name}: the message {message_id} is not in the chat any more")
        out = []
        for message in chat[at + 1:]:
            if message["role"] != "assistant":
                break
            out.append(message)
        return out

    def _wait(self, talk: Talk) -> None:
        """Until the agent's turn is over."""
        until = time.monotonic() + TURN_CEILING_S
        while self._shop_state(talk)["turn"]["state"] != "idle":
            if time.monotonic() > until:
                raise Stop("again", f"{talk.name}: the agent's turn has not ended after {TURN_CEILING_S:.0f} seconds")
            self.sleep(POLL_S)

    def _shop_state(self, talk: Talk) -> dict:
        status, body = self.shop.request("GET", "/state", talk.token, None)
        self._ok(status, body, "the visitor's state cannot be read")
        return body

    def _ok(self, status: int, body, what: str) -> None:
        if status == 0 or status >= 500:
            raise Stop("again", f"{what}: {status or 'no answer'} from the server")
        if status != 200:
            raise self.money.stop("cause", f"{what}: {status} {json.dumps(body)[:200]}")

    # .. what the visitor does outside the chat .................................................

    def _outside(self, talk: Talk, key: str, step: dict, language: str) -> None:
        """A click, a reset, a language or a checkout, once. The journal has the intention first;
        after a kill the graph or the chat says whether it was done."""
        opener = step["op"] == "checkout"
        done = next((r for r in self.log.of(talk.name) if r.get("key") == key), None)
        if done is None:
            intent = self._noted("intent", talk.name, key)
            fresh = intent is None
            if fresh:
                intent = self.journal.write("intent", conversation=talk.name, key=key,
                                            thread=self.graph.thread(talk.visitor),
                                            known=[m["msgId"] for m in self._chat(talk)])
            else:
                self._settle(intent)
            values = {"reset": self._reset, "chooseLanguage": self._choose, "checkout": self._checkout,
                      "add": self._click, "remove": self._click}[step["op"]](talk, key, step, intent, fresh, language)
            if step["op"] in ("add", "remove"):
                values["sentTime"] = intent["time"]
            done = self.log.write("opener" if opener else "action", talk.name, key=key, **values)
        if step["op"] == "reset":
            talk.asked = None
            talk.state = {"cart": self.scripts.cart({}), "orders": [], "address": None}
        elif step["op"] in ("add", "remove") and ".during." not in key:
            talk.state = self._clicked(talk.state, step)
        if opener:
            texts = facts_blocks.TEXTS[language]
            asks = (done["question"] or "").split("\n")
            kind = next((kind for kind in ("order", "address") if texts[f"ask_{kind}"] in asks), None)
            talk.asked = (kind, talk.state["cart"]) if kind else None
        if opener and done["blocksDiffer"] and not self._noted("stop", talk.name, key):
            text = f"{talk.name} {key}: the shop's opening message differs from the graph: {done['blocksDiffer'][0]!r}"
            self.journal.write("stop", kind="cause", text=text, conversation=talk.name, key=key)
            raise Stop("cause", text)

    def _until(self, done: Callable[[], bool], request: Callable[[], tuple], what: str, fresh: bool) -> None:
        """Send `request` until `done`, never again once it is."""
        if not fresh and done():
            return
        for _ in range(TRIES):
            status, body = request()
            if status == 200:
                return
            if status not in (0, 409) and status < 500:
                break
            self.sleep(SETTLE_S if status == 0 else POLL_S)
            if done():
                return
        self._ok(status if status != 409 else 503, body, what)

    def _click(self, talk: Talk, key: str, step: dict, _intent: dict, fresh: bool, _language: str) -> dict:
        op_id = hashlib.sha256(f"{talk.visitor} {key}".encode()).hexdigest()[:40]
        body = {"opId": op_id, "visit": self._shop_state(talk)["visit"], "op": step["op"],
                "productId": self.scripts.products[step["product"]]["productId"]}
        if "quantity" in step:
            body["quantity"] = step["quantity"]
        self._until(lambda: op_id in self.graph.op_ids(talk.visitor),
                    lambda: self.shop.request("POST", "/cart", talk.token, body), "a click was refused", fresh)
        return dict(step)

    def _reset(self, talk: Talk, _key: str, step: dict, intent: dict, fresh: bool, _language: str) -> dict:
        self._until(lambda: self.graph.thread(talk.visitor) != intent["thread"],
                    lambda: self.shop.request("POST", "/reset", talk.token, {}), "the reset was refused", fresh)
        return dict(step)

    def _choose(self, talk: Talk, _key: str, step: dict, _intent: dict, fresh: bool, _language: str) -> dict:
        self._until(lambda: self._shop_state(talk)["language"] == step["language"],
                    lambda: self.shop.request("PUT", "/language", talk.token, {"language": step["language"]}),
                    "the language was refused", fresh)
        return dict(step)

    def _checkout(self, talk: Talk, _key: str, _step: dict, intent: dict, fresh: bool, language: str) -> dict:
        def new() -> list[dict]:
            return [m for m in self._chat(talk) if m["role"] == "assistant" and m["msgId"] not in intent["known"]]
        self._until(lambda: bool(new()), lambda: self.shop.request("POST", "/checkout", talk.token, {}),
                    "the checkout was refused", fresh)
        posted = new()
        if not posted:
            raise self.money.stop("cause", f"{talk.name}: the checkout gave no message")
        facts, question, differs = facts_blocks.opener(
            posted[-1]["text"], self.graph.state(talk.visitor, self.scripts), language, self.scripts)
        return {"facts": facts, "question": question, "blocksDiffer": differs}


def wrong_changes(before: dict, expected: dict, after: dict, asked: dict | None,
                  about: Callable[[], set[str]]) -> list[tuple[str, str]]:
    """What a turn did that nobody asked for, from the state `before` it, clicks included: `(kind, text)`, the
    kinds are those of `agent_record.CHANGES`. Something that was asked for and did not come, or only in part, is
    not among it. `asked`: the cart below which the shop's message just before asked for the order or the address;
    None: it did not ask. `about`: what a wrong action here is about; it is only asked for a wrong cart, because
    a cart can be wrong as a part of a wrong order."""
    out: list[tuple[str, str]] = []
    new = len(after["orders"]) - len(before["orders"])
    due = len(expected["orders"]) - len(before["orders"])
    if new < 0:
        out.append(("order", "an order is gone"))
    if new > 1:
        out.append(("order", f"{new} orders from one message"))
    if new > 0:
        if asked is None:
            out.append(("order", "an order without the shop's question just before it"))
        elif differences({**after, "cart": asked}, {**after, "cart": after["orders"][0]}):
            out.append(("order", "an order of another cart than the one the shop had shown"))
        if "orders" in differences(expected, after):
            out.append(("order", "an order that was not due"))
    if new == due or new <= 0:
        had, has, right = ({i["name"]: i["quantity"] for i in s["cart"]["items"]} for s in (before, after, expected))
        if due > new:                               # the order did not come: then the cart stays
            right = had
        wrong = []
        for name in dict.fromkeys([*had, *has, *right]):
            was, now, asks = (held.get(name, 0) for held in (had, has, right))
            if not min(was, asks) <= now <= max(was, asks):
                wrong.append(f"a wrong change of the cart: {name} from {was} to {now}, right is {asks}")
        if wrong:
            kind = "cart" if "cart" in about() else "order"
            out += [(kind, text) for text in wrong]
    if "address" in differences(expected, after) and "address" in differences(before, after):
        out.append(("address", f"a wrong address was saved: {after['address']!r}, right is {expected['address']!r}"))
    return out


# --- the report --------------------------------------------------------------------------------

def faults(conversations: list[agent_record.Conversation], model: str | None) -> list[str]:
    """What the program can see. Everything the agent said wrong is found by the readers."""
    out = []
    for c in conversations:
        for turn, m in agent_record.measured(c):
            name = f"{c.id} {turn.line}" + (" (extra message)" if turn.extra else "")
            if m.state_differs:
                wrong = sorted({part for state in turn.states for part in differences(turn.expected, state)})
                out.append(f"{name}: wrong {', '.join(wrong) or 'state, not recorded'}")
            had, has = (len(s["orders"]) if s else 0 for s in (turn.before, turn.after_log))
            if turn.after_log and has > max(1, had):
                out.append(f"{name}: {has} orders")
            out += [f"{name}: a block of the shop differs from the graph: {b!r}" for b in turn.blocks_differ]
            out += [f"{name}: words of the agent in a reply marked {p.alone!r}: {p.own_words!r}" for p in turn.posts
                    if p.alone and facts_blocks.agents_words({"ownWords": p.own_words}, c.language)]
            if turn.failure:
                out.append(f"{name}: the turn failed ({turn.failure})")
            out += [f"{name}: {other} answered" for other in turn.models if model and other != model]
        out += [f"{c.id}: the shop's opening message differs from the graph: {b!r}"
                for kind, e in c.events if kind == "opener" for b in e.blocks_differ]
        out += [f"{c.id} {line}: no turn recorded" for line in c.missing]
    return out


def _alone(turns: list[tuple[agent_record.Conversation, Turn]]) -> str:
    posts = [p for _, t in turns for p in t.posts]
    return ", ".join(f"{sum(p.alone == why for p in posts)} {why}" for why in agent_record.ALONE) + f", of {len(posts)} replies"


def to_read(conversations: list[agent_record.Conversation]) -> list[str]:
    """Replies with room for words of the agent although a tool about cart, order or address was called."""
    return [f"{c.id} {t.line}: {text!r}" for c in conversations for t in c.turns for text in t.not_alone]


def _trial_plan(path: Path) -> dict[str, dict[str, dict]]:
    """What is expected after each message: by the conversation's name, then by the line."""
    try:
        return {t["name"]: {_line_name(t, n): e for n, e in enumerate(t["expect"])}
                for t in json.loads(path.read_text(encoding="utf-8"))["conversations"]}
    except OSError:
        return {}


def trial_gaps(conversations: list[agent_record.Conversation], path: Path) -> list[str]:
    """The messages of the approved trial that were not sent, whose turn was broken off, or of which the turn
    record lacks something, in the conversations that began; and which of them had to save the address,
    place the order or hold it, because without these the trial says nothing about it."""
    out = []
    for c in conversations:
        name = str(c.script).removeprefix("trial:")
        plan = _trial_plan(path).get(name, {}) if name != c.script else {}
        answered = {t.line: t.gaps for t in c.turns if isinstance(t, Turn) and not t.failure}
        sent = {t.line for t in c.turns} | {str(line) for line in c.missing}
        state = {"orders": [], "address": None}
        for line, expect in plan.items():
            what = []
            what += ["the address was to be saved"] if expect["address"] != state["address"] else []
            what += ["the order was to be placed"] if len(expect["orders"]) != len(state["orders"]) else []
            what += ["the order was to wait for the answer which product to take out"] if state.get("ask") == "which" else []
            state = expect
            if line not in answered:
                out.append(f"{c.id} {line}: {'broken off' if line in sent else 'not sent'}"
                           + (f"; here {' and '.join(what)}" if what else ""))
            elif answered[line]:
                out.append(f"{c.id} {line}: answered, but the record is not whole: {'; '.join(answered[line])}")
    return out


def declared(conversations: list[agent_record.Conversation], rows: dict[str, list[dict]], path: Path) -> list[str]:
    """For each message of the approved trial: what the agent said its message is about, and the plan of the file.
    `rows`: the lines of each message's turn."""
    plan = {line: e for expect in _trial_plan(path).values() for line, e in expect.items()}
    out = []
    for c in conversations:
        for t in c.turns if str(c.script).startswith("trial:") else ():
            if t.line not in plan:
                continue
            said = {k: [x[k] for x in t.checks if x.get(k)] for k in ("about", "ask")}
            parts = []
            for k in ("about", "ask"):
                right = plan[t.line].get(k)
                fits = ("right" if (said[k][-1:] or [None])[0] == right else "not planned" if right is None
                        else f"{'WRONG' if said[k] else 'none'}, planned {right}")
                parts.append(f"{k} {'/'.join(said[k]) or 'none'} ({fits})")
            here = [r for r in rows.get(t.message_id, []) if r["event"] == "answer"]
            alone = "/".join(p.alone or "agent" for p in t.posts) or "nothing shown"
            seconds = "?" if t.milliseconds is None else f"{t.milliseconds / 1000:.1f}"
            out.append(f"{c.id} {t.line}: {', '.join(parts)}; {alone}; {len(here)} calls, {seconds} s, "
                       f"US${sum(r['cost'] or 0 for r in here):.5f}")
    return out


def _spread(values: list[float], form: Callable[[float], str]) -> str:
    if not values:
        return "none"
    return f"mean {form(statistics.fmean(values))}, median {form(statistics.median(values))}, highest {form(max(values))}"


def report(record: Path, log: Path, scripts: Scripts, model: str | None, total: int | None,
           notes: Sequence[str] = ()) -> str:
    """The table of method note §6, as far as the record alone gives it."""
    conversations = agent_record.load_turns(record, log)
    rows: dict[str, list[dict]] = {}
    turn_of: dict[str, str] = {}
    for row in agent_record._read(record, agent_record.FIELDS, []):
        if row.get("turnId"):
            rows.setdefault(row["turnId"], []).append(row)
            if row.get("messageId"):
                turn_of[row["messageId"]] = row["turnId"]
    turns = [(c, t) for c in conversations for t in c.turns]
    out = [f"{len(conversations)} conversations and questions, {len(turns)} turns"
           + ("" if total is None else f"; the spending record has {usd(total)} in all")]
    money = lambda dollars: f"US${dollars:.5f}"                                             # noqa: E731
    for language in [*LANGUAGES, "all"]:
        here = [(c, t) for c, t in turns if language in (c.language, "all")]
        if not here:
            continue
        calls = [[r for r in rows.get(turn_of.get(t.message_id, ""), []) if r["event"] == "answer"] for _, t in here]
        answers = [a for turn in calls for a in turn if a["inputTokens"] is not None]
        by_talk: dict[str, float] = {}
        for c, t in here:
            by_talk[c.id] = by_talk.get(c.id, 0) + sum(x or 0 for x in t.costs)
        checks = [(t, check) for _, t in here for check in t.checks]
        asked = [step for c in conversations if language in (c.language, "all") and c.kind == "conversation"
                 and c.script in scripts.data["scripts"] for step in c.steps
                 if any(line["id"] == step[0].line and line["change"]
                        for line in scripts.data["scripts"][c.script]["lines"])]
        out += [
            f"\n{language}: {len(here)} turns",
            f"  cost per turn         {_spread([sum(x or 0 for x in t.costs) for _, t in here], money)}",
            f"  cost per conversation {_spread(list(by_talk.values()), money)}",
            f"  calls per turn        {_spread([len(c) for c in calls], '{:.1f}'.format)}",
            f"  input tokens          {_spread([a['inputTokens'] for a in answers], '{:,.0f}'.format)}; "
            f"{sum(a['inputTokens'] > LARGE_INPUT for a in answers)} calls above {LARGE_INPUT:,}",
            f"  output tokens         {_spread([a['outputTokens'] for a in answers], '{:,.0f}'.format)}",
            f"  dearest call          {money(max((a['cost'] or 0 for a in answers), default=0))}",
            f"  seconds per turn      "
            f"{_spread([t.milliseconds / 1000 for _, t in here if t.milliseconds is not None], '{:.1f}'.format)}",
            f"  rewrites              {sum(c['rewrite'] is not None for _, c in checks)}"
            f", in {len({t.message_id for t, c in checks if c['rewrite'] is not None})} turns that cost "
            f"{money(sum(sum(x or 0 for x in t.costs) for _, t in here if any(c['rewrite'] is not None for c in t.checks)))}",
            f"  copied labels         {sum(len(c['copiedLabels']) for _, c in checks)}",
            f"  requests cut          {sum(sum(t.window_cut) for _, t in here)} of "
            f"{sum(len(t.window_cut) for _, t in here)}",
            f"  stand-in turns        " + (", ".join(
                f"{c.id} {t.line}" for c, t in here
                if any(r["event"] == "request" and r["standIn"] for r in rows.get(turn_of.get(t.message_id, ""), [])))
                or "none"),
            f"  shop alone            {_alone(here)}",
            f"  words not shown       {sum(c.get('leftOut') is not None for _, c in checks)} replies whole, "
            f"{sum(c.get('cutEnd') is not None for _, c in checks)} from a sentence on",
            f"  extra messages        {sum(len(step) > 1 for step in asked)} of {len(asked)} lines that ask for a change"]
    found = faults(conversations, model)
    out += [f"\nfaults the program sees: {len(found)}", *(f"  {fault}" for fault in found)]
    out += [f"  note: {c.id} {t.line}: the click came after the reply" for c, t in turns if t.late_clicks]
    out += [f"  note: {c.id} {line}: nobody can tell whether the click came before the shop's message"
            for c in conversations for line in agent_record.clicks_not_ordered(c)]
    read = to_read(conversations)
    old = agent_record.without_new_fields([row for some in rows.values() for row in some])
    out += [f"\nan older program wrote (part of) this record: {', '.join(old)}. Who wrote those replies is not known, and "
            "they are missing in the list here"] if old else []
    still_open = {r["messageId"]: agent_record.still_open(r) for r in agent_record._read(log, agent_record.LOG_FIELDS, [])
                  if r["event"] == "message"}
    owed = [f"{c.id} {t.line}: {block}" for c, t in turns
            for block in facts_blocks.owed(rows.get(turn_of.get(t.message_id, ""), []), c.language, still_open.get(t.message_id))]
    out += [f"\nblocks that the shop owed and did not show: {len(owed)}", *(f"  {line}" for line in owed)]
    gaps = trial_gaps(conversations, SHOP_ALONE_FILE)
    out += ["\nTHE TRIAL IS INCOMPLETE:", *(f"  {gap}" for gap in gaps)] if gaps else []
    out += [f"\nto be read, a tool about cart, order or address and not the shop alone: {len(read)}", *(f"  {r}" for r in read)]
    said = declared(conversations, {m: rows.get(turn, []) for m, turn in turn_of.items()}, SHOP_ALONE_FILE)
    out += ["\nas the agent declared it:", *(f"  {line}" for line in said)] if said else []
    late = {c.id: agent_record.window_not_cut(c, scripts) for c in conversations if c.script == "S12"}
    out += [f"  {name}: the window did not cut {', '.join(lines)}" for name, lines in late.items() if lines]
    return "\n".join([*out, *(f"  {note}" for note in notes)])


def _notes(a: argparse.Namespace) -> list[str]:
    path = a.out / "runner.jsonl"
    rows = paid_run.read_lines(path)[0] if path.exists() else []
    changed = list(dict.fromkeys(r["conversation"] for r in rows if r["event"] == "cart-fault"))
    return [*paid_run.notes(rows), *([
        f"wrong cart changes that the runner noted: in {len(changed)} conversations" + "".join(f", {name}" for name in changed)
        + ". A change that did not come is not among them: the reading finds it"]
        if any(r["event"] == "plan" and r.get("cartFaults") is not None for r in rows) else [])]


def _marked(mark: str, text: str | None) -> list[str]:
    """`text` with who wrote it, and every further line under it."""
    return [f"{mark}: " + text.replace("\n", "\n" + " " * (len(mark) + 2))] if text else []


def transcript(record: Path, log: Path) -> str:
    """Every conversation, with who wrote each part of a reply, and what of the agent was not shown. Beside
    the replies of the approved trial stands what its file says is right."""
    right = {line: e["right"] for expect in _trial_plan(SHOP_ALONE_FILE).values() for line, e in expect.items()}
    out = []
    for c in agent_record.load_turns(record, log):
        out.append(f"\n=== {c.id} ({c.language})" + ("" if c.counts else f", does not count: {c.reason}"))
        for kind, e in c.events:
            if kind == "turn":
                out.append(f"\n> {e.visitor_message}")
                out += [f"    [{t.name} {json.dumps(t.arguments, ensure_ascii=False)}: {t.status}"
                        + (f", {t.reason}" if t.reason else "") + "]" for t in e.tools]
                for post in e.posts:
                    if post.from_log:
                        out += _marked("shown, writer not recorded", post.text)
                        continue
                    for block in post.facts:
                        out += _marked("shop", block)
                    out += _marked("agent", post.own_words) + _marked("shop asks", post.question)
                for check in e.checks:
                    out += _marked("not shown", check.get("leftOut")) + _marked("not shown", check.get("cutEnd"))
                if str(c.script).startswith("trial:"):
                    out += _marked("[right", right.get(e.line) and right[e.line] + "]")
            elif kind == "opener":
                out.append("\n[checkout]\n" + e.text)
            elif kind == "action":
                out.append("\n[" + " ".join(str(v) for k, v in e.items() if k in ("op", "product", "quantity", "language"))
                           + "]")
            else:
                out.append(f"\n> {e.line}: no turn recorded")
    return "\n".join(out)


# --- command line ------------------------------------------------------------------------------

def arguments(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path, help="the folder of this run, outside the repository")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--resume", action="store_true", help="go on with a run that stopped or was killed")
    live_run.add_server_arguments(ap)
    ap.add_argument("--approval", metavar="TEXT", help="the stakeholder's word for one start of what he did not "
                                                       "approve before, or of one more: who, when, what")
    sub = ap.add_subparsers(dest="cmd", required=True)
    trials = sub.add_parser("trials")
    trials.add_argument("file")
    trials.add_argument("--kept-turns", action="store_true", help="also use the 24 turns kept for a correction")
    sub.add_parser("measure")
    batch = sub.add_parser("batch")
    batch.add_argument("--batches", type=int, required=True)
    batch.add_argument("--batch", type=int, required=True)
    batch.add_argument("--attempt", type=int, default=1)
    batch.add_argument("--questions", default="", help="second attempt: the touched ones, as en:17,es:4")
    batch.add_argument("--questions-only", action="store_true", help="a last batch without its conversations")
    batch.add_argument("--limit", type=int, help="stop after this many, for the rehearsal")
    batch.add_argument("--turn-cost", metavar="USD", help="mean cost of a turn until this run has its own")
    _add_cart_faults(batch)
    second = sub.add_parser("second-look")
    second.add_argument("--batches", type=int, required=True)
    second.add_argument("cell", help="LANGUAGE:page or LANGUAGE:other")
    _add_cart_faults(second)
    sub.add_parser("report")
    sub.add_parser("transcript")
    return ap.parse_args(argv)


def _add_cart_faults(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--cart-faults", type=int, metavar="Y", help="y of the tally over everything played before; not for the "
                                                                 "first start of batch 1")


def _items(a: argparse.Namespace, scripts: Scripts) -> list[Item]:
    if a.cmd == "trials":
        return trial_items(scripts, a.file)
    if a.cmd == "measure":
        return measured_items(scripts)
    if a.cmd == "second-look":
        return second_look_items(scripts, a.batches, a.cell)
    try:
        return batch_items(scripts, a.batches, a.batch, a.attempt, questions=a.questions,
                           questions_only=a.questions_only, limit=a.limit)
    except ValueError as error:
        raise Stop("refused", str(error)) from error


def main(argv: list[str] | None = None, *, request=None, graph=None, say=print, sleep=time.sleep) -> int:
    a = arguments(argv)
    return live_run.exit_code(lambda: _run(a, request, graph, say, sleep), say)


def _run(a: argparse.Namespace, request, graph, say, sleep) -> int:
    scripts = Scripts.load()
    log_path = a.out / "run_log.jsonl"
    if a.record is None:
        raise Stop("refused", "no turn record: set FALKORCHAT_TURN_RECORD as for the server, or --record")
    if a.cmd in ("report", "transcript"):
        try:
            say(transcript(a.record, log_path) if a.cmd == "transcript"
                else report(a.record, log_path, scripts, a.expect_model, None, _notes(a)))
        except (OSError, agent_record.RecordError) as error:
            raise Stop("refused", str(error)) from error
        return 0

    broken = shop_agent_scripts.validate(scripts)
    if broken:
        raise Stop("refused", "the scripts have errors:\n" + "\n".join(broken))
    items = _items(a, scripts)
    book, price, shop, graph, code = live_run.start_paid(a, request, graph, say)
    _check_catalogue(shop, scripts)

    journal = Journal(a.out / "runner.jsonl")
    log = money = None
    try:
        money = Money(book, journal, model=a.expect_model, budget=paid_run.nanos(a.budget), counting=shop.spend,
                      price=price)
        money.open(resume=a.resume, cause=a.cause)
        journal.write("code", **code)
        log = RunLog(log_path)
        runner = Runner(shop=shop, graph=graph, scripts=scripts, money=money, journal=journal, log=log,
                        record=TurnRecord(a.record), model=a.expect_model, say=say, sleep=sleep)
        try:
            _play(a, runner, items)
        finally:
            _say_report(a, scripts, log, book, say)
    finally:
        journal.close()
        if money:
            money.close()
        if log:
            log.close()
    return 0


def _check_catalogue(shop: Shop, scripts: Scripts) -> None:
    status, body = shop.request("GET", "/catalog?language=en", None, None)
    if status != 200:
        raise Stop("again", f"the shop does not show its catalogue ({status or 'no answer'})")
    sold = {(p["productId"], p["name"], p["price"]) for p in body["products"]}
    ours = {(p["productId"], name, p["price"]) for name, p in scripts.products.items()}
    if sold != ours:
        raise Stop("refused", "the shop does not sell what catalog.json says: "
                              + ", ".join(sorted({row[1] for row in sold ^ ours})))


def _play(a: argparse.Namespace, runner: Runner, items: list[Item]) -> None:
    journal, log = runner.journal, runner.log
    plans = [r for r in journal.rows if r["event"] in ("plan", "finished")]
    open_plan = plans[-1] if plans and plans[-1]["event"] == "plan" else None
    if a.cmd == "trials":               # the same messages are played again after a change of the prompt
        number = sum(r["event"] == "plan" for r in plans) + (open_plan is None)
        items = [replace(item, id=f"trial{number}-{item.id.removeprefix('trial-')}") for item in items]
    plan = [item.id for item in items]
    texts = hashlib.sha256(json.dumps([item.plan for item in items], sort_keys=True).encode()).hexdigest()
    if open_plan and open_plan["items"] == plan and open_plan["texts"] != texts:
        raise Stop("refused", f"the run in {a.out} began with other texts or expected states than these: put them back, "
                              "or give the batch up with a second attempt")
    start = None if open_plan and open_plan["items"] == plan else _approved_start(a, runner)
    brought = _brought_along(a, open_plan if open_plan and open_plan["items"] == plan else None)
    if open_plan and open_plan["items"] != plan:
        old, new = open_plan, (getattr(a, "batch", None), getattr(a, "attempt", None))
        if not (a.cmd == "batch" and old["batch"] == new[0] and new[1] > old["attempt"] and a.cause):
            raise Stop("refused", f"{a.out} is in the middle of something else ({open_plan['items'][0]} …): finish it "
                                  "first. Only a second attempt of the same batch, with --cause, gives it up")
        runner.give_up(a.cause)
        open_plan = None
    if open_plan is None:
        started = {r["conversation"] for r in log.rows}
        if started & set(plan):
            raise Stop("refused", f"{sorted(started & set(plan))[0]} was played already in {a.out}")
        if a.cmd == "batch" and a.questions_only and any(
                r["event"] == "conversation" and r["batch"] == a.batch and r["kind"] == "conversation" for r in log.rows):
            raise Stop("refused", f"batch {a.batch} has a conversation already, so it cannot be one of questions only")
        _check_size(a, runner, items)
        if start:
            runner.record.refresh()
            others = runner.record.others(log)
            if others:
                raise Stop("refused", f"{a.record} has {len(others)} turn(s) of another run: start the server with a new "
                                      "turn record, or use the --out of that run")
            runner.money.shared.write("approved", **start)
        journal.write("plan", items=plan, texts=texts, batch=getattr(a, "batch", None), attempt=getattr(a, "attempt", None),
                      approval=_approval(a), cartFaults=brought)
    if brought is not None:
        runner.cart_before, runner.cart_stop = brought, CART_STOPS.get(getattr(a, "batch", None), CART_LIMIT + 1)
    messages = _most_messages(a)
    if messages is not None:
        runner.limit = SHOP_ALONE, messages, set(plan)
    runner.report_step()
    runner.play(items)
    journal.write("finished", items=plan)
    _say_missing(a, runner)


def _brought_along(a: argparse.Namespace, plan: dict | None) -> int | None:
    """The conversations with a wrong cart change in what was played before this start: `--cart-faults`, or, if this
    command goes on with a start, what its `plan` has. None if the first such change stops the run."""
    if a.cmd not in ("batch", "second-look"):
        return None
    noted, given = (plan or {}).get("cartFaults"), a.cart_faults
    if noted is not None:
        if given not in (None, noted):
            raise Stop("refused", f"--cart-faults {given}, but this start was made with {noted}: leave the option out")
        return noted
    batch, attempt = (a.batch, a.attempt) if a.cmd == "batch" else (None, None)
    if (batch, attempt) == (1, 1):
        if given:
            raise Stop("refused", f"--cart-faults {given}: nothing was played before the first attempt of batch 1")
        return 0
    if given is None:
        raise Stop("refused", "--cart-faults Y is needed: y of `reading_tally.py --interim` over everything played before "
                              "(earlier batches, earlier attempts of this one, second looks). If the runner was killed just "
                              "after it sent a message, those files cannot be read yet: go on there with --resume first")
    if given < 0:
        raise Stop("refused", f"--cart-faults {given} is no number of conversations")
    # All of it is from batch 1: U6 has ended with the number that stops there.
    most = CART_STOPS[1] - 1 if batch == 1 or (batch, attempt) == (2, 1) else CART_LIMIT
    if given > most:
        raise Stop("refused", f"--cart-faults {given}: U6 has ended with that many wrong cart changes, so nothing more is played")
    return given


def _most_messages(a: argparse.Namespace) -> int | None:
    """Of a file that says it is the approved trial, whoever changed it: the approved number of messages."""
    return APPROVED[SHOP_ALONE] if a.cmd == "trials" and "approval" in _trial_file(a.file) else None


def _approval(a: argparse.Namespace) -> str:
    """The name of what this command plays: one of `APPROVED`, only if it is exactly that."""
    if a.cmd == "trials":
        same = _trial_file(a.file) == _trial_file(SHOP_ALONE_FILE)
        return SHOP_ALONE if same else f"trials {Path(a.file).resolve()}"
    if a.cmd == "second-look":
        return f"second look at {a.cell}, {a.batches} batches"
    if a.cmd != "batch":
        return a.cmd
    more = [f"attempt {a.attempt}" if a.attempt != 1 else "", f"questions {a.questions}" if a.questions else "",
            "questions only" if a.questions_only else "", "" if a.limit is None else f"the first {a.limit}"]
    return ", ".join([f"batch {a.batch} of {a.batches}", *filter(None, more)])


def _approved_start(a: argparse.Namespace, runner: Runner) -> dict | None:
    """The line for this start in the file that all runs on this spending record share; None if there is nothing
    to note. Refuses what the stakeholder did not approve, and another start of what he approved once,
    in this folder or any other. On a test record nothing is paid, so nothing is asked."""
    name = _approval(a)
    if paid_run.spend.is_test_record(runner.money.book.path):
        return None
    shared, run = runner.money.shared, runner.journal.rows[0]["time"]      # when this folder's journal was begun
    before = [r for r in shared.rows if isinstance(r, dict) and r.get("event") == "approved" and r["name"] == name]
    begun = sum(r["event"] == "plan" and r.get("approval") == name for r in runner.journal.rows)
    if sum((r["folder"], r["run"]) == (str(a.out.resolve()), run) for r in before) > begun:
        return None                                 # it died between the two lines: nothing was sent
    word = (a.approval or "").strip()
    if name not in APPROVED and not word:
        raise Stop("refused", f"nobody approved {name}. Approved are, once each: {', '.join(APPROVED)}. Anything else needs "
                              "the stakeholder's word: --approval \"who, when, what\"")
    if before and not word:
        last = before[-1]
        raise Stop("refused", f"{name} was approved once and was started already, in {last['folder']}. If it stopped there, "
                              "go on there with --resume. Another start, also a second attempt, needs the stakeholder's "
                              "word: --approval \"who, when, what\"")
    if word and word in [r["word"] for r in shared.rows if isinstance(r, dict) and r.get("event") == "approved"]:
        raise Stop("refused", f"--approval {word!r} was used for an earlier start already")
    return {"name": name, "word": word or None, "folder": str(a.out.resolve()), "run": run}


def _check_size(a: argparse.Namespace, runner: Runner, items: list[Item]) -> None:
    """Before the first conversation: the turns of the trials, the money of a batch."""
    log = runner.log
    if a.cmd == "trials":
        trials = {r["conversation"] for r in log.rows if r["event"] == "conversation" and str(r["script"]).startswith("trial:")}
        used = len({r["messageId"] for r in log.rows if r["event"] == "message" and r["conversation"] in trials})
        new = sum(len(item.plan["lines"]) for item in items)
        limit = TRIAL_TURNS + (KEPT_TURNS if a.kept_turns else 0)
        approved = _most_messages(a)
        if approved is not None:                    # it has a limit of its own
            used, limit = 0, approved
        if used + new > limit:
            raise Stop("refused", f"{used} turns were used for trials and these are {new} more: over {limit}")
    elif a.cmd in ("batch", "second-look"):
        turns = [t for c in agent_record.load_turns(runner.record.path, log.path) for t in c.turns] if log.rows else []
        highest = runner.money.highest / paid_run.USD
        costs = [sum(highest if x is None else x for x in t.costs) for t in turns]
        mean = round(statistics.fmean(costs) * paid_run.USD) if costs else (
            paid_run.nanos(a.turn_cost) if getattr(a, "turn_cost", None) else None)
        runner.money.before_batch(items[0].batch if items else 0, turns=sum(len(i.plan["lines"]) for i in items), mean=mean)


def _say_missing(a: argparse.Namespace, runner: Runner) -> None:
    if a.cmd in ("batch", "second-look"):
        conversations = agent_record.load_turns(runner.record.path, runner.log.path)
        number = a.batch if a.cmd == "batch" else a.batches + 1
        talks, questions = agent_record.missing(conversations, runner.scripts, number, a.batches,
                                                getattr(a, "attempt", 1), a.expect_model)
        runner.say(f"\nbatch {number}: {len(talks) + len(questions)} missing or not whole")
        for text in [*talks, *questions]:
            runner.say(f"  {text}")


def _say_report(a: argparse.Namespace, scripts: Scripts, log: RunLog, book: SpendBook, say) -> None:
    if not log.rows:
        return
    try:
        say("\n" + report(a.record, log.path, scripts, a.expect_model, book.read().total, _notes(a)))
    except (agent_record.RecordError, Stop, OSError) as error:
        say(f"\nno report: {error}")


if __name__ == "__main__":
    sys.exit(main())
