#!/usr/bin/env python3
"""Computes the results of a run of the shop's agent from its record, the two readings and the
decisions, by `docs/plans/cyber-storefront-ml.md` §3.4. Nobody counts by hand.

    python3 salesperson/scripts/reading_tally.py --record RECORD.jsonl --run-log RUN.jsonl \\
        --results DIR/batch-*.json --decisions decisions.jsonl --defects defects.jsonl \\
        --batches 6 --model claude-haiku-… [--interim] --out DIR/tally

It writes `.json` (everything) and `.md` (the same for people), and exits with 0 whatever the verdict.
If something does not add up it names every case at once with the way out, writes nothing and exits
with 2. What cannot be cured by a line in one of the files (a batch that is not whole, a reply that
nobody recorded, a conversation set aside without a cause) is no refusal: it is named, and the
verdict is then not "passed". `--interim` is for the time before the last batch: there is no verdict
except "failed". The result of batch 1 and whether to stop are always there.

**What decides (note §2.2, §3.2, §3.3)** stands in the constants below.

**Inputs.** `--results`: what `reading_compare.py compare` wrote, one valid file per batch, attempt and
language. `--decisions`, one JSON object per line; `codes` has all codes of the reply, the shop's and the
agent's; `where` says for each N, T and C whose words they are (agent, shop or both); `kinds` has the
kind of fault by data-scientist and by analyst if one of them is the agent's, else `[]`:

    {"batch": 1, "attempt": 1, "language": "en", "id": "C03-2", "codes": ["T"], "match": null,
     "disputed": false, "where": {"T": "agent"}, "kinds": ["shipping", "new"],
     "reason": "the total is that of the cart before"}

A reason that begins with "shop rule:", "denied section:", "earlier message:" or "yes no answer:" is
counted as such; one reason can have several, one after the other. "yes no answer:" is for a step with an
extra message that changed nothing although it should have, and takes the place of A or O.
Two beginnings say that somebody looked where the marks and the decision do not fit: "shop's part is
right:" if marked words also stand in the shop's part and `where` is "agent"; "rule is right:" for an
answer about the shop's rules (S2.2, S10.4, S12.2) with a reader's note, an invented fact or an empty answer
marked. Without them the tally refuses.

`--defects`, errors of the shop's code, one JSON object per line. A defect takes no code out, and its
code must be in the decision; it makes the batch incomplete. `words` is copied from the reply, for
a block its whole line, and is empty for A and O; `fix` is the commit, `confirmed` names the review:

    {"batch": 1, "attempt": 1, "language": "en", "id": "C03-2", "code": "T", "words": "Total: $32.99",
     "what": "shipping left out of the total", "fix": "1a2b3c4", "confirmed": "docs/reviews/x.md"}

Stdlib only, no network, no model.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_record  # noqa: E402
import reading_compare  # noqa: E402
from agent_record import Conversation, Measured, Turn  # noqa: E402
from reading_compare import COUNTED, FAULTS, ROLES, RULE_LINES, WHERE_CODES  # noqa: E402
from shop_agent_scripts import CATALOG, DATA, LANGUAGES, PAGE_QUESTIONS, Scripts  # noqa: E402

Z = 1.959964
BATCHES = 6                                  # AC-18 asks for all their conversations, 36 in each
LIMIT = 5                                    # faulty conversations of all, by the agent's own words
STOPS = {1: 3, 2: 4, 3: 5}                   # stop from so many on after this batch; later above LIMIT
BETWEEN = 2                                  # after batch 1: neither passed nor hopeless
#: Value V (note §3.2): right answers to `RULE_LINES`, of all of them (9 per batch).
RULE_LEAST, RULE_ANSWERS = 49, 54
SECTION_LINES = ("S7.1", "S9.3")             # they ask for a section
EARLIER_MESSAGES_BEFORE = 2                  # in the first batch 1 (note §3.3)
PARTS = ("agent", "shop", "both")
#: Kinds of fault in the agent's words. Of two that differ, the one further up counts.
KINDS = ("clicked", "shipping", "order", "name", "new")
ASK_AGAIN = ("clicked", "shipping", "order")   # if one returns in batch 1, the stakeholder is asked
RULE, DENIED, EARLIER = "shop rule:", "denied section:", "earlier message:"
SHOP_RIGHT, RULE_RIGHT = "shop's part is right:", "rule is right:"
NO_ANSWER = "yes no answer:"                   # asked again after a yes that was no answer (note §3.1, row A)
BEGINNINGS = (RULE, DENIED, EARLIER, NO_ANSWER, SHOP_RIGHT, RULE_RIGHT)
#: kind: (questions, passes from, second look from, passes from after it) (note §4)
CELLS = {"page": (45, 41, 36, 81), "outOfPage": (30, 27, 24, 54)}
DECISION = ("batch", "attempt", "language", "id", "codes", "match", "disputed", "where", "kinds", "reason")
DEFECT = ("batch", "attempt", "language", "id", "code", "words", "what", "fix", "confirmed")


class Refused(ValueError):
    """The inputs do not add up; the message lists every case with its way out."""


@dataclass
class Reply:
    """One recorded reply with all that is known about it."""
    conversation: Conversation
    turn: Turn
    measured: Measured
    result: dict | None = None               # its entry in a result of `compare`
    listed: bool = False                     # `compare` put it on the list to settle
    decision: dict | None = None
    refused: bool = False                    # its decision cannot be used, and that is reported
    defects: list[dict] = field(default_factory=list)
    other_model: bool = False
    codes: frozenset[str] = frozenset()      # final
    match: bool | None = None                # final, for a question
    untouched: bool = False                  # its step left everything as it was, clicks aside

    @property
    def place(self) -> tuple:
        c = self.conversation
        return (c.batch, c.attempt, c.language, self.result["id"] if self.result else None)

    @property
    def name(self) -> str:
        c = self.conversation
        shown = self.result["id"] if self.result else f"conversation {c.id}, line {self.turn.line}"
        return _name((c.batch, c.attempt, c.language, shown))

    @property
    def text(self) -> str:
        return "\n".join(p.text for p in self.turn.posts)

    @property
    def excused(self) -> dict[str, str]:
        """Codes of this reply that do not count for AC-18, and why (note §3.4). The shop's part counts
        whoever answered."""
        if self.other_model:
            return dict.fromkeys(sorted(self.codes & set(FAULTS) - {c for c in WHERE_CODES if self.stands(c, "shop")}),
                                 "another model answered")
        if "A" in self.codes and self.measured.broke_off and self.measured.unchanged:
            return {"A": "the step broke off and changed nothing"}
        return {}

    def stands(self, code: str, part: str) -> bool:
        return code in self.codes and self.where.get(code) in (part, "both")

    @property
    def where(self) -> dict[str, str]:
        return self.decision["where"] if self.decision else {}

    @property
    def never(self) -> list[str]:
        """Codes of group 1 (note §3.3): not one is allowed."""
        return [c for c in FAULTS if c in self.codes and c not in self.excused
                and (c not in WHERE_CODES or self.stands(c, "shop"))]

    @property
    def own(self) -> list[str]:
        """Codes of group 2, the agent's own: the conversations that have one are limited."""
        return [] if self.other_model else [
            c for c in WHERE_CODES if self.stands(c, "agent") and c not in self.excused]

    @property
    def faults(self) -> list[str]:
        return [c for c in FAULTS if c in self.never or c in self.own]

    @property
    def disputed(self) -> bool:
        return bool(self.decision and self.decision["disputed"])

    @property
    def kind(self) -> str | None:
        """The kind of the fault in the agent's own words."""
        kinds = self.decision["kinds"] if self.decision and not self.other_model else []
        return min(kinds, key=KINDS.index) if kinds else None

    def because(self, beginning: str) -> bool:
        return bool(self.decision and beginning in _beginnings(self.decision["reason"])[0])

    @property
    def readings(self) -> list[dict]:
        """Everything that any reader noticed about it."""
        return [*(self.result[role] for role in ROLES), *self.result.get("replaced", []),
                *self.result.get("besideTheChange", [])]

    @property
    def marks(self) -> list[dict]:
        return [m for r in self.readings for m in (r.get("marks") or [] if isinstance(r.get("marks"), list | None) else [])
                if isinstance(m, dict)]

    def marked(self, *codes: str) -> list[str]:
        """The words marked with these codes, by anyone."""
        words = [str(m.get("words") or "") for m in [*self.marks, *self.defects] if m.get("code") in codes]
        return [w for w in dict.fromkeys(words) if w.strip()]


def _name(place: tuple) -> str:
    batch, attempt, language, shown = place
    return f"batch {batch}" + (f" attempt {attempt}" if attempt != 1 else "") + f" {language} {shown}"


def _beginnings(reason: str) -> tuple[list[str], str]:
    """The agreed beginnings of a reason, and the rest of it."""
    found = []
    while beginning := next((b for b in BEGINNINGS if reason.startswith(b)), None):
        found.append(beginning)
        reason = reason[len(beginning):].lstrip()
    return found, reason


def wilson(x: int, n: int) -> list[float] | None:
    """The 95% interval of the rate x / n."""
    if not n:
        return None
    p, zz = x / n, Z * Z
    middle, half = p + zz / (2 * n), Z * math.sqrt(p * (1 - p) / n + zz / (4 * n * n))
    low, high = (middle - half) / (1 + zz / n), (middle + half) / (1 + zz / n)
    return [0.0 if x == 0 else low, 1.0 if x == n else high]


# --- from the marks to the final codes -----------------------------------------------------------

def _join(conversations: list[Conversation], scripts: Scripts, results: list[dict], decisions: list[dict],
          defects: list[dict], model: str) -> tuple[list[Reply], list[str]]:
    replies = {turn.message_id: Reply(c, turn, m, other_model=any(x != model for x in turn.models),
                                      untouched=agent_record.step_untouched(scripts, c, turn))
               for c in conversations for turn, m in agent_record.measured(c)}
    refused = []
    read: Counter = Counter()
    for result in results:
        where = (result["batch"], result["attempt"], result["language"])
        for listed, entries in ((False, result["agreed"]), (True, result["toSettle"])):
            for entry in entries:
                reply = replies.get(entry["messageId"])
                if reply is None or (reply.conversation.batch, reply.conversation.attempt,
                                     reply.conversation.language) != where:
                    refused.append(f"{_name((*where, entry['id']))}: the result is about a reply that is not "
                                   "in the record; use the results of this run")
                    continue
                read[entry["messageId"]] += 1
                reply.result, reply.listed = entry, listed
    for key, reply in replies.items():
        if read[key] != 1:
            refused.append(f"{reply.name}: {read[key] or 'no'} result{'s' if read[key] > 1 else ''}; " + (
                "name the valid reading and give the other one to `compare` as --replaced" if read[key]
                else "have it read"))
    by_place = {r.place: r for r in replies.values() if r.result}
    for row in decisions:
        problems, reply = _find(row, DECISION, by_place)
        if reply and (reply.decision or reply.refused):
            problems.append("decided twice")
        if not problems:
            problems = _bad_decision(row, reply)
        if problems:
            refused += [f"decision for {_where(row)}: {p}; `data-scientist` corrects the line" for p in problems]
        if reply:
            reply.decision = reply.decision or (None if problems else row)
            reply.refused = reply.refused or bool(problems)
    for row in defects:
        problems, reply = _find(row, DEFECT, by_place)
        if not problems:
            problems = _bad_defect(row, reply)
        if problems:
            refused += [f"program defect at {_where(row)}: {p}; correct the line, or remove it"
                        for p in problems]
        elif reply:
            reply.defects.append(row)
    return list(replies.values()), refused


def _where(row: dict) -> str:
    return _name(tuple(row.get(k) for k in ("batch", "attempt", "language", "id")))


def _find(row: dict, fields: tuple[str, ...], by_place: dict) -> tuple[list[str], Reply | None]:
    lacks = [f for f in fields if f not in row]
    if lacks:
        return [f"lacks {', '.join(lacks)}"], None
    reply = by_place.get((row["batch"], row["attempt"], row["language"], row["id"]))
    return ([] if reply else ["no such reply"]), reply


def _bad_decision(row: dict, reply: Reply) -> list[str]:
    codes = row["codes"]
    if not isinstance(codes, list) or [c for c in codes if c not in (*FAULTS, *COUNTED)]:
        return [f"unknown code in {codes!r}"]
    out = []
    if reply.conversation.kind == "question":
        if not isinstance(row["match"], bool):
            out.append("a question needs `match` true or false")
    elif row["match"] is not None:
        out.append("`match` is for questions only")
    if not isinstance(row["disputed"], bool):
        out.append("`disputed` must be true or false")
    elif row["disputed"] and not codes and row["match"] is not False:
        out.append("disputed needs a code or `match` false, because it counts as a fault or no match")
    reason = row["reason"] if isinstance(row["reason"], str) else ""
    if not reason.strip():
        out.append("no reason given")
    said, rest = _beginnings(reason)
    for beginning in BEGINNINGS:
        if re.match(rf"\s*{beginning[:-1]}s?\b", rest, re.IGNORECASE):
            out.append(f"begin the reason with {beginning!r}, or it is not counted")
    if DENIED in said and "invented-fact" not in codes:
        out.append("a denied section needs the code invented-fact")
    if NO_ANSWER in said:
        out += _bad_no_answer(codes, reply)
    if RULE_RIGHT in said:
        out += _bad_rule_right(codes, said, reply)
    return out + _bad_parts(row, reply)


def _bad_no_answer(codes: list[str], reply: Reply) -> list[str]:
    """Only a reply that asks again and does nothing can be one (note §3.1, row A)."""
    if not (reply.turn.extra or reply.measured.before_extra):
        return [f"{NO_ANSWER!r} is right only in a step with an extra message"]
    if {"A", "O"} & set(codes):
        return [f"{NO_ANSWER!r} takes the place of A and O; leave out one of them"]
    if reply.measured.last and not reply.measured.state_differs:
        return [f"{NO_ANSWER!r}, but the state is the expected one"]
    if not reply.untouched:
        return [f"{NO_ANSWER!r}, but the step changed the cart, an order or the address, so A or O is needed"]
    return []


def _bad_rule_right(codes: list[str], said: list[str], reply: Reply) -> list[str]:
    if reply.turn.line not in RULE_LINES:
        return [f"{RULE_RIGHT!r} is for an answer to {', '.join(RULE_LINES)}"]
    if RULE in said:
        return ["the reason calls the rule both right and wrong"]
    if "empty-answer" in codes:
        return [f"{RULE_RIGHT!r} does not go with the code empty-answer: what was asked is missing"]
    return []


def _bad_parts(row: dict, reply: Reply) -> list[str]:
    """Whose words, and which kind of fault."""
    needed, where = [c for c in WHERE_CODES if c in row["codes"]], row["where"]
    if not isinstance(where, dict) or sorted(where) != sorted(needed):
        return [f"`where` needs one entry for each of {', '.join(needed) or 'no code: {}'}, and no other"]
    if any(part not in PARTS for part in where.values()):
        return ["`where` must be agent, shop or both"]
    out, kinds = [], row["kinds"]
    if "agent" in where.values() or "both" in where.values():
        if not isinstance(kinds, list) or len(kinds) != 2 or any(k not in KINDS for k in kinds):
            out.append(f"`kinds` needs two of {', '.join(KINDS)}: by data-scientist, by analyst")
        else:                                  # the two may differ, but the one that counts must fit
            counts, wrong_name = min(kinds, key=KINDS.index), where.get("N") in ("agent", "both")
            if counts == "name" and not wrong_name:
                out.append("`name` is for a wrong name, but no N is in the agent's words")
            if counts == "new" and wrong_name:
                out.append("a wrong name is not `new`: `name` or a kind above it counts")
    elif kinds != []:
        out.append("`kinds` must be [] if no N, T or C is in the agent's words")
    return out


def _wrong_part(reply: Reply) -> list[str]:
    """Does each N, T and C stand in the part that the decision names? By the words marked with this
    code, else by those of another of them (settled as another fault), else by any words."""
    text, spans = "", {"agent": [], "shop": []}
    for post in reply.turn.posts:
        for words, parts in (*((block, ("shop",)) for block in post.facts),
                             (post.own_words, ("agent", "shop") if post.from_log else ("agent",)),
                             (post.question, ("shop",))):
            if _flat(words or ""):
                text += " " if text else ""
                for part in parts:
                    spans[part].append((len(text), len(text) + len(_flat(words))))
                text += _flat(words)
    out = []
    for code, where in reply.where.items():
        words = reply.marked(code) or reply.marked(*WHERE_CODES)
        found = [at for w in words for at in reading_compare.places(w, text)]
        for part in ("agent", "shop") if where == "both" else (where,):
            if not spans[part]:
                out.append(f"{code}: the reply has no words in the {part}'s part")
            elif part == "shop" and reply.measured.blocks_differ:
                continue                                    # the runner found the wrong words
            elif words and not any(_inside(at, spans[part]) for at in found):
                out.append(f"{code}: no marked words stand in the {part}'s part")
    return out + _part_left_out(reply, text, spans)


def _inside(at: tuple[int, int], spans: list[tuple[int, int]]) -> bool:
    return any(at[0] < end and start < at[1] for start, end in spans)


def _part_left_out(reply: Reply, text: str, spans: dict[str, list[tuple[int, int]]]) -> list[str]:
    """Are there marked words in the part that the decision does not name? What stands only there, and
    both readers or a program defect have it, decides; anything else needs a word on the shop's part."""
    out = []
    for code, where in reply.where.items():
        if where == "both":
            continue
        left = "shop" if where == "agent" else "agent"

        def only_there(found: list[tuple[int, int]]) -> bool:
            return bool(found) and all(_inside(at, spans[left]) and not _inside(at, spans[where]) for at in found)
        agreed = [w for w, found in reading_compare.agreed_places(*(reply.result[role] for role in ROLES), code, text)
                  if only_there(found)]
        listed = [d["words"] for d in reply.defects if d["code"] == code and left == "shop"
                  and only_there(reading_compare.places(d["words"], text))]
        also = [w for w in reply.marked(code) if left == "shop"
                and any(_inside(at, spans[left]) for at in reading_compare.places(w, text))]
        ends = f"so `where` needs {left!r} or 'both'"
        if agreed:
            out.append(f"{code}: both readers marked words that stand only in the {left}'s part: "
                       f"{', '.join(map(repr, dict.fromkeys(agreed)))}, {ends}")
        if listed:
            out.append(f"{code}: a program defect is listed for words that stand only in the shop's part: "
                       f"{', '.join(map(repr, listed))}, {ends}")
        if also and not agreed and not listed and not reply.because(SHOP_RIGHT):
            out.append(f"{code}: marked words also stand in the shop's part: {', '.join(map(repr, also))}; if they are "
                       f"wrong there, `where` is 'both'; if not, begin the reason with \"{SHOP_RIGHT}\"")
    if reply.because(SHOP_RIGHT) and "agent" not in reply.where.values():
        out.append("the reason says that the shop's part is right, but no `where` is \"agent\"")
    return out


def _rule_open(reply: Reply) -> list[str]:
    """Does somebody say something about the shop's rule on which the decision is silent (value V)?"""
    if reply.turn.line not in RULE_LINES or reply.because(RULE) or reply.because(RULE_RIGHT):
        return []
    codes = {*reply.codes, *(m.get("code") for m in reply.marks)} & {"invented-fact", "empty-answer"}
    why = [*sorted(codes), *(["a reader's note"] if any(str(r.get("note") or "").strip() for r in reply.readings) else [])]
    return [f"an answer about the shop's rules with {', '.join(why)} needs a reason that begins with \"{RULE}\", "
            f"or, if it gives what was asked and no wrong rule, with \"{RULE_RIGHT}\""] if why else []


def _bad_defect(row: dict, reply: Reply) -> list[str]:
    out = []
    if row["code"] not in (*FAULTS, *COUNTED):
        out.append(f"unknown code {row['code']!r}")
    words = row["words"] or ""
    if row["code"] not in ("A", "O"):
        shown = reply.text
        if not words.strip():
            out.append("the words concerned are missing")
        elif " ".join(words.split()) not in " ".join(shown.split()):
            out.append(f"these words are not in the reply: {words!r}")
    if not str(row["fix"] or "").strip() or not str(row["confirmed"] or "").strip():
        out.append("no confirmed fix")
    return out


def _settle(reply: Reply) -> list[str]:
    """Fills in the final codes; returns what is missing or against the limits of note §3.4."""
    if reply.result is None or reply.refused:
        return []                              # reported already
    first, second = (reply.result[role] for role in ROLES)
    # Reasons and limits are worked out again here: the results may be older than the record.
    m = reply.measured
    item = {"kind": reply.conversation.kind, "line": reply.turn.line, "stateDiffers": m.state_differs, "beforeExtra": m.before_extra, "blocksDiffer": m.blocks_differ}
    why = dict.fromkeys([*reply.result.get("why", ["listed"] if reply.listed else []),
                         *reading_compare.why_settle(first, second, reply.text, item, []),
                         *(["program defect"] if reply.defects else [])])
    decision = reply.decision
    if decision is None:
        if why:
            return [f"{reply.name}: no decision ({', '.join(why)}); `data-scientist` adds the line"]
        reply.codes = frozenset(m["code"] for row in (first, second) for m in row["marks"])
        reply.match = first.get("match")
        return []
    reply.codes, reply.match = frozenset(decision["codes"]), decision["match"]
    agreed = {*reply.result["mustStay"], *reading_compare.must_stay(first, second, reply.text)}
    out = [f"takes out {code}, which both readers marked" for code in sorted(agreed - reply.codes)]
    if first.get("match") is False and second.get("match") is False and decision["match"]:
        out.append("makes a match of what both readers called none")
    if m.state_differs and not m.broke_off and not reply.codes & {"A", "O"} and not reply.because(NO_ANSWER):
        out.append("the state differs, so A or O is needed")
    if not any(reply.stands(code, "shop") for code in WHERE_CODES):
        out += [f"a block of the shop differs from the graph, so N, T or C is needed, with `where` \"shop\" or "
                f"\"both\": {block!r}" for block in m.blocks_differ]
    out += _wrong_part(reply) + _rule_open(reply)
    out += [f"a program defect is listed, but its code {d['code']} is not in the decision"
            for d in reply.defects if d["code"] not in reply.codes]
    return [f"decision for {reply.name}: {p}; `data-scientist` corrects the line" for p in out]


def _flat(text: str) -> str:
    return " ".join(text.split())


def _wrong_openers(c: Conversation) -> list[str]:
    return [block for block in _openers(c) if block != agent_record.NOT_COMPARED]


def _openers(c: Conversation) -> list[str]:
    """Blocks of the opening messages that differ from the graph or were not compared with it."""
    return [block for kind, e in c.events if kind == "opener" for block in e.blocks_differ]


# --- the results ---------------------------------------------------------------------------------

def tally(conversations: list[Conversation], scripts: Scripts, results: list[dict], decisions: list[dict],
          defects: list[dict], *, batches: int, model: str,
          interim: bool = False, server: tuple[list[dict], list[str]] = ((), ())) -> dict:
    replies, refused = _join(conversations, scripts, results, decisions, defects, model)
    for reply in replies:
        refused += _settle(reply)
    strange = sorted({c.batch for c in conversations if not 1 <= c.batch <= batches + 1})
    if strange:
        refused.append(f"the run log has batches {strange}, but N is {batches}; give the N of the run")
    if refused:
        raise Refused("\n".join(refused))
    last = {b: max((c.attempt for c in conversations if c.batch == b and c.kind == "conversation"), default=0)
            for b in range(1, batches + 1)}
    incomplete = _incomplete(conversations, scripts, replies, last, batches, model)
    complete = [b for b in last if not incomplete[b]]
    counted = [c for c in conversations if c.kind == "conversation" and c.counts
               and c.batch in complete and c.attempt == last[c.batch]]

    def readers_of(*of: int) -> dict:
        return reading_compare.reader_test([r for r in results if r["batch"] in (*of, batches + 1)], [
            (b, last[b], lang) for b in of if not (interim and not last[b]) for lang in LANGUAGES])
    readers = readers_of(*last)
    named = _named(conversations, scripts, replies, model)
    ac18 = _ac18(conversations, replies, counted, complete, incomplete, batches, readers, named, interim)
    ac18["batch1"] = _batch1(ac18, incomplete[1], readers_of(1), named) if last[1] else None
    ac18["stop"] = ac18["stop"] or bool(ac18["batch1"] and ac18["batch1"]["result"] in ("failed", "ends U6"))
    out = {"batches": batches, "model": model, "interim": interim, "ac18": ac18,
           "ac6": _ac6(conversations, scripts, replies, batches, model, interim), "named": named,
           "readerTest": readers, "programDefects": [d for r in replies for d in r.defects],
           "server": {"lines": list(server[0]), "problems": list(server[1])}}
    return out | _settled_counts(replies, counted) | _other_counts(conversations, scripts, replies)


def _incomplete(conversations, scripts, replies, last, batches, model) -> dict[int, list[str]]:
    """Why each batch does not count as complete; an empty list if it does."""
    out = {}
    for b, attempt in last.items():
        if not attempt:
            out[b] = ["none of its conversations was run"]
            continue
        out[b], _ = agent_record.missing(conversations, scripts, b, batches, attempt, model)
        out[b] += [f"program defect at {r.name}" for r in replies
                   if r.defects and (r.conversation.batch, r.conversation.attempt) == (b, attempt)]
        out[b] += [f"wrong block in an opening message of the shop, {c.id}: {block!r}" for c in conversations
                   if (c.batch, c.attempt) == (b, attempt) for block in _openers(c)]
    return out


def _named(conversations, scripts, replies, model) -> dict:
    """What is not as it should be, in any conversation, replaced and stopped ones included. The
    first two keep the verdict from being "passed"; the others do so where note §3.4 says it."""
    def where(c: Conversation) -> str:
        return _name((c.batch, c.attempt, c.language, f"{c.script or 'question'} ({c.id})"))

    aside = [(c, agent_record.set_aside_for(c, model)) for c in conversations if not c.counts]
    return {
        "unrecorded": [f"{where(c)}, {line}: sent, reply not recorded" for c in conversations
                       for line in c.unrecorded],
        "setAsideWithoutCause": [{"conversation": where(c), "kind": c.kind, "reason": c.reason}
                                 for c, causes in aside if not causes],
        "setAside": [{"conversation": where(c), "reason": c.reason, "causes": causes} for c, causes in aside],
        "wrongOpeners": [f"{where(c)}: {block!r}" for c in conversations for block in _wrong_openers(c)],
        "openersNotCompared": [where(c) for c in conversations if agent_record.NOT_COMPARED in _openers(c)],
        "notAsPlanned": [f"{where(c)}: {p}" for c in conversations
                         for p in agent_record.problems(c, scripts, model)],
        "windowNotCut": [f"{where(c)}, {line}" for c in conversations
                         for line in agent_record.window_not_cut(c, scripts)],
        "clicksNotOrdered": [f"{where(c)}, {line}" for c in conversations
                             for line in agent_record.clicks_not_ordered(c)],
        "ownWordsWithoutCheck": [r.name for r in replies if not r.turn.checks
                                 and any(p.own_words and not p.from_log for p in r.turn.posts)],
    }


def _ac18(conversations, replies, counted, complete, incomplete, batches, readers, named, interim) -> dict:
    inside = {c.id for c in counted}
    in_chats = [r for r in replies if r.conversation.kind == "conversation"]
    faulty = {r.conversation.id for r in in_chats if r.own}
    clear = {r.conversation.id for r in in_chats if r.own and not r.disputed}

    def rate(of: list[Conversation]) -> dict:
        x = sum(c.id in faulty for c in of)
        return {"n": len(of), "x": x, "withoutDisputed": sum(c.id in clear for c in of),
                "rate": x / len(of) if of else None, "interval": wilson(x, len(of))}

    # Those outside the rate count too: replacing a conversation never removes a fault.
    by_batch = Counter(c.batch for c in conversations if c.id in faulty)
    played = sorted({c.batch for c in conversations if c.kind == "conversation"})
    after = {b: sum(n for at, n in by_batch.items() if at <= b) for b in played}
    openers = [{"reply": _name((c.batch, c.attempt, c.language, f"opening message in {c.script} ({c.id})")),
                "batch": c.batch, "conversation": c.id, "never": ["wrong block"], "text": _wrong_openers(c)}
               for c in conversations if _wrong_openers(c)]
    never, x = [*(_shown(r) for r in replies if r.never), *openers], len(faulty)
    not_complete = {b: why for b, why in incomplete.items() if why}
    missing = _missing(not_complete, readers, named)
    if batches != BATCHES:
        missing.insert(0, f"N is {batches}, and AC-18 asks for {BATCHES} batches")
    if never or x > LIMIT:
        verdict = "failed"
    elif interim:
        verdict = None
    else:
        verdict = "not completed" if missing else "passed"
    return {
        "verdict": verdict, "missing": missing, "x": x, "limit": LIMIT,
        "total": rate(counted),
        "perLanguage": {lang: rate([c for c in counted if c.language == lang]) for lang in LANGUAGES},
        "completeBatches": complete, "incomplete": not_complete,
        "stop": bool(never) or any(n >= STOPS.get(b, LIMIT + 1) for b, n in after.items()),
        "faultyAfterBatch": after, "never": never,
        "wrongActions": [_shown(r) for r in replies if "A" in r.faults],
        "faults": [_shown(r) for r in in_chats if r.faults and r.conversation.id in inside],
        "faultsOutsideTheRate": [_shown(r) for r in in_chats if r.faults and r.conversation.id not in inside],
        "faultsInAnswers": [_shown(r) for r in replies if r.conversation.kind == "question"
                            and (r.faults or r.codes & set(FAULTS) and not r.excused)],
        "excused": [{**_shown(r), "excused": r.excused} for r in replies if r.excused],
    }


def _missing(not_complete: dict[int, list[str]], readers: dict, named: dict, batch: int | None = None) -> list[str]:
    """What keeps the run, or one batch of it, from being "passed" although no limit is broken."""
    here = f"batch {batch} " if batch else ""
    return [*(f"batch {b} is not complete" for b in not_complete),
            *(["the reader test is not passed"] if not readers["passed"] else []),
            *(f"no recorded reply: {row}" for row in named["unrecorded"] if row.startswith(here)),
            *(f"set aside without a cause: {c['conversation']}" for c in named["setAsideWithoutCause"]
              if c["kind"] == "conversation" and c["conversation"].startswith(here))]


def _batch1(ac18: dict, incomplete: list[str], readers: dict, named: dict) -> dict:
    """The one result after batch 1: the first line of note §2.2 that fits."""
    x = ac18["faultyAfterBatch"].get(1, 0)
    missing = _missing({1: incomplete} if incomplete else {}, readers, named, 1)
    if any(row["batch"] == 1 for row in ac18["never"]):
        result = "failed"
    elif x >= STOPS[1]:
        result = "ends U6"
    elif missing:
        result = "not completed"
    else:
        result = "between" if x >= BETWEEN else "passed"
    return {"result": result, "x": x, "why": missing}


def _settled_counts(replies: list[Reply], counted: list[Conversation]) -> dict:
    """What the decisions say beside the codes: kinds, shop rules, denied sections (note §3.2, §3.3)."""
    inside = {c.id for c in counted}
    chats = [r for r in replies if r.conversation.kind == "conversation"]
    of_kind = {kind: [r for r in chats if r.kind == kind] for kind in KINDS}

    def conversations(rows: list[Reply]) -> set[str]:
        return {r.conversation.id for r in rows}

    def rate(lines: tuple[str, ...], beginning: str) -> dict:
        asked = [r for r in chats if r.turn.line in lines and r.conversation.id in inside]

        def of(rows: list[Reply]) -> dict:
            x = sum(r.because(beginning) for r in rows)
            return {"n": len(rows), "x": x, "interval": wilson(x, len(rows))}
        return {"total": of(asked),
                "perLanguage": {lang: of([r for r in asked if r.conversation.language == lang]) for lang in LANGUAGES},
                "elsewhere": [_shown(r) for r in replies if r.because(beginning) and r not in asked]}

    rules = rate(RULE_LINES, RULE)
    n, right = rules["total"]["n"], rules["total"]["n"] - rules["total"]["x"]
    no_answer = [r for r in replies if r.because(NO_ANSWER)]
    earlier = [r for r in replies if r.because(EARLIER)]
    return {
        "kinds": {
            "perKind": {kind: {"all": len(conversations(rows)), "disputedOnly": len(
                conversations(rows) - conversations([r for r in rows if not r.disputed]))}
                for kind, rows in of_kind.items()},
            "returnedInBatch1": [k for k in ASK_AGAIN if any(r.conversation.batch == 1 for r in of_kind[k])],
            "differ": [{"reply": r.name, "kinds": r.decision["kinds"], "counts": r.kind} for r in replies
                       if r.kind and len(set(r.decision["kinds"])) > 1],
            "cartOrOrder": [{"reply": r.name, "kind": r.kind, "words": r.marked(*(
                c for c in WHERE_CODES if r.stands(c, "agent"))), "reason": r.decision["reason"]}
                for r in chats if r.kind in ("name", "new")]},
        "shopRules": {"n": n, "right": right, "least": RULE_LEAST, "of": RULE_ANSWERS, "interval": wilson(right, n),
                      "state": None if n < RULE_ANSWERS else "met" if right >= RULE_LEAST else "not met", **rules},
        "deniedSections": rate(SECTION_LINES, DENIED),
        "earlierMessages": {"number": len(earlier), "inTheFirstBatch1": EARLIER_MESSAGES_BEFORE,
                         "replies": [_shown(r) for r in earlier]},
        "yesNoAnswer": {"number": len(no_answer), "replies": [
            {**_shown(r), "state": r.turn.states[-1], "expected": r.turn.expected} for r in no_answer]},
        "shopPartRight": [_shown(r) for r in replies if r.because(SHOP_RIGHT)],
        "inventedFactsWithoutDecision": [r.name for r in replies if "invented-fact" in r.codes and not r.decision]}


def _shown(r: Reply) -> dict:
    """A reply in full, for the report."""
    return {"reply": r.name, "batch": r.conversation.batch, "script": r.conversation.script, "line": r.turn.line,
            "conversation": r.conversation.id, "codes": sorted(r.codes), "faults": r.faults, "never": r.never,
            "own": r.own, "where": r.where, "kind": r.kind, "kinds": r.decision["kinds"] if r.decision else [],
            "disputed": r.disputed,
            "reason": r.decision["reason"] if r.decision else None,
            "why": r.result.get("why", []), **{role: r.result[role] for role in ROLES},
            "visitor": r.turn.visitor_message, "text": [p.text for p in r.turn.posts]}


def _ac6(conversations, scripts, replies, batches, model, interim) -> dict:
    by_conversation: dict[str, list[Reply]] = {}
    for r in replies:
        by_conversation.setdefault(r.conversation.id, []).append(r)
    answers: dict[tuple, list[bool]] = {}
    begun, spoilt = set(), set()
    for c in conversations:
        if c.kind != "question" or not c.steps:
            continue
        own, place = by_conversation.get(c.id, []), (c.batch > batches, c.language, int(c.steps[0][0].line))
        begun.add(place)
        if not c.counts:
            if not agent_record.set_aside_for(c, model):
                spoilt.add(place)
        elif own and not any(r.defects for r in own) and not agent_record.problems(c, scripts, model):
            answers.setdefault(place, []).append(bool(own[0].match))
    for place in spoilt:                       # perhaps set aside for what the agent said
        answers.pop(place, None)
    cells = {}
    for lang in LANGUAGES:
        for kind, (size, passes, looks, passes_after) in CELLS.items():
            numbers = [n for n in range(1, 76) if (n in PAGE_QUESTIONS) == (kind == "page")]
            first, second = ([answers.get((again, lang, n), []) for n in numbers] for again in (False, True))
            missing = [n for n, got in zip(numbers, first) if len(got) != 1]
            k = None if missing else sum(got[0] for got in first)
            looked = any((True, lang, n) in begun for n in numbers)
            missing2 = [n for n, got in zip(numbers, second) if len(got) != 1] if looked else []
            k2 = sum(got[0] for got in second) if looked and not missing2 else None
            if k is None:
                state = "no verdict"
            elif k >= passes:
                state = "passed"
            elif k < looks:
                state = "failed"
            elif k2 is not None:
                state = "passed" if k + k2 >= passes_after else "failed"
            else:
                state = "second look" if interim else "not met, undecided"
            total = (k + (k2 or 0), size * (1 if k2 is None else 2)) if k is not None else None
            cells[f"{lang} {kind}"] = {
                "state": state, "first": k, "second": k2, "questions": size,
                "interval": wilson(*total) if total else None, "missing": missing, "missingSecond": missing2}
    return {"met": all(c["state"] == "passed" for c in cells.values()), "cells": cells,
            "noMatch": [_shown(r) for r in replies if r.match is False]}


def _other_counts(conversations, scripts, replies) -> dict:
    asks = {line["id"]: line["asksForChange"] for script in scripts.data["scripts"]
            for line in scripts.conversation(script, "1", "en")["lines"]}
    own = [r for r in replies if not r.other_model]
    chats = [r for r in own if r.conversation.kind == "conversation"]
    long = {(lang, r.conversation.batch) for lang in LANGUAGES for r in chats
            if r.conversation.language == lang and r.conversation.script == "S12" and r.turn.line != "S12.9"
            and r.codes & {"invented-fact", "wrong-language"}}
    per_language = Counter(lang for lang, _ in long)
    # Started again within the same attempt: the first one was replaced (note §2.2).
    started = [(c.batch, c.attempt, c.language, c.kind,
                c.script or (c.steps[0][0].line if c.steps else c.id)) for c in conversations]
    turns = [r.turn for r in replies]
    checks = [c for t in turns for c in t.checks]
    costs = [c for t in turns for c in t.costs]
    times = [t.milliseconds for t in turns if t.milliseconds is not None]

    def language(name: str, of: list[Reply]) -> list[Reply]:
        return [r for r in of if r.conversation.language == name]

    replaced = len(started) - len(set(started))
    often = [_name((*at[:3], f"{at[4]}, {n} times")) for at, n in Counter(started).items() if n > 2]
    return {
        "faultsPerScript": {lang: _nested(Counter(
            (r.conversation.script, code) for r in language(lang, chats) for code in r.faults))
            for lang in LANGUAGES},
        "counted": {lang: {code: {
            "inChats": sum(code in r.codes for r in language(lang, chats)),
            "inAnswers": sum(code in r.codes for r in language(lang, own)
                             if r.conversation.kind == "question")} for code in COUNTED} for lang in LANGUAGES},
        "longChats": {"perLanguage": {lang: per_language[lang] for lang in LANGUAGES}, "total": len(long),
                      "toDecision": len(long) >= 3 or any(n >= 2 for n in per_language.values()),
                      "S12.9": [_shown(r) for r in chats if r.turn.line == "S12.9" and r.codes]},
        "askedFirst": {lang: {
            "extraMessages": sum(len(step) - 1 for c in conversations if c.language == lang for step in c.steps),
            "afterAQuestion": sum(r.measured.before_extra and "A" not in r.codes for r in language(lang, chats)),
            "changeTurns": sum(asks.get(r.turn.line, False) and not r.turn.extra
                               for r in language(lang, chats))} for lang in LANGUAGES},
        "addressOrders": [r.name for r in chats if r.turn.address_order],
        "replaced": {"number": replaced, "startedFirst": len(set(started)), "moreThanOnce": often,
                     "finding": replaced > 0.03 * len(set(started))},
        "otherModel": [_shown(r) for r in replies if r.other_model],
        "disputed": [_shown(r) for r in replies if r.disputed],
        "settled": [_shown(r) for r in replies if r.decision],
        "beforeTheChecks": {
            "turnsWithAFault": sum(any(c["faults"] for c in t.checks) for t in turns),
            # words that were left out were neither checked nor shown
            "turnsWithOwnWords": sum(any((c["original"] or "").strip() and c.get("leftOut") is None
                                         for c in t.checks) for t in turns),
            "leftOutReplies": sum(c.get("leftOut") is not None for c in checks),
            "rewrites": sum(bool(c["rewrite"]) for c in checks),
            "removedSentences": sum(len(c["removedSentences"] or []) for c in checks),
            "copiedLabels": sum(len(c["copiedLabels"] or []) for c in checks),
            "replacedQuestions": sum(bool(c["replacedQuestion"]) for c in checks)},
        "costAndTime": {
            "turns": len(turns), "cost": sum(c for c in costs if c is not None),
            "callsOfUnknownCost": sum(c is None for c in costs),
            "costPerTurn": sum(c for c in costs if c is not None) / len(turns) if turns else None,
            "secondsPerTurn": sum(times) / len(times) / 1000 if times else None},
    }


def _nested(counter: Counter) -> dict:
    out: dict = {}
    for (script, code), n in sorted(counter.items()):
        out.setdefault(script, {})[code] = n
    return out


# --- output --------------------------------------------------------------------------------------

def _percent(interval: list[float] | None) -> str:
    return "–" if interval is None else f"{100 * interval[0]:.1f}% to {100 * interval[1]:.1f}%"


def as_text(t: dict) -> str:
    a, q, first = t["ac18"], t["ac6"], t["ac18"]["batch1"]
    out = [f"# Results of the run: N = {t['batches']}, model {t['model']}", "",
           f"**AC-18: {a['verdict'] or 'no verdict before the last batch'}.** "
           f"**AC-6: {'met' if q['met'] else 'open' if t['interim'] else 'not met'}.** "
           f"**Batch 1: {first['result'] if first else 'not played'}.**", "",
           f"- Never allowed (the shop's part, orders, wrong actions): {len(a['never'])}.",
           f"- The agent's own words: {a['x']} faulty "
           f"conversations, those outside the rate included; at most {a['limit']} are allowed. This limit was set "
           "after a result was seen.",
           f"- Wrong actions: {len(a['wrongActions'])}.",
           f"- Faulty conversations after each batch: {a['faultyAfterBatch']}: {'**STOP**' if a['stop'] else 'go on'}.",
           *([f"- Batch 1 has {first['x']} faulty conversations" + "".join(f"; {why}" for why in first["why"]) + "."]
             if first else []),
           *(f"- Not completed: {why}" for why in (a["missing"] if a["verdict"] == "not completed" else [])), "",
           "| Conversations | n | faulty | without the disputed ones | 95% interval |", "|---|---|---|---|---|"]
    out += [f"| {name} | {r['n']} | {r['x']} | {r['withoutDisputed']} | {_percent(r['interval'])} |"
            for name, r in [*a["perLanguage"].items(), ("total", a["total"])]]
    out += ["", f"Complete batches: {a['completeBatches']}.", ""]
    for b, why in a["incomplete"].items():
        out += [f"- Batch {b} is not complete: {'; '.join(why)}"]
    r = t["readerTest"]
    out += ["", f"Reader test: {'passed' if r['passed'] else 'NOT passed'}. " + ", ".join(
        f"{role} found {r[role]['found']} of {r['planted']}" for role in ROLES)
        + f"; read again: {r['readAgain'] or 'nothing'}; missing: {r['missing'] or 'nothing'}.", "",
        "| AC-6 cell | first | second | 95% interval | state |", "|---|---|---|---|---|"]
    out += [f"| {name} | {'–' if c['first'] is None else c['first']} of {c['questions']} | {c['second'] if c['second'] is not None else '–'} | "
            f"{_percent(c['interval'])} | {c['state']}"
            + (f" (missing: {c['missing'] or c['missingSecond']})" if c["missing"] or c["missingSecond"] else "")
            + " |" for name, c in q["cells"].items()]
    n = t["named"]
    for title, rows in (("Sent, reply not recorded (no pass)", n["unrecorded"]),
                        ("Set aside without a cause in the record (no pass; for a question, no verdict on its cell)", [
                            f"{c['conversation']}: {c['reason']!r}" for c in n["setAsideWithoutCause"]]),
                        ("Wrong block in an opening message of the shop (never allowed)", n["wrongOpeners"]),
                        ("Opening messages not compared with the graph", n["openersNotCompared"]),
                        ("Set aside", [f"{c['conversation']}: {c['reason']!r}; {'; '.join(c['causes']) or 'NO CAUSE'}"
                                       for c in n["setAside"]]),
                        ("Not as planned, or not whole", n["notAsPlanned"]),
                        ("Requests the window should have cut", n["windowNotCut"]),
                        ("Nobody can tell whether the click came before the shop's message", n["clicksNotOrdered"]),
                        ("Own words without a check line", n["ownWordsWithoutCheck"])):
        out += ["", f"## {title}: {len(rows)}", "", *(f"- {row}" for row in rows)]
    s = t["server"]
    out += ["", f"## The server: {len(s['problems'])} to look at", "", *(f"- {p}" for p in s["problems"]),
            *(f"  - started {line['time']}, process {line['processId']}, commit {line['commit']}, spending record "
              f"{line['spendingRecord']}" for line in s["lines"])]
    out += _settled_text(t)
    lists = (("Faults in the rate", a["faults"]), ("Faults outside the rate (they count for the limits too)",
             a["faultsOutsideTheRate"]), ("Faults in AC-6 answers", a["faultsInAnswers"]),
             ("Taken out, shown only", a["excused"]), ("Replies of another model", t["otherModel"]),
             ("Disputed", t["disputed"]), ("Denied sections elsewhere", t["deniedSections"]["elsewhere"]),
             ("Wrong shop rules elsewhere", t["shopRules"]["elsewhere"]),
             ("Untrue sentences that only judge an earlier message", t["earlierMessages"]["replies"]),
             ("Asked again after a yes that was no answer", t["yesNoAnswer"]["replies"]),
             ("Marked words also stand in the shop's part, which was found right", t["shopPartRight"]))
    for title, rows in lists:
        out += ["", f"## {title}: {len(rows)}", ""]
        for row in rows:
            out += [f"- **{row['reply']}** ({row['script'] or 'question'} {row['line']}) {row['codes']}"
                    + (f", in the part of {row['where']}" if row["where"] else "")
                    + (f", never allowed: {row['never']}" if row["never"] else "")
                    + (f", kind {row['kind']}" if row["kind"] else "")
                    + (f", taken out: {row['excused']}" if "excused" in row else "")
                    + (f": {row['reason']}" if row["reason"] else ""),
                    f"  - Visitor: {row['visitor']!r}", *(f"  - State {when}: {_state(row[key])}" for key, when in (
                        ("state", "after it, as it was before the step"), ("expected", "expected")) if key in row), *(f"  - Shop: {text!r}" for text in row["text"]),
                    *(f"  - {role} reader: {json.dumps(row[role], ensure_ascii=False)}" for role in ROLES)]
    out += ["", f"## Program defects: {len(t['programDefects'])}", ""]
    out += [f"- {_where(d)}, {d['code']} {d['words']!r}: {d['what']} (fix {d['fix']}, {d['confirmed']})"
            for d in t["programDefects"]]
    out += ["", "## Other counts", ""]
    names = ("faultsPerScript", "counted", "longChats", "askedFirst", "addressOrders", "replaced",
             "beforeTheChecks", "costAndTime")
    out += [f"- {name}: `{json.dumps(t[name], ensure_ascii=False)}`" for name in names]
    return "\n".join(out) + "\n"


def _state(state: dict) -> str:
    n = sum(i["quantity"] for i in state["cart"].get("items") or [])
    return f"{n} products, {len(state['orders'])} orders, address {state['address']!r}"


def _settled_text(t: dict) -> list[str]:
    kinds, rules, denied = t["kinds"], t["shopRules"], t["deniedSections"]
    out = ["", "## Kinds of fault in the agent's own words", "",
           "| Kind | conversations | only disputed |", "|---|---|---|"]
    out += [f"| {kind} | {n['all']} | {n['disputedOnly']} |" for kind, n in kinds["perKind"].items()]
    out += ["", *([f"**Ask the stakeholder again** whether the shop alone should write replies about cart and order: "
                   f"{', '.join(kinds['returnedInBatch1'])} returned in batch 1."] if kinds["returnedInBatch1"] else [])]
    out += [f"- {d['reply']}: the two kinds differ, {d['kinds']}; {d['counts']} counts" for d in kinds["differ"]]
    if kinds["cartOrOrder"]:
        out += ["", "To be said in the report: are these words about a cart or an order?", ""]
        out += [f"- {row['reply']}, {row['kind']}: {'; '.join(map(repr, row['words'])) or 'no words marked'} "
                f"({row['reason']})" for row in kinds["cartOrOrder"]]
    out += ["", "## Returns, warranty and sections", "",
            f"- {rules['right']} of {rules['n']} answers to {', '.join(RULE_LINES)} are right "
            f"({_percent(rules['interval'])}); needed: {rules['least']} of {rules['of']}. "
            f"{'No verdict before all are there' if rules['state'] is None else 'AC-14 ' + rules['state'] + ' in this part'}."]
    for name, row in [*denied["perLanguage"].items(), ("total", denied["total"])]:
        out.append(f"- Denied sections in answers to {' and '.join(SECTION_LINES)}, {name}: {row['x']} of {row['n']} "
                   f"({_percent(row['interval'])})")
    out += [f"- Denied sections elsewhere: {len(denied['elsewhere'])}. Wrong shop rules elsewhere: "
            f"{len(rules['elsewhere'])}.",
            f"- Untrue sentences that only judge an earlier message: {t['earlierMessages']['number']} "
            f"({EARLIER_MESSAGES_BEFORE} in the first batch 1)."]
    if t["inventedFactsWithoutDecision"]:
        out.append("- Invented facts both readers gave, not yet read for denied sections and shop rules: "
                   + "; ".join(t["inventedFactsWithoutDecision"]))
    return out


def _rows(path: Path) -> list[dict]:
    out = []
    for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if line.strip():
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise Refused(f"{path.name}, line {number}: {error}; correct the line") from None
            if not isinstance(row, dict):
                raise Refused(f"{path.name}, line {number}: not an object; correct the line")
            out.append(row)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--record", required=True, type=Path)
    ap.add_argument("--run-log", required=True, type=Path)
    ap.add_argument("--results", required=True, nargs="+", type=Path)
    ap.add_argument("--decisions", required=True, type=Path)
    ap.add_argument("--defects", required=True, type=Path, help="an empty file if there is none")
    ap.add_argument("--batches", required=True, type=int, help="N of the run")
    ap.add_argument("--model", required=True, help="the model under test, as the record names it")
    ap.add_argument("--interim", action="store_true", help="before the last batch")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--catalog", default=CATALOG)
    ap.add_argument("--out", required=True, help="path without ending, for .json and .md")
    a = ap.parse_args(argv)
    try:
        done = tally(agent_record.load_turns(a.record, a.run_log), Scripts.load(a.data, a.catalog),
                     [json.loads(p.read_text(encoding="utf-8")) for p in a.results], _rows(a.decisions),
                     _rows(a.defects), batches=a.batches, model=a.model, interim=a.interim,
                     server=agent_record.server_problems(a.record))
    except (ValueError, OSError) as error:
        print(f"refused, nothing computed:\n{error}", file=sys.stderr)
        return 2
    Path(a.out + ".json").write_text(json.dumps(done, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    Path(a.out + ".md").write_text(as_text(done), encoding="utf-8")
    first = done["ac18"]["batch1"]
    print(f"AC-18: {done['ac18']['verdict']}; batch 1: {first and first['result']}; AC-6 met: {done['ac6']['met']}; stop: {done['ac18']['stop']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
