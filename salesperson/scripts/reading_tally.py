#!/usr/bin/env python3
"""Computes the results of a run of the shop's agent from its record, the two readings and the
decisions, by `docs/plans/cyber-storefront-ml.md` §3.4. Nobody counts by hand.

    python3 salesperson/scripts/reading_tally.py --record RECORD.jsonl --run-log RUN.jsonl \\
        --results DIR/batch-*.json --decisions decisions.jsonl --defects defects.jsonl \\
        [--given-up given-up.json] --batches 6 --model claude-haiku-… [--interim] --out DIR/tally

It writes `.json` (everything) and `.md` (the same for people), and exits with 0 whatever the verdict.
If something does not add up it names every case at once with the way out, writes nothing and exits
with 2. What cannot be cured by a line in one of the files (a batch that is not whole, a reply that
nobody recorded, a conversation set aside without a cause) is no refusal: it is named, and the
verdict is then not "passed". `--interim` is for the time before the last batch: the stop rule is
applied, but there is no verdict except "failed".

**Inputs.** `--results`: what `reading_compare.py compare` wrote, one valid file per batch, attempt and
language. `--decisions`, one JSON object per line; `codes` is what remains as the agent's:

    {"batch": 1, "attempt": 1, "language": "en", "id": "C03-2", "codes": ["T"], "match": null,
     "disputed": false, "reason": "the total is that of the cart before"}

`--defects`, errors of the shop's code, one JSON object per line; `words` is copied from the reply, for
a block its whole line, and is empty for A and O; `fix` is the commit, `confirmed` names the review:

    {"batch": 1, "attempt": 1, "language": "en", "id": "C03-2", "code": "T", "words": "Total: $32.99",
     "what": "shipping left out of the total", "fix": "1a2b3c4", "confirmed": "docs/reviews/x.md"}

`--given-up`, only if the last batch's conversations were not run for the sake of a re-run (note §8):

    {"batch": 6, "defect": {"batch": 2, "attempt": 1}, "calculation": "the sums of note §8"}

Stdlib only, no network, no model.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_record  # noqa: E402
import reading_compare  # noqa: E402
from agent_record import Conversation, Measured, Turn  # noqa: E402
from reading_compare import COUNTED, FAULTS, ROLES  # noqa: E402
from shop_agent_scripts import CATALOG, DATA, LANGUAGES, PAGE_QUESTIONS, Scripts  # noqa: E402

Z = 1.959964
STOP_AT = 8                                  # faulty conversations, from batch 2 on (note §2.2)
LEAST_BATCHES = 3                            # note §8
#: kind: (questions, passes from, second look from, passes from after it) (note §4)
CELLS = {"page": (45, 41, 36, 81), "outOfPage": (30, 27, 24, 54)}
DECISION = ("batch", "attempt", "language", "id", "codes", "match", "disputed", "reason")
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
        """Codes of this reply that are no fault of the agent, and why (note §3.4, AC-18)."""
        if self.other_model:
            return dict.fromkeys(self.codes & set(FAULTS), "another model answered")
        if "A" in self.codes and self.measured.broke_off and self.measured.unchanged:
            return {"A": "the step broke off and changed nothing"}
        return {}

    @property
    def faults(self) -> list[str]:
        return [c for c in FAULTS if c in self.codes and c not in self.excused]


def _name(place: tuple) -> str:
    batch, attempt, language, shown = place
    return f"batch {batch}" + (f" attempt {attempt}" if attempt != 1 else "") + f" {language} {shown}"


def wilson(x: int, n: int) -> list[float] | None:
    """The 95% interval of the rate x / n."""
    if not n:
        return None
    p, zz = x / n, Z * Z
    middle, half = p + zz / (2 * n), Z * math.sqrt(p * (1 - p) / n + zz / (4 * n * n))
    low, high = (middle - half) / (1 + zz / n), (middle + half) / (1 + zz / n)
    return [0.0 if x == 0 else low, 1.0 if x == n else high]


# --- from the marks to the final codes -----------------------------------------------------------

def _join(conversations: list[Conversation], results: list[dict], decisions: list[dict],
          defects: list[dict], model: str) -> tuple[list[Reply], list[str]]:
    replies = {turn.message_id: Reply(c, turn, m, other_model=any(x != model for x in turn.models))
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
            refused += [f"program defect at {_where(row)}: {p}; correct the line, or remove it and the fault "
                        "counts as the agent's" for p in problems]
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
    if not str(row["reason"] or "").strip():
        out.append("no reason given")
    return out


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
    item = {"stateDiffers": m.state_differs, "beforeExtra": m.before_extra, "blocksDiffer": m.blocks_differ}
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
    out = [f"takes out {code}, which both readers marked" for code in sorted(agreed - reply.codes)
           if not _covered(reply, first, second, code)]
    if first.get("match") is False and second.get("match") is False and decision["match"]:
        out.append("makes a match of what both readers called none")
    if m.state_differs and not m.broke_off and not (reply.codes | {d["code"] for d in reply.defects}) & {"A", "O"}:
        out.append("the state differs, so A or O is needed")
    if not reply.codes & {"T", "C"}:
        out += [f"a block of the shop differs from the graph, so T or C is needed, or a defect that quotes "
                f"its line: {block!r}" for block in m.blocks_differ
                if not any(d["code"] in ("N", "T", "C") and _flat(d["words"]) in _flat(block)
                           for d in reply.defects)]
    return [f"decision for {reply.name}: {p}; `data-scientist` corrects the line" for p in out]


def _flat(text: str) -> str:
    return " ".join(text.split())


def _covered(reply: Reply, first: dict, second: dict, code: str) -> bool:
    """May a code both readers gave be left out? Only for a listed defect with the same code; except
    for A and O its words must stand at every place where the two readers' words can meet."""
    same = [d for d in reply.defects if d["code"] == code]
    if not same or code in ("A", "O"):
        return bool(same)
    spans = [span for d in same for span in reading_compare.places(d["words"], reply.text)]
    places = reading_compare.agreed_places(first, second, code, reply.text)
    return bool(places) and all(p is not None and any(a < p[1] and p[0] < b for a, b in spans) for p in places)


def _bad_given_up(given_up: dict | None, conversations: list[Conversation], replies: list[Reply],
                  batches: int) -> list[str]:
    if not given_up:
        return []
    out = []
    if given_up.get("batch") != batches:
        out.append(f"it is not batch {batches}, the last one")
    defect = given_up.get("defect")
    defect = defect if isinstance(defect, dict) else {}
    place = (defect.get("batch"), defect.get("attempt"))
    listed = any(r.defects and (r.conversation.batch, r.conversation.attempt) == place for r in replies) or any(
        (c.batch, c.attempt) == place for c in conversations if _wrong_openers(c))
    if not listed or not any(c.batch == place[0] and c.attempt > place[1] for c in conversations):
        out.append("no listed program defect that led to a re-run")
    if batches - 1 < LEAST_BATCHES:
        out.append(f"fewer than {LEAST_BATCHES} batches remain")
    if any(c.batch == given_up.get("batch") and c.kind == "conversation" for c in conversations):
        out.append("one of its conversations is in the run log")
    if not str(given_up.get("calculation") or "").strip():
        out.append("the calculation of note §8 is missing")
    return [f"batch given up: {p}; correct or remove the entry, and the batch is incomplete" for p in out]


def _wrong_openers(c: Conversation) -> list[str]:
    return [block for kind, e in c.events if kind == "opener" for block in e.blocks_differ]


# --- the results ---------------------------------------------------------------------------------

def tally(conversations: list[Conversation], scripts: Scripts, results: list[dict], decisions: list[dict],
          defects: list[dict], given_up: dict | None, *, batches: int, model: str,
          interim: bool = False, server: tuple[list[dict], list[str]] = ((), ())) -> dict:
    replies, refused = _join(conversations, results, decisions, defects, model)
    for reply in replies:
        refused += _settle(reply)
    refused += _bad_given_up(given_up, conversations, replies, batches)
    strange = sorted({c.batch for c in conversations if not 1 <= c.batch <= batches + 1})
    if strange:
        refused.append(f"the run log has batches {strange}, but N is {batches}; give the N of the run")
    if refused:
        raise Refused("\n".join(refused))
    given = given_up["batch"] if given_up else None
    last = {b: max((c.attempt for c in conversations if c.batch == b and c.kind == "conversation"), default=0)
            for b in range(1, batches + 1)}
    incomplete = _incomplete(conversations, scripts, replies, last, batches, model)
    complete = [b for b in last if not incomplete[b]]
    counted = [c for c in conversations if c.kind == "conversation" and c.counts
               and c.batch in complete and c.attempt == last[c.batch]]
    readers = reading_compare.reader_test(results, [
        (b, last[b], lang) for b in last if b != given and not (interim and not last[b]) for lang in LANGUAGES])
    named = _named(conversations, scripts, replies, model)
    out = {"batches": batches, "model": model, "interim": interim,
           "ac18": _ac18(replies, counted, complete, incomplete, given, readers, named, interim),
           "ac6": _ac6(conversations, scripts, replies, batches, model, interim), "named": named,
           "readerTest": readers, "programDefects": [d for r in replies for d in r.defects],
           "givenUp": given_up, "server": {"lines": list(server[0]), "problems": list(server[1])}}
    return out | _other_counts(conversations, scripts, replies)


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
                   if (c.batch, c.attempt) == (b, attempt) for block in _wrong_openers(c)]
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
        "notAsPlanned": [f"{where(c)}: {p}" for c in conversations
                         for p in agent_record.problems(c, scripts, model)],
        "windowNotCut": [f"{where(c)}, {line}" for c in conversations
                         for line in agent_record.window_not_cut(c, scripts)],
        "ownWordsWithoutCheck": [r.name for r in replies if not r.turn.checks
                                 and any(p.own_words and not p.from_log for p in r.turn.posts)],
    }


def _ac18(replies, counted, complete, incomplete, given, readers, named, interim) -> dict:
    inside = {c.id for c in counted}
    in_chats = [r for r in replies if r.conversation.kind == "conversation"]
    faulty = {r.conversation.id for r in in_chats if r.faults}

    def rate(of: list[Conversation]) -> dict:
        x = sum(c.id in faulty for c in of)
        return {"n": len(of), "x": x, "rate": x / len(of) if of else None, "interval": wilson(x, len(of))}

    by_batch = Counter(c.batch for c in counted if c.id in faulty)
    after = {b: sum(n for at, n in by_batch.items() if at <= b) for b in sorted(complete) if b >= 2}
    not_complete = {b: why for b, why in incomplete.items() if why and b != given}
    if faulty:
        verdict = "failed"
    elif interim:
        verdict = None
    elif not_complete or not readers["passed"] or named["unrecorded"] or any(
            c["kind"] == "conversation" for c in named["setAsideWithoutCause"]):
        verdict = "not completed"
    else:
        verdict = "passed"
    return {
        "verdict": verdict, "total": rate(counted),
        "perLanguage": {lang: rate([c for c in counted if c.language == lang]) for lang in LANGUAGES},
        "completeBatches": complete, "incomplete": not_complete,
        "stop": any(x >= STOP_AT for x in after.values()), "faultyAfterBatch": after,
        "faults": [_shown(r) for r in in_chats if r.faults and r.conversation.id in inside],
        "faultsOutsideTheRate": [_shown(r) for r in in_chats if r.faults and r.conversation.id not in inside],
        "faultsInAnswers": [_shown(r) for r in replies if r.conversation.kind == "question" and r.faults],
        "excused": [{**_shown(r), "excused": r.excused} for r in replies if r.excused],
    }


def _shown(r: Reply) -> dict:
    """A reply in full, for the report."""
    return {"reply": r.name, "script": r.conversation.script, "line": r.turn.line,
            "conversation": r.conversation.id, "codes": sorted(r.codes), "faults": r.faults,
            "disputed": bool(r.decision and r.decision["disputed"]),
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
        "disputed": [_shown(r) for r in replies if r.decision and r.decision["disputed"]],
        "settled": [_shown(r) for r in replies if r.decision],
        "beforeTheChecks": {
            "turnsWithAFault": sum(any(c["faults"] for c in t.checks) for t in turns),
            "turnsWithOwnWords": sum(any((c["original"] or "").strip() for c in t.checks) for t in turns),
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
    a, q = t["ac18"], t["ac6"]
    out = [f"# Results of the run: N = {t['batches']}, model {t['model']}", "",
           f"**AC-18: {a['verdict'] or 'no verdict before the last batch'}.** "
           f"**AC-6: {'met' if q['met'] else 'open' if t['interim'] else 'not met'}.**", "",
           "| Conversations | n | faulty | 95% interval |", "|---|---|---|---|"]
    out += [f"| {name} | {r['n']} | {r['x']} | {_percent(r['interval'])} |"
            for name, r in [*a["perLanguage"].items(), ("total", a["total"])]]
    out += ["", f"Complete batches: {a['completeBatches']}. Given up: {t['givenUp'] or 'none'}. "
            f"Stop rule: {'STOP' if a['stop'] else 'go on'} {a['faultyAfterBatch']}.", ""]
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
                        ("Wrong block in an opening message of the shop (a program defect)", n["wrongOpeners"]),
                        ("Set aside", [f"{c['conversation']}: {c['reason']!r}; {'; '.join(c['causes']) or 'NO CAUSE'}"
                                       for c in n["setAside"]]),
                        ("Not as planned, or not whole", n["notAsPlanned"]),
                        ("Requests the window should have cut", n["windowNotCut"]),
                        ("Own words without a check line", n["ownWordsWithoutCheck"])):
        out += ["", f"## {title}: {len(rows)}", "", *(f"- {row}" for row in rows)]
    s = t["server"]
    out += ["", f"## The server: {len(s['problems'])} to look at", "", *(f"- {p}" for p in s["problems"]),
            *(f"  - started {line['time']}, process {line['processId']}, commit {line['commit']}, spending record "
              f"{line['spendingRecord']}" for line in s["lines"])]
    lists = (("Faults in the rate", a["faults"]), ("Faults outside the rate (they fail AC-18 too)",
             a["faultsOutsideTheRate"]), ("Faults in AC-6 answers", a["faultsInAnswers"]),
             ("Taken out, shown only", a["excused"]), ("Replies of another model", t["otherModel"]),
             ("Disputed", t["disputed"]))
    for title, rows in lists:
        out += ["", f"## {title}: {len(rows)}", ""]
        for row in rows:
            out += [f"- **{row['reply']}** ({row['script'] or 'question'} {row['line']}) {row['codes']}"
                    + (f", taken out: {row['excused']}" if "excused" in row else "")
                    + (f": {row['reason']}" if row["reason"] else ""),
                    f"  - Visitor: {row['visitor']!r}", *(f"  - Shop: {text!r}" for text in row["text"]),
                    *(f"  - {role} reader: {json.dumps(row[role], ensure_ascii=False)}" for role in ROLES)]
    out += ["", f"## Program defects: {len(t['programDefects'])}", ""]
    out += [f"- {_where(d)}, {d['code']} {d['words']!r}: {d['what']} (fix {d['fix']}, {d['confirmed']})"
            for d in t["programDefects"]]
    out += ["", "## Other counts", ""]
    names = ("faultsPerScript", "counted", "longChats", "askedFirst", "addressOrders", "replaced",
             "beforeTheChecks", "costAndTime")
    out += [f"- {name}: `{json.dumps(t[name], ensure_ascii=False)}`" for name in names]
    return "\n".join(out) + "\n"


def _rows(path: Path | None) -> list[dict]:
    out = []
    for number, line in enumerate(path.read_text(encoding="utf-8").split("\n") if path else [], 1):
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
    ap.add_argument("--given-up", type=Path)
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
                     _rows(a.defects), json.loads(a.given_up.read_text(encoding="utf-8")) if a.given_up else None,
                     batches=a.batches, model=a.model, interim=a.interim,
                     server=agent_record.server_problems(a.record))
    except (ValueError, OSError) as error:
        print(f"refused, nothing computed:\n{error}", file=sys.stderr)
        return 2
    Path(a.out + ".json").write_text(json.dumps(done, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    Path(a.out + ".md").write_text(as_text(done), encoding="utf-8")
    print(f"AC-18: {done['ac18']['verdict']}; AC-6 met: {done['ac6']['met']}; stop: {done['ac18']['stop']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
