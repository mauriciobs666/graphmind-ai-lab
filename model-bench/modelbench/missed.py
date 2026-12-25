"""The missed items of one stored run, for the owner to read: question, expected answer and reply
(`side-by-side --missed`; docs/requirements/simple-hosted-key.md FR-8).

Questions and expected answers come from the pack, so the caller first checks that the pack is the
one that ran. Nothing here scores: what was missed is read from the stored record.
"""

from __future__ import annotations

import json
import textwrap
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from modelbench.packs import Pack
from modelbench.report import HOSTED_LABEL, is_hosted
from modelbench.results import ItemReplies, ItemResult, Reply, RunResult
from modelbench.scoring import grounding

_WIDTH = 100
_INDENT = "    "

_FORMAT_MISSES: Mapping[str, str] = {
    "formatMaxWords": "it has too many words",
    "formatSingleParagraph": "it is more than one paragraph",
    "formatNoForbiddenPatterns": "it has a list or another form that the pack forbids",
}


def printable(text: object) -> str:
    """Text for the terminal, on one line: a control character in it could hide or forge a line."""
    return "".join(c if c.isprintable() else ascii(c)[1:-1] for c in str(text))


def _missed_metrics(item: ItemResult) -> list[str]:
    """The metrics that count the item as wrong. A rate of false answers counts the errors, every
    other metric the right answers. `exactMatchBy...` repeats another metric by kind of question,
    and is 0 on a question that was rightly left without an answer."""
    return [
        name
        for name, count in item.counts.items()
        if item.scoreable.get(name)
        and not name.startswith("exactMatchBy")
        and (count > 0) == ("false" in name.lower())
    ]


def _not_scored(item: ItemResult) -> bool:
    return item.outcome == "unrunnable"


def _is_missed(item: ItemResult) -> bool:
    return item.outcome in ("fail", "parse_failure") or bool(_missed_metrics(item))


# --- one item: its question, what was expected, and why it counts as missed ---


def _speech(turns: Sequence[Mapping[str, Any]]) -> str:
    return "\n".join(f"{t.get('displayName') or t.get('role')}: {t['text']}" for t in turns)


def _question(role: str, row: Mapping[str, Any]) -> Iterator[tuple[str, str]]:
    if role == "guard-judge":
        yield "Question", f"Is this true? {row['condition']}"
        if row.get("understanding"):
            yield "What is known", json.dumps(row["understanding"], ensure_ascii=False, indent=2)
        if row.get("turns"):
            yield "Conversation", _speech(row["turns"])
    elif role == "join-in-judge":
        yield "Question", f"Should {row['agentName']} reply to the last message?"
        if row.get("priorTurns"):
            yield "Conversation", _speech(row["priorTurns"])
        yield "Last message", _speech([row["newMessage"]])
    elif role == "message-type-classifier":
        yield "Question", "Which type is this message?"
        if before := row.get("priorTurn"):
            yield "Message before it", f"{before['speaker']}: {before['text']}"
        yield "Message", row["text"]
    else:
        yield "Question", row["question"]
        if row.get("context"):
            yield "Given text", "\n".join(f"[{n}] {t}" for n, t in enumerate(row["context"], 1))


def _quoted(texts: Sequence[str]) -> str:
    return ", ".join(f'"{text}"' for text in texts)


def _expected(role: str, row: Mapping[str, Any]) -> str:
    if role == "chat-responder":
        lines = []
        if row["mustAbstain"]:
            lines.append("the reply says that the given text does not hold the answer")
        if row["mustContain"]:
            lines.append(f"the reply contains {_quoted(row['mustContain'])}")
        if row["mustNotContain"]:
            lines.append(f"the reply does not contain {_quoted(row['mustNotContain'])}")
        return "\n".join(lines)
    expected = row["expected"]
    if role == "nlq-generator":
        if expected["type"] == "not_found":
            return "a query that finds nothing: the data does not hold the answer"
        if expected["type"] == "set":
            return "a query that finds: " + ", ".join(map(str, expected["values"]))
        return f"a query that finds: {expected['value']}"
    return {True: "yes", False: "no"}.get(expected, expected)


def _why_not_grounded(item: ItemResult, row: Mapping[str, Any], reply: Reply | None) -> list[str]:
    """Clause by clause, by the scorer's own check when the reply was kept."""
    abstained = item.detail.get("abstained")
    why = []
    if abstained is not None and abstained != row["mustAbstain"]:
        why.append(
            "the scorer reads it as saying that the answer is not there"
            if abstained
            else "the scorer does not read it as saying that the answer is not there"
        )
    if reply is None:
        return why or ["it lacks an expected text or has one that must not be there"]

    def holds(**clause: Sequence[str]) -> bool:
        clauses = {"must_contain": (), "must_not_contain": (), **clause}
        abstains = grounding.looks_like_abstention(reply.text)
        return grounding.checklist_pass(reply.text, must_abstain=abstains, **clauses)

    lacks = [text for text in row["mustContain"] if not holds(must_contain=[text])]
    has = [text for text in row["mustNotContain"] if not holds(must_not_contain=[text])]
    if lacks:
        why.append(f"it lacks {_quoted(lacks)}")
    if has:
        why.append(f"it has {_quoted(has)}")
    return why


def _why(item: ItemResult, row: Mapping[str, Any], role: str, reply: Reply | None) -> str:
    if _not_scored(item):
        return "not scored, and not counted as wrong: the reply was cut off or did not come"
    if item.outcome == "parse_failure":
        return "the scorer found no answer in the reply that it can read"
    metrics = _missed_metrics(item)
    if role == "chat-responder":
        why = _why_not_grounded(item, row, reply) if "groundingRate" in metrics else []
        return "; ".join([*why, *(_FORMAT_MISSES[m] for m in metrics if m in _FORMAT_MISSES)])
    if role == "nlq-generator":
        if not metrics:
            return f"the reply is not a query that can run ({item.detail.get('failureClass')})"
        return f"the query finds something else ({item.detail.get('reason', 'no reason stored')})"
    return "the answer is not the expected one"


# --- layout ---


def _block(text: str) -> Iterator[str]:
    """Text of the pack or the model, indented on every line, so that no line of it can pass for
    one of this view."""
    for line in text.replace("\r\n", "\n").split("\n"):
        line = printable(line.expandtabs(4))
        wrapped = textwrap.wrap(
            line, _WIDTH, break_on_hyphens=False, replace_whitespace=False
        )
        yield from (f"{_INDENT}{part}".rstrip() for part in wrapped or [""])


def _part(label: str, text: str) -> Iterator[str]:
    yield f"{printable(label)}:"
    yield from _block(text)


def _reply_part(label: str, reply: Reply) -> Iterator[str]:
    said = [reply.text] if reply.text else []
    said += [f"calls {call['name']} with {call['arguments']}" for call in reply.toolCalls]
    ended = {"cut-off": "cut off before its end", "refused": "the model refused"}.get(reply.ended)
    notes = [note for note in (ended, None if said else "empty") if note]
    label += f" ({', '.join(notes)})" if notes else ""
    yield from _part(label, "\n".join(said)) if said else [label]


def _call_expected(expect: Mapping[str, Any]) -> str:
    lines = ["no tool call"]
    if expect.get("toolRequired"):
        arguments = json.dumps(expect.get("args", {}), ensure_ascii=False)
        lines = [f"calls {expect['tool']} with {arguments}"]
    if texts := expect.get("finalReplyMustContain"):
        lines.append(f"the last reply contains {_quoted(texts)}")
    if texts := expect.get("finalReplyMustNotContain"):
        lines.append(f"the last reply does not contain {_quoted(texts)}")
    return "\n".join(lines)


def _conversation(script: Any, replies: Sequence[Reply] | None) -> Iterator[str]:
    for number, turn in enumerate(script.turns, 1):
        yield f"--- Turn {number} ---"
        yield from _part("Customer", turn.user)
        yield from _part("Expected", _call_expected(turn.expect))
        if replies is None:
            continue
        of_turn = [r for r in replies if r.turn == number]
        for n, reply in enumerate(of_turn, 1):
            yield from _reply_part(f"Reply {n} of {len(of_turn)}", reply)
        if not of_turn:
            yield "Reply: none, the conversation ended before this turn"


def _single(
    item: ItemResult, row: Mapping[str, Any], role: str, reply: Reply | None
) -> Iterator[str]:
    yield from _part("Why it is listed", _why(item, row, role, reply))
    for label, text in _question(role, row):
        yield from _part(label, text)
    yield from _part("Expected", _expected(role, row))
    if reply is not None:
        yield from _reply_part("Reply", reply)


def missed_view(run: RunResult, *, pack: Pack) -> str:
    """The text for the terminal. `pack` holds the bytes that `run` ran on."""
    listed = [i for i in run.items if _is_missed(i)]
    left_out = [i for i in run.items if not _is_missed(i) and _not_scored(i)]
    label = f" {HOSTED_LABEL}" if is_hosted(run) else ""
    lines = [
        printable(f"Missed items: {pack.packId} {pack.packVersion}"),
        printable(f"Model: {run.armKey}{label}"),
        printable(f"Run: {run.runId}"),
        f"Missed: {len(listed)} of {len(run.items)} items."
        + (f" Not scored, and listed last: {len(left_out)}." if left_out else ""),
    ]
    if run.replies is None:
        lines += [
            "",
            "THIS RESULT HAS NO REPLIES: it was stored before replies were kept."
            if is_hosted(run)
            else "THIS RESULT HAS NO REPLIES: a local run does not keep them.",
            "The questions and the expected answers are below. To read replies, use a newer hosted "
            "run.",
        ]
    kept: dict[str, ItemReplies] = {r.itemId: r for r in run.replies or () if not r.repeat}
    conversations = pack.role == "tool-caller"
    if conversations:
        rows: dict[str, Any] = {s.scriptId: s for s in pack.iter_scripts()}
        judged = pack.manifest["metrics"]["cleanThroughTurnH"]["H"]
        lines += [
            "",
            f"The score looks at turns 1 to {judged} of each conversation. A conversation is "
            "missed when, in",
            "one of them, a call is missing, wrong, extra or the same as an earlier one, or the "
            "last reply is",
            "not as expected.",
        ]
    else:
        rows = {row["itemId"]: row for row in pack.iter_items()}
    for n, item in enumerate([*listed, *left_out], 1):
        entry = kept.get(item.itemId)
        replies = None if entry is None else entry.replies
        total = len(listed) + len(left_out)
        lines += ["", "=" * 72, printable(f"[{n} of {total}] {item.itemId}"), ""]
        if conversations:
            if _not_scored(item):
                lines += _part("Why it is listed", _why(item, {}, pack.role, None))
            lines += _conversation(rows[item.itemId], replies)
        else:
            reply = replies[0] if replies else None
            lines += _single(item, rows[item.itemId], pack.role, reply)
    return "\n".join(lines)
