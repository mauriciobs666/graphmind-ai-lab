"""The missed items of one stored run, for the owner to read: question, expected answer and reply
(`side-by-side --missed`; docs/requirements/simple-hosted-key.md FR-8).

Questions and expected answers come from the pack, so the caller first checks that the pack is the
one that ran. What was missed is read from the stored record. Which turn of a conversation was wrong
is not in it, so the scorer is asked again, on the stored replies.
"""

from __future__ import annotations

import json
import textwrap
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from modelbench.convo import Conversation, ConversationTrace, ToolDispatchFailed, TurnTrace, drive
from modelbench.lmstudio import ChatResult, LMStudioCallFailed
from modelbench.packs import Pack
from modelbench.report import HOSTED_LABEL, is_hosted
from modelbench.results import ItemReplies, ItemResult, Reply, RunResult
from modelbench.scoring import grounding, toolcalls, wording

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
        if not row["answerable"]:
            return "a query that finds nothing: no query of this form can answer the question"
        if expected["type"] == "not_found":
            return "a query that finds nothing: the data does not hold the answer"
        if expected["type"] == "set":
            return "a query that finds: " + ", ".join(map(str, expected["values"]))
        return f"a query that finds: {expected['value']}"
    return {True: "yes", False: "no"}.get(expected, expected)


def _why_not_grounded(item: ItemResult, row: Mapping[str, Any], reply: Reply | None) -> list[str]:
    """Clause by clause, by the scorer's own checks when the reply was kept."""
    abstained = item.detail.get("abstained")
    why = []
    if abstained is not None and abstained != row["mustAbstain"]:
        why.append(
            "the scorer reads it as saying that the answer is not there"
            if abstained
            else "the scorer does not read it as saying that the answer is not there, or finds an "
            "answer, a guess or a value that is not in the given text beside that"
        )
    if reply is None:
        return why or ["it lacks an expected text or has one that must not be there"]

    lacks = grounding.missing_texts(reply.text, row["mustContain"])
    has = grounding.forbidden_texts(reply.text, row["mustNotContain"])
    uncounted = [text for text in lacks if wording.mentions(text, reply.text)]
    if absent := [text for text in lacks if text not in uncounted]:
        why.append(f"it lacks {_quoted(absent)}")
    if uncounted:
        why.append(
            f"it has {_quoted(uncounted)} only where it does not count: denied, in a range or as "
            "another quantity"
        )
    if has:
        why.append(f"it has {_quoted(has)}")
    return why


_APART = "; the report counts it apart, in no rate"


def _why_unreadable(item: ItemResult, role: str) -> str:
    why = "the scorer found no answer in the reply that it can read"
    if not item.scoreable:
        return why + _APART
    wrong = bool(_missed_metrics(item))
    if role in ("guard-judge", "join-in-judge"):
        why += '; it takes that as "no", which is '
        why += "wrong here" if wrong else "right here, so the report does not count it as wrong"
        return why
    return f"{why}, and counts it as wrong"


def _why_no_query(item: ItemResult, row: Mapping[str, Any]) -> str:
    if failure := item.detail.get("failureClass"):
        return f"the reply is not a query that can run ({failure}){_APART}"
    if row["answerable"]:
        return f"the query finds something else ({item.detail.get('reason', 'no reason stored')})"
    why = "the query finds something, and it should find nothing"
    if item.detail.get("luckyPass"):
        why += "; what it finds is the true answer, but the scorer asks for nothing"
    return why


def _why(item: ItemResult, row: Mapping[str, Any], role: str, reply: Reply | None) -> str:
    if _not_scored(item):
        return "not scored, and not counted as wrong: the reply was cut off or did not come"
    if item.outcome == "parse_failure":
        return _why_unreadable(item, role)
    if not item.scoreable and "failureClass" not in item.detail:
        return "no reply came before the time limit; the report counts it in no rate"
    if role == "nlq-generator":
        return _why_no_query(item, row)
    if role == "chat-responder":
        metrics = _missed_metrics(item)
        why = _why_not_grounded(item, row, reply) if "groundingRate" in metrics else []
        return "; ".join([*why, *(_FORMAT_MISSES[m] for m in metrics if m in _FORMAT_MISSES)])
    return "the answer is not the expected one"


# --- a conversation: which turns were wrong, and why ---


class _OtherReplies(Exception):
    """The stored replies are not those of this conversation."""


def _replayed(
    script: Conversation, replies: Sequence[Reply], pack: Pack
) -> ConversationTrace | None:
    """The conversation as the run drove it, with the stored replies in place of the model and the
    pack's own simulated shop. No model is called. `None` when the replies do not fit."""
    left = iter(replies)
    turn = 0

    def model(messages: Sequence[Mapping[str, Any]], **_: Any) -> ChatResult:
        nonlocal turn
        turn += messages[-1]["role"] == "user"
        reply = next(left, None)
        if reply is None or reply.turn != turn:
            raise _OtherReplies
        if reply.ended == "cut-off":
            raise LMStudioCallFailed("cut off", status=None, body=None)
        calls = tuple(
            {"id": str(n), "type": "function", "function": dict(call)}
            for n, call in enumerate(reply.toolCalls)
        )
        return ChatResult(
            message={"role": "assistant", "content": reply.text},
            tool_calls=calls,
            toolCallForm="native" if calls else "prose",
            stats=None,
            model_info=None,
            runtime=None,
            usage=None,
            wallClockMs=None,
        )

    shop = pack.load_tool_module().build_environment()
    try:
        trace = drive(shop, script, model, pack.prompt_config())
    except ToolDispatchFailed as exc:
        trace = ConversationTrace(
            script.scriptId, script.shape, script.replicate, turns=exc.completedTurns
        )
    except _OtherReplies:
        return None
    return trace if next(left, None) is None else None


def _call(name: str, arguments: Mapping[str, Any]) -> str:
    return f"{name} with {json.dumps(arguments, ensure_ascii=False)}"


def _why_turn(
    script: Conversation, turns: Sequence[TurnTrace], n: int, pack: Pack
) -> Iterator[str]:
    """Turn `n`, from 0, by the scorer's own checks."""
    expect, turn = script.turns[n].expect, turns[n]
    needed = expect["tool"] if expect.get("toolRequired") else None
    called = [(d.name, d.parsedArguments) for d in turn.dispatches]
    if turn.turnDisposition != "replied":
        limit = f"it called tools {turn.iterations} times, the limit for a turn"
        yield f"{limit}, and gave no last reply"
    names = dict.fromkeys(name for name, _ in called)
    if needed and not called:
        unread = any(result.tool_calls for result in turn.chatResults)
        yield "its call could not be read" if unread else "it made no call"
        return
    if needed and needed not in names:
        yield f"it did not call {needed}"
    if extra := [name for name in names if name != needed]:
        yield f"it called {', '.join(extra)}, which this turn does not need"
    if not needed:
        return

    wanted = expect.get("args", {})
    schemas = pack.prompt_config().toolSchemas
    for name, arguments in called:
        if name != needed:
            continue
        schema = toolcalls.properties_for_tool(schemas, name)
        found = toolcalls.argument_correctness(wanted, arguments, schema=schema)
        for argument in found.omittedRequired:
            yield f"in {name}, {argument} is missing"
        for argument in found.wrongValue:
            is_, should = (
                json.dumps(a[argument], ensure_ascii=False) for a in (arguments, wanted)
            )
            yield f"in {name}, {argument} is {is_} and should be {should}"

    before = [(i, d.name, d.parsedArguments) for i in range(n) for d in turns[i].dispatches]
    repeated = "the scorer counts every repeated call as wrong"
    for i, call in enumerate(called):
        if call in called[:i]:
            yield f"{repeated}: this turn made this call twice: {_call(*call)}"
            break
        if earlier := [number for number, *made in before if tuple(made) == call]:
            right = call[0] == needed and toolcalls.argument_correctness(wanted, call[1]).allCorrect
            yield (
                repeated
                + (", also this one, which the script expects" if right else "")
                + f": turn {earlier[0] + 1} already made this call: {_call(*call)}"
            )

    said = turn.finalReplyText
    must, must_not = (
        expect.get(key, []) for key in ("finalReplyMustContain", "finalReplyMustNotContain")
    )
    if said is not None:
        if lacks := [t for t in must if not toolcalls.reply_matches_tool(said, [t], [])]:
            yield f"the last reply lacks {_quoted(lacks)}"
        if has := [t for t in must_not if not toolcalls.reply_matches_tool(said, [], [t])]:
            yield f"the last reply has {_quoted(has)}"


def _wrong_turns(
    item: ItemResult, script: Conversation, replies: Sequence[Reply], pack: Pack, *, judged: int
) -> dict[int, str]:
    """The turns, from 1, that the scorer counted as wrong, of those that decide the score. Empty
    when the stored replies do not lead to the stored score."""
    trace = _replayed(script, replies, pack)
    if trace is None:
        return {}
    clean = toolcalls._score_one_conversation(
        script, trace, schemas=pack.prompt_config().toolSchemas, tally=toolcalls._Tally()
    )
    if toolcalls.clean_through_turn(trace, clean, h=judged) != "failed" or item.outcome != "fail":
        return {}
    return {
        n + 1: "; ".join(_why_turn(script, trace.turns, n, pack))
        for n, right in enumerate(clean[:judged])
        if not right
    }


def _numbers(turns: Sequence[int]) -> str:
    *first, last = map(str, turns)
    return f"turns {', '.join(first)} and {last}" if first else f"turn {last}"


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


def _reply_part(label: str, reply: Reply, *, tools: bool = False) -> Iterator[str]:
    said = [reply.text] if reply.text else []
    said += [f"calls {call['name']} with {call['arguments']}" for call in reply.toolCalls]
    cut = "cut off before its end" + ("; it may have been writing a call" if tools else "")
    ended = {"cut-off": cut, "refused": "the model refused"}.get(reply.ended)
    nothing = "no text" if ended else "empty"
    notes = [note for note in (ended, None if said else nothing) if note]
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


def _expected_before(script: Conversation, number: int) -> int | None:
    """The turn that expects the same call as turn `number`, before it."""
    expect = script.turns[number - 1].expect
    if not expect.get("toolRequired"):
        return None
    same = (
        n
        for n, turn in enumerate(script.turns[: number - 1], 1)
        if turn.expect.get("toolRequired")
        and (turn.expect["tool"], turn.expect.get("args")) == (expect["tool"], expect.get("args"))
    )
    return next(same, None)


def _conversation(
    item: ItemResult,
    script: Conversation,
    replies: Sequence[Reply] | None,
    damage: str | None,
    pack: Pack,
    *,
    judged: int,
) -> Iterator[str]:
    wrong = {} if replies is None else _wrong_turns(item, script, replies, pack, judged=judged)
    if _not_scored(item):
        why = _why(item, {}, pack.role, None)
    elif wrong:
        why = f"the scorer counts {_numbers(list(wrong))} as wrong"
    else:
        why = f"the scorer counts one or more of turns 1 to {judged} as wrong; "
        why += (
            "the replies would show which"
            if replies is None
            else "the stored replies do not show which"
        )
    yield from _part("Why it is listed", why)
    if damage:
        yield f"Replies: {damage}"
    for number, turn in enumerate(script.turns, 1):
        yield f"--- Turn {number} ---"
        yield from _part("Customer", turn.user)
        yield from _part("Expected", _call_expected(turn.expect))
        before = _expected_before(script, number)
        if before and not wrong and not _not_scored(item) and number <= judged:
            yield from _block(
                f"note: turn {before} expects the same call, and the scorer counts every repeated "
                "call as wrong"
            )
        if replies is None:
            continue
        of_turn = [r for r in replies if r.turn == number]
        for n, reply in enumerate(of_turn, 1):
            yield from _reply_part(f"Reply {n} of {len(of_turn)}", reply, tools=True)
        if not of_turn:
            yield "Reply: none, the conversation ended before this turn"
        if number in wrong:
            yield from _part("Counted as wrong", wrong[number])


def _single(
    item: ItemResult, row: Mapping[str, Any], role: str, reply: Reply | None, damage: str | None
) -> Iterator[str]:
    yield from _part("Why it is listed", _why(item, row, role, reply))
    for label, text in _question(role, row):
        yield from _part(label, text)
    yield from _part("Expected", _expected(role, row))
    if reply is not None:
        yield from _reply_part("Reply", reply)
    elif damage:
        yield f"Reply: {damage}"


def _checked_replies(
    run: RunResult, *, one_each: bool
) -> tuple[dict[str, ItemReplies], dict[str, str], list[str]]:
    """The replies of each item; for an item without them, what is wrong; and all that is wrong.
    `one_each`: an item is one call, and so has one reply."""
    if run.replies is None:
        return {}, {}, []
    items = [i.itemId for i in run.items]
    own = [e for e in run.replies if not e.repeat]
    count = Counter(e.itemId for e in own)
    missing = [name for name in items if not count[name]]
    twice = [name for name in items if count[name] > 1]
    damaged = [
        e
        for e in run.replies
        if not e.replies or (one_each and not e.repeat and len(e.replies) > 1)
    ]
    named = [
        (e.itemId or "an entry without an item id") + (" (the repeat)" if e.repeat else "")
        for e in damaged
    ]
    unknown = [e.itemId for e in run.replies if e.itemId and e.itemId not in items]
    at_item = {
        **{
            e.itemId: "what is stored is damaged, so it is not shown"
            for e in damaged
            if not e.repeat
        },
        **dict.fromkeys(twice, "stored more than once, so none is shown"),
        **dict.fromkeys(missing, "none is stored for this item"),
    }
    found = []
    for label, names in (
        ("no reply is stored", ["every item"] if len(missing) == len(items) else missing),
        ("stored more than once", twice),
        ("damaged", named),
        ("of no item of this run", unknown),
    ):
        if names:
            found += _block(f"{label}: {', '.join(names)}")
    return {e.itemId: e for e in own if e.itemId not in at_item}, at_item, found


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
    if in_no_rate := sum(not _missed_metrics(i) for i in listed):
        lines.append(
            f"Of these, not counted as wrong in any rate of the report: {in_no_rate}. "
            "The reason says so."
        )
    if run.replies is None:
        lines += [
            "",
            "THIS RESULT HAS NO REPLIES: it was stored before replies were kept."
            if is_hosted(run)
            else "THIS RESULT HAS NO REPLIES: a local run does not keep them.",
            "The questions and the expected answers are below. To read replies, use a newer hosted "
            "run.",
        ]
    conversations = pack.role == "tool-caller"
    kept, damage, found = _checked_replies(run, one_each=not conversations)
    if found:
        lines += [
            "",
            "THE STORED REPLIES ARE DAMAGED. The scores do not depend on them.",
            *found,
        ]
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
        broken = damage.get(item.itemId)
        if conversations:
            script = rows[item.itemId]
            lines += _conversation(item, script, replies, broken, pack, judged=judged)
        else:
            reply = replies[0] if replies else None
            lines += _single(item, rows[item.itemId], pack.role, reply, broken)
    return "\n".join(lines)
