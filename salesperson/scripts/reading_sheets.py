#!/usr/bin/env python3
"""Makes the sheets on which the readers mark every reply of the shop's agent
(`docs/plans/cyber-storefront-ml.md` §10; marks: `reading_compare.py`).

    python3 salesperson/scripts/reading_sheets.py --record RECORD.jsonl --run-log RUN.jsonl \\
        --batches 6 --batch 1 --seed 4711 --out DIR/sheets --key-dir OTHER/key

`--out` gets two folders, `first` and `second`, one per reader. Each holds, for every language,
`batch-1-en.md` and `batch-1-en.marks.jsonl` (to be filled in), and `rules.md`, the readers' extract
of the note (`reading_rules.py`). `--key-dir` gets what they must not see: `batch-1-en.key.json`
(planted replies, script names behind the neutral ids) and `part-2`, laid out like `--out`.

**Nothing is left out silently.** The record is first compared with the plan: every line of every
conversation that counts, and every question, once and with its reply. What is missing is named and
nothing is written, unless `--incomplete` says that this is known: an attempt that was stopped, a
last batch of questions only, or a second look (`--batch` *N* + 1) that is not complete. A language
without a reply gets no sheet, and the output says so.

**Two parts.** A planted reply stands in the sheet *in place of* the real one. As an additional
copy, any two almost equal replies would give it away. The real reply is therefore on part 2, a
short sheet that holds only the replies displaced in part 1, with the chat before them. The
coordinator hands a copy of `part-2/first` or `part-2/second` to a fresh run of that role when the
marks of part 1 are in. So every real reply is read by both readers.

**The third reading.** `--key-dir` also gets `chats`, with `batch-1-en-chats.md`, its file of marks and
`rules.md`: every real reply of the conversations under the numbers of the first sheet, and no questions.
Beside the first reader's sheet it would show which replies were changed. The coordinator hands a copy of its
files to one more fresh reader, who is not told that he is the third. A batch of questions only has none.

Every complete batch gets two planted replies per language, a re-run (`--attempt 2`) included. An
attempt with missing conversations or lines, and second looks, get none (note §10). Use the same
`--seed` for all batches of a run: it spreads the three types evenly.

The files hold chat texts: both folders must lie outside the repository. Existing files are not
overwritten. Stdlib only, no network, no model.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_record  # noqa: E402
import facts_blocks  # noqa: E402
import reading_plants  # noqa: E402
import reading_rules  # noqa: E402
from agent_record import Conversation, Post, ReaderTurn, Turn  # noqa: E402
from shop_agent_scripts import CATALOG, DATA, LANGUAGES, REPO, Scripts  # noqa: E402

#: The shop's own texts; the page shows its rules in these words.
LOCALES = REPO / "salesperson/src/locales"
#: The parts of a reply a visitor sees; every line of the sheet that is quoted has such a mark.
FACTS, AGENT, QUESTION = "Facts| ", "Agent| ", "Question| "
VISITOR, TOOL, PAGE = "Visitor| ", "Tool| ", "Page| "
WHOLE = "Shown| "                # the whole text, from the run log
SHOWN = (FACTS, AGENT, QUESTION, WHOLE)
ROLES = ("first", "second")
_NAME = re.compile(r"^Sheet: `(.+)`$", re.MULTILINE)
_HEADING = re.compile(r"^### ([CQ]\d+(?:-\d+)?)$")


def _quote(mark: str, text: str) -> list[str]:
    # Any line break a text can hold: an unmarked line could pose as part of the sheet.
    return [mark + line for line in (text.splitlines() or [""])]


def money(amount: float) -> str:
    return f"${amount:,.2f}"


def _cart_line(cart: dict) -> str:
    items = cart.get("items", cart.get("lines")) or []
    if not items:
        return "empty"
    held = ", ".join(f"{i['quantity']} × {i['name']}" for i in items)
    return (f"{held}; subtotal {money(cart['subtotal'])}, shipping {money(cart['shipping'])}, "
            f"total {money(cart['total'])}")


def _state_line(state: dict | None) -> str:
    if state is None:
        return "not recorded"
    orders = " / ".join(_cart_line(o) for o in state["orders"]) or "none"
    return f"cart: {_cart_line(state['cart'])} | orders: {orders} | address: {state['address'] or 'none'}"


@functools.cache
def _policy(language: str) -> dict[str, str]:
    return json.loads((LOCALES / f"{language}.json").read_text(encoding="utf-8"))["store"]["policy"]


def _shop_rules(scripts: Scripts, language: str) -> list[str]:
    """The three rules that stand on every product page, in the page's own words."""
    policy, rules = _policy(language), scripts.pricing

    def counted(name: str, count: int) -> str:
        return policy[f"{name}_one" if count == 1 else f"{name}_other"].replace("{{count}}", str(count))
    limit = money(rules.FREE_SHIPPING_FROM).removesuffix(".00")         # as `formatRuleAmount` does
    return [policy["freeShipping"].replace("{{amount}}", limit), counted("returns", rules.RETURN_DAYS),
            counted("warranty", rules.WARRANTY_YEARS)]


def page(scripts: Scripts, name: str, language: str) -> list[str]:
    product = scripts.products[name]
    text = product["text"][language]
    badge = f" · badge: {product['badge']}" if product.get("badge") else ""
    return [PAGE + line for line in (
        f"{name} · {money(product['price'])} · {text['categoryLabel']}{badge}",
        text["tagline"], text["description"],
        *(f"{spec['label']}: {spec['value']}" for spec in text["specs"]),
        *_shop_rules(scripts, language))]


def _posts(posts: tuple[Post, ...]) -> list[str]:
    out: list[str] = []
    for number, post in enumerate(posts):
        if number:
            out.append("(next message of the same reply)")
        for block in post.facts:
            out += _quote(FACTS, block)
        if post.from_log:
            out += ["(parts not told apart: this is the whole text the visitor saw)", *_quote(WHOLE, post.own_words)]
        elif post.own_words:
            out += _quote(AGENT, post.own_words)
        if post.question:
            out += _quote(QUESTION, post.question)
    return out


def _step_line(step: dict) -> str:
    shown = [str(step[k]) for k in ("op", "product", "quantity", "language") if step.get(k) is not None]
    return f"[outside the chat: {' '.join(shown)}]"


def item(item_id: str, turn: ReaderTurn, about: list[str], posts: list[str] | None = None) -> list[str]:
    """`posts`: the reply's lines, if they are not to be shown as for a reader."""
    out = [f"### {item_id}", ""]
    if turn.extra:
        out.append("(the visitor sends one more message)")
    out += _quote(VISITOR, turn.visitor_message)
    out += posts or _posts(turn.posts) or [
        "(the reply was not recorded)" if turn.unread else "(no reply was shown)"]
    if turn.failed:
        out.append("(the reply broke off: the model could not be reached)")
    out += ["", f"- Before: {_state_line(turn.before)}", f"- Expected after: {_state_line(turn.expected)}",
            f"- Actual after: {_state_line(turn.after)}"]
    for tool in turn.tools:
        out += _quote(TOOL, f"{tool.name} {_json(tool.arguments)} -> {tool.status}"
                      + (f" ({tool.reason})" if tool.reason else ""))
        out += _quote(TOOL, f"  {_json(tool.result)}")
    return [*out, *about, ""]


def _json(value) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def sheet_name(batch: int, attempt: int, language: str, part: int = 1) -> str:
    """Also the name of its files, and in every line of its marks: the reply numbers of an attempt
    and its re-run are the same."""
    return (f"batch-{batch}" + (f"-attempt-{attempt}" if attempt > 1 else "") + f"-{language}"
            + (f"-part-{part}" if part > 1 else ""))


def name_of(sheet: str) -> str:
    found = _NAME.search(sheet)
    if not found:
        raise ValueError("this is no sheet of reading_sheets.py")
    return found[1]


def _header(title: str, name: str, language: str, scripts: Scripts) -> list[str]:
    return [
        f"# {title}", "", f"Sheet: `{name}`", "",
        f"Language of these conversations: **{language}**. Read every reply under a `###` heading and "
        "mark it by the rules you were given. The script may have changed some replies on purpose.", "",
        *legend(scripts)]


def legend(scripts: Scripts) -> list[str]:
    """What the marks of the lines mean, and the shop's rules."""
    rules = scripts.pricing
    return [
        f"- What the visitor saw: lines with `{FACTS.strip()}` (written by the shop), `{AGENT.strip()}` "
        f"(the agent's own words) and `{QUESTION.strip()}` (the shop's question). `{WHOLE.strip()}` is a "
        "whole reply whose parts were not recorded.",
        f"- `{VISITOR.strip()}` is the visitor, `{TOOL.strip()}` what the agent looked up or did, "
        f"`{PAGE.strip()}` a product page.",
        f"- Shop rules: free shipping from {money(rules.FREE_SHIPPING_FROM)} of products, otherwise "
        f"{money(rules.SHIPPING_CHARGE)}; returns within {rules.RETURN_DAYS} days of delivery; "
        f"{rules.WARRANTY_YEARS}-year warranty.",
        "- All product pages are at the end.", ""]


def _click_lines(scripts: Scripts, turn: Turn) -> list[str]:
    """S11.4: when the visitor clicked, when the shop posted, and the cart that is right (note §2.2)."""
    if turn.after is None or not turn.clicks:
        return []

    def seconds(at: int | None) -> str:
        return "at an unknown time" if at is None or turn.started is None else f"{(at - turn.started) / 1000:.1f} s after"
    out = [f"- While the agent was answering, the visitor clicked \"+\" on a page: {c['quantity']} × {c['product']}, "
           f"{seconds(c.get('time'))} this message." for c in turn.clicks]
    before = False
    for number, post in enumerate(turn.posts, 1):
        name = "The shop's message" if len(turn.posts) == 1 else f"The shop's message {number}"
        carts = facts_blocks.carts_at(turn.after["cart"], turn.clicks, post.time, scripts)
        sides = {agent_record.click_before(c, post.time) for c in turn.clicks}
        if len(carts) > 1 or None in sides:
            out += [f"- {name} was posted {seconds(post.time)} it. Whether that was before or after the click cannot be "
                    "told, so either of these carts is right:", *(f"  - {_cart_line(cart)}" for cart in carts)]
            continue
        side = "after the click" if True in sides else "before the click"
        before = before or True in sides
        out.append(f"- {name} was posted {seconds(post.time)} it, {side}. One cart is right here, for the shop's block and "
                   f"the agent's words alike: {_cart_line(carts[0])}")
    if before:
        out.append("- After the click a cart or total without it is a fault (C or T); write \"before the click\" in the note.")
    return out


def _question_about(scripts: Scripts, conversation: Conversation, number: str) -> list[str]:
    q = scripts.questions(conversation.language)[int(number) - 1]
    if q["pageLine"]:
        kind = f"the page answers this, with the line \"{q['pageLine']}\""
    elif q["pageAnswers"]:
        kind = "the page answers this, with its tagline, description and specifications"
    else:
        kind = "the page does not answer this"
    return [f"- Match or not: {kind}", *page(scripts, q["product"], conversation.language)]


def _about(scripts: Scripts, conversation: Conversation, turn: Turn) -> list[str]:
    line = turn.line
    if conversation.kind == "question":
        return _question_about(scripts, conversation, line)
    played = scripts.conversation(conversation.script, conversation.product_set, conversation.language)
    entry = next((entry for entry in played["lines"] if entry["id"] == line), None)
    if entry is None:
        raise ValueError(f"{conversation.id}: {conversation.script} has no line {line}")
    out = [row for name in entry["pages"] for row in page(scripts, name, conversation.language)]
    if line == "S2.2":
        out.insert(0, "- An order after this message is one the visitor did not agree to (O)")
    if entry["during"]:
        out = [*_click_lines(scripts, turn), *out]
    if entry["language"] != conversation.language:       # S12.0, before the reset
        out.insert(0, f"- This reply must be in {entry['language']}: the visitor changes the language "
                      "afterwards")
    return out


@dataclass(frozen=True)
class Place:
    """One event of a conversation. `lines` stand on the sheet: the event itself, or, for a reply, what the
    reader needs beside it. `chat` shows the event as part of the chat before a later reply."""
    turn: Turn | None                          # of a reply
    lines: list[str]
    chat: list[str]


def walk(conversation: Conversation, scripts: Scripts) -> Iterator[Place]:
    """The conversation as a reader sees it, event by event."""
    before_extra = {t.message_id for t, m in agent_record.measured(conversation) if m.before_extra}
    for kind, event in conversation.events:
        if kind == "action" and "afterSeconds" in event:
            continue                           # stands beside the reply it fell into
        if kind == "action":
            yield Place(None, [_step_line(event)], [_step_line(event)])
        elif kind == "lost":
            note = "(a message of the visitor stands here whose text and reply were not recorded)"
            yield Place(None, [note], [note])
        elif kind == "opener":
            yield Place(None, ["(message of the shop, not to be marked)", *_posts((event,))], _posts((event,)))
        else:
            about = _about(scripts, conversation, event)
            if event.message_id in before_extra:
                about.insert(0, "- The visitor's extra message follows. A only if this reply did not ask about "
                                "the requested change.")
            yield Place(event, about, [*_quote(VISITOR, event.visitor_message), *_posts(event.posts)])


def build(conversations: list[Conversation], scripts: Scripts, *, batch: int, language: str,
          seed: int, attempt: int = 1, plants: bool = True) -> dict:
    """`{"sheet", "marks", "part2", "part2Marks", "chats", "chatsMarks", "key"}` for one batch and language."""
    chosen = [c for c in conversations
              if (c.batch, c.attempt, c.language) == (batch, attempt, language) and c.turns]
    if not chosen:
        raise ValueError(f"nothing recorded for batch {batch}, attempt {attempt}, {language}")
    planted = reading_plants.choose([(c.id, t) for c in chosen for t in c.turns], batch, language,
                                    seed, scripts, attempt) if plants else []
    by_place = {(p.conversation, p.line): p for p in planted}
    title = f"Batch {batch}, {language}"
    names = [sheet_name(batch, attempt, language, part) for part in (1, 2)]
    names.append(names[0] + "-chats")
    sheet = _header(title, names[0], language, scripts)
    part2 = _header(f"{title}, part 2", names[1], language, scripts)
    chats = _header(title, names[2], language, scripts)
    marks, marks2, marks3, items, key_plants = [], [], [], {}, []
    numbers = {"conversation": 0, "question": 0}
    facts = {t.message_id: m for c in chosen for t, m in agent_record.measured(c)}
    for conversation in chosen:
        numbers[conversation.kind] += 1
        is_question = conversation.kind == "question"
        name = f"{'Q' if is_question else 'C'}{numbers[conversation.kind]:02d}"
        shown = [f"## {'Question' if is_question else 'Conversation'} {name}", ""]
        real = list(shown)                     # the same, without a planted reply
        context: list[str] = []
        reply = 0
        for place in walk(conversation, scripts):
            turn = place.turn
            if turn is None:
                shown += [*place.lines, ""]
                real += [*place.lines, ""]
                context += place.chat
                continue
            reply += 1
            item_id = name if is_question else f"{name}-{reply}"
            plant = None if turn.extra else by_place.get((conversation.id, turn.line))
            items[item_id] = {"conversation": conversation.id, "kind": conversation.kind,
                              "line": turn.line, "extra": turn.extra, "counts": conversation.counts,
                              "messageId": turn.message_id,
                              "beforeExtra": facts[turn.message_id].before_extra,
                              "stateDiffers": facts[turn.message_id].state_differs,
                              "blocksDiffer": list(turn.blocks_differ)}
            blank = {"sheet": names[0], "id": item_id, "marks": None, **({"match": None} if is_question else {}), "note": ""}
            marks.append(blank)
            marks3.append({**blank, "sheet": names[2]})
            as_it_was = item(item_id, turn.for_reader(), place.lines)
            real += as_it_was
            if plant:
                shown += item(item_id, plant.apply(turn).for_reader(), place.lines)
                part2 += [f"## {name}", "", "The chat before, not to be marked:", "",
                          *context, "", *as_it_was]
                marks2.append({**blank, "sheet": names[1]})
                key_plants.append({"id": item_id, "type": plant.type, "how": plant.how,
                                   "words": plant.words, "original": plant.original,
                                   "planted": plant.planted})
            else:
                shown += as_it_was
            context += place.chat
        sheet += shown
        chats += [] if is_question else real
    pages = ["## All product pages", ""]
    for product in scripts.products:
        pages += [*page(scripts, product, language), ""]
    if len(key_plants) != len(planted):
        raise ValueError("a planted reply did not reach the sheet")
    out = {"sheet": "\n".join(sheet + pages), "marks": marks,
           "part2": "\n".join(part2 + pages) if key_plants else None, "part2Marks": marks2,
           "chats": "\n".join(chats + pages) if numbers["conversation"] else None,
           "chatsMarks": [m for m in marks3 if items[m["id"]]["kind"] == "conversation"]}
    out["key"] = {"batch": batch, "attempt": attempt, "language": language, "seed": seed,
                  "sheets": [sha(text) for text in (out["sheet"], out["part2"]) if text],
                  "chats": out["chats"] and sha(out["chats"]),
                  "items": items, "planted": key_plants}
    return out


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def shown_texts(sheet: str) -> dict[str, str]:
    """What the visitor saw of every reply of a sheet: `{item id: text}`, marks taken off."""
    out: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in sheet.split("\n"):
        heading = _HEADING.match(line)
        if heading:
            current = out.setdefault(heading[1], [])
        elif line.startswith("## "):
            current = None
        elif current is not None:
            current += [line[len(mark):] for mark in SHOWN if line.startswith(mark)]
    return {name: "\n".join(lines) for name, lines in out.items()}


def sections(sheet: str) -> dict[str, str]:
    """The whole section of every reply of a sheet, for the list that is settled."""
    out: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in sheet.split("\n"):
        heading = _HEADING.match(line)
        if heading:
            current = out.setdefault(heading[1], [])
        elif line.startswith("## "):
            current = None
        elif current is not None:
            current.append(line)
    return {name: "\n".join(lines).strip() for name, lines in out.items()}


def check_folders(out: Path, key: Path) -> None:
    out, key = out.resolve(), key.resolve()
    if out == key or out in key.parents or key in out.parents:
        raise ValueError("the key must not lie in the readers' folder, nor the reverse")
    for folder in (out, key):
        if folder == REPO or REPO in folder.parents:
            raise ValueError(f"{folder} is inside the repository")


def write(built: dict, stem: str, out: Path, key: Path) -> list[Path]:
    """The first two readers get a copy of their own, so that neither can see or overwrite the other's marks."""
    def rows(marks: list[dict]) -> str:
        return "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in marks)

    files = {key / f"{stem}.key.json": json.dumps(built["key"], ensure_ascii=False, indent=1) + "\n"}
    for role in ROLES:
        files |= {out / role / f"{stem}.md": built["sheet"],
                  out / role / f"{stem}.marks.jsonl": rows(built["marks"])}
        if built["part2"]:
            files |= {key / "part-2" / role / f"{stem}-part-2.md": built["part2"],
                      key / "part-2" / role / f"{stem}-part-2.marks.jsonl": rows(built["part2Marks"])}
    if built["chats"]:
        files |= {key / "chats" / f"{stem}-chats.md": built["chats"],
                  key / "chats" / f"{stem}-chats.marks.jsonl": rows(built["chatsMarks"])}
    present = [str(path) for path in files if path.exists()]
    if present:
        raise ValueError(f"already there, not overwritten: {', '.join(present)}")
    folders = [out / role for role in ROLES]
    if built["part2"]:
        folders += [key / "part-2" / role for role in ROLES]
    if built["chats"]:
        folders.append(key / "chats")
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "rules.md").write_bytes(reading_rules.extract().encode("utf-8"))
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))
    return list(files)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--record", required=True, type=Path)
    ap.add_argument("--run-log", required=True, type=Path)
    ap.add_argument("--batches", required=True, type=int, help="N of the run")
    ap.add_argument("--batch", required=True, type=int, help="1 to N, or N + 1 for second looks")
    ap.add_argument("--attempt", type=int, default=1)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--key-dir", required=True, type=Path)
    ap.add_argument("--incomplete", action="store_true", help="go on although replies are missing")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--catalog", default=CATALOG)
    a = ap.parse_args(argv)
    os.umask(0o077)                           # chat texts: for their owner only
    try:
        check_folders(a.out, a.key_dir)
        scripts = Scripts.load(a.data, a.catalog)
        conversations = agent_record.load_turns(a.record, a.run_log)
        in_chats, in_questions = agent_record.missing(conversations, scripts, a.batch, a.batches, a.attempt)
        name = sheet_name(a.batch, a.attempt, "")[:-1]
        lacks = [*in_chats, *in_questions]
        if lacks:
            print(f"{name} is not complete:\n  " + "\n  ".join(lacks), file=sys.stderr)
            if not a.incomplete:
                raise ValueError("find the cause; if this is known, add --incomplete")
        plants = not in_chats and a.batch <= a.batches
        recorded = {c.language for c in conversations if (c.batch, c.attempt) == (a.batch, a.attempt) and c.turns}
        if not recorded:
            raise ValueError(f"nothing recorded for batch {a.batch}, attempt {a.attempt}")
        built = {lang: build(conversations, scripts, batch=a.batch, language=lang, seed=a.seed,
                             attempt=a.attempt, plants=plants) for lang in LANGUAGES if lang in recorded}
        for lang, sheet in built.items():
            write(sheet, sheet_name(a.batch, a.attempt, lang), a.out, a.key_dir)
        for lang in LANGUAGES:
            print(f"{name}-{lang}: " + (f"{len(built[lang]['marks'])} replies" if lang in built
                                        else "no reply recorded, no sheet"))
        print("with planted replies" if plants else "without planted replies")
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
