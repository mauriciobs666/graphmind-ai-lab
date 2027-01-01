"""The dry run before any paid call (docs/plans/cyber-storefront.md §3.10): script S12 in all its
product sets and languages, and then the trial of `shop_alone_trial.json`, played by `agent_run.py` against the real server and database, with the
stub model of `stub_llm_server.py`, a price for it and a test spending record. Then every value of
method note §7.3 is read back from the turn record and compared with what the stub sent and
received, with the chat, and with the graph.

    python3 dry_run.py --out /abs/folder/outside/the/repository [--graph-port 6397]

Each start makes a new folder `run-N` in it with everything of that run: `result.json` has the
verdict and every problem, `steps.log` what each program said. The exit code is 0 only if
nothing differs and every planned case happened. The runner stops at each US$5 step as in a paid run,
and is started again with `--resume`.

It uses the test database only: the workspace `ws:NAME` and the reference graph `reference-NAME`,
which stay there and are used again by the next start. No setting of this machine reaches the
server, so no key and no real spending record can be used. Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import paid_run  # noqa: E402
from agent_record import still_open  # noqa: E402
from facts_blocks import TEXTS, WHICH_OPEN, asks_which, owed  # noqa: E402
from shop_agent_scripts import Scripts, differences  # noqa: E402
from shop_client import http_request  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CHAT = REPO / "falkor-chat"
MODEL = "stub/shop"
#: US dollars per million tokens: high enough that the whole run passes a US$5 step.
PRICE = {"input": 4.1, "output": 21.7}
BUDGET = "100"
LONG = 8_000
NEUTRAL = "..."
PRESENTER = "dry-run"
#: What the shop records for a held call, and words of what it tells the model then (`shop_turn.py`).
REASONS = (
    ("already placed in this turn", "already placed in this turn"), ("cart is empty", "the cart is empty"),
    ("address missing", "there is no delivery address"), ("address missing", "was just asked"),
    ("just asked", "was just asked"), ("not confirmed", "asks whether to place this order"),
    ("the visitor said no", "the customer said no when"),
    (WHICH_OPEN, "asked to take something out of the cart and has not said"),
    ("already in the cart", "was already in the cart"), ("quantity", "must be a whole number"))
_VISITOR = re.compile(r"^Customer: (.*)$", re.MULTILINE)


# --- the comparison ----------------------------------------------------------------------------

def _flat(text) -> str:
    return " ".join(str(text or "").split())


def _context(content: str) -> dict:
    return json.loads(content.rpartition("CONTEXT:\n")[2])


def _is_question(text: str) -> bool:
    """Is it one that the shop asks, or the address it shows before one?"""
    for texts in TEXTS.values():
        lines = text.split("\n")
        if len(lines) > 1 and _like(texts["address"], lines[0]):
            lines = lines[1:]
        if len(lines) == 1 and any(_like(texts[k], lines[0]) for k in (
                "ask_order", "ask_address", "ask_again", "ask_which", "ask_which_any", "address", "ask_add", "ask_add_more",
                "ask_how_many", "ask_how_many_each", "ask_new_address")):
            return True
    return False


def _open_question(text: str | None) -> str | None:
    """What the shop's question asks for: "order" or "address"."""
    for texts in TEXTS.values():
        for line in (text or "").split("\n"):
            if line in (texts["ask_order"], texts["ask_address"]):
                return "order" if line == texts["ask_order"] else "address"
    return None


#: Tools that change cart or address or ask for an order, and tools that only look at them (plan §3.6 c).
_ACTS, _LOOKS = {"add_to_cart", "remove_from_cart", "clear_cart", "place_order", "save_profile"}, {
    "view_cart", "view_order", "get_profile"}


_FALLBACKS = {texts["fallback"] for texts in TEXTS.values()}


def _without_labels(check: dict) -> str:
    return "\n".join(line for line in check["original"].splitlines() if line.strip() not in check["copiedLabels"])


def _why_alone(pairs: list[tuple[dict, str]], declared: list) -> str:
    """Why the shop has to answer alone after these calls and declarations. If neither says so, nothing was
    left of the agent's words."""
    names = {c["name"] for c, result in pairs if not result.startswith("error:")
             and (c["name"] != "save_profile" or c["arguments"].get("deliveryAddress"))}
    return ("acted" if names & _ACTS else "declared" if "cart_order_address" in declared
            else "looked" if names & _LOOKS else "nothing left")


def _like(pattern: str, line: str) -> bool:
    return bool(re.fullmatch(re.sub(r"\\{\w+\\}", ".+", re.escape(pattern)), line))


def _in_offer(fault) -> bool:
    """Is it a fault in an offer: a wrong number, asked again after the visitor's yes, or of what the agent has just added?
    It has no sentence, and the message may stay as it is."""
    return isinstance(fault, dict) and fault.get("check") in ("quantity", "agreed", "added")


def _held(state: dict) -> dict:
    return {i["name"]: i["quantity"] for i in ((state.get("cart") or {}).get("items") or [])}


def _amounts(cart: dict) -> list:
    return [{i["name"]: i["lineTotal"] for i in cart["items"]}, *(round(cart[k], 2) for k in ("subtotal", "shipping", "total"))]


class _Problems(list):
    def same(self, where: str, what: str, recorded, right) -> None:
        if recorded != right:
            self.append(f"{where}: {what}: recorded {_short(recorded)}, right is {_short(right)}")


def _short(value) -> str:
    text = json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) < 160 else f"{text[:150]}… ({len(text)} characters)"


def compare(record: list[dict], sent: list[dict], log: list[dict], chats: dict[str, list[dict]], *, model: str,
            cost: Callable[[int, int], int], cart: Callable[[dict[str, int]], dict]) -> list[str]:
    """Every difference between the turn record and the other witnesses. `sent` is the log of the
    stub, `chats` the chat of each conversation as the shop gives it, `cart` the right cart for these products. One visitor at a time, so
    the calls of both files are in the same order."""
    problems = _Problems()
    answers = [r for r in record if r["event"] == "answer"]
    problems.same("all", "number of model calls", len(answers), len(sent))
    for n, (a, s) in enumerate(zip(answers, sent), 1):
        known = s["status"] == 200
        where = f"call {n} ({s['line']})"
        problems.same(where, "model", a["model"], model if known else None)
        problems.same(where, "model that the provider names", a["reportedModel"], s["reported"] if known else None)
        problems.same(where, "status", a["status"], "known" if known else "free")
        if known:
            problems.same(where, "tokens", [a["inputTokens"], a["outputTokens"]], [s["inputTokens"], s["outputTokens"]])
            problems.same(where, "cost", None if a["cost"] is None else round(a["cost"] * paid_run.USD),
                          cost(s["inputTokens"], s["outputTokens"]))
    calls: dict[str, list[dict]] = {}
    for a, s in zip(answers, sent):
        calls.setdefault(a.get("turnId"), []).append(s)
    turns: dict[str, dict[str, list[dict]]] = {}
    for row in record:
        if row.get("turnId"):
            turns.setdefault(row["messageId"], {}).setdefault(row["event"], []).append(row)

    lines: dict[str, list[dict]] = {}
    for row in record:
        if row.get("turnId"):
            lines.setdefault(row["messageId"], []).append(row)
    languages = {r["conversation"]: r["language"] for r in log if r["event"] == "conversation"}

    messages = {(r["conversation"], r["messageId"]): r for r in log if r["event"] == "message"}
    before: dict[str, dict] = {}
    which_open: dict[str, bool] = {}
    wiped = _before_a_reset(log)
    for (name, message_id), message in messages.items():
        where = f"{name} {message['line']}"
        rows = turns.pop(message_id, None)
        previous, before[name] = before.get(name, {"orders": [], "address": None}), message["after"]
        if rows is None:
            problems.append(f"{where}: no turn recorded")
            continue
        problems += [f"{where}: the shop owed and did not show: {block}"
                     for block in owed(lines[message_id], languages.get(name, "en"), still_open(message))]
        for event in ("turn_start", "turn_end"):
            problems.same(where, f"number of {event} lines", len(rows.get(event, [])), 1)
        if any(t["reason"] == WHICH_OPEN for t in rows.get("tool", [])) and not which_open.get(name):
            problems.append(f"{where}: an order was held, but it was not open which product to take out")
        if rows.get("reply"):       # a turn without a reply leaves it as it was
            which_open[name] = bool(rows["reply"][-1].get("removalQuestionOpen"))
        turn_id = next(iter(rows.values()))[0]["turnId"]
        chat = chats[name]
        if message_id in wiped:
            chat = _wiped_chat(message, rows, calls.get(turn_id, []))
        _compare_turn(problems, where, message_id, rows, calls.get(turn_id, []), message["after"], previous, chat,
                      cart)
    problems += [f"the turn of message {message_id} is in no conversation" for message_id in turns]
    return problems


def _before_a_reset(log: list[dict]) -> set[str]:
    """The messages of S12.0: the visitor resets the shop after it, which deletes the chat."""
    out: set[str] = set()
    for n, row in enumerate(log):
        if row["event"] == "action" and row["op"] == "reset":
            out |= {r["messageId"] for r in log[:n] if r["event"] == "message" and r["conversation"] == row["conversation"]}
    return out


def _wiped_chat(message: dict, rows: dict, sent: list[dict]) -> list[dict]:
    """The chat of that one message, from what the runner saw and what the stub was sent."""
    said = [t for m in sent[0]["messages"] if m["role"] == "user" for t in _VISITOR.findall(m["content"])] if sent else []
    replies = [r["replyId"] for r in rows.get("reply", [])][:1]
    return [{"msgId": message["messageId"], "role": "user", "text": "\n".join(said), "createdAt": 0},
            *({"msgId": i, "role": "assistant", "text": message["shown"], "createdAt": 0} for i in replies)]


def _compare_turn(problems: _Problems, where: str, message_id: str, rows: dict, sent: list[dict], after: dict,
                  previous: dict, chat: list[dict], cart: Callable[[dict[str, int]], dict]) -> None:
    at = next((n for n, m in enumerate(chat) if m["msgId"] == message_id), None)
    if at is None:
        problems.append(f"{where}: its message is not in the chat")
        return
    upto = next((n for n in range(at + 1, len(chat)) if chat[n]["role"] != "assistant"), len(chat))
    ended = max((r["time"] for r in rows.get("turn_end", [])), default=None)      # later ones are of a checkout
    posted = {m["msgId"]: m for m in chat[at + 1:upto] if ended is None or m["createdAt"] <= ended}
    main = [s for s in sent if s["line"] != "query generator"]

    # each model call
    requests = rows.get("request", [])
    problems.same(where, "number of requests", len(requests), len(main))
    for q, s in zip(requests, main):
        talk = [m for m in s["messages"] if m["role"] != "system"]
        end = max(n for n, m in enumerate(talk) if m["role"] == "user")
        said = [t for m in talk[:end + 1] if m["role"] == "user" for t in _VISITOR.findall(m["content"])]
        window = chat[max(0, at + 1 - q["messagesSent"]):at + 1]
        cut = bool(_context(talk[end]["content"]).get("earlierMessagesNotShown"))
        stand_in = talk[0]["content"] == NEUTRAL
        problems.same(where, "first message sent", q["firstMessageId"], window[0]["msgId"] if window else None)
        problems.same(where, "messages sent", [m["text"] for m in window if m["role"] != "assistant"], said)
        problems.same(where, "window cut", q["windowCut"], cut)
        problems.same(where, "window cut, by the number of messages", q["messagesSent"] < at + 1, cut)
        problems.same(where, "first role", q["firstRole"], talk[0]["role"])
        problems.same(where, "stand-in", q["standIn"], stand_in)

    # each tool call; the result is what the model was told in its next request
    called = [c for s in main for c in s["toolCalls"]]
    last = main[-1]["messages"] if main else []
    end = max((n for n, m in enumerate(last) if m["role"] == "user"), default=0)
    told = [m["content"] for m in last[end + 1:] if m["role"] == "tool"]
    problems.same(where, "tool results that the model was told", len(told), len(called))
    pairs = [(c, r) for c, r in zip(called, told) if c["name"] != "post_message"]
    tools = [t for t in rows.get("tool", []) if t["name"] != "post_message"]
    problems.same(where, "tool calls", [[t["name"], t["arguments"]] for t in tools],
                  [[c["name"], c["arguments"]] for c, _ in pairs])
    for t, (c, result) in zip(tools, pairs):
        name = f"{where} {c['name']}"
        problems.same(name, "result", t["result"], result)
        held = '"held": true' in result
        status = "held" if held else "refused" if result.startswith("error:") else "done"
        problems.same(name, "status", t["status"], status)
        if status == "held":
            right = [reason for reason, words in REASONS for told in [json.loads(result)["reason"]] if words in told]
            if t["reason"] not in right:
                problems.append(f"{name}: reason: recorded {t['reason']!r}, right is {' or '.join(right) or 'unknown'}")
        else:
            problems.same(name, "has a reason", bool(t["reason"]), status != "done")

    # each reply: the agent's texts, as sent, and what was made of them
    said = [(c["arguments"], result) for c, result in zip(called, told) if c["name"] == "post_message"]
    texts = [arguments["text"] for arguments, _ in said]
    checks = rows.get("check", [])
    problems.same(where, "original texts", [c["original"] for c in checks], texts)
    for n, (c, (arguments, result)) in enumerate(zip(checks, said)):
        rewritten = result.startswith("Not sent.")
        problems.same(where, "what the agent declared", [c["about"], c["ask"]], [arguments.get("about"), arguments.get("ask")])
        if "askProducts" in c:                      # not in older records
            problems.same(where, "the products that the agent declared", c["askProducts"], arguments.get("askProducts"))
        problems.same(where, "rewrite", c["rewrite"], (texts[n + 1:] or [""])[0] if rewritten else None)
        problems.same(where, "fault for which a rewrite was asked", bool(c["faults"]),
                      rewritten or bool(c["removedSentences"]) or any(map(_in_offer, c["faults"])))
        problems += [f"{where}: a fault without its sentence" for f in c["faults"]
                     if not _in_offer(f) and not (isinstance(f, dict) and f.get("sentence") and _flat(f["sentence"]) in _flat(c["original"]))]
        labels = [line.strip() for line in c["original"].splitlines() if line.lstrip().startswith("Shop (")]
        problems.same(where, "copied labels", c["copiedLabels"], labels)
        problems.same(where, "words left out, and an end cut off", None not in (c["leftOut"], c["cutEnd"]), False)
    replies = rows.get("reply", [])
    problems.same(where, "replies", [r["replyId"] for r in replies], list(posted))
    for r in replies:
        parts = [*r["facts"], r["ownWords"], r["question"]]
        problems.same(where, "text shown", _flat("\n".join(p for p in parts if p)),
                      _flat(posted.get(r["replyId"], {}).get("text")))
        asked = _open_question(r["question"])
        for kind in ("order", "address"):
            problems.same(where, f"{kind} question open", r[f"{kind}QuestionOpen"], asked == kind)
        for_which = any(asks_which(e["question"]) for e in replies[:replies.index(r) + 1])
        held = any(t["status"] == "held" and t["reason"] == WHICH_OPEN for t in tools)
        if r.get("removalQuestionOpen") and (held or not for_which):
            problems.append(f"{where}: it is recorded as open which product to take out, but " + (
                "an order was held for that already" if held else "the shop did not ask it"))
        for part in (*r["facts"], *([r["question"]] if r["question"] else [])):
            problems.same(where, f"{_short(part)} is a question of the shop", part in r["facts"], not _is_question(part))

    # a reply of the shop alone comes at the end of the turn, and none of the agent's words are in it
    kept_back = [c for c, (_, result) in zip(checks, said) if result.startswith("not posted")]
    alone = [r for r in replies if r["alone"] is not None]
    problems.same(where, "replies of the shop alone", len(alone), int(bool(kept_back or not texts)))
    for r in alone:
        problems.same(where, "why the shop answers alone", r["alone"], _why_alone(pairs, [a.get("about") for a, _ in said]))
        if r["ownWords"] and not (r["ownWords"] in _FALLBACKS and not r["facts"] and not r["question"]):
            problems.append(f"{where}: words of the agent in a reply of the shop alone: {r['ownWords']!r}")
    for c in kept_back:
        problems.same(where, "words left out", _flat(c["leftOut"]), _flat(_without_labels(c)))
        problems.same(where, "question in place of one that was not shown", c["replacedQuestion"], None)

    # the parts of any other reply: the agent's own words are what is left of its last text
    finals = [c for c in checks if c["rewrite"] is None and c not in kept_back]
    spoken = [r for r in replies if r["alone"] is None]
    problems.same(where, "texts that were not written again", len(finals), len(spoken))
    for r, c in zip(spoken, finals):
        own = _flat(_without_labels(c))
        # `cutEnd` has a line for each "so I can't add one to your cart", which stood before the mark that ends its
        # sentence, and then the end of the text.
        ends = [line for line in (c["cutEnd"] or "").splitlines() if line.strip()]
        while ends and not own.endswith(_flat("\n".join(ends))):
            before, found, behind = own.partition(_flat(ends[0]))
            if not found or found[-1] in ".!?":
                break
            own, ends = before.rstrip() + behind, ends[1:]
        c = {**c, "cutEnd": "\n".join(ends) or None}
        for part, whole in (("cutEnd", False), ("leftOut", True)):
            if c[part] is not None:
                if not (own == _flat(c[part]) if whole else own.endswith(_flat(c[part])) and own != _flat(c[part])):
                    problems.append(f"{where}: {part}: {c[part]!r}, but the text was {own!r}")
                own = own.removesuffix(_flat(c[part])).strip()
        for sentence in c["removedSentences"]:
            own = " ".join(own.replace(_flat(sentence), "", 1).split())
        if not own and not r["facts"] and not r["question"]:
            own = r["ownWords"] if r["ownWords"] in _FALLBACKS else ""
        problems.same(where, "own words", _flat(r["ownWords"]), own)
        if any(re.search(r"\?\W*$", s) for s in c["removedSentences"]):
            problems.same(where, "question in place of a wrong one", c["replacedQuestion"], r["question"])
        else:
            problems.same(where, "question in place of a wrong one", c["replacedQuestion"], None)
    for c in checks:
        if c["rewrite"] is not None:
            problems.same(where, "question in place of one that was written again", c["replacedQuestion"], None)

    # the turn
    for state in (*rows.get("turn_start", []), *rows.get("turn_end", [])):
        items = state["cart"]["items"]
        problems.same(where, "sums in the cart", [state["cart"]["subtotal"], state["cart"]["total"]], [
            round(sum(i["lineTotal"] for i in items), 2), round(state["cart"]["subtotal"] + state["cart"]["shipping"], 2)])
        problems.same(where, "amounts of the lines in the cart", [i["lineTotal"] for i in items],
                      [round(i["price"] * i["quantity"], 2) for i in items])
    for start in rows.get("turn_start", []):
        problems.same(where, "visitor's message", start["visitorMessage"], chat[at]["text"])
        if main:
            asked = [m for m in main[0]["messages"] if m["role"] == "user"][-1]["content"]
            shown = _context(asked)
            problems.same(where, "cart before", _held(start), _held(shown))
            problems.same(where, "amounts that the model was shown with the cart",      # plan §3.6 a
                          sorted(set(shown["cart"]) & {"subtotal", "shipping", "total"}), [])
        problems.same(where, "amounts of the cart before", _amounts(start["cart"]), _amounts(cart(_held(start))))
        problems.same(where, "orders before", len(start["orders"]), len(previous["orders"]))
        problems.same(where, "address before", start["address"], previous["address"])
        problems.same(where, "started after the message", start["time"] >= chat[at]["createdAt"], True)
        first = min((m["createdAt"] for m in posted.values() if m["createdAt"]), default=start["time"])
        problems.same(where, "started before the reply", start["time"] <= first, True)
    for stop in rows.get("turn_end", []):
        problems.same(where, "state after", differences(after, stop), [])
        problems.same(where, "failure", stop["failure"], None)


def not_covered(record: list[dict], sent: list[dict], log: list[dict]) -> list[str]:
    """The cases that the stub plays on purpose, and that did not happen."""
    checks = [r for r in record if r["event"] == "check"]
    tools = [r for r in record if r["event"] == "tool"]
    alone = [r.get("alone") for r in record if r["event"] == "reply"]
    cases = {
        "a reply after which the end of the agent's words was cut off": any(c["cutEnd"] for c in checks),
        "words that were left out": any(c["leftOut"] for c in checks),
        "a message without a declaration": any(c["about"] is None for c in checks),
        "a question that the agent had the shop ask": any(c["ask"] for c in checks),
        **{f"a reply of the shop alone, because: {why}": why in alone for why in ("acted", "declared", "looked")},
        "a fault": any(c["faults"] for c in checks),
        "a rewrite": any(c["rewrite"] for c in checks),
        "a copied label": any(c["copiedLabels"] for c in checks),
        "a held call": any(t["status"] == "held" for t in tools),
        f"a tool result over {LONG:,} characters": any(len(str(t["result"])) > LONG for t in tools),
        "a stand-in": any(r["standIn"] for r in record if r["event"] == "request"),
        "a replaced question": any(c["replacedQuestion"] for c in checks),
        "another name of the provider for the model": any(s["status"] == 200 and s["reported"] != s["model"] for s in sent),
        "a call of the query generator": any(s["line"] == "query generator" for s in sent),
        "an order that was due and did not come": any(
            r["event"] == "message" and r["after"] and "expected" in r
            and len(r["expected"]["orders"]) > len(r["after"]["orders"]) for r in log),
        "an order one line early": any(r["event"] == "message" and r.get("addressOrder") for r in log),
    }
    return [case for case, happened in cases.items() if not happened]


# --- the programs ------------------------------------------------------------------------------

def environment(folder: Path | str, *, graph_port: int, stub_port: int, shop_port: int, name: str,
                base: dict | None = None) -> dict[str, str]:
    """All that the programs get to know. Nothing else of this shell is passed on."""
    base = os.environ if base is None else base
    return {
        **{k: base[k] for k in ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR") if k in base},
        "PYTHONDONTWRITEBYTECODE": "1",
        "FALKORDB_HOST": "127.0.0.1", "FALKORDB_PORT": str(graph_port), "EMBEDDING_DIM": "8",
        "FALKORCHAT_EMBEDDING_DIM": "8", "FALKORCHAT_WS_ID": name, "FALKORCHAT_REFERENCE_GRAPH": f"reference-{name}",
        "FALKORCHAT_USER_ID": "u1", "FALKORCHAT_AGENT_ID": "assistant", "FALKORCHAT_AGENT_NAME": "Assistant",
        "FALKORCHAT_ENABLE_AGENT": "1", "FALKORCHAT_WORKFLOW_ENABLED": "1",
        "FALKORCHAT_TRIGGER_DEF_KEY": "salesperson", "FALKORCHAT_TRIGGER_DEF_VERSION": "v10",
        "FALKORCHAT_TRIGGER_RESPONDER_FALLTHROUGH": "0", "FALKORCHAT_STOREFRONT_ENABLED": "1",
        "FALKORCHAT_STOREFRONT_DIR": f"{folder}/page", "FALKORCHAT_STOREFRONT_PRESENTER_KEY": PRESENTER,
        "FALKORCHAT_OPENCODE_CONFIG": f"{folder}/opencode.json", "FALKORCHAT_MODEL_CONFIG": f"{folder}/models.json",
        "FALKORCHAT_SPEND_DB": f"{folder}/spend.test.sqlite3", "FALKORCHAT_TURN_RECORD": f"{folder}/turns.jsonl",
    }


def check_free(port: int) -> None:
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError as error:
            raise SystemExit(f"port {port} is in use: {error}") from error


def _new_folder(out: Path) -> Path:
    if out.resolve().is_relative_to(REPO):
        raise SystemExit("--out must be outside the repository: it holds chat texts")
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    for n in range(1, 10_000):
        try:
            (out / f"run-{n}").mkdir(mode=0o700)
        except FileExistsError:
            continue
        return (out / f"run-{n}").resolve()
    raise SystemExit(f"{out} is full")


def _write_settings(folder: Path, stub_port: int) -> None:
    (folder / "page").mkdir()
    (folder / "page" / "index.html").write_text("<!doctype html><title>dry run</title>")
    (folder / "opencode.json").write_text(json.dumps({"provider": {"stub": {"options": {
        "baseURL": f"http://127.0.0.1:{stub_port}/v1"}}}}))
    (folder / "models.json").write_text(json.dumps({
        "defaults": {kind: MODEL for kind in ("agent", "step", "guard", "extraction", "embedding")},
        "models": {MODEL: {"price": PRICE, "dim": 8}}}))


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def _until_up(process: subprocess.Popen, url: str, what: str) -> None:
    until = time.monotonic() + 300
    while True:
        try:
            with urllib.request.urlopen(url, timeout=30):
                return
        except OSError:
            if process.poll() is not None or time.monotonic() > until:
                raise RuntimeError(f"{what} did not start: see steps.log") from None
        time.sleep(0.5)


def play(folder: Path, a: argparse.Namespace) -> dict:
    env = environment(folder, graph_port=a.graph_port, stub_port=a.port, shop_port=a.port + 1, name=a.name)
    _write_settings(folder, a.port)
    server_python = str(CHAT / "server/.venv/bin/python")
    shop_url, steps, started, stops = f"http://127.0.0.1:{a.port + 1}", open(folder / "steps.log", "ab"), [], 0

    def run(*command, check=True) -> int:
        steps.write(f"\n$ {' '.join(map(str, command))}\n".encode())
        steps.flush()
        code = subprocess.run([str(c) for c in command], env=env, cwd=folder, stdin=subprocess.DEVNULL, stdout=steps,
                              stderr=subprocess.STDOUT).returncode
        if check and code:
            raise RuntimeError(f"{Path(str(command[0])).name} ended with {code}: see steps.log")
        return code

    def start(*command) -> subprocess.Popen:
        started.append(subprocess.Popen([str(c) for c in command], env=env, cwd=folder, stdin=subprocess.DEVNULL,
                                        stdout=steps, stderr=subprocess.STDOUT))
        return started[-1]

    try:
        stub = start(sys.executable, HERE / "stub_llm_server.py", "--port", a.port, "--delay-ms", 0,
                     "--agent", "dry-run", "--log", folder / "sent.jsonl")
        _until_up(stub, f"http://127.0.0.1:{a.port}/v1/models", "the stub model")
        for script in ("create_workspace.sh", "seed_demo.sh", "seed_catalog.sh", "seed_salesperson.sh"):
            run(CHAT / "scripts" / script, a.name)
        run(CHAT / "scripts/verify_salesperson.sh", a.name)     # an older v10 of an earlier start is not replaced
        run(CHAT / "scripts/set_shop_model.sh", MODEL)
        shop = start(server_python, "-m", "uvicorn", "falkorchat.app:app", "--host", "127.0.0.1", "--port", a.port + 1)
        _until_up(shop, shop_url + "/shop/api/catalog?language=en", "the shop")
        runner = [sys.executable, HERE / "agent_run.py", "--out", folder / "log", "--base-url", shop_url,
                  "--expect-model", MODEL, "--budget", BUDGET, "--dry-run"]
        for command in (["measure"], ["trials", HERE / "shop_alone_trial.json"]):
            code = run(*runner, *command, check=False)
            while code == paid_run.EXIT_CODES["step"]:
                stops += 1
                code = run(*runner, "--resume", *command, check=False)
            if code:
                raise RuntimeError(f"agent_run.py ended with {code}: see steps.log")
        request, chats = http_request(shop_url), {}
        for row in _rows(folder / "log/runner.jsonl"):
            if row["event"] == "joined":
                status, chat = request("GET", "/messages?since=0&limit=200", f"{row['visitor']}.{row['token']}", None)
                if status != 200:
                    raise RuntimeError(f"the chat of {row['conversation']} cannot be read ({status})")
                chats[row["conversation"]] = chat
        return {"chats": chats, "stops": stops}
    finally:
        for process in reversed(started):
            process.terminate()
        for process in started:
            try:
                process.wait(30)
            except subprocess.TimeoutExpired:
                process.kill()
        steps.close()


def judge(folder: Path, chats: dict, stops: int) -> dict:
    record, sent, log = (_rows(folder / name) for name in ("turns.jsonl", "sent.jsonl", "log/run_log.jsonl"))
    price = paid_run.price_of(MODEL, folder / "models.json")
    problems = compare(record, sent, log, chats, model=MODEL, cost=price.cost, cart=Scripts.load().cart)
    problems += [f"planned, but it did not happen: {case}" for case in not_covered(record, sent, log)]
    if not stops:
        problems.append("planned, but it did not happen: a stop at a US$5 step")
    counted = paid_run.SpendBook(folder / "spend.test.sqlite3", dry_run=True).read()
    right = sum(price.cost(s["inputTokens"], s["outputTokens"]) for s in sent if s["status"] == 200)
    if counted.total != right:
        problems.append(f"the spending record has {counted.total}, the calls cost {right}")
    return {"passed": not problems, "problems": problems, "conversations": len(chats),
            "turns": sum(r["event"] == "turn_end" for r in record), "modelCalls": len(sent),
            "spentNanos": counted.total, "stopsAtAStep": stops}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--judge", metavar="RUN", help="only compare the files of an earlier run again, e.g. run-3")
    ap.add_argument("--graph-port", type=int, default=6397, help="of the test database on this machine")
    ap.add_argument("--port", type=int, default=8500, help="of the stub model; the shop gets the next one")
    ap.add_argument("--name", default="dry-run-u6c", help="of the workspace")
    a = ap.parse_args(argv)
    if a.judge:
        folder = (a.out / a.judge).resolve()
        old = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        return _finish(folder, judge(folder, json.loads((folder / "chats.json").read_text(encoding="utf-8")),
                                     old.get("stopsAtAStep", 0)))
    if a.graph_port == 6379 or a.name == "demo":
        raise SystemExit("6379 is the main database and demo the owner's shop: the dry run seeds its own graphs and "
                         "needs a test database")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", a.name):
        raise SystemExit("--name: small letters, digits and hyphens only")
    os.umask(0o077)                 # chats, for this program and those it starts
    check_free(a.port)
    check_free(a.port + 1)
    folder = _new_folder(a.out)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))     # so that the programs are stopped too
    try:
        played = play(folder, a)
        (folder / "chats.json").write_text(json.dumps(played["chats"], ensure_ascii=False), encoding="utf-8")
        result = judge(folder, played["chats"], played["stops"])
    except Exception as error:  # noqa: BLE001 — the result file always says how it ended
        result = {"passed": False, "problems": [f"{type(error).__name__}: {error}"]}
    return _finish(folder, result)


def _finish(folder: Path, result: dict) -> int:
    (folder / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({**result, "problems": result["problems"][:20]}, indent=2, ensure_ascii=False))
    print(f"{'passed' if result['passed'] else 'NOT passed'}: {folder / 'result.json'}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
