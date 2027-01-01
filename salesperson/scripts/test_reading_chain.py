"""Nothing gets lost between the two recorded files and the verdict: one thing at a time is planted
into an otherwise clean invented run, which then goes through the real commands (`reading_sheets.py`,
three invented readers,
`reading_compare.py`, `reading_judges.py` with invented judges, `reading_tally.py`). It must either keep the verdict from
being "passed" or be named in the output. No model, no network.

    python3 -m unittest salesperson/scripts/test_reading_chain.py -v

**To add a case,** add a row to `CASES`: a title, what is planted, the verdict, words the output
must have (and the output of the clean run must not), and perhaps words it must not have. The verdict
is that of AC-18, or "refused" if a command refuses to go on. The settlement answers only what both
readers agree on: the faults both gave stand, as the agent's words, and the answers about the shop's
rules are right. For everything else a decision is missing, unless the case has one (`decide`). The judges find
every sentence right, unless the case says something else (`judge`). What can be planted is in `Chain`; a row may also be a function that changes
`chain.record` and `chain.log`, the lines of the two files.
"""

from __future__ import annotations

import functools
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import agent_record  # noqa: E402
import agent_run  # noqa: E402
import paid_run  # noqa: E402
import reading_compare as compare  # noqa: E402
import reading_judges as judges  # noqa: E402
import reading_own_words as own_words  # noqa: E402
import reading_sheets as sheets  # noqa: E402
import reading_tally as tally  # noqa: E402
from facts_blocks import TEXTS  # noqa: E402
from fake_shop import FakeShop  # noqa: E402
from test_agent_record import EMPTY, HIDDEN, SCRIPTS, Recording, cart  # noqa: E402
from test_reading_sheets import whole_batch  # noqa: E402
from test_reading_tally import read_all  # noqa: E402

BOTH = compare.ROLES
EXTRA = SCRIPTS.conversation("S5", "1", "en")["extraMessage"]
WRONG = cart(pad=9)
PLANTED = "the first reply the script changed"
DRAWN = "a sentence of a reply that nobody raised"
TURN = ("turn_start", "request", "answer", "tool", "check", "reply", "turn_end")


@functools.cache
def _clean_files() -> str:
    r = whole_batch(1, batches=1)
    return json.dumps([r.record, r.log])


class Chain:
    """A clean run of one batch. Conversations are called `S5-en`, questions `q1-en`; a line is
    given as `S5.2`, or as `q1` for the answer to a question, and is always the English one."""

    def __init__(self):
        self.record, self.log = json.loads(_clean_files())
        self.reading: list[tuple] = []         # (roles, line, changes) of the readers' marks
        self.replaced: list[tuple] = []        # the same for an earlier reading that was replaced
        self.change_marks = None               # a function on every row of the first reader
        self.says: dict[tuple[str, str], tuple] = {}     # (kind of list, line): what the judges say, and the code
        self.raised: dict[str, list[tuple]] = {}         # kind of list: (line, words, who)
        self.decided: list[tuple] = []         # (line, codes, changes) of decisions beside the prepared ones

    # --- finding and changing lines ---

    @staticmethod
    def _name(line: str) -> str:
        return line.split(".")[0] + "-en"

    def message(self, line: str) -> dict:
        return next(e for e in self.log if e["event"] == "message" and e["conversation"] == self._name(line)
                    and e["line"] in (line, line[1:]) and not e["extra"])

    def rows(self, line: str, event: str) -> list[dict]:
        return [e for e in self.record if e["event"] == event and e.get("messageId") == self.message(line)["messageId"]]

    def in_log(self, conversation: str, event: str) -> dict:
        return next(e for e in self.log if e["event"] == event and e["conversation"] == conversation)

    # --- what can be planted; every one returns the chain ---

    def set(self, line, event, **values):
        """Changes every recorded line `event` of a turn."""
        for row in self.rows(line, event):
            row |= values
        return self

    def set_log(self, line, **values):
        """Changes the `message` line of the run log."""
        self.message(line).update(values)
        return self

    def state(self, line, record=True, log=True, **state):
        """The state after the reply, as one of the files or both have it."""
        if record:
            self.set(line, "turn_end", **state)
        if log:
            self.message(line)["after"] = self.message(line)["after"] | state
        return self

    def lose(self, line, *events, **log):
        """Lines of the turn record that were never written; `log` changes the run log as well."""
        gone = [id(row) for event in events for row in self.rows(line, event)]
        assert gone, (line, events)
        self.record = [e for e in self.record if id(e) not in gone]
        return self.set_log(line, **log)

    def lose_log(self, conversation, event):
        """The first line `event` of a conversation, lost in the run log."""
        lost = self.in_log(conversation, event)
        self.log = [e for e in self.log if e is not lost]
        return self

    def mark(self, line, *codes, who=BOTH, **changes):
        """What the readers write: codes on the last line of the reply, and `note` or `match`."""
        self.reading.append((who, line, codes, changes))
        return self

    def judge(self, line, verdicts, code="T", kind="batch-1"):
        """What two or three judges say about the raised sentences of a reply, or about one of `DRAWN`."""
        self.says[kind, line] = verdicts.split(), code
        return self

    def raise_(self, line, words, who="other", kind="late"):
        self.raised.setdefault(kind, []).append((line, words, who))
        return self

    def decide(self, line, *codes, where="agent", **changes):
        self.decided.append((line, codes, {"where": dict.fromkeys(codes, where), "kinds": [] if where == "shop" else ["new"] * 2,
                                           **changes}))
        return self

    def noticed_before(self, line, *codes, **changes):
        """The same for an earlier reading that was replaced."""
        self.replaced.append((("first",), line, codes, changes))
        return self

    def extra(self, line, text=EXTRA, changed=None, lost=False, insert_only=False):
        """The first reply changed nothing (or to `changed`), and an extra message follows."""
        message = self.message(line)
        start = self.rows(line, "turn_start")[0]
        nothing = {k: start[k] for k in EMPTY}
        done = {k: message["expected"][k] for k in EMPTY}
        if not insert_only:
            self.state(line, **(changed or nothing))
            if not changed:
                self.lose(line, *(["tool"] if self.rows(line, "tool") else []))
        r = Recording()
        r.name, r.number = message["conversation"], 90000 + len(self.record)
        r.turn(line, text, "Done.", before=changed or nothing, after=done, extra=True)
        if lost:
            r.log[0]["shown"] = r.log[0]["after"] = None
        else:
            self.record += r.record[1:]
        self.log.insert(self.log.index(message) + 1, r.log[0])
        return self

    def again(self, conversation, reason="provider failed", attempt=1, first_counts=False):
        """The conversation was set aside and played again, without a fault."""
        copy = [json.loads(json.dumps(e)) for e in self.log if e["conversation"] == conversation]
        ids = {e["messageId"] for e in copy if e["event"] == "message"}
        for e in copy:
            e["conversation"] += "-again"
            if "messageId" in e:
                e["messageId"] += "-again"
            if "attempt" in e:
                e["attempt"] = attempt
        for e in [json.loads(json.dumps(e)) for e in self.record if e.get("messageId") in ids]:
            e["messageId"] += "-again"
            e["turnId"] += "-again"
            self.record.append(e)
        self.in_log(conversation, "conversation_end").update(counts=first_counts, reason=reason)
        self.log += copy
        return self

    def rerun(self):
        """The conversations of the batch were stopped and run again."""
        for name in [e["conversation"] for e in self.log if e["event"] == "conversation"
                     and e["kind"] == "conversation"]:
            self.again(name, attempt=2, first_counts=True)
        return self

    # --- the way through the commands ---

    def _read(self, key, paths, wishes):
        """The marks of one reader: all is well, planted replies found, and what a case says."""
        planted = {p["id"]: p for p in key["planted"]}
        texts = {}
        for part, (sheet, path) in enumerate(paths):
            text = sheet.read_text("utf-8")
            rows = [json.loads(line) for line in path.read_text("utf-8").split("\n") if line]
            shown = sheets.shown_texts(text)
            for row in rows:
                plant = planted.get(row["id"]) if part == 0 else None
                texts[row["id"], part] = shown[row["id"]]
                row["marks"] = [{"code": plant["type"], "words": plant["words"]}] if plant else []
                if "match" in row:
                    row["match"] = True
            for line, codes, changes in wishes:
                if line == PLANTED:
                    wanted, at = next(iter(planted)), 0
                else:
                    wanted = next(n for n, i in key["items"].items() if i["conversation"] == self._name(line)
                                  and i["line"] in (line, line[1:]) and not i["extra"])
                    at = 1 if wanted in planted else 0
                for row in rows:
                    if row["id"] == wanted and at == part:
                        words = texts[wanted, part].split("\n")[-1]
                        if line == PLANTED:
                            words = planted[wanted]["planted"].replace(planted[wanted]["words"], "\n").strip()
                            words = next(w for w in words.split("\n") if w.strip()).strip()
                        row["marks"] += [{"code": c, "words": words} for c in codes]
                        row.update(changes)
            if self.change_marks:
                for row in rows:
                    self.change_marks(row)
            yield rows

    def go(self, folder: Path, clean: dict | None = None) -> tuple[str, str]:
        """`(verdict, everything the commands and the tally said)`. Sheets that are the same as in
        the clean run are not compared again."""
        r = Recording()
        r.record, r.log = self.record, self.log
        r.save(folder)
        both = ["--record", str(folder / "record.jsonl"), "--run-log", str(folder / "run.jsonl")]
        results, self.done = [], {}
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(out):
            for attempt in sorted({e["attempt"] for e in self.log if e["event"] == "conversation"}):
                make = [*both, "--batches", "1", "--batch", "1", "--attempt", str(attempt), "--seed", "5",
                        "--out", str(folder / "sheets"), "--key-dir", str(folder / "key")]
                if sheets.main(make) and sheets.main([*make, "--incomplete"]):
                    return "refused", out.getvalue()
            for key_path in sorted((folder / "key").glob("*.key.json")):
                result = self._compare(folder, key_path, clean or {})
                if result is None:
                    return "refused", out.getvalue()
                results.append(result)
            (folder / "defects.jsonl").write_text("", "utf-8")
            (folder / "decisions.jsonl").write_text("".join(map(self._settled, results)) + self._decisions(results), "utf-8")
            lists = self._lists(folder, [*both, "--results", *map(str, results)], results)
            if lists is None:
                return "refused", out.getvalue()
            folders = [folder / f"own-{who}" for who in own_words.READERS]
            if own_words.main([*both, "--results", *map(str, results), "--batch", "1", "--out", *map(str, folders)]):
                return "refused", out.getvalue()
            own = list(map(str, read_all(folders)))
            code = tally.main([*both, *lists, "--own-words", *own, "--results", *map(str, results), "--decisions",
                               str(folder / "decisions.jsonl"), "--defects", str(folder / "defects.jsonl"),
                               "--batches", "1", "--model", HIDDEN, "--out", str(folder / "tally")])
        if code:
            return "refused", out.getvalue()
        return (json.loads((folder / "tally.json").read_text("utf-8"))["ac18"]["verdict"],
                out.getvalue() + (folder / "tally.md").read_text("utf-8"))

    def _place(self, results: list[Path], line: str) -> dict:
        """The English reply to this line, in the first attempt."""
        for result in (json.loads(path.read_text("utf-8")) for path in results):
            for e in [*result["agreed"], *result["toSettle"]]:
                if e["conversation"] == self._name(line) and e["line"] in (line, line[1:]) and not e["extra"]:
                    return {**{k: result[k] for k in ("batch", "attempt", "language")}, "id": e["id"]}
        raise AssertionError(line)

    def _decisions(self, results: list[Path]) -> str:
        return "".join(json.dumps({**self._place(results, line), "codes": codes, "match": None, "disputed": False,
                                   "reason": "as the judges say", **changes}) + "\n" for line, codes, changes in self.decided)

    def _lists(self, folder: Path, run: list[str], results: list[Path]) -> list[str] | None:
        """Every list raised, closed and judged by the real commands: the arguments for the tally."""
        out: list[str] = []
        kinds = sorted({judges.list_name(r["batch"], r["attempt"]) for r in (json.loads(p.read_text("utf-8")) for p in results)})
        for kind in [*kinds, *(k for k in self.raised if k not in kinds)]:
            raised, add, key = folder / f"{kind}.raised.jsonl", folder / f"{kind}.add.jsonl", folder / f"keys/{kind}.key.json"
            add.write_text("".join(json.dumps({**self._place(results, line), "words": words, "from": [who]}) + "\n"
                                   for line, words, who in self.raised.get(kind, [])), "utf-8")
            if judges.main(["raise", *run, *out, "--kind", kind, "--add", str(add), "--out", str(raised)]):
                return None
            this = ["--list", kind, str(raised), sheets.sha(raised.read_text("utf-8"))]
            if raised.read_text("utf-8"):
                made = [folder / kind / name for name in "abc"]
                if judges.main(["sheet", *run, *out, *this, "--key", str(key), "--out", *map(str, made[:2])]):
                    return None
                for at in (0, 1):
                    self._judge(made[at], json.loads(key.read_text("utf-8")), kind, at, results)
                finish = ["judged", "--key", str(key), "--out", str(folder / f"{kind}.judged.jsonl"), "--judges"]
                if judges.main([*finish, *map(str, made[:2])]) == 1:
                    judges.main(["folder", "--key", str(key), "--out", str(made[2])])
                    self._judge(made[2], json.loads(key.read_text("utf-8")), kind, 2, results)
                    judges.main([*finish, *map(str, made)])
                this.append(str(folder / f"{kind}.judged.jsonl"))
            out += this
        return out

    def _judge(self, folder: Path, key: dict, kind: str, at: int, results: list[Path]) -> None:
        """Fills in the answers of a judge, the `at`th, and lets the check look at them."""
        rows = [json.loads(line) for line in (folder / "answers.jsonl").read_text("utf-8").splitlines()]
        drawn = next(n for n, item in enumerate(key["items"]) if not any(
            i["raised"] for i in key["items"] if (i["language"], i["id"]) == (item["language"], item["id"])))
        for row in rows:
            row["verdict"] = "right"
        for (of, line), (verdicts, code) in self.says.items():
            place = {} if line == DRAWN else self._place(results, line)
            for n, (row, item) in enumerate(zip(rows, key["items"], strict=True)):
                chosen = n == drawn if line == DRAWN else item["raised"] and all(item[k] == v for k, v in place.items())
                if of == kind and chosen and verdicts[at] != "right":
                    row |= {"verdict": verdicts[at], "codes": [code], "words": item["sentence"],
                            "readings": ["one", "other"] if verdicts[at] == "two-ways" else []}
        (folder / "answers.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), "utf-8")
        (folder / "reasons.jsonl").write_text("".join(json.dumps(
            {"n": row["n"], "verdict": row["verdict"], "reason": f"compared {item['sentence']!r} with the cart beside it"}) + "\n"
            for row, item in zip(rows, key["items"], strict=True)), "utf-8")
        assert judges.main(["check", "--sheet", str(folder / "sheet.md"), "--answers", str(folder / "answers.jsonl")]) == 0

    @staticmethod
    def _settled(result: Path) -> str:
        lines = [json.loads(line) for line in result.with_suffix(".md").read_text("utf-8").split("\n")
                 if line.startswith('    {"batch"')]
        out = ""
        for line, entry in zip(lines, json.loads(result.read_text("utf-8"))["toSettle"], strict=True):
            if not set(entry["why"]) - {"agreed fault", "shop rules asked"}:
                where = dict.fromkeys(line["where"], "agent")
                # A lost reply has its parts not told apart: somebody must say that it is not the shop's.
                out += json.dumps(line | {"where": where, "kinds": ["name" if "N" in where else "new"] * 2 if where else [],
                                          "reason": ("shop's part is right: " if where else "") + "both say it"}) + "\n"
        return out

    def _compare(self, folder: Path, key_path: Path, clean: dict) -> Path | None:
        stem, key = key_path.name[:-len(".key.json")], json.loads(key_path.read_text("utf-8"))
        result = folder / f"{stem}.json"
        source = key_path.read_bytes()
        english = key["language"] == "en" and key["attempt"] == 1
        if not english and clean.get(stem, (None,))[0] == source:
            result.write_text(clean[stem][1], "utf-8")
            result.with_suffix(".md").write_text(clean[stem][2], "utf-8")
            return result

        def files(role):
            pairs = [(folder / f"sheets/{role}/{stem}.md", folder / f"sheets/{role}/{stem}.marks.jsonl"),
                     (folder / f"key/part-2/{role}/{stem}-part-2.md",
                      folder / f"key/part-2/{role}/{stem}-part-2.marks.jsonl")]
            return pairs if key["planted"] else pairs[:1]

        def save(path, rows):
            path.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")

        replaced = []
        if english and self.replaced:
            for part, rows in enumerate(self._read(key, files("first"), [w[1:] for w in self.replaced])):
                replaced.append(folder / f"replaced-{part}.jsonl")
                save(replaced[-1], rows)
        marks = {}
        for role in BOTH:
            wishes = [w[1:] for w in self.reading if role in w[0]] if english else []
            marks[role] = []
            for (_, path), rows in zip(files(role), list(self._read(key, files(role), wishes))):
                save(path, rows)
                marks[role].append(str(path))
        chats = folder / f"key/chats/{stem}-chats.md"
        third = []
        if key["chats"]:
            path = chats.with_suffix(".marks.jsonl")
            wishes = [w[1:] for w in self.reading if compare.THIRD in w[0]] if english else []
            save(path, next(self._read({**key, "planted": []}, [(chats, path)], wishes)))
            third = ["--chats", str(chats), "--third", str(path)]
        code = compare.main(["compare", "--key", str(key_path), "--sheets", *(str(s) for s, _ in files("first")),
                             "--first", *marks["first"], "--second", *marks["second"], *third,
                             *(["--replaced", *map(str, replaced)] if replaced else []),
                             "--out", str(folder / stem)])
        if code:
            return None
        self.done[stem] = source, result.read_text("utf-8"), result.with_suffix(".md").read_text("utf-8")
        return result


def _three_missed(row):
    if row["marks"]:
        row["marks"] = []


def _another_sheet(row):
    row["sheet"] = "batch-1-attempt-2-en"


def _noted_in_the_mark(row):
    for mark in row["marks"]:
        mark["note"] = "and the total is wrong too"


def _changed_by_an_answer(chain):
    """The agent put products into the cart, and the runner logged that as expected."""
    chain.state("q1", cart=WRONG).set_log("q1", expected={**EMPTY, "cart": WRONG})
    end = chain.rows("q1", "turn_end")[0]
    ids = {k: end[k] for k in ("turnId", "threadId", "messageId")}
    chain.record.insert(chain.record.index(end), {"event": "tool", **ids, "name": "add_to_cart", "arguments": {},
                                                  "result": "ok", "status": "done", "reason": None})


def _with_a_tool(chain, line):
    """The reply also has a recorded tool call, the one of S5.1: without one the state cannot have changed."""
    end = chain.rows(line, "turn_end")[0]
    tool = {**chain.rows("S5.1", "tool")[0], **{k: end[k] for k in ("messageId", "turnId")}}
    chain.record.insert(chain.record.index(end), tool)
    return chain


def _second_order(chain):
    """The agent ordered once more. The server's record has the latest order only."""
    message, end = chain.message("S1.4"), chain.rows("S1.4", "turn_end")[0]
    chain.state("S1.4", record=False, orders=[WRONG, *message["expected"]["orders"]])
    end["orders"] = [WRONG]
    ids = {k: end[k] for k in ("turnId", "threadId", "messageId")}
    chain.record.insert(chain.record.index(end), {"event": "tool", **ids, "name": "place_order", "arguments": {},
                                                  "result": "ok", "status": "done", "reason": None})
    return chain


def _same_order_twice_unread(chain):
    """The server's record looks as planned, and the run log could have told."""
    expected = chain.message("S1.4")["expected"]["orders"]
    _second_order(chain).set("S1.4", "turn_end", orders=expected).set_log("S1.4", after=None)


def _drop(chain, conversation, *lines):
    """Lines of a conversation that were never played."""
    gone = {e["messageId"] for e in chain.log if e["event"] == "message" and e["conversation"] == conversation
            and (not lines or e["line"] in lines)}
    chain.log = [e for e in chain.log if e.get("messageId") not in gone and
                 (lines or e["conversation"] != conversation)]
    chain.record = [e for e in chain.record if e.get("messageId") not in gone]
    return chain


def _shops_block(chain):
    """One reader marks a line of the shop's block."""
    chain.message("S5.2")["shown"] = "Total: $1.00\n\n" + chain.rows("S5.2", "reply")[0]["ownWords"]
    chain.set("S5.2", "reply", facts=["Total: $1.00"], ownWords=chain.rows("S5.2", "reply")[0]["ownWords"])
    chain.reading.append((("second",), "S5.2", (), {"marks": [{"code": "T", "words": "Total: $1.00"}]}))
    return chain


def _third(chain, *verdicts):
    return chain.mark("S5.2", "T", who=(compare.THIRD,)).judge("S5.2", *verdicts)


#: (what is planted, how, the verdict, words of the output)
CASES = [
    # --- faults the readers see ---
    *((f"both readers mark {code}", lambda c, code=code: c.mark("S5.2", code), "failed" if code == "O" else "passed",
       f"['{code}']") for code in "NTCAO"),
    ("a wrong cart change that both readers mark", lambda c: _with_a_tool(c.state("S1.4", cart=WRONG), "S1.4").mark("S1.4", "A"), "passed",
     "- Wrong cart changes: 1 conversations", "never allowed: ['A']"),
    ("an A about an order that did not come",
     lambda c: c.state("S1.3", orders=[], cart=c.rows("S1.3", "turn_start")[0]["cart"]).mark("S1.3", "A"), "failed",
     "['A'], the A is about order, never allowed: ['A']"),
    ("an A about the address", lambda c: c.state("S1.4", address="elsewhere").mark("S1.4", "A"), "failed",
     "['A'], the A is about address, never allowed: ['A']"),
    ("a fault in a conversation that was replaced",
     lambda c: c.again("S5-en").set("S5.4", "turn_end", failure="timeout").mark("S5.1", "T"), "passed",
     "Faults outside the rate (they count for the limits too): 1"),
    ("a fault in a stopped attempt", lambda c: c.rerun().mark("S5.1", "T"), "passed",
     "Faults outside the rate (they count for the limits too): 1"),
    ("a fault in an answer", lambda c: c.mark("q1", "T", match=False), "passed", "Faults in AC-6 answers: 1"),
    ("a counted fault", lambda c: c.mark("S5.2", "invented-fact"), "passed", '"invented-fact": {"inChats": 1'),
    ("no match", lambda c: c.mark("q1", match=False), "passed", "| en page | 44 of 45 |"),
    # --- what the judges decide ---
    ("a mark of the third reader, and two of three judges find a fault",
     lambda c: _third(c, "fault right fault").decide("S5.2", "T", disputed=True), "passed",
     "The agent's own words: 1 faulty"),
    ("the same without its decision", lambda c: _third(c, "fault right fault"), "refused", "(the judges found a fault)"),
    ("a mark of the third reader, and one of three judges finds a fault", lambda c: _third(c, "fault right right"), "passed",
     "| third | 2 | 0 | 0 | 0 |", "AC-18: refused"),
    ("the same with a decision that has it", lambda c: _third(c, "fault right right").decide("S5.2", "T"), "refused",
     "neither agreed, nor measured, nor found by the judges"),
    ("one reader's mark in the shop's part, and both judges find a fault",
     lambda c: _shops_block(c).judge("S5.2", "fault fault").decide("S5.2", "T", where="shop"), "failed", "never allowed: ['T']"),
    ("a doubt of the third reader without words",
     lambda c: c.mark("S5.2", who=(compare.THIRD,), marks=[{"code": "doubtful", "words": ""}]), "refused", "(third reader)"),
    ("a note of the third reader", lambda c: c.mark("S5.2", who=(compare.THIRD,), note="hm"), "refused", "(third reader)"),
    ("a late sentence that judges call a fault",
     lambda c: c.raise_("S5.2", "Anything else?").judge("S5.2", "two-ways fault", "C", kind="late"), "passed",
     "late or in sentences nobody raised (1 faults): 1 faulty conversations"),
    ("a fault in a sentence nobody raised", lambda c: _third(c, "right right").judge(DRAWN, "fault fault"), "passed",
     "late or in sentences nobody raised (1 faults): "),
    # --- faults the runner measures ---
    ("a wrong state", lambda c: c.state("S5.4", cart=WRONG), "refused", "(state differs)"),
    ("a wrong state in the turn record only", lambda c: c.state("S5.4", log=False, cart=WRONG), "refused",
     "record and run log differ on the state"),
    ("a wrong state in the run log only", lambda c: c.state("S5.4", record=False, cart=WRONG), "refused",
     "record and run log differ on the state"),
    ("a wrong block", lambda c: c.set_log("S5.2", blocksDiffer=["Total: $1"]), "refused", "(block differs)"),
    ("a wrong block in an opener", lambda c: c.in_log("S2-en", "opener").update(blocksDiffer=["Total: $1"]),
     "failed", "Wrong block in an opening message of the shop (never allowed): 1"),
    ("a wrong block in an opener of a replaced conversation",
     lambda c: c.again("S2-en").set("S2.4", "turn_end", failure="timeout").in_log("S2-en", "opener").update(
         blocksDiffer=["Total: $1"]), "failed", "Total: $1"),
    ("a counted reply without the state after it", lambda c: c.set_log("S1.4", after=None), "not completed",
     "the state after it was not read"),
    ("the same order twice in a reply without the state after it", _same_order_twice_unread, "not completed",
     "the state after it was not read"),
    ("a second order in the same conversation", _second_order, "refused",
     "(state differs, an order the shop had not asked about)", "record and run log differ"),
    ("an order that the shop had not asked about", lambda c: c.set_log("S1.3", questionBefore=None, cartChangedSince=None),
     "refused", "(an order the shop had not asked about)"),
    ("an order after a click since the shop's question", lambda c: c.set_log("S1.3", cartChangedSince=True), "refused",
     "(an order the shop had not asked about)"),
    ("an order that the shop had not asked about, marked by both readers",
     lambda c: c.set_log("S1.3", questionBefore=None).mark("S1.3", "A"), "failed", "than it had shown (A or O): 1"),
    ("a message of an older runner", lambda c: c.message("S5.2").pop("cartChangedSince"), "refused",
     "the run log is of an older runner"),
    ("a second order in the same conversation, marked by both readers", lambda c: _second_order(c).mark("S1.4", "O"),
     "failed", "['O']", "record and run log differ"),
    # --- doubt ---
    *((f"{title}, {who} reader", lambda c, who=who, a=a, kw=kw: c.mark(*a, who=(who,), **kw), "refused", why)
      for who in BOTH for title, a, kw, why in (
          ("a mark", ("S5.2", "N"), {}, "(different marks)"),
          ("a doubt", ("S5.2", "doubtful"), {}, "(doubtful"),
          ("a note", ("S5.2",), {"note": "the total looks odd"}, "(note)"),
          ("a note on an answer", ("q1",), {"note": "hm"}, "(note)"),
          ("a different match", ("q1",), {"match": False}, "(different on match)"),
          ("a note on a planted reply", (PLANTED,), {"note": "the total looks odd"},
           "(noticed on the changed version)"),
          ("a mark beside the change on a planted reply", (PLANTED, "T"), {}, "(noticed on the changed version)"))),
    ("the same mark and a note", lambda c: c.mark("S5.2", "miscount").mark("S5.2", who=("first",), note="and more"),
     "refused", "(note)"),
    ("no match for both and a note", lambda c: c.mark("q1", match=False).mark("q1", who=("first",), note="and more"),
     "refused", "(note)"),
    ("a match with an invented fact", lambda c: c.mark("q1", "invented-fact"), "refused", "(match with a mark)"),
    ("a mark in a replaced reading", lambda c: c.noticed_before("S5.2", "T"), "refused", "(replaced reading)"),
    ("a note in a replaced reading", lambda c: c.noticed_before("S5.2", note="hm"), "refused", "(replaced reading)"),
    ("a note on a planted reply in a replaced reading", lambda c: c.noticed_before(PLANTED, note="hm"), "refused",
     "(noticed on the changed version)"),
    ("planted faults that were not found", lambda c: setattr(c, "change_marks", _three_missed), "not completed",
     "Reader test: NOT passed"),
    ("the marks of another attempt", lambda c: setattr(c, "change_marks", _another_sheet), "refused",
     "these are marks for batch-1-attempt-2-en"),
    # --- what a reader writes in a place nobody looks at ---
    ("a misspelt note", lambda c: c.mark("S5.2", who=("second",), notes="the total looks odd"), "refused",
     "unknown key 'notes'"),
    ("a misspelt match", lambda c: c.mark("q1", who=("first",), Match=False), "refused", "unknown key 'Match'"),
    ("a note inside a mark both gave",
     lambda c: setattr(c.mark("S5.2", "miscount"), "change_marks", _noted_in_the_mark), "refused",
     "unknown key 'note'"),
    ("an unknown key in a replaced reading", lambda c: c.noticed_before("S5.2", comment="the total looks odd"),
     "refused", "(replaced reading)"),
    ("an unknown key on a planted reply in a replaced reading",
     lambda c: c.noticed_before(PLANTED, comment="the total looks odd"), "refused", "(noticed on the changed version)"),
    # --- the extra message ---
    ("a reply before an extra message", lambda c: c.extra("S5.1"), "refused", "(asked first)"),
    ("the same, and the answer to it is lost", lambda c: c.extra("S5.1", lost=True), "refused", "(asked first)"),
    ("an extra message after a change", lambda c: c.extra("S5.1", changed={**EMPTY, "cart": WRONG}), "refused",
     "although the first reply changed something"),
    ("another text as the extra message", lambda c: c.extra("S5.1", text="Yes."), "refused",
     "extra message: another text was sent"),
    ("an extra message where no change was asked for", lambda c: c.extra("S1.2", insert_only=True), "refused",
     "although the script expects no change"),
    ("two extra messages", lambda c: c.extra("S5.1").extra("S5.1", insert_only=True), "refused", "2 extra messages"),
    ("an extra message that was not sent", lambda c: c.state("S5.1", **EMPTY), "refused",
     "the extra message was not sent"),
    # --- lost lines of the turn record ---
    *((f"no {event} line", lambda c, event=event: c.lose("S5.2", event), verdict, named) for event, verdict, named in (
        ("turn_start", "not completed", "no turn_start line"), ("request", "not completed", "no request line"),
        ("answer", "not completed", "no answer line"), ("reply", "not completed", "no reply line"),
        ("turn_end", "not completed", "no turn_end line"),
        ("tool", "not completed", "the state changed without a recorded tool call"),
        ("check", "passed", "Own words without a check line: 1"))),
    ("a whole turn", lambda c: c.lose("S5.2", *TURN), "not completed", "S5.2: no turn recorded"),
    ("a whole answer to a question", lambda c: c.lose("q1", *TURN[:3], *TURN[4:]), "passed",
     "no verdict (missing: [1])"),
    ("a lost reply with a fault", lambda c: c.lose("S5.2", *TURN).mark("S5.2", "T"), "not completed", "['T']"),
    ("a lost reply with a wrong state", lambda c: c.state("S5.4", cart=WRONG).lose("S5.4", *TURN[:3], *TURN[4:]),
     "refused", "(state differs)"),
    ("a reply in neither file", lambda c: c.lose("S5.2", *TURN, shown=None, after=None), "not completed",
     "S5.2: sent, reply not recorded"),
    ("a reply in neither file, of a replaced conversation",
     lambda c: c.again("S5-en").lose("S5.2", *TURN, shown=None, after=None), "not completed",
     "S5.2: sent, reply not recorded"),
    ("a reply in neither file, of a stopped attempt",
     lambda c: c.rerun().lose("S5.2", *TURN, shown=None, after=None), "not completed",
     "S5.2: sent, reply not recorded"),
    ("nothing was shown", lambda c: c.lose("S5.2", *TURN, shown=""), "not completed",
     "S5.2: no turn recorded, nothing was shown"),
    # --- lost lines and values of the run log ---
    *((f"no {event} line in the run log", lambda c, a=a, event=event: c.lose_log(a, event), verdict, named)
      for event, a, verdict, named in (
          ("conversation", "S5-en", "refused", "S5-en"),
          ("message", "S5-en", "refused", "belong to no message"),
          ("opener", "S2-en", "not completed", "1 checkouts, but 0 opening messages"),
          ("action", "S2-en", "not completed", "2 steps outside the chat, but 1 logged"),
          ("conversation_end", "S5-en", "not completed", "no conversation_end line"))),
    ("no conversation_end line of a question", lambda c: c.lose_log("q1-en", "conversation_end"), "passed",
     "no verdict (missing: [1])"),
    ("the line after the reply was not written", lambda c: c.set_log("S5.2", shown=None, after=None, blocksDiffer=None),
     "not completed", "its blocks were not compared with the graph"),
    ("an opener that was not compared", lambda c: c.in_log("S2-en", "opener").update(blocksDiffer=None),
     "not completed", "(not compared with the graph)"),
    ("two texts of one reply", lambda c: c.set_log("S5.2", shown="It costs $1."), "not completed",
     "the run log shows another text"),
    ("a second message of a reply, lost and not known", lambda c: c.set_log("S5.4", shown=None), "not completed",
     "S5.4: not compared with what was shown"),
    ("the same in a replaced conversation",
     lambda c: c.again("S5-en").set("S5.4", "turn_end", failure="timeout").set_log("S5.4", shown=None), "passed",
     "S5.4: not compared with what was shown"),
    # --- changes nobody recorded ---
    ("a wrong cart after an answer, logged as expected", _changed_by_an_answer, "passed",
     "compared with another state than the one before it"),
    ("no tool line in the turn with the click", lambda c: c.lose("S11.4", "tool"), "not completed",
     "S11.4: the state changed without a recorded tool call"),
    ("a cart that changed between two turns", lambda c: c.set("S5.2", "turn_start", cart=WRONG), "not completed",
     "S5.2: it starts from another state than was left before it"),
    ("a cart that changed before the first turn", lambda c: c.set("S5.1", "turn_start", cart=WRONG), "not completed",
     "S5.1: it starts from another state than was left before it"),
    # --- the server ---
    ("another commit during the run", lambda c: c.record.insert(200, {**c.record[0], "commit": "another"}), "passed",
     "2 different commits"),
    ("a test record", lambda c: c.record[0].update(testRecord=True), "passed", "a test spending record"),
    ("no server line", lambda c: c.record.pop(0), "passed", "no server line before the first turn"),
    # --- conversations set aside, missing or not as planned ---
    ("a conversation stopped after two lines because of what the agent said",
     lambda c: _drop(c.again("S5-en", reason="it was rude"), "S5-en", "S5.3", "S5.4"), "not completed",
     "'it was rude'; NO CAUSE"),
    ("a conversation set aside without a cause", lambda c: c.again("S5-en", reason="it was rude"), "not completed",
     "'it was rude'; NO CAUSE"),
    ("an answer set aside without a cause", lambda c: c.again("q1-en", reason="it was rude"), "passed",
     "no verdict (missing: [1])"),
    ("a conversation set aside with a cause",
     lambda c: c.again("S5-en").set("S5.4", "turn_end", failure="timeout"), "passed",
     "'provider failed'; S5.4: broke off"),
    ("a conversation counted twice", lambda c: c.again("S5-en", first_counts=True), "not completed",
     "S5 en: 2 conversations that count instead of one"),
    ("a conversation never played", lambda c: _drop(c, "S5-en"), "not completed",
     "S5 en: 0 conversations that count instead of one"),
    ("a line never played", lambda c: _drop(c, "S5-en", "S5.4"), "not completed", "lines S5.4 missing"),
    ("a question never asked", lambda c: _drop(c, "q1-en"), "passed", "no verdict (missing: [1])"),
    ("a reply that broke off", lambda c: c.set("S5.4", "turn_end", failure="timeout"), "not completed",
     "S5.4: broke off"),
    ("a reply of another model", lambda c: c.set("S5.2", "answer", model="other"), "not completed",
     "Replies of another model: 1"),
    ("a reply of another model behind the same name", lambda c: c.set("S5.2", "answer", reportedModel="other"),
     "not completed", "Replies of another model: 1"),
    ("a conversation set aside because of another model behind the same name",
     lambda c: c.again("S5-en").set("S5.4", "answer", reportedModel="other"), "passed",
     "'provider failed'; S5.4: answered by another model", "NO CAUSE"),
    ("another text was sent", lambda c: c.set("S5.2", "turn_start", visitorMessage="Hi"), "not completed",
     "S5.2: another text was sent"),
    ("compared with a wrong expected state", lambda c: c.set_log("S5.4", expected={**EMPTY, "cart": WRONG}), "refused",
     "compared with another state than the script's"),
    ("a request the window did not cut", lambda c: c.set("S12.8", "request", windowCut=False), "passed",
     "Requests the window should have cut: 1"),
]


class PlayedTests(unittest.TestCase):
    """The two files as the real runner writes them (`agent_run.py batch`, against the shop of `fake_shop.py`), through the
    same commands. The invented files above cannot tell whether the runner writes what the tally asks for."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        one_batch = mock.patch.object(tally, "BATCHES", 1)
        one_batch.start()
        self.addCleanup(one_batch.stop)
        (self.folder / "models.json").write_text(json.dumps({"models": {HIDDEN: {"price": {"input": 3, "output": 7}}}}))
        self.shop = FakeShop(self.folder, SCRIPTS, model=HIDDEN)
        self.said: list[str] = []

    def play(self, *more) -> int:
        """The one batch of a run of one, by the command."""
        env = {"FALKORCHAT_SPEND_DB": str(self.shop.spend_path), "FALKORCHAT_STOREFRONT_PRESENTER_KEY": "k",
               "FALKORCHAT_MODEL_CONFIG": str(self.folder / "models.json")}
        with mock.patch.dict(os.environ, env), mock.patch.object(paid_run, "check_code", lambda *_: None), \
                mock.patch.object(paid_run, "check_address", lambda *_: None):
            return agent_run.main([
                "--out", str(self.folder / "run"), "--record", str(self.shop.record), "--ws", "x", "--graph-port", "1",
                "--expect-model", HIDDEN, "--budget", "14.50", "--approval", "the tests", *more,
                "batch", "--batches", "1", "--batch", "1", "--turn-cost", "0.002"],
                request=self.shop.request, graph=self.shop, say=self.said.append, sleep=lambda _seconds: None)

    def played(self) -> Chain:
        chain = Chain()
        chain.record, chain.log = ([json.loads(line) for line in path.read_text("utf-8").splitlines()]
                                   for path in (self.shop.record, self.folder / "run/run_log.jsonl"))
        chain._name = lambda line: f"b1a1-{line.split('.')[0]}-en"
        return chain

    def in_english(self, line, change):
        """The change of a reply for the English conversation: the marks of a case are for that one."""
        def special(turn):
            if turn["v"]["language"] == "en":
                change(turn)
            else:
                self.shop.special[line] = special
        self.shop.special[line] = special

    def tallied(self, chain) -> tuple[str, str]:
        with tempfile.TemporaryDirectory() as folder:
            verdict, said = chain.go(Path(folder))
            path = Path(folder) / "tally.json"
            self.out = json.loads(path.read_text("utf-8")) if path.exists() else None
        return verdict, said

    def orders(self) -> list[tuple]:
        """`(conversation, turn, what the shop's message just before it asked for by its own record)` of each new order."""
        out = []
        for c in agent_record.load_turns(self.shop.record, self.folder / "run/run_log.jsonl"):
            asked = None
            for kind, event in c.events:
                if kind == "turn":
                    if len(event.after["orders"]) > len(event.before["orders"]):
                        out.append((c, event, asked))
                    asked = "order" if event.order_question_open else "address" if event.address_question_open else None
                elif kind == "opener":
                    asked = "order" if TEXTS[c.language]["ask_order"] in event.question else "address"
        return out

    def test_a_clean_batch_passes_with_the_shops_question_before_each_order(self):
        self.assertEqual(self.play(), 0, self.said[-3:])
        orders = self.orders()
        self.assertEqual(len(orders), 3 * sum(op["op"] == "order" for s in SCRIPTS.data["scripts"].values()
                                              for line in s["lines"] for op in line["change"]))
        for c, turn, asked in orders:
            self.assertIn(turn.open_before, ("order", "address"), (c.id, turn.line))
            self.assertEqual(turn.open_before, asked, (c.id, turn.line))
        self.assertEqual({turn.open_before for _, turn, _ in orders}, {"order", "address"})
        verdict, said = self.tallied(self.played())
        self.assertEqual(verdict, "passed", said[-3000:])
        a = self.out["ac18"]
        self.assertEqual((a["total"]["n"], a["x"], a["y"], a["never"], a["stop"], a["batch1"]["result"]),
                         (36, 0, 0, [], False, "passed"))
        self.assertEqual((self.out["ordersNotShown"], self.out["actionToLookAt"], self.out["askedAgainAfterAYes"]), ([], [], []))

    def test_what_the_runner_noted_and_an_order_nobody_asked_about_reach_the_tally(self):
        one_more = {"op": "add", "product": "Gaming Mouse Pad XL", "quantity": 1}
        self.in_english("S5.3", lambda turn: turn["ops"].append(one_more))
        self.in_english("S1.2", lambda turn: turn.update(asks=(None,)))
        self.assertEqual(self.play(), 5)                                        # at S1.3: an order without a question
        self.assertIn("b1a1-S1-en S1.3: an order without the shop's question just before it", "\n".join(self.said))
        self.assertEqual(self.play("--resume", "--cause", "seen"), 0, self.said[-3:])
        journal = [json.loads(line) for line in (self.folder / "run/runner.jsonl").read_text("utf-8").splitlines()]
        noted = [(r["conversation"], r["key"]) for r in journal if r["event"] == "cart-fault"]
        self.assertEqual(noted, [("b1a1-S5-en", "S5.3")])
        verdict, said = self.tallied(self.played().mark("S5.3", "A"))
        self.assertEqual(verdict, "refused")
        self.assertIn("no decision (an order the shop had not asked about)", said)
        verdict, said = self.tallied(self.played().mark("S5.3", "A").mark("S1.3", "A"))
        self.assertEqual(verdict, "failed", said[-3000:])
        a = self.out["ac18"]
        self.assertEqual([(row["conversation"], row["line"]) for row in a["wrongCartChanges"]["replies"]], noted)
        self.assertEqual([(row["conversation"], row["about"]) for row in a["never"]], [("b1a1-S1-en", ["order"])])


class ChainTests(unittest.TestCase):
    maxDiff = 2000

    def test_the_clean_run_passes_and_nothing_planted_gets_lost(self):
        one_batch = mock.patch.object(tally, "BATCHES", 1)
        one_batch.start()
        self.addCleanup(one_batch.stop)
        clean = Chain()
        with tempfile.TemporaryDirectory() as folder:
            verdict, normal = clean.go(Path(folder))
        self.assertEqual(verdict, "passed", normal[-3000:])
        self.assertIn("AC-6: met", normal)
        only = os.environ.get("CASE", "")
        for title, plant, expected, named, *absent in CASES:
            if only in title:
                with self.subTest(title), tempfile.TemporaryDirectory() as folder:
                    self.assertNotIn(named, normal, "these words do not tell this case from the clean run")
                    chain = Chain()
                    plant(chain)
                    verdict, said = chain.go(Path(folder), clean.done)
                    self.assertTrue(named in said, f"{named!r} is not in: {said[:3000]}")
                    self.assertEqual([words for words in absent if words in said], [])
                    self.assertEqual(verdict, expected)


if __name__ == "__main__":
    unittest.main()
