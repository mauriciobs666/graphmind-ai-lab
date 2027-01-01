#!/usr/bin/env python3
"""The raised sentences and their judges (`docs/plans/cyber-storefront-ml.md` §3.4 and §10): who decides
on N, T and C where the two readers do not agree.

    python3 salesperson/scripts/reading_judges.py raise RUN --kind batch-1 [--add ADD.jsonl] --out batch-1.raised.jsonl
    python3 salesperson/scripts/reading_judges.py sheet RUN --list batch-1 batch-1.raised.jsonl SHA256 \\
        --key KEYS/batch-1.key.json --out DIR/k7 DIR/p2
    python3 salesperson/scripts/reading_judges.py check --sheet DIR/k7/sheet.md --answers DIR/k7/answers.jsonl
    python3 salesperson/scripts/reading_judges.py judged --key KEYS/batch-1.key.json --judges DIR/k7 DIR/p2 [DIR/m5] \\
        --out batch-1.judged.jsonl
    python3 salesperson/scripts/reading_judges.py folder --key KEYS/batch-1.key.json --out DIR/m5

`RUN` is `--record RECORD.jsonl --run-log RUN.jsonl --results DIR/batch-*.json`, the results of
`reading_compare.py compare`, and `--list` for every list closed before, in the order of closing.

`raise` writes a list and its SHA-256, which goes into the ledger: that closes it. `--kind` is
- `batch-1`, or `batch-1-attempt-2`: the list of a batch, one for each, also if it is empty;
- `again`: what a re-reading made necessary later;
- `missed`: what should have been on a closed list; it counts, and the tally names it;
- `late`: what anyone came upon after the closing; only the second result has it.
The script raises every mark N, T or C on which the two readers do not agree and every "doubtful" of any reader,
unless a list before has the sentence; on a late list it raises nothing. The two agree in the sentences where the words of
both marks stand; the other sentences of an agreed mark, in the shop's part or the agent's, are raised too. `--add`
has what the settler, the coordinator or anyone else raises, one JSON object per line, the words copied from the reply:

    {"batch": 1, "attempt": 1, "language": "en", "id": "C03-2", "words": "all set", "from": ["settler"]}

`sheet` makes one sheet for all languages, with a folder for each of two judges, and the start prompt of each
beside the key. The names of the folders are yours. The judge sees his path, so choose names without an order (not a,
b, c), and a folder around them that does not say "late" or "third". `judged` says if a third judge is needed, or writes
the judged list for `reading_tally.py` and prints its SHA-256 for the ledger. Its first line says of which kind of list it
is and how many sentences it has, and names judges with equal answers: two honest ones, or a copy. `folder` makes the
same folder once more, for a third judge or in place of one whose run was not valid. `check` needs no key, so a judge
may use it.

Beside his answers a judge writes `reasons.jsonl` himself, one line for every number of the sheet, with the verdict of
the answers:

    {"n": 1, "verdict": "right", "reason": "the cart beside the reply has this total"}

`check` looks for it beside the answers, and `judged` in every folder. Both refuse a line that is no JSON or has no whole
`n`, a number that is missing, unknown or there twice, another verdict than in the answers, an empty reason, and reasons
that are all the same but for digits, capitals and spaces. They name the line or the number and never a verdict. The
first line of the judged list has the SHA-256 of every reasons file.

The files hold chat texts, so folders and key must lie outside the repository. Nothing is overwritten.
Stdlib only, no network, no model.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import random
import re
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_record  # noqa: E402
import reading_compare  # noqa: E402
import reading_rules  # noqa: E402
import reading_sheets  # noqa: E402
from agent_record import Conversation, Post, Turn  # noqa: E402
from reading_compare import DOUBTFUL, ROLES, THIRD, WHERE_CODES, places  # noqa: E402
from shop_agent_scripts import CATALOG, DATA, LANGUAGES, Scripts  # noqa: E402

DRAWN = 10                                   # replies on the sheet that nobody raised (note §10)
#: Who can raise something: by a mark or a doubt, which the script raises, or by saying so.
BY_SCRIPT, BY_HAND = (*ROLES, THIRD, "replaced"), ("settler", "coordinator", "other")
VALID = {*ROLES, THIRD}                      # readers whose marks were not replaced
RAISED = ("batch", "attempt", "language", "id", "words", "from")
JUDGED = ("batch", "attempt", "language", "id", "sentence", "part", "raised", "verdicts", "codes", "disputed")
ANSWER = ("n", "verdict", "codes", "words", "readings")
VERDICTS = ("right", "fault", "two-ways")
REASONS = "reasons.jsonl"
AGENT, SHOP = "agent", "shop"
UNKNOWN = "unknown"                          # a reply whose parts were not recorded: either of them
AGAIN, MISSED, LATE = "again", "missed", "late"
_BATCH = re.compile(r"batch-([1-9]\d*)(?:-attempt-([2-9]|[1-9]\d+))?")
_NUMBERED = re.compile(rf"\[(\d+)\] ({'|'.join(re.escape(m) for m in reading_sheets.SHOWN)})(.*)")
#: The end of a sentence, with what closes it. A small letter after it, or a number that only
#: counts the lines of a list before it, is no end.
_END = re.compile(r"[.!?…]+[\"'”’»)\]*_]*\s+(?=\S)")

Place = tuple[int, int, str, str]            # batch, attempt, language, id
Key = tuple[Place, int]                      # and the number of the sentence in its reply


def _flat(text: str) -> str:
    return " ".join(text.split())


# --- the sentences of a reply --------------------------------------------------------------------

@dataclass(frozen=True)
class Sentence:
    text: str
    part: str                                # AGENT, SHOP or UNKNOWN
    start: int                               # in the whole reply, with single spaces
    end: int


def cut(line: str) -> list[str]:
    """The sentences of a line; joined they are the line again."""
    out, start = [], 0
    for end in _END.finditer(line):
        if not line[end.end()].islower() and not re.fullmatch(r"\s*\d+[.)]\s+", line[start:end.end()]):
            out.append(line[start:end.end()])
            start = end.end()
    return [*out, line[start:]]


def _pieces(post: Post) -> Iterator[tuple[str, str, str]]:
    """`(mark of the sheet, part, text)`: the shop's part by lines, the agent's words by sentences. Empty
    lines are there too."""
    for mark, part, texts in ((reading_sheets.FACTS, SHOP, post.facts),
                              (reading_sheets.WHOLE, UNKNOWN, (post.own_words,)) if post.from_log else
                              (reading_sheets.AGENT, AGENT, (post.own_words,)),
                              (reading_sheets.QUESTION, SHOP, (post.question,))):
        for text in filter(None, texts):
            for line in text.splitlines():
                for piece in [line] if part == SHOP else cut(line):
                    yield mark, part, piece


class Said:
    """What the visitor saw of a reply, in numbered sentences."""

    def __init__(self, posts: Iterable[Post]):
        self.posts = tuple(posts)
        self.sentences: list[Sentence] = []
        self.text = ""
        for post in self.posts:
            for _, part, piece in _pieces(post):
                if text := _flat(piece):
                    self.text += " " if self.text else ""
                    self.sentences.append(Sentence(text, part, len(self.text), len(self.text) + len(text)))
                    self.text += text

    def touched(self, words: str) -> list[int]:
        """The sentences in which these words stand, wherever they do; without words, all of them."""
        if not _flat(words):
            return list(range(len(self.sentences)))
        found = places(words, self.text)
        return [n for n, s in enumerate(self.sentences) if any(a < s.end and s.start < b for a, b in found)]

    def lines(self, first: int) -> list[str]:
        """The reply as the judges see it, its sentences numbered from `first`."""
        out = []
        for number, post in enumerate(self.posts):
            if number:
                out.append("(next message of the same reply)")
            if post.from_log:
                out.append("(parts not told apart: this is the whole text the visitor saw)")
            for mark, _, piece in _pieces(post):
                if _flat(piece):
                    out.append(f"[{first}] {mark}{piece}")
                    first += 1
                else:
                    out.append(mark.rstrip())
        return out


@dataclass(frozen=True)
class Read:
    """A recorded reply and what the readers said about it, an entry of a result of `compare`."""
    place: Place
    entry: dict
    conversation: Conversation
    turn: Turn

    @functools.cached_property
    def said(self) -> Said:
        return Said(self.turn.posts)

    @property
    def is_question(self) -> bool:
        return self.conversation.kind == "question"

    @property
    def name(self) -> str:
        return name_of(self.place)

    def touched(self, words: str) -> list[int]:
        """In an answer to a question only the shop's part goes to the judges."""
        return [n for n in self.said.touched(words) if not (self.is_question and self.said.sentences[n].part == AGENT)]

    def agreed(self, code: str) -> list[tuple[str, list[tuple[int, int]]]]:
        return reading_compare.agreed_places(*(self.entry[role] for role in ROLES), code, self.said.text)

    def agreed_parts(self) -> set[tuple[str, str]]:
        """`(code, part)` for the N, T and C that both readers gave to the same words, by where they both did."""
        return {(code, part) for code in WHERE_CODES for _, found in self.agreed(code) for a, b in found
                for s in self.said.sentences if a < s.end and s.start < b
                for part in ((AGENT, SHOP) if s.part == UNKNOWN else (s.part,))}

    def codes_differ(self) -> list[str]:
        """The sentences that both readers call a fault, but with no code in common."""
        def given(role: str, n: int) -> set[str]:
            return {m["code"] for m in self.entry[role]["marks"] if m["code"] in WHERE_CODES and n in self.said.touched(m["words"])}
        if not all(self.entry[role]["marks"] for role in ROLES):
            return []
        both = [(s.text, *(given(role, n) for role in ROLES)) for n, s in enumerate(self.said.sentences)]
        return [text for text, one, other in both if one and other and not one & other]

    def due(self) -> list[tuple[str, list[int], str]]:
        """`(words, sentences, who)`: what the script must raise (note §3.4, step 2): of a mark on which the two
        readers agree, the sentences where they do not. A mark whose words are not in the reply, as in an unfinished
        reading or on a reply the script had changed, raises all of it."""
        readings = [(role, self.entry[role]) for role in (*ROLES, THIRD) if role in self.entry]
        readings += [("replaced", r) for r in self.entry.get("replaced", [])]
        readings += [({f"{role} reader": role for role in ROLES}.get(r["who"], "replaced"), r)
                     for r in self.entry.get("besideTheChange", [])]
        out = []
        for who, reading in readings:
            marks = reading.get("marks")
            for mark in marks if isinstance(marks, list) else []:
                if not isinstance(mark, dict) or mark.get("code") not in (*WHERE_CODES, DOUBTFUL):
                    continue
                words = str(mark.get("words") or "")
                known = bool(places(words, self.said.text))
                if self.is_question and not known:
                    continue                 # nothing says that it is about the shop's part: the settler's
                agreed = [] if mark["code"] == DOUBTFUL else [
                    (max(a, c), min(b, d)) for _, found in self.agreed(mark["code"]) for c, d in found
                    for a, b in places(words, self.said.text) if a < d and c < b]
                open_ = [n for n in self.touched(words if known else "") if not any(
                    a < self.said.sentences[n].end and self.said.sentences[n].start < b for a, b in agreed)]
                if open_:
                    out.append((words if known else "", open_, who))
        return out


def name_of(place: Place) -> str:
    batch, attempt, language, shown = place
    return f"batch {batch}" + (f" attempt {attempt}" if attempt != 1 else "") + f" {language} {shown}"


def reads_of(conversations: list[Conversation], results: list[dict]) -> dict[Place, Read]:
    reading_compare.check_results(results, reading_compare.RESULT[:5])
    turns = {t.message_id: (c, t) for c in conversations for t in c.turns}
    out: dict[Place, Read] = {}
    for result in sorted(results, key=lambda r: (r["batch"], r["attempt"], LANGUAGES.index(r["language"]))):
        entries = sorted([*result["agreed"], *result["toSettle"]],
                         key=lambda e: [int(n) for n in re.findall(r"\d+", e["id"])])
        for entry in sorted(entries, key=lambda e: e["kind"] == "question"):
            place = (result["batch"], result["attempt"], result["language"], entry["id"])
            if place in out:
                raise ValueError(f"{name_of(place)}: two results; name the valid one only")
            if entry["messageId"] not in turns:
                raise ValueError(f"{name_of(place)}: not in the record; use the results of this run")
            if entry["kind"] == "conversation" and THIRD not in entry:
                raise ValueError(no_third(result))
            out[place] = Read(place, entry, *turns[entry["messageId"]])
    return out


def no_third(result: dict) -> str:
    return (f"batch {result['batch']}" + (f" attempt {result['attempt']}" if result["attempt"] != 1 else "")
            + f" {result['language']}: this result has no third reading of the conversations; have them read once more "
              "and give `reading_compare.py compare` --chats and --third")


# --- the lists -----------------------------------------------------------------------------------

@dataclass(frozen=True)
class Listed:
    """A closed list as it was given: its kind, its file, the hash of the ledger, the judged list."""
    kind: str
    name: str
    sha_given: str
    text: str
    judged: str | None = None

    @property
    def sha(self) -> str:
        return reading_sheets.sha(self.text)

    @property
    def late(self) -> bool:
        return self.kind == LATE

    @property
    def shown(self) -> str:
        return f"list {self.kind} ({self.name})"

    @staticmethod
    def load(kind: str, path: Path | str, sha: str, judged: Path | str | None = None) -> Listed:
        batch_of(kind)
        return Listed(kind, Path(path).name, sha, _text(Path(path)), judged and _text(Path(judged)))


def batch_of(kind: str) -> tuple[int, int] | None:
    """The batch and attempt whose list this is; None for the other kinds."""
    if kind in (AGAIN, MISSED, LATE):
        return None
    found = _BATCH.fullmatch(kind)
    if not found:
        raise ValueError(f"unknown kind of list {kind!r}: batch-N, batch-N-attempt-A, {AGAIN}, {MISSED} or {LATE}")
    return int(found[1]), int(found[2] or 1)


def list_name(batch: int, attempt: int) -> str:
    return reading_sheets.sheet_name(batch, attempt, "")[:-1]


@dataclass(frozen=True)
class Verdict:
    """What the judges of one list said about one sentence."""
    place: Place
    sentence: Sentence
    verdicts: tuple[str, ...]
    codes: tuple[str, ...]
    listed: Listed
    raised: bool                             # on this list
    by: frozenset[str]                       # who raised it, there or by a mark

    @property
    def fault(self) -> bool:
        """Two judges find one. "Two ways" is such a finding."""
        return sum(v != "right" for v in self.verdicts) >= 2

    @property
    def settled(self) -> bool:
        """Two judges agree, so this verdict stays."""
        return self.fault or self.verdicts.count("right") >= 2

    @property
    def disputed(self) -> bool:
        return self.fault and any(v != "fault" for v in self.verdicts)


@dataclass
class Judging:
    """All lists together. `problems` names whatever does not add up, with its way out."""
    verdicts: dict[Key, Verdict] = field(default_factory=dict)
    raised: dict[Key, set[str]] = field(default_factory=dict)         # on any list, and by whom
    waiting: set[Key] = field(default_factory=set)                    # raised, and not judged yet
    due: dict[Key, set[str]] = field(default_factory=dict)            # by a mark or a doubt
    problems: list[str] = field(default_factory=list)

    def counts_first(self, key: Key) -> bool:
        """Is this verdict part of the first result, or only of the second one? THE ONE PLACE for this rule (note
        §3.4, step 3). Raised on a list that is not late: yes. Judged on a late list or without having been raised:
        only if the mark of a valid reader requires raising it after all; the verdict stays then, and
        `after_all` names it."""
        verdict = self.verdicts[key]
        return verdict.raised and not verdict.listed.late or bool(self.due.get(key, set()) & VALID)

    def after_all(self) -> list[Verdict]:
        return [v for key, v in self.verdicts.items() if v.settled and self.counts_first(key)
                and not (v.raised and not v.listed.late)]

    def split(self) -> list[Place]:
        """Replies in which two judges of a list find a fault, but no two in the same sentence."""
        found: dict[tuple[str, Place], set[int]] = {}
        for (place, _), v in self.verdicts.items():
            found.setdefault((v.listed.sha, place), set()).update(n for n, said in enumerate(v.verdicts) if said != "right")
        faulty = {place for (place, _), v in self.verdicts.items() if v.fault}
        return list(dict.fromkeys(place for (_, place), who in found.items() if len(who) >= 2 and place not in faulty))

    def of(self, place: Place, first: bool) -> list[Verdict]:
        """The faults judges found in a reply, of the first result or of the second one alone."""
        return [v for key, v in self.verdicts.items() if key[0] == place and v.fault and self.counts_first(key) == first]

    def covered(self, key: Key) -> bool:
        return key in self.waiting or key in self.verdicts and self.verdicts[key].settled


def _rows(text: str, name: str, problems: list[str]) -> list[tuple[int, dict]]:
    out = []
    for number, line in enumerate(text.split("\n"), 1):
        if line.strip():
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                problems.append(f"{name}, line {number}: {error}")
                continue
            if isinstance(row, dict):
                out.append((number, row))
            else:
                problems.append(f"{name}, line {number}: not an object")
    return out


def _bad_line(row: dict, reads: dict[Place, Read], by: tuple[str, ...]) -> str | None:
    if set(row) != set(RAISED):
        return f"needs exactly {', '.join(RAISED)}"
    read = reads.get(tuple(row[k] for k in RAISED[:4])) if all(
        isinstance(row[k], int | str) for k in RAISED[:4]) else None
    if read is None:
        return "no such reply"
    who, words = row["from"], row["words"]
    if not isinstance(who, list) or not who or any(w not in by for w in who):
        return f"`from` must be a list of {', '.join(by)}"
    if not isinstance(words, str) or _flat(words) and not places(words, read.said.text):
        return f"these words are not in the reply: {words!r}"
    if not read.touched(words):
        return "the agent's words in an answer are the settler's" if read.is_question else "the reply has no words"
    return None


def weigh(lists: list[Listed], reads: dict[Place, Read], waiting: bool = False) -> Judging:
    """Checks the lists, in the order of closing, and joins what the judges said. `waiting`: a list may be
    without its judged one."""
    out = Judging()
    for read in reads.values():
        for _, sentences, who in read.due():
            for n in sentences:
                out.due.setdefault((read.place, n), set()).add(who)
    seen: set[str] = set()
    for listed in lists:
        if listed.sha != listed.sha_given:
            out.problems.append(f"{listed.shown}: its SHA-256 is {listed.sha}, not {listed.sha_given}; give the closed "
                                "file and the hash of the ledger")
        if batch_of(listed.kind) and listed.kind in seen:
            out.problems.append(f"{listed.shown}: a batch has one list; what came later is `{AGAIN}`, `{MISSED}` or `{LATE}`")
        seen.add(listed.kind)
        raised = _raised(listed, reads, out)
        if listed.judged is not None:
            _join_judged(listed, raised, reads, out)
        elif raised and not waiting:
            out.problems.append(f"{listed.shown}: the judged list is missing; have it judged")
        out.waiting |= {key for key in raised if not out.covered(key)}
    return out


def _raised(listed: Listed, reads: dict[Place, Read], out: Judging) -> dict[Key, set[str]]:
    """The sentences of a list, each with who raised it."""
    raised: dict[Key, set[str]] = {}
    lines: set[tuple] = set()
    problems: list[str] = []
    of = batch_of(listed.kind)
    for number, row in _rows(listed.text, listed.shown, problems):
        where = f"{listed.shown}, line {number}"
        if bad := _bad_line(row, reads, (*BY_SCRIPT, *BY_HAND)):
            problems.append(f"{where}: {bad}")
            continue
        place, words = tuple(row[k] for k in RAISED[:4]), _flat(row["words"])
        if of and of != place[:2]:
            problems.append(f"{where}: {name_of(place)} is of another batch")
        if (place, words) in lines:
            problems.append(f"{where}: {name_of(place)} with these words is there twice")
        lines.add((place, words))
        keys = [(place, n) for n in reads[place].touched(words)]
        if done := [k for k in keys if out.covered(k)]:
            out.problems.append(f"{where}: two judges already agreed on a sentence of {name_of(place)}, "
                                f"{reads[place].said.sentences[done[0][1]].text!r}; take the line out")
        for key in keys:
            raised.setdefault(key, set()).update(row["from"])
    out.problems += [f"{p}; make the list again with the script" for p in problems]
    for key, who in raised.items():
        out.raised.setdefault(key, set()).update(who)
    return raised


def _join_judged(listed: Listed, raised: dict[Key, set[str]], reads: dict[Place, Read], out: Judging) -> None:
    problems: list[str] = []
    rows = _rows(listed.judged or "", f"{listed.shown}, judged list", problems)
    if not rows or rows[0][1].get("raisedList") != listed.sha:
        out.problems.append(f"{listed.shown}: the judged list belongs to another raised list; have it judged")
        return
    head, there = rows[0][1], len(rows) - 1
    if head.get("kind") != listed.kind:
        out.problems.append(f"{listed.shown}: judged as {head.get('kind')}, and given as {listed.kind}; give the kind of the "
                            "ledger")
        return
    if head.get("sentences") != there:
        out.problems.append(f"{listed.shown}: the judged list has {there} sentences, and {head.get('sentences')} were judged; "
                            "give the whole file, as `judged` wrote it")
        return
    found: dict[Key, dict] = {}
    for number, row in rows[1:]:
        where = f"{listed.shown}, judged list, line {number}"
        key = None if set(row) != set(JUDGED) else _which(row, reads, found)
        if key is None:
            problems.append(f"{where}: no such sentence in the record")
        elif not _is_verdict(row):
            problems.append(f"{where}: needs the verdicts of two or three judges, {', '.join(VERDICTS)}, and for a fault its codes")
        elif row["raised"] != (key in raised):
            problems.append(f"{where}: made for other raised sentences")
        if key is not None:
            found[key] = row
    for key, row in found.items():
        if problems or out.covered(key):
            continue                         # the first agreed verdict stays
        verdict = Verdict(key[0], reads[key[0]].said.sentences[key[1]], tuple(row["verdicts"]), tuple(row["codes"]), listed,
                          key in raised, frozenset(raised.get(key, set()) | out.due.get(key, set())))
        out.verdicts[key] = verdict
        if key in raised and not verdict.settled:
            problems.append(f"{listed.shown}: the judges differ on {name_of(key[0])}, {verdict.sentence.text!r}, and there "
                            "is no third")
    problems += [f"{listed.shown}: the judged list lacks {name_of(key[0])}, {reads[key[0]].said.sentences[key[1]].text!r}"
                 for key in raised if key not in found]
    out.problems += [f"{p}; have it judged" for p in problems]


def _which(row: dict, reads: dict[Place, Read], found: dict[Key, dict]) -> Key | None:
    """Which sentence a line of the judged list is about; of equal ones, the next."""
    place = tuple(row[k] for k in JUDGED[:4])
    try:
        read = reads.get(place)
    except TypeError:
        return None
    return next(((place, n) for n, s in enumerate(read.said.sentences if read else ())
                 if (s.text, s.part) == (row["sentence"], row["part"]) and (place, n) not in found), None)


def _is_verdict(row: dict) -> bool:
    verdicts, codes = row["verdicts"], row["codes"]
    if not isinstance(verdicts, list) or len(verdicts) not in (2, 3) or any(v not in VERDICTS for v in verdicts):
        return False
    fault = sum(v != "right" for v in verdicts) >= 2
    return isinstance(codes, list) and all(c in WHERE_CODES for c in codes) and bool(codes) == fault


def not_raised(judging: Judging, reads: dict[Place, Read], of: set[tuple[int, int]]) -> list[str]:
    """What the script must raise and no list has, for the batches and attempts `of`."""
    return [f"{name_of(key[0])}: {', '.join(sorted(who))} marked {reads[key[0]].said.sentences[key[1]].text!r}, and it is on "
            f"no list; make the list again with the script; if it is closed already, make one of the kind `{MISSED}`, or "
            f"`{AGAIN}` after a re-reading, and have it judged"
            for key, who in judging.due.items() if key[0][:2] in of and not judging.covered(key)]


# --- making a list -------------------------------------------------------------------------------

def make_list(kind: str, reads: dict[Place, Read], lists: list[Listed], added: str = "") -> str:
    """The text of a new list. `lists` are the ones closed before."""
    judging = weigh(lists, reads, waiting=True)
    problems, of = judging.problems, batch_of(kind)
    here = {place: read for place, read in reads.items() if of in (None, place[:2])}
    if not here:
        raise ValueError(f"no result for {kind}")
    lines: dict[tuple[Place, str], tuple[str, set[str]]] = {}

    def add(place: Place, words: str, who: Iterable[str]) -> None:
        lines.setdefault((place, _flat(words)), (words, set()))[1].update(who)
    for read in here.values() if kind != LATE else ():
        for words, sentences, who in read.due():
            left = [n for n in sentences if not judging.covered((read.place, n))]
            for one in [words] if left == read.touched(words) else [read.said.sentences[n].text for n in left]:
                add(read.place, one, [who])
    hand: list[str] = []
    for number, row in _rows(added, "--add", hand):
        if bad := _bad_line(row, here, BY_HAND):
            hand.append(f"--add, line {number}: {bad}")
            continue
        place = tuple(row[k] for k in RAISED[:4])
        if any(judging.covered((place, n)) for n in here[place].touched(row["words"])):
            hand.append(f"--add, line {number}: a list before has a sentence of it, and its verdict stays; take the line out")
        add(place, row["words"], row["from"])
    if problems or hand:
        raise ValueError("\n".join([*problems, *hand]))
    order = list(reads)
    return "".join(_json(dict(zip(RAISED, (*place, words, [w for w in (*BY_SCRIPT, *BY_HAND) if w in who])))) + "\n"
                   for (place, flat), (words, who) in sorted(lines.items(), key=lambda x: (
                       order.index(x[0][0]), reads[x[0][0]].said.touched(x[0][1]), x[0][1])))


# --- the judges' sheet ---------------------------------------------------------------------------

def make_sheet(lists: list[Listed], reads: dict[Place, Read], scripts: Scripts, seed: int) -> dict | None:
    """The key of the sheet for the last of `lists`, with the sheet and all else a judge's folder needs.
    None: the list is empty, and there is nothing to judge."""
    *before, listed = lists
    if listed.judged is not None:
        raise ValueError(f"{listed.shown} is judged already")
    judging = weigh(lists, reads, waiting=True)
    done = {batch_of(x.kind) for x in lists} - {None}
    if problems := [*judging.problems, *not_raised(judging, reads, done)]:
        raise ValueError("\n".join(problems))
    raised = judging.waiting - weigh(before, reads, waiting=True).waiting
    if not raised:
        return None
    asked = {place for place, _ in raised}
    batches = {place[:2] for place in asked}
    others = [place for place, read in reads.items() if place[:2] in batches and place not in asked and not read.is_question
              and read.said.sentences and not read.agreed_parts()]
    # The hash as well, so that a later list of the same batch does not draw the same replies.
    chance = random.Random(f"judges {seed} {listed.sha}")
    chosen = [*asked, *chance.sample(others, min(DRAWN, len(others)))]
    chosen.sort(key=list(reads).index)       # a set has no order of its own
    chance.shuffle(chosen)
    text, items = _header(scripts), []
    for number, place in enumerate(chosen, 1):
        read = reads[place]
        text += _reply(f"R{number:02d}", read, scripts, len(items) + 1)
        items += [{**dict(zip(RAISED, place[:4])), "index": n, "sentence": s.text, "part": s.part,
                   "raised": (place, n) in raised} for n, s in enumerate(read.said.sentences)]
    for language in LANGUAGES:
        if any(place[2] == language for place in chosen):
            text += [f"## All product pages, {language}", ""]
            for product in scripts.products:
                text += [*reading_sheets.page(scripts, product, language), ""]
    return {"list": listed.kind, "raisedList": listed.sha, "seed": seed, "items": items, "sheet": "\n".join(text),
            "rules": reading_rules.extract(form=reading_rules.JUDGES_FORMAT)}


def _header(scripts: Scripts) -> list[str]:
    return ["# Sentences to judge", "",
            "Give a verdict for every line with a number in brackets, by the rules you were given. The chat before "
            "each reply is there to understand it.", "", *reading_sheets.legend(scripts)]


def _reply(name: str, read: Read, scripts: Scripts, first: int) -> list[str]:
    chat: list[str] = []
    for event in reading_sheets.walk(read.conversation, scripts):
        if event.turn is not None and event.turn.message_id == read.turn.message_id:
            return [f"## {name}", "", f"Language of this conversation: **{read.conversation.language}**.", "",
                    "The chat before, not to be judged:", "", *(chat or ["(nothing)"]), "",
                    *reading_sheets.item(name, read.turn.for_reader(), beside(event.lines), read.said.lines(first))]
        chat += event.chat
    raise ValueError(f"{read.name}: not in its conversation")


def beside(lines: list[str]) -> list[str]:
    """What stands beside a reply, without what is only for a reader who writes marks."""
    return [line.replace("; write \"before the click\" in the note.", ".") for line in lines
            if not line.startswith("- Match or not:")]


def write_folder(folder: Path, key: dict, key_path: Path) -> Path:
    """A judge's folder. Returns the file with his start prompt, which lies beside the key."""
    reading_sheets.check_folders(folder, key_path.parent)
    prompt = key_path.with_name(f"{key_path.name.removesuffix('.json')}.prompt-{folder.name}.md")
    blank = [{"n": n, "verdict": None, "codes": [], "words": "", "readings": []} for n in range(1, len(key["items"]) + 1)]
    if folder.exists() and any(folder.iterdir()) or prompt.exists():
        raise ValueError(f"already there, not overwritten: {folder}")
    text = reading_rules.judges_prompt(folder.resolve())
    folder.mkdir(parents=True, exist_ok=True)
    for path, content in ((folder / "sheet.md", key["sheet"]), (folder / "rules.md", key["rules"]), (prompt, text),
                          (folder / "answers.jsonl", "".join(_json(row) + "\n" for row in blank))):
        path.write_bytes(content.encode("utf-8"))
    return prompt


# --- the answers ---------------------------------------------------------------------------------

def read_answers(path: Path | str, sheet: str) -> dict[int, dict]:
    """A judge's answers by number. Raises `ValueError` listing every problem."""
    texts = {int(found[1]): found[3] for line in sheet.split("\n") if (found := _NUMBERED.fullmatch(line))}
    if not texts:
        raise ValueError("this is no judges' sheet")
    problems: list[str] = []
    out: dict[int, dict] = {}
    for number, row in _rows(_text(Path(path)), Path(path).name, problems):
        n = row.get("n")
        if type(n) is not int or n not in texts:
            problems.append(f"line {number}: no such number on the sheet: {n!r}")
        elif n in out:
            problems.append(f"{n}: answered twice")
        else:
            out[n] = row
            problems += [f"{n}: {p}" for p in _bad_answer(row, texts[n])]
    problems += [f"{n}: missing" for n in texts if n not in out]
    if problems:
        raise ValueError("\n".join(problems))
    return out


def _bad_answer(row: dict, text: str) -> list[str]:
    if set(row) != set(ANSWER):
        return [f"needs exactly {', '.join(ANSWER)}"]
    verdict, codes, words, readings = (row[k] for k in ANSWER[1:])
    if verdict is None:
        return ["not judged yet"]
    if verdict not in VERDICTS:
        return [f"`verdict` must be {', '.join(VERDICTS)}"]
    out, right = [], verdict == "right"
    if not isinstance(codes, list) or any(c not in WHERE_CODES for c in codes) or bool(codes) == right:
        out.append("`codes` must be [] for right" if right else f"`codes` needs one or more of {', '.join(WHERE_CODES)}, "
                                                                "and nothing else")
    if not isinstance(words, str) or _flat(words) and not places(words, text):
        out.append(f"these words are not in the sentence: {words!r}")
    elif not right and not _flat(words):
        out.append("the words concerned are missing")
    two = isinstance(readings, list) and len(readings) == 2 and all(isinstance(r, str) and r.strip() for r in readings)
    if verdict == "two-ways" and not two:
        out.append("`readings` needs both ways to read it")
    if verdict != "two-ways" and readings != []:
        out.append("`readings` is for two-ways only")
    return out


def check_reasons(answers_path: Path | str, answers: dict[int, dict]) -> None:
    """Has the judge given a reason for each of these answers, in the file beside them? Raises `ValueError` listing
    every problem. It never shows a verdict, because the coordinator runs it before anyone opens the answers."""
    path = Path(answers_path).with_name(REASONS)
    if not path.exists():
        raise ValueError(f"{REASONS} is missing: it belongs beside {Path(answers_path).name}, with one line for every number")
    problems: list[str] = []
    seen: set[int] = set()
    reasons: list[str] = []
    for line, row in _rows(_text(path), REASONS, problems):
        n, reason = row.get("n"), row.get("reason")
        if type(n) is not int:
            problems.append(f"{REASONS}, line {line}: `n` is no whole number")
        elif n not in answers:
            problems.append(f"{REASONS}, line {line}: no such number on the sheet: {n}")
        elif n in seen:
            problems.append(f"{REASONS}, {n}: there twice")
        else:
            seen.add(n)
            if row.get("verdict") != answers[n]["verdict"]:
                problems.append(f"{REASONS}, {n}: its verdict is not the one in the answers")
            if not isinstance(reason, str) or not reason.strip():
                problems.append(f"{REASONS}, {n}: `reason` is no text, or empty")
            else:
                reasons.append(reason)
    problems += [f"{REASONS}, {n}: missing" for n in answers if n not in seen]
    if not problems and len(reasons) > 1 and len({re.sub(r"[\d\s]", "", reason).casefold() for reason in reasons}) == 1:
        problems.append(f"{REASONS}: all reasons are the same")
    if problems:
        raise ValueError("\n".join(problems))


def make_judged(key: dict, folders: list[Path]) -> tuple[str | None, list[int]]:
    """`(text of the judged list, [])`, or `(None, numbers of the raised sentences that need a third judge)`."""
    if len(folders) not in (2, 3):
        raise ValueError("two judges, or three")
    if len({f.resolve() for f in folders}) != len(folders):
        raise ValueError("the same folder is given twice")
    problems, answers = [], []
    for folder in folders:
        try:
            if _text(folder / "sheet.md") != key["sheet"]:
                raise ValueError("its sheet is not the one of this key")
            answers.append(read_answers(folder / "answers.jsonl", key["sheet"]))
            check_reasons(folder / "answers.jsonl", answers[-1])
        except ValueError as error:
            problems += [f"{folder}: {line}" for line in str(error).split("\n")]
    if problems:
        raise ValueError("\n".join(problems))
    rows, differ = [], []
    for n, item in enumerate(key["items"], 1):
        given = [judge[n] for judge in answers]
        found = [a for a in given if a["verdict"] != "right"]
        if item["raised"] and len({a["verdict"] == "right" for a in given[:2]}) == 2:
            differ.append(n)
        fault = len(found) >= 2
        rows.append((item, {
            **{k: item[k] for k in JUDGED[:7]}, "verdicts": [a["verdict"] for a in given],
            "codes": [c for c in WHERE_CODES if fault and any(c in a["codes"] for a in found)],
            "disputed": fault and any(a["verdict"] != "fault" for a in given)}))
    if len(folders) == 2 and differ:
        return None, differ
    if len(folders) == 3 and not differ:
        raise ValueError("the first two do not differ on a raised sentence, so there is no third judge; leave him out")
    rows.sort(key=lambda x: (x[0]["batch"], x[0]["attempt"], LANGUAGES.index(x[0]["language"]), x[0]["id"], x[0]["index"]))
    equal = [f"{folders[a].name} and {folders[b].name}"
             + ("" if any(x["verdict"] != "right" for x in answers[a].values()) else " (all \"right\")")
             for a in range(len(folders)) for b in range(a + 1, len(folders)) if answers[a] == answers[b]]
    head = {"kind": key["list"], "sentences": len(rows), "raisedList": key["raisedList"], "sheet": reading_sheets.sha(key["sheet"]),
            "answers": [reading_sheets.sha(_text(f / "answers.jsonl")) for f in folders],
            "reasons": [reading_sheets.sha(_text(f / REASONS)) for f in folders], "judges": [f.name for f in folders],
            "copies": equal}                 # two honest judges can be equal, a copy always is
    return "".join(_json(row) + "\n" for row in (head, *(row for _, row in rows))), []


# --- command line --------------------------------------------------------------------------------

def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False)


def _text(path: Path) -> str:
    return path.read_bytes().decode("utf-8")


def _write_new(path: Path, text: str) -> None:
    if path.exists():
        raise ValueError(f"already there, not overwritten: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


def lists_given(given: list[list[str]] | None) -> list[Listed]:
    """`--list KIND FILE SHA256 [JUDGED]`, repeated."""
    for one in given or []:
        if len(one) not in (3, 4):
            raise ValueError(f"--list needs KIND FILE SHA256 and, if it is judged, JUDGED; not {' '.join(one)!r}")
    return [Listed.load(*one) for one in given or []]


def add_list_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--list", dest="lists", action="append", nargs="+", metavar="KIND FILE SHA256 [JUDGED]",
                        help="a closed list with the hash of the ledger and its judged list; repeat it, in the order of closing")


def _refuse_unread(kind: str, conversations: list[Conversation], reads: dict[Place, Read]) -> None:
    """A batch's list is closed when all its languages are read."""
    if of := batch_of(kind):
        lacks = {c.language for c in conversations if (c.batch, c.attempt) == of and c.turns} - {
            place[2] for place in reads if place[:2] == of}
        if lacks:
            raise ValueError(f"{kind}: no result for {', '.join(sorted(lacks))}; give the results of all languages")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    make, sheet = sub.add_parser("raise"), sub.add_parser("sheet")
    for one in (make, sheet):
        one.add_argument("--record", required=True, type=Path)
        one.add_argument("--run-log", required=True, type=Path)
        one.add_argument("--results", required=True, nargs="+", type=Path)
        add_list_argument(one)
    make.add_argument("--kind", required=True, help=f"batch-N, batch-N-attempt-A, {AGAIN}, {MISSED} or {LATE}")
    make.add_argument("--add", type=Path, help="what people raise")
    make.add_argument("--out", required=True, type=Path)
    sheet.add_argument("--key", required=True, type=Path)
    sheet.add_argument("--out", required=True, nargs=2, type=Path, help="the folders of the two judges")
    sheet.add_argument("--data", default=DATA)
    sheet.add_argument("--catalog", default=CATALOG)
    folder = sub.add_parser("folder")
    folder.add_argument("--key", required=True, type=Path)
    folder.add_argument("--out", required=True, type=Path)
    check = sub.add_parser("check")
    check.add_argument("--sheet", required=True, type=Path)
    check.add_argument("--answers", required=True, type=Path)
    judged = sub.add_parser("judged")
    judged.add_argument("--key", required=True, type=Path)
    judged.add_argument("--judges", required=True, nargs="+", type=Path, help="their folders, in the order of judging")
    judged.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    os.umask(0o077)                           # chat texts: for their owner only
    try:
        if a.cmd == "check":
            answers = read_answers(a.answers, _text(a.sheet))
            check_reasons(a.answers, answers)
            print(f"{len(answers)} sentences judged, nothing wrong in the two files")
        elif a.cmd == "folder":
            _prompt_made(write_folder(a.out, json.loads(_text(a.key)), a.key))
        elif a.cmd == "judged":
            text, differ = make_judged(json.loads(_text(a.key)), a.judges)
            if text is None:
                print(f"the judges differ on raised sentences ({', '.join(map(str, differ))}): a third judge is needed, an "
                      "`analyst`; make his folder with `folder`")
                return 1
            _write_new(a.out, text)
            print(f"judged list, for the ledger: SHA-256 {reading_sheets.sha(text)}: {a.out}")
            for pair in json.loads(text.split("\n")[0])["copies"]:
                print(f"equal answers: {pair}")
        else:
            results = [json.loads(_text(p)) for p in a.results]
            conversations = agent_record.load_turns(a.record, a.run_log)
            reads = reads_of(conversations, results)
            lists = lists_given(a.lists)
            if a.cmd == "raise":
                _refuse_unread(a.kind, conversations, reads)
                text = make_list(a.kind, reads, lists, _text(a.add) if a.add else "")
                _write_new(a.out, text)
                print(f"{text.count(chr(10))} lines, SHA-256 {reading_sheets.sha(text)}: {a.out}")
            else:
                _sheet(a, lists, reads, results)
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


def _sheet(a: argparse.Namespace, lists: list[Listed], reads: dict[Place, Read], results: list[dict]) -> None:
    if not lists:
        raise ValueError("--list is missing; the last one given is the one to judge")
    if a.out[0].resolve() == a.out[1].resolve():
        raise ValueError("the same folder is given twice")
    of = batch_of(lists[-1].kind)
    seed = next((r["seed"] for r in results if of in (None, (r["batch"], r["attempt"]))), 0)
    key = make_sheet(lists, reads, Scripts.load(a.data, a.catalog), seed)
    if key is None:
        print("the list is empty: there is no judging, and the tally needs no judged list for it")
        return
    for folder in a.out:
        reading_sheets.check_folders(folder, a.key.parent)
    _write_new(a.key, _json(key) + "\n")
    print(f"{len(key['items'])} sentences on the sheet")
    for folder in a.out:
        _prompt_made(write_folder(folder, key, a.key))


def _prompt_made(prompt: Path) -> None:
    print(f"start prompt {prompt}, SHA-256 {reading_sheets.sha(_text(prompt))}")


if __name__ == "__main__":
    sys.exit(main())
