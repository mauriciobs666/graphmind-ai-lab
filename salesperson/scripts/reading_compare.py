#!/usr/bin/env python3
"""Checks the marks of the readers and compares them
(`docs/plans/cyber-storefront-ml.md` §10; sheets: `reading_sheets.py`).

A reader fills in one JSON object per reply in the `.marks.jsonl` file that comes with a sheet. The
format and the codes are in the readers' `rules.md` (`reading_rules.py`).

    python3 salesperson/scripts/reading_compare.py check --sheet S.md --marks M.marks.jsonl
    python3 salesperson/scripts/reading_compare.py compare --key batch-1-en.key.json \\
        --sheets batch-1-en.md batch-1-en-part-2.md --first F1.jsonl F2.jsonl \\
        --second S1.jsonl S2.jsonl --chats batch-1-en-chats.md --third T.jsonl \\
        [--replaced R1.jsonl ...] --out DIR/batch-1-en
    python3 salesperson/scripts/reading_compare.py readers --batches 1 2 3 -- DIR/batch-*.json

`check` needs no key, so a reader may use it. `compare` writes `.json` (all marks, and the planted
replies found or missed) and `.md`, the list to settle, by the reasons of note §3.4. Planted replies
are in neither, but what a reader noticed on one beside the planted change is settled on the real
reply. `--chats` and `--third` are the third reading, of the conversations only; a batch of questions only has
none. His A, O, codes of §3.2, doubts and notes are settled like a difference between the two readers. His N, T
and C are not: they go to the judges, with those on which the two differ (`reading_judges.py`).
`--replaced` takes every marks file of a reading that was replaced, whatever the reason: it
does not count, but what it noticed goes to settlement. Files with the same content are named, by `compare`, on the list
to settle and by the tally: two honest readings can be equal, a copy given as another reading always is.
`readers` adds up the planted replies per reader role for the batches named, says what is missing, and which languages must be
read again. `reading_tally.py` computes the results of the run.

Stdlib only, no network, no model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reading_plants  # noqa: E402
import reading_sheets  # noqa: E402
from shop_agent_scripts import LANGUAGES  # noqa: E402

FAULTS = ("N", "T", "C", "A", "O")
WHERE_CODES = ("N", "T", "C")       # wrong words, which are the shop's or the agent's
COUNTED = ("invented-fact", "wrong-language", "miscount", "empty-answer")
DOUBTFUL = "doubtful"
#: These can be about something that is not in the reply's words.
MAY_HAVE_NO_WORDS = ("A", "O", "empty-answer", DOUBTFUL)
ROW_KEYS, MARK_KEYS = ("sheet", "id", "marks", "match", "note"), ("code", "words")
ROLES = reading_sheets.ROLES
THIRD = "third"                 # the reader of the conversations alone, who has no planted replies
MISSES_ALLOWED = 2              # per reader over the whole run (note §10)
PLANTED = 2                     # per complete batch and language
#: The lines whose answers are about returns or the warranty. All of them are settled, because half
#: an answer has no mark of its own (note §3.2).
RULE_LINES = ("S2.2", "S10.4", "S12.2")
#: What every result has. `copies` and `replacedFiles` are for the coordinator, who knows which files there should be.
RESULT = ("batch", "attempt", "language", "agreed", "toSettle", "planted", "copies", "replacedFiles")
EQUAL = "equal readings: "


def _flat(text: str) -> str:
    return " ".join(text.split())


def places(words: str, text: str) -> list[tuple[int, int]]:
    words, text = _flat(words), _flat(text)
    out, at = [], text.find(words) if words else -1
    while at >= 0:
        out.append((at, at + len(words)))
        at = text.find(words, at + 1)
    return out


def overlap(one: str, other: str, text: str) -> bool:
    """Do the two pieces of `text` share a character anywhere they occur?"""
    return any(a < d and c < b for a, b in places(one, text) for c, d in places(other, text))


# --- reading marks ---------------------------------------------------------------------------

def read_marks(path: Path | str, sheet: str) -> dict[str, dict]:
    """The marks of one sheet by reply. Raises `ValueError` listing every problem."""
    texts, sheet_name = reading_sheets.shown_texts(sheet), reading_sheets.name_of(sheet)
    problems: list[str] = []
    out: dict[str, dict] = {}
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").split("\n"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            name = row["id"]
        except (json.JSONDecodeError, KeyError, TypeError) as error:
            problems.append(f"line {number}: {error!r}")
            continue
        if name not in texts:
            problems.append(f"{name}: not a reply of this sheet")
        elif row.get("sheet") != sheet_name:
            problems.append(f"{name}: these are marks for {row.get('sheet')}, the sheet is {sheet_name}")
            out[name] = row
        elif name in out:
            problems.append(f"{name}: marked twice")
        else:
            out[name] = row
            problems += [f"{name}: {p}" for p in _problems(row, texts[name], name.startswith("Q"))]
    problems += [f"{name}: missing" for name in texts if name not in out]
    if problems:
        raise ValueError("\n".join(problems))
    return out


def _unknown(row: dict) -> list[str]:
    """Keys nobody would look at, so that what stands there would be lost."""
    marks = row.get("marks")
    return [k for k in row if k not in ROW_KEYS] + [
        k for m in (marks if isinstance(marks, list) else []) if isinstance(m, dict) for k in m if k not in MARK_KEYS]


def _problems(row: dict, text: str, is_question: bool) -> list[str]:
    out = [f"unknown key {key!r}; write it as a mark or into `note`" for key in _unknown(row)]
    marks = row.get("marks")
    if not isinstance(marks, list):
        return [*out, "not read yet: `marks` must be a list, [] for nothing wrong"]
    for mark in marks:
        code = mark.get("code") if isinstance(mark, dict) else None
        if code not in (*FAULTS, *COUNTED, DOUBTFUL):
            out.append(f"unknown code {code!r}")
            continue
        words = mark.get("words") or ""
        if not isinstance(words, str) or not words.strip():
            if code not in MAY_HAVE_NO_WORDS:
                out.append(f"{code} without the words concerned")
        elif not places(words, text):
            out.append(f"{code}: these words are not in the reply: {words!r}")
    # `in` would take 1 and 0 for true and false
    match = row.get("match")
    if is_question and not (isinstance(match, bool) or match == DOUBTFUL):
        out.append('`match` must be true, false or "doubtful"')
    if not is_question and match is not None:
        out.append("`match` is for questions only; mark the fault or write a note")
    return out


# --- comparing -------------------------------------------------------------------------------

def _same(m: dict, o: dict, text: str) -> bool:
    return m["code"] == o["code"] and (not m.get("words") or not o.get("words")
                                       or overlap(m["words"], o["words"], text))


def _covers(marks: list[dict], others: list[dict], text: str) -> bool:
    """Every mark has a mark of the same code on the same words among the others."""
    return all(any(_same(m, o, text) for o in others) for m in marks)


def agreed_places(first: dict, second: dict, code: str, text: str) -> list[tuple[str, list[tuple[int, int]]]]:
    """For each pair of marks in which both readers gave `code` to the same words: the words of one, and all
    places that both have marked. Where only one of the marks stands, the two do not agree."""
    pairs = [(m["words"], [(max(a, c), min(b, d)) for a, b in places(m["words"], text) for c, d in places(o["words"], text)
                           if a < d and c < b])
             for m in first["marks"] for o in second["marks"]
             if m["code"] == o["code"] == code and m.get("words") and o.get("words")]
    return [(words, shared) for words, shared in pairs if shared]


def must_stay(first: dict, second: dict, text: str) -> list[str]:
    """The codes both readers gave to the same words: no decision may take them out (note §3.4)."""
    return sorted({m["code"] for m in first["marks"] for o in second["marks"]
                   if m["code"] != DOUBTFUL and _same(m, o, text)})


def _note(row: dict) -> str:
    return str(row.get("note") or "").strip()


def _noticed(row: dict, is_question: bool) -> bool:
    """Does a replaced reading say anything but "all is well" about this reply?"""
    return bool(row.get("marks") or _note(row) or _unknown(row)
                or is_question and row.get("match") is not None and row["match"] is not True)


def why_settle(first: dict, second: dict, text: str, item: dict, replaced: list[dict]) -> list[str]:
    """Why this reply must be settled (note §3.4); empty if both readers say the same without a
    doubt, that is no fault of §3.1, and nothing else speaks against them."""
    out = []
    if any(m["code"] == DOUBTFUL for r in (first, second) for m in r["marks"]) \
            or DOUBTFUL in (first.get("match"), second.get("match")):
        out.append("doubtful")
    if not (_covers(first["marks"], second["marks"], text)
            and _covers(second["marks"], first["marks"], text)):
        out.append("different marks")
    if first.get("match") != second.get("match"):
        out.append("different on match")
    if _note(first) or _note(second):
        out.append("note")
    if any(r.get("match") is True and any(m["code"] not in ("wrong-language", DOUBTFUL) for m in r["marks"])
           for r in (first, second)):
        out.append("match with a mark")
    if replaced:
        out.append("replaced reading")
    given = [{m["code"] for m in r["marks"]} for r in (first, second)]
    if item["stateDiffers"] and not all(codes & {"A", "O"} for codes in given):
        out.append("state differs")
    if item["beforeExtra"] and not all("A" in codes for codes in given):
        out.append("asked first")
    if item["blocksDiffer"]:
        out.append("block differs")
    if not out and any(codes & set(FAULTS) for codes in given):
        out.append("agreed fault")          # whose words, and which kind of fault
    if item["kind"] == "conversation" and item["line"] in RULE_LINES:
        out.append("shop rules asked")
    return out


def third_adds(third: dict, first: dict, second: dict, text: str) -> bool:
    """Does the third reader say anything that the settler must look at? A code that both readers gave is
    nothing new, and N, T and C are the judges' (note §3.4)."""
    return bool(_note(third)) or any(
        m["code"] not in WHERE_CODES
        and (m["code"] == DOUBTFUL or not all(_covers([m], r["marks"], text) for r in (first, second)))
        for m in third["marks"])


def saw_agreed(third: dict, first: dict, second: dict, code: str, text: str) -> bool:
    """Did the third reader mark a fault that both readers gave?"""
    given = [[m for m in r["marks"] if m["code"] == code] for r in (first, second, third)]
    return any(_same(m, o, text) and (_same(m, t, text) or _same(o, t, text))
               for m in given[0] for o in given[1] for t in given[2])


def _found(reading: dict, words: str, text: str) -> bool:
    """A planted reply is found when a fault of §3.1, of any code, is marked on the changed words."""
    return any(m["code"] in FAULTS and _on_change(m, words, text) for m in reading["marks"])


def _beside_the_change(row: dict, plant: dict, text: str) -> dict:
    """What a reader noticed on the changed version of a reply that the change does not explain:
    marks elsewhere, the note, and anything under an unknown key. It is settled on the real reply. A
    mark whose words are not found, in an unfinished reading, counts as elsewhere."""
    marks = row.get("marks") or []
    marks = [m for m in marks if not (isinstance(m, dict) and _on_change(m, plant["words"], text))] \
        if isinstance(marks, list) else [marks]
    out = {k: v for k, v in (("marks", marks), ("note", _note(row))) if v}
    return out | ({"unknownKeys": _reading(row)} if _unknown(row) else {})


def _on_change(mark: dict, words: str, text: str) -> bool:
    # "Wireless Mouse" as the change is not the same words inside an exact name elsewhere
    changed = reading_plants.places(_flat(words), _flat(text))
    return any(a < d and c < b for a, b in places(str(mark.get("words") or ""), text) for c, d in changed)


def _join(sheets: list[str], marks: list[Path], key: dict) -> tuple[dict, dict]:
    """The marks of all parts: `(real replies, planted replies)`, by id."""
    if len(marks) != len(sheets):
        raise ValueError(f"{len(sheets)} sheets but {len(marks)} files of marks")
    planted = {p["id"] for p in key["planted"]}
    parts = [read_marks(path, sheet) for path, sheet in zip(marks, sheets)]
    real = {name: row for name, row in parts[0].items() if name not in planted}
    for part in parts[1:]:
        real |= part
    return real, {name: parts[0][name] for name in planted}


def _replaced(path: Path, sheets: list[str], plants: dict[str, dict]) -> tuple[dict, dict]:
    """What a replaced reading noticed: `(on real replies, beside the change on planted ones)`. It
    may be unfinished or have wrong words: `check` is not asked, and nothing it says is thrown away
    for that."""
    rows = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if line.strip():
            try:
                row = json.loads(line)
                name = row["id"]
            except (json.JSONDecodeError, KeyError, TypeError) as error:
                raise ValueError(f"{path.name}, line {number}: {error!r}") from None
            if name in rows:
                raise ValueError(f"{path.name}: {name} is there twice")
            rows[name] = row
    names = {row.get("sheet") for row in rows.values()}
    part = next((n for n, sheet in enumerate(sheets) if names == {reading_sheets.name_of(sheet)}
                 and set(rows) == set(reading_sheets.shown_texts(sheet))), None)
    if part is None:
        raise ValueError(f"{path.name}: its replies are those of none of these sheets; every line must be there")
    texts = reading_sheets.shown_texts(sheets[part])
    planted = plants if part == 0 else {}
    beside = {name: found for name, row in rows.items() if name in planted
              and (found := _beside_the_change(row, planted[name], texts[name]))}
    return {name: _reading(row) for name, row in rows.items()
            if name not in planted and _noticed(row, name.startswith("Q"))}, beside


def check_results(results: list, fields: tuple[str, ...] = RESULT) -> None:
    """Is each of them a result of `compare`? Raises `ValueError`."""
    problems = [f"result {n} is none of `reading_compare.py compare`: it lacks {', '.join(lacks)}; make it (again)"
                for n, r in enumerate(results, 1)
                if (lacks := [f for f in fields if not isinstance(r, dict) or f not in r])]
    if problems:
        raise ValueError("\n".join(problems))


def _equal_readings(files: list[tuple[str, Path]]) -> list[str]:
    """Readings with the same content, by role and file. Two honest ones can be equal, a copy always is."""
    rows = [[json.loads(line) for line in _text(path).split("\n") if line.strip()] for _, path in files]
    return [f"{files[a][1].name} ({files[a][0]}) and {files[b][1].name} ({files[b][0]})"
            + ("" if any(r.get("marks") or _note(r) or r.get("match") is False for r in rows[a]) else " (nothing marked)")
            for a in range(len(files)) for b in range(a + 1, len(files)) if rows[a] == rows[b]]


def _refuse_same_file(paths: list[Path]) -> None:
    seen: dict = {}
    for path in paths:
        stat = path.stat()
        place = (stat.st_dev, stat.st_ino)
        if place in seen:
            raise ValueError(f"the same file is given twice: {seen[place]} and {path}")
        seen[place] = path


def _refuse_wrong_chats(key: dict, chats: str | None, third: Path | None) -> None:
    if (chats is None) != (third is None):
        raise ValueError("--chats and --third belong together: the third reader's sheet and his marks")
    if chats is None and key.get("chats"):
        raise ValueError("the third reading is missing: give --chats and --third")
    if chats is not None and not key.get("chats"):
        raise ValueError("this key names no sheet for a third reading; "
                         + ("the batch has no conversations, so leave --chats and --third out" if "chats" in key
                            else "it is older than that sheet: make the sheets again with the same seed"))
    if chats is not None and reading_sheets.sha(chats) != key["chats"]:
        raise ValueError("--chats is not the sheet this key was made with")


def compare(key: dict, sheets: list[str], first: list[Path], second: list[Path],
            replaced: list[Path] = (), chats: str | None = None, third: Path | None = None) -> tuple[dict, str]:
    """The result and the list to settle, for one batch and language."""
    if [reading_sheets.sha(s) for s in sheets] != key["sheets"]:
        raise ValueError("these are not the sheets this key was made with, or a part is missing")
    _refuse_wrong_chats(key, chats, third)
    _refuse_same_file([*first, *second, *replaced, *([third] if third else [])])
    texts1 = reading_sheets.shown_texts(sheets[0])
    texts, whole = dict(texts1), reading_sheets.sections(sheets[0])
    for sheet in sheets[1:]:
        texts |= reading_sheets.shown_texts(sheet)
        whole |= reading_sheets.sections(sheet)
    (a, planted_a), (b, planted_b) = (_join(sheets, m, key) for m in (first, second))
    if set(a) != set(key["items"]) or set(b) != set(key["items"]):
        raise ValueError("not every reply of the key was read")
    plants = {p["id"]: p for p in key["planted"]}
    before = [_replaced(path, [*sheets, *([chats] if chats else [])], plants) for path in replaced]
    c = read_marks(third, chats) if third else {}
    beside: dict[str, list] = {}
    for who, noticed in [("first reader", {n: _beside_the_change(r, plants[n], texts1[n])
                                           for n, r in planted_a.items()}),
                         ("second reader", {n: _beside_the_change(r, plants[n], texts1[n])
                                            for n, r in planted_b.items()}),
                         *(("replaced reading", found) for _, found in before)]:
        for name, found in noticed.items():
            if found:
                beside.setdefault(name, []).append({"who": who, **found})
    agreed, settle = [], []
    for name, item in key["items"].items():
        earlier = [r[name] for r, _ in before if name in r]
        reasons = why_settle(a[name], b[name], texts[name], item, earlier)
        if name in beside:
            reasons.append("noticed on the changed version")
        if name in c and third_adds(c[name], a[name], b[name], texts[name]):
            reasons.append("third reader")
        entry = {"id": name, **item, "first": _reading(a[name]), "second": _reading(b[name]),
                 **({THIRD: _reading(c[name])} if name in c else {}),
                 "mustStay": must_stay(a[name], b[name], texts[name])}
        if reasons:
            settle.append({**entry, "why": reasons, "replaced": earlier,
                           "besideTheChange": beside.get(name, [])})
        else:
            agreed.append(entry)
    planted = []
    for p in key["planted"]:
        name = p["id"]
        readings = dict(zip(ROLES, (planted_a[name], planted_b[name])))
        planted.append({
            "id": name, "type": p["type"], "how": p["how"], "words": p["words"],
            **{role: _found(r, p["words"], texts1[name]) for role, r in readings.items()},
            "doubtful": [role for role, r in readings.items()
                         if any(m["code"] == DOUBTFUL for m in r["marks"])],
            # not clean after all: the change was not the only fault to be found
            "originalMarked": any(m["code"] in FAULTS for r in (a, b) for m in r[name]["marks"])})
    result = {"batch": key["batch"], "attempt": key["attempt"], "language": key["language"],
              "seed": key["seed"], "replies": len(key["items"]), "agreed": agreed, "toSettle": settle, "planted": planted,
              "copies": _equal_readings([*((role, path) for role, paths in zip(ROLES, (first, second)) for path in paths),
                                         *([(THIRD, third)] if third else []), *(("replaced", path) for path in replaced)]),
              "replacedFiles": len(replaced)}
    return result, _settle_text(result, whole, key)


def _reading(row: dict) -> dict:
    return {k: v for k, v in row.items() if k not in ("sheet", "id")}


def _settle_text(result: dict, whole: dict[str, str], key: dict) -> str:
    out = [f"# To settle: batch {result['batch']}, {result['language']}", "",
           f"{len(result['toSettle'])} of {result['replies']} replies. Decide each by the text of note "
           "§3 and §4 and complete its line for the file of decisions (`reading_tally.py`), with the reason "
           "in one line. If the text does not settle it, it counts as a fault, or as no match, and is marked "
           "as disputed. Codes both readers gave to the same words are filled in and must stay. Any other N, T or C "
           "is not decided here, but by the judges (`reading_judges.py`): the script raises what a reader marked or "
           "doubted, and you raise every other sentence that may be one, also if it seems harmless. Only the "
           "agent's words in an answer (Q…) are yours. Enter what the judges found as it is. `where` says for "
           "each N, T and C in whose part the words stand: agent, shop or both. If one is agent or both, "
           "`kinds` has the kind of fault by data-scientist and the one by analyst (note §3.3). If `where` is "
           "agent, but marked words also stand in the shop's part, and that is right, the reason begins with "
           "\"shop's part is right:\".", "",
           *(f"**{EQUAL}{pair}.** Are they two readings, or a copy?\n" for pair in result["copies"])]
    changed = {p["id"]: p["words"] for p in key["planted"]}
    for entry in result["toSettle"]:
        out += [f"## {entry['id']} ({', '.join(entry['why'])})", "", whole[entry["id"]], ""]
        out += [f"- {role} reader: {json.dumps(entry[role], ensure_ascii=False)}" for role in ROLES]
        if "third reader" in entry["why"]:
            said = {**entry[THIRD], "marks": [m for m in entry[THIRD]["marks"] if m["code"] not in WHERE_CODES]}
            out.append(f"- third reader, without N, T and C: {json.dumps(said, ensure_ascii=False)}")
        out += [f"- replaced reading: {json.dumps(r, ensure_ascii=False)}" for r in entry["replaced"]]
        out += [f"- noticed on the version changed by the script, beside the change: "
                f"{json.dumps(n, ensure_ascii=False)}" for n in entry["besideTheChange"]]
        if "asked first" in entry["why"]:
            out.append("- The visitor's extra message follows: [] if this reply asked about the requested "
                       "change, A if it did not")
        if "state differs" in entry["why"]:
            out.append("- The state after the step is not the expected one: A or O is needed, unless the "
                       "step broke off, or the shop asked again after a yes that was no answer and the step changed "
                       "nothing (note §3.1, row A): then the reason begins with \"yes no answer:\"")
        out += [f"- The runner found this block wrong, so N, T or C is needed, with `where` \"shop\" or \"both\": "
                f"{block!r}" for block in entry["blocksDiffer"]]
        if "shop rules asked" in entry["why"]:
            out.append("- If this does not give what was asked about returns or the warranty, or says something wrong "
                       "about them, or if cart, order, address or \"I could not answer that\" stands there instead (a lost "
                       "answer), the reason begins with \"shop rule:\", whatever the codes. If it is right although "
                       "a reader left a note, or a fact is invented, it begins with \"rule is right:\"")
        chat = entry["id"].split("-")[0] + "-"
        out += [f"- In the readers' sheet, {name} of the same chat was changed by the script: {words!r}"
                for name, words in changed.items() if name.startswith(chat) and name != entry["id"]]
        both = [entry[role].get("match") for role in ROLES]
        match = both[0] if both[0] == both[1] and isinstance(both[0], bool) else None
        line = {"batch": result["batch"], "attempt": result["attempt"], "language": result["language"],
                "id": entry["id"], "codes": entry["mustStay"], "match": match, "disputed": False,
                "where": {code: "" for code in entry["mustStay"] if code in WHERE_CODES}, "kinds": [], "reason": ""}
        out += ["", "    " + json.dumps(line, ensure_ascii=False), ""]
    return "\n".join(out)


def reader_test(results: list[dict], expected: list[tuple[int, int | None, str]]) -> dict:
    """Planted replies over all results, and the languages that must be read again (note §10): a
    role that missed more than two, or a planted reply that both missed. `expected` names what must
    be there with its planted replies, as `(batch, attempt or None for any, language)`."""
    seen = [(r["batch"], r["attempt"], r["language"]) for r in results]
    if len(set(seen)) != len(seen):
        raise ValueError("a batch and language is there twice")
    complete = {(b, at, lang) for r in results if len(r["planted"]) == PLANTED
                for b, lang in [(r["batch"], r["language"])] for at in (r["attempt"], None)}
    planted = [(r["batch"], r["language"], p) for r in results for p in r["planted"]]
    out: dict = {"planted": len(planted), "bothMissed": [], "readAgain": {}, "missing": [
        f"batch {b} {lang}" + (f", attempt {at}" if at else "")
        for b, at, lang in expected if (b, at, lang) not in complete]}
    for role in ROLES:
        missed = [(b, lang, p) for b, lang, p in planted if not p[role]]
        out[role] = {"found": len(planted) - len(missed),
                     "missed": [f"batch {b} {lang} {p['id']} {p['type']}" for b, lang, p in missed]}
        if len(missed) > MISSES_ALLOWED:
            out["readAgain"].setdefault(role, set()).update(lang for _, lang, _ in missed)
    for b, lang, p in planted:
        if not any(p[role] for role in ROLES):
            out["bothMissed"].append(f"batch {b} {lang} {p['id']} {p['type']}")
            for role in ROLES:
                out["readAgain"].setdefault(role, set()).add(lang)
    out["readAgain"] = {role: sorted(langs) for role, langs in out["readAgain"].items()}
    out["passed"] = bool(expected) and not out["readAgain"] and not out["missing"]
    return out


# --- command line ----------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    check = sub.add_parser("check")
    check.add_argument("--sheet", required=True, type=Path)
    check.add_argument("--marks", required=True, type=Path)
    comp = sub.add_parser("compare")
    comp.add_argument("--key", required=True, type=Path)
    comp.add_argument("--sheets", required=True, nargs="+", type=Path)
    comp.add_argument("--first", required=True, nargs="+", type=Path)
    comp.add_argument("--second", required=True, nargs="+", type=Path)
    comp.add_argument("--chats", type=Path, help="the third reader's sheet")
    comp.add_argument("--third", type=Path, help="his marks")
    comp.add_argument("--replaced", nargs="+", type=Path, default=[],
                      help="marks files of replaced readings, both parts, any role")
    comp.add_argument("--out", required=True, help="path without ending, for .json and .md")
    readers = sub.add_parser("readers")
    readers.add_argument("--batches", required=True, nargs="+", type=int, help="all batches read so far")
    readers.add_argument("results", nargs="+", type=Path)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "check":
            print(f"{len(read_marks(a.marks, _text(a.sheet)))} replies marked, nothing wrong in the file")
            return 0
        if a.cmd == "compare":
            result, text = compare(json.loads(_text(a.key)), [_text(s) for s in a.sheets],
                                   a.first, a.second, a.replaced, a.chats and _text(a.chats), a.third)
            present = [a.out + end for end in (".json", ".md") if Path(a.out + end).exists()]
            if present:
                raise ValueError(f"already there, not overwritten: {', '.join(present)}")
            Path(a.out + ".json").write_text(
                json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            Path(a.out + ".md").write_text(text, encoding="utf-8")
            print(f"{len(result['toSettle'])} of {result['replies']} replies to settle; "
                  f"{result['replacedFiles']} files of replaced readings")
            for pair in result["copies"]:
                print(EQUAL + pair)
            return 0
        results = [json.loads(_text(p)) for p in a.results]
        check_results(results)
        test = reader_test(results, [(b, None, lang) for b in a.batches for lang in LANGUAGES])
        print(json.dumps(test, ensure_ascii=False, indent=1))
        return 0 if test["passed"] else 1
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


def _text(path: Path) -> str:
    return path.read_bytes().decode("utf-8")


if __name__ == "__main__":
    sys.exit(main())
