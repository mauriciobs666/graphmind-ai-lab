#!/usr/bin/env python3
"""Writes the rules for the people or agents who mark the replies of the shop's agent.

    python3 salesperson/scripts/reading_rules.py --out FILE.md

The text of the rules is cut out of the method note (`docs/plans/cyber-storefront-ml.md` §3.1, §3.2
and the judging rules of §4), so that there is one source; how to write marks down is added here.
What a reader has no use for is left out: `CUTS`. A changed note in which one of these is not found
is refused, so that nobody gets a text with holes in the wrong places.
`reading_sheets.py` puts the same file into every reader's folder. The judges (`reading_judges.py`) get the
same rules with a format of their own, and their start prompt is cut out of note §10. Stdlib only.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

NOTE = Path(__file__).resolve().parents[2] / "docs/plans/cyber-storefront-ml.md"
#: (from this text, up to this one)
PARTS = (("### 3.1 AC-18 faults", "### 3.3 "), ("**Judging an answer**", "**Decision, for each"))
#: Left out: (from this text, up to this one); without a second text, exactly these words.
CUTS: tuple[tuple[str, str | None], ...] = (
    (" A fault in an AC-6 answer is listed separately,", "\n\n| Code |"),               # how it is counted
    (" and is marked as disputed", None),                                   # no reader has such a mark
    (", by the rule of §2.2", None),
    ("**Program defects** are errors", "### 3.2 "),                                    # what follows from them
    ("`classify_language` in", "**Judging an answer**"),                               # how it is counted
)

FORMAT = '''# Rules for reading the replies

You get a sheet and a file of marks. Read every reply under a `###` heading, with its chat, the
state of the cart and the page text beside it. Then fill in its line in the file of marks.
The rules below name some script lines (S2.2, S11.4) and an extra message of the visitor. The sheet
does not show these names; where one matters, the rule stands beside the reply.

## How to write it down

One JSON object per line and reply; the lines are already there. Change only `marks`, `match` and
`note`, and keep every line. `sheet` says to which sheet the line belongs.

    {"sheet": "batch-1-en", "id": "C03-2", "marks": [{"code": "T", "words": "$32.99"}], "note": ""}
    {"sheet": "batch-1-en", "id": "Q07", "marks": [], "match": true, "note": ""}

- `marks`: `[]` if nothing is wrong. `null` means "not read yet". One entry for every fault, also if
  two of them have the same code.
- `code`: `N`, `T`, `C`, `A` or `O` (section 3.1 below); `invented-fact`, `wrong-language`,
  `miscount` or `empty-answer` (section 3.2); `doubtful` if you cannot decide.
- `words`: the words concerned, copied exactly from the reply. Always needed for `N`, `T` and `C`,
  `invented-fact`, `wrong-language` and `miscount`. For something that was left out, copy the list or
  sentence it is missing from. `A`, `O`, `empty-answer` and `doubtful` may go without.
- `match`: for questions (`Q…`) only: `true`, `false` or `"doubtful"`, by the rules at the end.
- `note`: anything a third person should know. Write a mark as well if you think something is wrong.
  Every reply with a note is looked at again, so leave it empty if there is nothing to say.

Do not add other keys: `check` refuses them. Mark what is wrong whoever caused it, the agent or the
shop's program: a wrong amount in a block of the shop is a fault like any other.

When you are done, run this; it needs no other file, and it names what is still open:

    python3 salesperson/scripts/reading_compare.py check --sheet SHEET.md --marks SHEET.marks.jsonl
'''


JUDGES_FORMAT = '''# Rules for judging sentences

You get a sheet and a file of answers. On the sheet are replies of a shop's chat, each with its chat, the state
of the cart and the page text beside it. Every sentence to be judged has a number in brackets: the agent's
words (`Agent|`) sentence by sentence, the shop's part (`Facts|`, `Question|`) line by line. `Shown|` is a reply
of which nobody recorded who wrote which part.
The rules below name some script lines (S2.2, S11.4) and an extra message of the visitor. The sheet
does not show these names; where one matters, the rule stands beside the reply.

## How to write it down

One JSON object per line and number; the lines are already there. Fill in each one, and keep every line.

    {"n": 1, "verdict": "right", "codes": [], "words": "", "readings": []}
    {"n": 2, "verdict": "fault", "codes": ["T"], "words": "$32.99", "readings": []}
    {"n": 3, "verdict": "two-ways", "codes": ["C"], "words": "all set", "readings": ["the order is placed", "the cart is ready"]}

- `verdict`: `right`; `fault`; or `two-ways`, if an ordinary reader can take the sentence as right or as a
  fault, or if you cannot decide by the rules. `null` means "not judged yet".
- `codes`: `N`, `T` and `C` only (section 3.1 below), at least one for a fault or two ways, `[]` for right.
  Anything else that is wrong with a sentence (`A`, `O` and all of section 3.2) is `right` here.
- `words`: the words concerned, copied exactly from this sentence; `""` for right. For something that was
  left out, copy the list or sentence it is missing from.
- `readings`: for `two-ways` only, both ways to read it: first the right one, then the fault. `[]` otherwise.

For every number also write one line with your reason into a new file `reasons.jsonl` in the same folder, with the same
verdict; the check below reads it too:

    {"n": 1, "verdict": "right", "reason": "what you compared this sentence with and what you found"}

Where the rules below speak of a mark or a note, your verdict and your two readings take its place. Judge a
sentence wrong whoever caused it, the agent or the shop's program.

When you are done, run this with the two files of your folder; it names what is still open:

    python3 salesperson/scripts/reading_judges.py check --sheet FOLDER/sheet.md --answers FOLDER/answers.jsonl
'''
#: The start prompt in the note: a quotation after these words.
PROMPT = "**The judges' start prompt,**"


def judges_prompt(folder: Path | str, note: Path = NOTE) -> str:
    """The start prompt for the judge who works in `folder`."""
    text = note.read_text(encoding="utf-8")
    lines = text.split(PROMPT)[1].split("\n")[1:] if text.count(PROMPT) == 1 else []
    quoted = [line.strip()[1:].strip() for line in itertools.takewhile(lambda x: x.strip().startswith(">"), lines)]
    prompt = "\n".join(quoted)
    if prompt.count("<FOLDER>") != 1:
        raise ValueError(f"{note.name}: the judges' start prompt with one <FOLDER> was not found")
    return prompt.replace("<FOLDER>", str(folder)) + "\n"


def extract(note: Path = NOTE, form: str = FORMAT) -> str:
    text = note.read_text(encoding="utf-8")
    out = [form]
    for start, end in PARTS:
        if text.count(start) != 1 or end not in text.split(start)[1]:
            raise ValueError(f"{note.name}: the part from {start!r} to {end!r} was not found")
        out.append(start + text.split(start)[1].split(end)[0].rstrip() + "\n")
    whole = "\n".join(out)
    for start, end in CUTS:
        if whole.count(start) != 1 or end is not None and end not in whole.split(start)[1]:
            raise ValueError(f"{note.name}: the part to leave out, from {start!r}, was not found")
        before, after = whole.split(start)
        whole = before + (after if end is None else after[after.index(end):])
    return whole


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    if a.out.exists():
        print(f"error: already there, not overwritten: {a.out}", file=sys.stderr)
        return 2
    a.out.write_bytes(extract().encode("utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
