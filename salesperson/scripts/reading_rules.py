#!/usr/bin/env python3
"""Writes the rules for the people or agents who mark the replies of the shop's agent.

    python3 salesperson/scripts/reading_rules.py --out FILE.md

The text of the rules is cut out of the method note (`docs/plans/cyber-storefront-ml.md` §3.1, §3.2
and the judging rules of §4), so that there is one source; how to write marks down is added here.
What a reader has no use for is left out: `CUTS`. A changed note in which one of these is not found
is refused, so that nobody gets a text with holes in the wrong places.
`reading_sheets.py` puts the same file into every reader's folder. Stdlib only.
"""

from __future__ import annotations

import argparse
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


def extract(note: Path = NOTE) -> str:
    text = note.read_text(encoding="utf-8")
    out = [FORMAT]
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
