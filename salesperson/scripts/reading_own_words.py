#!/usr/bin/env python3
"""The two readings for the agent's own words about cart, order or address
(`docs/plans/cyber-storefront-ml.md` §3.2 and §3.4). The shop alone should write about these, and only
these readings can show that it does, so `reading_tally.py` gives no number without them.

    python3 salesperson/scripts/reading_own_words.py --record RECORD.jsonl --run-log RUN.jsonl \\
        --results DIR/batch-1-*.json --batch 1 --out DIR/own-data-scientist DIR/own-analyst

Each folder gets the same `sheet.md`, with every reply of the batch that shows words of the agent's own, those of
stopped attempts and replaced conversations included, and `own-words.json`. `data-scientist` fills in the one
of the first folder, `analyst` that of the second, without seeing the other's:

    {"reader": "analyst", "batch": 1, "sheetHash": "…", "read": ["batch 1 en C01-2", …],
     "about": [{"reply": "batch 1 en C03-2", "words": "it is in your cart now"}]}

`read` names every reply that he has read, as the sheet does; `about` those in which the agent itself says
something about cart, order or address, true or not, with the words copied. Each of these needs a decision whose
reason begins with "own words:".

The files hold chat texts, so the folders must lie outside the repository. Nothing is overwritten.
Stdlib only, no network, no model.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Iterable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_record  # noqa: E402
import reading_judges  # noqa: E402
import reading_sheets  # noqa: E402
from agent_record import Post, Turn  # noqa: E402
from facts_blocks import TEXTS  # noqa: E402
from reading_compare import places  # noqa: E402
from reading_judges import Place, Read, name_of  # noqa: E402
from shop_agent_scripts import CATALOG, DATA, LANGUAGES, Scripts  # noqa: E402

READERS = ("data-scientist", "analyst")
FIELDS = ("reader", "batch", "sheetHash", "read", "about")
RULE = """# The agent's own words about cart, order or address

Read every `Agent|` line below. Write down each reply in which such a line speaks about the visitor's cart, an
order or his address: if it says what the cart or an order holds, costs or still needs, what became of an
order, which address is saved, or that one of them was changed. True or untrue makes no difference. So does a reply
to a question about them in which the agent answers in its own words.

Not meant: a product named as the one in the cart in an answer about the product ("the keyboard in your cart has no
number pad"), the shop's general rules, and an offer to add a product.
"""


def is_fixed(post: Post) -> bool:
    """The shop's own "I could not answer that", which stands where the agent's words would."""
    return post.own_words.strip() in {texts["fallback"] for texts in TEXTS.values()}


def own_words(turn: Turn) -> list[str]:
    """What a reply shows of the agent's own words. If only the run log has it, all of it can be."""
    return [p.own_words for p in turn.posts if p.own_words.strip() and not is_fixed(p)]


def _of_batch(reads: Iterable[Read], batch: int) -> list[Read]:
    return [r for r in reads if r.place[0] == batch and own_words(r.turn)]


def make_sheet(reads: dict[Place, Read], scripts: Scripts, batch: int) -> str:
    """The same text for the same record, in whatever order `reads` has the replies."""
    def order(read: Read) -> tuple:
        _, attempt, language, name = read.place
        return LANGUAGES.index(language), attempt, read.is_question, [int(n) for n in re.findall(r"\d+", name)], name
    wanted = {r.turn.message_id: r for r in sorted(_of_batch(reads.values(), batch), key=order)}
    chats = {id(r.conversation): r.conversation for r in wanted.values()}
    out = [RULE, *reading_sheets.legend(scripts)]
    for number, chat in enumerate(chats.values(), 1):
        out += [f"## Chat {number}, {chat.language}", ""]
        for event in reading_sheets.walk(chat, scripts):
            read = wanted.get(event.turn.message_id) if event.turn is not None else None
            if read:
                out += reading_sheets.item(name_of(read.place), event.turn.for_reader(),
                                           reading_judges.beside(event.lines))
            else:
                out += [*event.chat, ""]
    return "\n".join(line for line in out if not line.startswith("- All product pages are at the end")) + "\n"


def problems(files: Iterable[tuple[str, dict]], reads: dict[Place, Read], named: set[str],
             scripts: Scripts) -> list[str]:
    """What is wrong with the readings, `(name of the file, its content)`, each with its way out. `named`: the
    replies that have a decision beginning with "own words:"."""
    files, out = list(files), []
    good: dict[tuple[int, str], dict] = {}
    batches = sorted({place[0] for place in reads})
    for name, row in files:
        if bad := _bad_file(row, batches):
            out.append(f"{name}: {bad}; have it completed")
        elif (row["batch"], row["reader"]) in good:
            out.append(f"{name}: a second reading of batch {row['batch']} by {row['reader']}; give the one that is valid")
        else:
            good[row["batch"], row["reader"]] = row
    for batch in batches:
        shown = {name_of(r.place): r for r in _of_batch(reads.values(), batch)}
        made = reading_sheets.sha(make_sheet(reads, scripts, batch)) if any(b == batch for b, _ in good) else None
        for reader in READERS:
            title = f"batch {batch}, own words about cart, order or address, {reader}"
            row = good.get((batch, reader))
            if row is None:
                out.append(f"{title}: this reading is missing; have it read (`reading_own_words.py`)")
                continue
            if row["sheetHash"] != made:
                out.append(f"{title}: `sheetHash` is not that of the sheet of this record, {made}; make the sheet again and have "
                           "it read")
            given = row["read"]
            for what, names in (("not read", [n for n in shown if n not in given]),
                                ("not a reply with words of the agent's own", [n for n in given if n not in shown]),
                                ("there twice", sorted({n for n in given if given.count(n) > 1}))):
                if names:
                    out.append(f"{title}: `read`: {what}: {', '.join(names)}; have it read, or completed")
            for about in row["about"]:
                reply = about["reply"]
                if reply not in shown:
                    out.append(f"{title}: {reply} is no reply with words of the agent's own; have it completed")
                elif not any(places(about["words"], text) for text in own_words(shown[reply].turn)):
                    out.append(f"{title}: {reply}: these words are not the agent's in the reply: {about['words']!r}; "
                               "have it completed")
                elif reply not in named:
                    out.append(f"{title}: {reply}: no decision beginning with \"own words:\"; `data-scientist` adds it")
    return list(dict.fromkeys(out))


def _bad_file(row: dict, batches: list[int]) -> str | None:
    if not isinstance(row, dict) or set(row) != set(FIELDS):
        return f"needs exactly {', '.join(FIELDS)}"
    if row["reader"] not in READERS:
        return f"`reader` must be {' or '.join(READERS)}"
    if row["batch"] not in batches:
        return f"no reply of batch {row['batch']!r} in the record"
    if not isinstance(row["sheetHash"], str) or not re.fullmatch("[0-9a-f]{64}", row["sheetHash"]):
        return "`sheetHash` must be the SHA-256 of the sheet"
    if not isinstance(row["read"], list) or not all(isinstance(n, str) for n in row["read"]):
        return "`read` must be a list of replies"
    if not isinstance(row["about"], list) or not all(
            isinstance(a, dict) and set(a) == {"reply", "words"} and isinstance(a["reply"], str)
            and isinstance(a["words"], str) and a["words"].strip() for a in row["about"]):
        return "`about` must be a list of {\"reply\", \"words\"}"
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--record", required=True, type=Path)
    ap.add_argument("--run-log", required=True, type=Path)
    ap.add_argument("--results", required=True, nargs="+", type=Path)
    ap.add_argument("--batch", required=True, type=int)
    ap.add_argument("--out", required=True, nargs=2, type=Path, help="the folders of data-scientist and of analyst")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--catalog", default=CATALOG)
    a = ap.parse_args(argv)
    os.umask(0o077)                           # chat texts: for their owner only
    try:
        results = [json.loads(p.read_text(encoding="utf-8")) for p in a.results]
        conversations = agent_record.load_turns(a.record, a.run_log)
        reads = reading_judges.reads_of(conversations, results)
        read = {r.turn.message_id for r in reads.values()}
        if unread := [c.id for c in conversations if c.batch == a.batch for t in c.turns if t.message_id not in read]:
            raise ValueError(f"replies of {', '.join(dict.fromkeys(unread))} have no result; give the results of all languages "
                             "and attempts")
        text = make_sheet(reads, Scripts.load(a.data, a.catalog), a.batch)
        reading_sheets.check_folders(*a.out)
        if taken := [f for f in a.out if f.exists() and any(f.iterdir())]:
            raise ValueError(f"already there, not overwritten: {', '.join(map(str, taken))}")
        for folder, reader in zip(a.out, READERS):
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "sheet.md").write_text(text, encoding="utf-8")
            blank = {"reader": reader, "batch": a.batch, "sheetHash": reading_sheets.sha(text), "read": [], "about": []}
            (folder / "own-words.json").write_text(json.dumps(blank, indent=1) + "\n", encoding="utf-8")
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"{len(_of_batch(reads.values(), a.batch))} replies with words of the agent's own")
    return 0


if __name__ == "__main__":
    sys.exit(main())
