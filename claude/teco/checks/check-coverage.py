#!/usr/bin/env python3
"""Coverage probe of the teco playbooks (plan s3).

Each `##` section of a playbook names its event(s) on one `Event:` line, ended
by a blank line or the section (coordgraph keeps only that line out of the
mirrored text, so a wrapped one would be indexed). Every
such event must be listed on a teco.md pointer line

    Playbook `claude/teco/playbooks/<name>.md` at: <event>; <event>; ...

and each hook-delivered playbook must keep its selectors.tsv rows (six
tab-separated columns) with the label of the plan's delivery table; an Agent
row's matcher must also match every role its events name. No other matcher or
predicate behaviour is checked here: test-inject-playbook.sh owns that.
Events of pointer playbooks, delegate-recovery's pointer events and the
POINTER_ONLY events have no row.

The expected events are read from the playbooks, so one event deleted from a
playbook's `Event:` line and its pointer together is seen only if it is in
POINTER_ONLY: neither line is a sentence check-mapping.py maps. That check does
see a deleted section, while it is run.

    check-coverage.py [--root DIR]
    check-coverage.py --mutants      delete each event from either place, wrap each Event
                                   line; each must go red
"""
import argparse
import glob
import os
import re
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
TECO = "claude/teco/teco.md"
BOOKS = "claude/teco/playbooks"

# Delivery table of the plan s3, held here so that deleting a row cannot turn a
# hook-delivered event into a pointer-only one: (playbook, tool) -> event label.
HOOKS = {
    ("integration-commit", "Bash"): "git commit",
    ("ledger", "Bash"): "ledger write",
    ("ledger", "Edit|Write"): "ledger write",
    ("ccg-impact-brief", "Agent"): "Agent dispatch",
    ("mutation-testing", "Agent"): "Agent dispatch",
    ("delegate-recovery", "SendMessage"): "SendMessage",
}
# Hooked playbooks whose section events are the hook's own event.
EVENT_IS_HOOK = {"integration-commit", "ledger", "ccg-impact-brief", "mutation-testing"}
# Events of a hooked playbook that no selectors.tsv row can name.
POINTER_ONLY = {
    ("mutation-testing", "mutating an argument or clearing a surviving mutant at integration"),
}
POINTER = re.compile(r"^\s*Playbook `claude/teco/playbooks/([\w-]+)\.md` at: (.+?)\.?\s*$")


def read(root, rel):
    with open(os.path.join(root, rel), encoding="utf-8") as fh:
        return fh.read()


def load(root):
    books = {}
    for path in sorted(glob.glob(os.path.join(root, BOOKS, "*.md"))):
        books[os.path.basename(path)[:-3]] = read(root, os.path.relpath(path, root))
    return books, read(root, TECO), read(root, BOOKS + "/selectors.tsv")


def clean(event):
    return re.sub(r"\s+", " ", event.replace("`", "")).strip().rstrip(".")


def check(books, teco, selectors):
    errors = []
    pointers = {}
    for line in teco.split("\n"):
        m = POINTER.match(line)
        if m:
            pointers.setdefault(m.group(1), set()).update(clean(e) for e in m.group(2).split(";"))
    rows = {}
    for line in selectors.split("\n"):
        if not line or line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) != 6:
            errors.append("selectors.tsv: not six columns: %s" % line[:60])
            continue
        rows[(cols[0], cols[1])] = (cols[2], cols[3])
    for key, label in HOOKS.items():
        if key not in rows:
            errors.append("selectors.tsv: no row for %s on %s" % key)
        elif rows[key][1] != label:
            errors.append("selectors.tsv: %s on %s: label %r, not %r" % (key + (rows[key][1], label)))
    for key in rows:
        if key not in HOOKS:
            errors.append("selectors.tsv: %s on %s is not in the probe's delivery table" % key)
        elif key[0] not in books:
            errors.append("selectors.tsv: no playbook file for %s" % key[0])
    for name in pointers:
        if name not in books:
            errors.append("teco.md: pointer to a missing playbook %s" % name)
    seen = set()
    for name, text in books.items():
        for section in re.split(r"^## ", text, flags=re.M)[1:]:
            title = section.split("\n")[0]
            m = re.search(r"^Event: (.+)$", section, flags=re.M)
            if not m:
                errors.append("%s: section without an Event line: %s" % (name, title))
                continue
            rest = section[m.end():]
            if rest.strip() and not rest.startswith("\n\n"):
                errors.append("%s: Event line not followed by a blank line: %s" % (name, title))
            for raw in m.group(1).split(";"):
                event = clean(raw)
                seen.add((name, event))
                if event not in pointers.get(name, set()):
                    errors.append("%s: event %r is on no teco.md pointer line (%s)" % (name, event, title))
                if name not in EVENT_IS_HOOK or (name, event) in POINTER_ONLY:
                    continue
                for (book, tool), label in HOOKS.items():
                    if book != name:
                        continue
                    if not event.startswith(label):
                        errors.append("%s: event %r is not the hook's %r" % (name, event, label))
                    elif tool == "Agent" and (book, tool) in rows:
                        for role in re.findall(r"`([\w-]+)`", raw.split(" to ", 1)[-1]):
                            if not re.search(rows[(book, tool)][0], role):
                                errors.append("%s: matcher misses %s (%s)" % (name, role, title))
    for name, event in sorted(POINTER_ONLY - seen):
        errors.append("%s: no section names the pointer-only event %r" % (name, event))
    return errors


def mutants(books, teco, selectors):
    """(label, mutated inputs): one event deleted from either place, one Event line wrapped."""
    for name, text in books.items():
        for m in re.finditer(r"^Event: .+$", text, flags=re.M):
            cut = dict(books)
            cut[name] = text[:m.end()] + "\nwrapped" + text[m.end():]
            yield ("%s: wrap %s" % (name, m.group(0)[:60]), (cut, teco, selectors))
    lines = teco.split("\n")
    for i, line in enumerate(lines):
        m = POINTER.match(line)
        if not m:
            continue
        events = m.group(2).split(";")
        for j, event in enumerate(events):
            rest = events[:j] + events[j + 1:]
            new = line[:m.start(2)] + ";".join(rest) + "."
            yield ("teco.md: %s: drop %s" % (m.group(1), clean(event)),
                   (books, "\n".join(lines[:i] + [new] + lines[i + 1:]), selectors))
        yield ("teco.md: drop the %s pointer line" % m.group(1),
               (books, "\n".join(lines[:i] + lines[i + 1:]), selectors))
    for name, event in sorted(POINTER_ONLY):
        cut = dict(books)
        cut[name] = books[name].replace("; " + event, "")
        yield ("%s: drop %s from the playbook" % (name, event), (cut, teco, selectors))
    rows = selectors.split("\n")
    for i, row in enumerate(rows):
        if not row or row.startswith("#"):
            continue
        cols = row.split("\t")
        yield ("selectors.tsv: drop %s on %s" % (cols[0], cols[1]),
               (books, teco, "\n".join(rows[:i] + rows[i + 1:])))
        for role in re.findall(r"[\w-]+", cols[2]) if cols[1] == "Agent" else []:
            new = "\t".join(cols[:2] + [cols[2].replace(role, "nobody")] + cols[3:])
            yield ("selectors.tsv: drop %s from %s" % (role, cols[0]),
                   (books, teco, "\n".join(rows[:i] + [new] + rows[i + 1:])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=REPO)
    ap.add_argument("--mutants", action="store_true")
    args = ap.parse_args()
    inputs = load(args.root)
    errors = check(*inputs)
    for e in errors:
        print("FAIL  " + e)
    sections = sum(len(re.findall(r"^## ", t, flags=re.M)) for t in inputs[0].values())
    print("%d playbooks, %d sections: %s" % (len(inputs[0]), sections,
                                            "RED, %d error(s)" % len(errors) if errors else "green"))
    if errors or not args.mutants:
        return 1 if errors else 0
    total = survivors = 0
    for label, mutated in mutants(*inputs):
        total += 1
        if not check(*mutated):
            survivors += 1
            print("SURVIVED  " + label)
    print("mutants: %d, %d survived" % (total, survivors))
    return 1 if survivors else 0


if __name__ == "__main__":
    sys.exit(main())
