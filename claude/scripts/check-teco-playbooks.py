#!/usr/bin/env python3
"""audit-team.sh check 16: teco's playbooks can be delivered.

The hook (claude/scripts/inject-playbook.sh) is fail-open: a bad selectors.tsv
row, a missing playbook or a body over its budget is skipped in silence, so this
is where such a fault is seen. Every playbook named in selectors.tsv or by a
teco.md path, and every file in the playbooks directory, must exist, be listed
in coordination-graph/kb-files.txt, have a `##` section and fit the budget.
The budget also covers the playbooks one call can receive together: those whose
rows share a tool. Spec: claude/docs/plans/teco-prompt-split.md section 9.

    check-teco-playbooks.py [--root DIR]
    check-teco-playbooks.py --mutants    break a copy each way; each must go red

Exit: 0 clean (and every mutant red) · 1 otherwise.
"""
import argparse
import glob
import os
import re
import shutil
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BOOKS = "claude/teco/playbooks"
SELECTORS = BOOKS + "/selectors.tsv"
TECO = "claude/teco/teco.md"
REGISTRY = "coordination-graph/kb-files.txt"
# The hook's BODY_MAX, measured as it measures: characters, frontmatter and
# surrounding blank space removed, summed over the bodies of one denial.
BODY_MAX = 9000
TOOLS = ("Bash", "SendMessage", "Agent", "Edit", "Write")    # teco.md's PreToolUse matcher


def read(root, rel):
    with open(os.path.join(root, rel), encoding="utf-8") as fh:
        return fh.read()


def check(root):
    """(errors, summary)."""
    errors, rows = [], []
    for number, line in enumerate(read(root, SELECTORS).split("\n"), 1):
        if not line or line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) != 6:
            errors.append("selectors.tsv line %d: %d tab-separated columns, not 6 (the hook skips it)"
                          % (number, len(cols)))
            continue
        rows.append(cols)
        # matcher, predicate and scope: the hook runs them with re.search; a bad
        # matcher ends its whole run, a bad predicate or scope drops the row.
        for index, what in ((1, "tool"), (2, "matcher"), (4, "predicate"), (5, "scope")):
            if index >= 4 and cols[index] == "-":
                continue
            try:
                pattern = re.compile(cols[index])
            except re.error:
                errors.append("selectors.tsv line %d: %s: bad %s regex %r"
                              % (number, cols[0], what, cols[index]))
                continue
            if what == "tool" and not any(pattern.fullmatch(t) for t in TOOLS):
                errors.append("selectors.tsv line %d: %s: tool regex %r matches no hooked tool"
                              % (number, cols[0], cols[index]))
    if not rows:
        errors.append("selectors.tsv: no rows")

    names = {cols[0] for cols in rows}
    pointed = set(re.findall(re.escape(BOOKS) + r"/([\w-]+)\.md", read(root, TECO)))
    if not pointed:
        errors.append("teco.md names no playbook")
    names |= pointed
    names |= {os.path.basename(p)[:-3] for p in glob.glob(os.path.join(root, BOOKS, "*.md"))}

    registry = {line.strip() for line in read(root, REGISTRY).split("\n")}
    sizes = {}
    for name in sorted(names):
        rel = "%s/%s.md" % (BOOKS, name)
        if not os.path.isfile(os.path.join(root, rel)):
            errors.append("%s: named by selectors.tsv or teco.md, no such file" % rel)
            continue
        if rel not in registry:
            errors.append("%s: not registered in %s" % (rel, REGISTRY))
        body = re.sub(r"\A---\r?\n.*?\r?\n---\r?\n", "", read(root, rel), flags=re.S).strip()
        sizes[name] = len(body)
        if not re.search(r"^## ", body, flags=re.M):
            errors.append("%s: no `##` section" % rel)
        if len(body) > BODY_MAX:
            errors.append("%s: %d characters, over %d (the hook never delivers it)"
                          % (rel, len(body), BODY_MAX))

    groups = {}
    for tool in TOOLS:
        group = []
        for cols in rows:
            try:
                matches = re.fullmatch(cols[1], tool)
            except re.error:                     # reported above
                continue
            if matches and cols[0] in sizes and cols[0] not in group:
                group.append(cols[0])
        if len(group) > 1:
            groups[tuple(group)] = sum(sizes[n] for n in group)
    for group, total in sorted(groups.items()):
        if total > BODY_MAX:
            errors.append("delivered together: %s: %d characters, over %d (the hook drops the later one)"
                          % (" + ".join(group), total, BODY_MAX))

    summary = "%d playbooks; delivered together: %s" % (
        len(sizes), ", ".join("%s %d" % (" + ".join(g), t) for g, t in sorted(groups.items())) or "none")
    return errors, summary


def mutants():
    """(label, file, edit, expected error fragment); edit(text) -> text, None deletes the file."""
    def sub(old, new):
        return lambda text: text.replace(old, new, 1)

    def grow(size):
        return lambda text: text + "x" * size

    ledger = BOOKS + "/ledger.md"
    yield "selectors row loses a column", SELECTORS, sub("\tgit commit\t", "\t"), "not 6"
    yield "bad matcher regex", SELECTORS, sub("Bash\t\\bgit", "Bash\t(\\bgit"), "bad matcher regex"
    yield "bad predicate regex", SELECTORS, sub("(?i)snapshotId", "(?i)(snapshotId"), "bad predicate regex"
    yield "bad scope regex", SELECTORS, sub("(?i)\\b(implement", "(?i)\\b((implement"), "bad scope regex"
    yield "tool regex matches no tool", SELECTORS, sub("delegate-recovery\tSendMessage", "delegate-recovery\tSendMesage"), "matches no hooked tool"
    yield "selectors rows all gone", SELECTORS, lambda t: "", "no rows"
    yield "selectors names a missing playbook", SELECTORS, sub("delegate-recovery\tSend", "nobook\tSend"), "no such file"
    yield "pointer names a missing playbook", TECO, sub("playbooks/review-gates.md", "playbooks/nobook.md"), "no such file"
    yield "teco.md names no playbook", TECO, lambda t: t.replace(BOOKS + "/", "x/"), "names no playbook"
    yield "pointed playbook deleted", BOOKS + "/review-gates.md", None, "no such file"
    yield "playbook unregistered", REGISTRY, sub(ledger + "\n", ""), "not registered"
    yield "playbook without sections", ledger, lambda t: t.replace("## ", "# "), "no `##` section"
    yield "one playbook over budget", BOOKS + "/review-gates.md", grow(9000), "never delivers it"
    yield "Agent pair over budget", BOOKS + "/mutation-testing.md", grow(1700), "ccg-impact-brief + mutation-testing"
    yield "Bash pair over budget", ledger, grow(1700), "integration-commit + ledger"


def run_mutants():
    survivors = total = 0
    for label, rel, edit, fragment in mutants():
        total += 1
        with tempfile.TemporaryDirectory() as tmp:
            for part in (BOOKS, TECO, REGISTRY):
                src, dst = os.path.join(REPO, part), os.path.join(tmp, part)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                (shutil.copytree if os.path.isdir(src) else shutil.copyfile)(src, dst)
            path = os.path.join(tmp, rel)
            if edit is None:
                os.remove(path)
            else:
                before = read(tmp, rel)
                after = edit(before)
                if after == before:
                    survivors += 1
                    print("NOT APPLIED  " + label)
                    continue
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(after)
            if not any(fragment in e for e in check(tmp)[0]):
                survivors += 1
                print("SURVIVED  " + label)
    print("mutants: %d, %d survived" % (total, survivors))
    return 1 if survivors else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=REPO)
    ap.add_argument("--mutants", action="store_true")
    args = ap.parse_args()
    try:
        errors, summary = check(args.root)
    except OSError as exc:
        print("cannot read: %s" % exc)
        return 1
    for e in errors:
        print(e)
    if errors:
        return 1
    print(summary)
    return run_mutants() if args.mutants else 0


if __name__ == "__main__":
    sys.exit(main())
