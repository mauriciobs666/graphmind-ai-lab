#!/usr/bin/env python3
"""Sentence-level mapping check of the teco prompt split (plan s10).

Every sentence of both baselines (git show 738e5ec8) must have a row in
mapping.tsv: either a destination sentence that still exists under the named
file and heading, or DROP with a reason.

    check-mapping.py [--root DIR]   check the destinations under DIR (default: this repo)
    check-mapping.py --mutants      delete each destination sentence in turn; each must go red

A gate artifact: a later rewording of a destination sentence turns it red.
"""
import argparse
import hashlib
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sentences import BASELINES, baseline, norm, sentences  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))


def rows():
    with open(os.path.join(HERE, "mapping.tsv"), encoding="utf-8") as fh:
        return [line.rstrip("\n").split("\t") for line in fh if not line.startswith("#")]


def expected():
    out = {}
    for key, path in BASELINES.items():
        for i, (_h, s) in enumerate(sentences(baseline(REPO, path))):
            out["%s%03d" % (key, i)] = hashlib.sha1(s.encode()).hexdigest()[:12]
    return out


def load(root, table):
    """file -> set of (heading, sentence) for markdown, or the normalised text of a script."""
    found = {}
    for f in {r[3] for r in table if r[3] != "DROP"}:
        try:
            with open(os.path.join(root, f), encoding="utf-8") as fh:
                text = fh.read()
        except OSError:
            found[f] = set() if f.endswith(".md") else ""
            continue
        found[f] = set(sentences(text)) if f.endswith(".md") else norm(text)
    return found


def check(table, want, found):
    errors, seen = [], set()
    for r in table:
        ident, sha, excerpt, f, heading, dest = r
        seen.add(ident)
        if want.get(ident) != sha:
            errors.append("%s: not a baseline sentence (stale row): %s" % (ident, excerpt))
        elif f == "DROP":
            if not dest.strip():
                errors.append("%s: drop without a reason" % ident)
        elif not (((heading, dest) in found[f]) if f.endswith(".md") else dest in found[f]):
            errors.append("%s: destination sentence missing from %s (%s): %s" % (ident, f, heading, dest[:90]))
    errors += ["%s: baseline sentence has no row" % i for i in sorted(set(want) - seen)]
    return errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=REPO)
    ap.add_argument("--mutants", action="store_true")
    args = ap.parse_args()
    table, want = rows(), expected()
    found = load(args.root, table)
    errors = check(table, want, found)
    for e in errors:
        print("FAIL  " + e)
    dests = sorted({(r[3], r[4], r[5]) for r in table if r[3] != "DROP"})
    drops = sum(r[3] == "DROP" for r in table)
    print("%d baseline sentences, %d rows (%d DROP), %d distinct destination sentences: %s"
          % (len(want), len(table), drops, len(dests), "RED, %d error(s)" % len(errors) if errors else "green"))
    if errors or not args.mutants:
        return 1 if errors else 0
    survivors = 0
    for f, heading, dest in dests:
        mutated = dict(found)
        mutated[f] = found[f] - {(heading, dest)} if f.endswith(".md") else found[f].replace(dest, "")
        if not check(table, want, mutated):
            survivors += 1
            print("SURVIVED  delete from %s: %s" % (f, dest[:90]))
    # and the check must notice a baseline sentence losing its row
    if not check(table[1:], want, found) and sum(r[0] == table[0][0] for r in table) == 1:
        survivors += 1
        print("SURVIVED  drop the first mapping row")
    print("mutants: %d deletions, %d survived" % (len(dests), survivors))
    return 1 if survivors else 0


if __name__ == "__main__":
    sys.exit(main())
