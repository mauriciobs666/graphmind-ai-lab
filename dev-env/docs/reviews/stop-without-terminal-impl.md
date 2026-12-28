# Review: `stop` without a terminal

> **Status:** archived · **Owner:** `analyst` · **Tracks:** GAL-F0080

**Scope:** uncommitted `dev-env/` diff against `4360c01e`, checked against FR-9, AC-9 and the decision of 2026-12-28.
Read, not run: the implementer's affected-test run was still in progress, so **this review does not call the suite green**.
CPG: considered, not relevant — no graph covers `dev-env`.

## Verdict: approve with suggestions

No blocker, no major.

## Findings

**m1 (minor, wrong, fix now; verified).** `dev-env/docs/HISTORY.md:8`: "before, it then stopped everything at once" is
not so. The old code drained, looked again, and ended with exit 3 if there was a reason by then. The earlier review
corrected the same words in the README (S3, `docs/reviews/dev-environment-switch-impl.md:917`).
*Wording:* "before, it then went on without asking".

**n1 (nit, wrong, fix now; verified).** `dev-env/tests/stub/test_stop.py`, `test_look_alikes_are_named`: the comment at
its exit 3, "because of the demo, and only of that", is no longer true: exit 3 now comes in any case. The
test still proves its name, by the single `  ! ` line. Drop the comment or move it to that line.

Backlog: none.

## Code (traced in `run`, `_agreed`, `ask`, `has_terminal`)

- No terminal, no `--yes`: list, then exit 3 before the drain file is created.
- Terminal gone between check and question, or at the second question: `ask` checks again, so it is a no.
- Terminal back in between: it asks, even with no reason. Safe.
- Terminal gone during the drain with nothing new: it goes on. It began in a terminal; `DESIGN.md` §6 step 4 says so.
- `--yes` returns before any terminal check.

## Tests

- `unasked()` cannot pass without a terminal: that gives 3, and its callers expect 0.
- `loses_its_terminal()`: both users also need text that only the second look prints ("did not confirm", "Since the
  list:"), so exit 3 at the list fails them.
- `asks_for()`: exit 3 alone proves nothing now; the `  ! ` line it requires does.
- Logs: both new tests fail on the old code; mutants a, b, c, d and d2 each fail one or more tests; `stop.py` is restored after them.

## Spec check

`DESIGN.md` §1 and §6 and `README.md` match the code; `dev-env/AGENTS.md` needs no change. Sweep of all tracked and
untracked text files that name `dev-env`: the agents' rule (`teco`, `tico`, `devops`), `claude/`, `dashboard/` and
`falkor-chat/` texts stay true. Old behaviour remains only in archived documents, no change:
`docs/plans/dev-environment-switch.md:322`, `docs/test-plans/dev-environment-switch.md:31`,
`docs/reviews/dev-environment-switch-impl.md:918` and `:932`.
