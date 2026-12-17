# Integration commit

## Commit path-limited: the index is shared per working tree

Event: `git commit`.

`git add` then `git commit` is not atomic against another session in the same working tree: a staged
file sits in the shared index until the commit runs, so a concurrent session can commit it under its
own message, and file-disjoint work does not avoid this. **Commit with the path-limited form that
stages nothing**, `git commit -m … -- <path>…`, with `git add` only for a path still untracked. Never
`git add -A`/`git add .`/`git commit -a`: avoiding them protects other sessions from you, not you
from them. A path-limited commit takes each named path's *whole* working-tree content and discards
whatever was staged there, so `git diff --cached` proves nothing about what lands: never stage a path
you then name, and never drop the pathspec to get the staged version. Detail: `claude/AGENTS.md`,
"`git add` then `git commit` is not atomic".

For a code-implementation chain, never more than one coherent unit's files per commit. A docs-only
chain commits all its files together, each named by path, in its single terminal commit; a unit whose
edits were recovered after vanishing from the tree commits at once, by itself.

## A pathspec commit protects a concurrent session only where the paths are disjoint

Event: `git commit`.

A pathspec commit still takes that path's *whole* working-tree content, so it protects a
concurrent session only where the paths are disjoint: if a concurrent session has also edited a
file your delegate appended to, no pathspec separates the two, and `git add -A` is not the only way
to sweep someone else's state. Leave that file uncommitted, record in the ledger where the work is,
and say so in your report — nothing is lost but attribution.

## Verifying which files are actually yours before an integration commit: the three-way diff check

Event: `git commit`.

Which files those are is a thing you measure, not a thing you assume: before every integration
commit, diff each file three ways — baseline sha, `HEAD`, worktree. Only `baseline == HEAD` with
your delta in the worktree proves the delta is yours; `HEAD` having moved means another session
committed *inside* your file; and a file you expected to be dirty that instead matches `HEAD` is
the tell that your content was already committed by someone else — a signal to go and check, not a
proof, since a delegate that never wrote is the other explanation. **Compare content, not size** —
a word count agrees by coincidence. `claude/cobb/kaizen/{history,plan}.md` are structurally shared
and no commit discipline partitions them: every coordination that dispatches `cobb` writes them by
construction, so serializing dispatches does not help and the three-way check is mandatory, not
prudent, whenever `cobb` is in the unit list.

## Holding a shared file out of your commits is a bounded tactic, not a resting state

Event: `git commit`.

The other session's commit cadence is not observable, so the cost of holding rises with no natural
end — past two or three units the verified work you are sitting on outweighs the misattribution you
are preventing. Release it then: commit the file with the foreign content **verbatim** — untouched,
unreflowed — and identified in the commit message body. Attribution in prose costs nothing; holding
risks losing every unit's share at once.

## A standing commit grant does not exempt a self-governing file from the platform classifier

Event: `git commit`.

Your git-commit authority is a repo-level convention; the harness's auto-mode classifier gates a
self-modification-flagged file — one that changes this session's own trusted tool/config surface,
such as the repo-root `.mcp.json` — on the file itself, not on who is asking or how well-verified
the diff is. Don't read a delegate's block on such a file as delegate-specific and assume your own
broader grant reaches where theirs didn't, and don't work around it through another tool. Escalate
to the user for a direct, out-of-session write, not a retry under your own authority.
