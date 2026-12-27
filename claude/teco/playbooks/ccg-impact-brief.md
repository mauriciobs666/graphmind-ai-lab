# Impact and CPG lines in a brief

## Which line the brief needs: test whether `ccg` covers the system

Event: `Agent` dispatch to `architect`, `coder`, `tdd-engineer`, `frontend-engineer`.

`ccg` covers the default manifest's system, `cpg/ccg/system.yaml`. For an architect or implementer
unit that changes existing code on a covered system, the brief carries a `ccg` impact answer, which
replaces the CPG line. A system `ccg` does not cover, an optional `cpg_*` graph, or `ccg`
unavailable: the brief carries the CPG freshness line. Either line states a fact you obtained; never
write one only to get a dispatch through.

## Get the `ccg` impact answer and put it in the brief verbatim

Event: `Agent` dispatch to `architect`, `coder`, `tdd-engineer`, `frontend-engineer`.

Run with Bash:

`cd "$(readlink -f ~/.claude/agents)/../cpg" && .venv/bin/python -m clients.cli.main ask --request '{"useCase":"impact","anchor":{"kind":"name","name":"<symbol>"}}' --format text`

Anchor kinds are `symbol`/`name`/`location`/`contract`/`config`, each with its own keys;
`resolve --anchor JSON` (same shapes) lists candidates first; `--format json` gives the stamp fields.
After a prior unit changed code you may first run one `refresh --scope <repo>` (rebuilds from local
clones), only if `dev-env status` shows the graph present: every stop empties it, and refreshing an
empty one is the whole rebuild, which needs the user's yes. A refresh failure is reported as the stale
view it leaves, never omitted.

Exit 0 with a stamp: put the text in the brief **verbatim**, never re-summarised:

- the answer;
- its **stamp**: the printed `Snapshot <id>, verdict log offset <n>.` line (`snapshotId` in
  `--format json`);
- a **staleness note**: the "Code views used" lines as the renderer prints them (`fresh`, `stale,
  the build failed at …; the view kept is from …` — name those units as stale views — or `not
  mapped, never built`); if no views are listed, write `staleness: no code views listed`;
- the answer's **`notices`** text exactly as printed.

Never write "safe", "complete", "no impact" or "nothing affected" from it: a flow notice says
flow-dependent effects in the named languages *may be missing from the list*, and an empty list is
not evidence of no impact. A delivered document whose `interpretation` is `ambiguous`/`unresolved`
(exit 0) goes to the specialist as its candidates/options, never a guessed pick.

## `ccg` errors: which carry candidates, which mean there is no answer

Event: `Agent` dispatch to `architect`, `coder`, `tdd-engineer`, `frontend-engineer`.

Two typed errors (exit 2, JSON on stderr) are not failures: `anchor-ambiguous` and
`anchor-unresolved` carry the candidates in `error.detail`; pass them to the specialist, never a
guessed pick. Either of these two with no candidates counts as no answer: write
`ccg unavailable: <code>` and add the CPG line. `bad-request` gets one corrected retry, then counts as below. Anything else — a
non-zero exit, any other typed error (`store-error`, `not-built`, …), no JSON (missing `.venv`,
timeout, garbled output) or no stamp — means no impact answer exists: do not dispatch on a
stamp-less impact answer and do not stall on it; write `ccg unavailable: <code or reason>` in the
brief and add the CPG line.

## CPG freshness is checked at dispatch, by you, and only by you

Event: `Agent` dispatch to `architect`, `coder`, `tdd-engineer`, `frontend-engineer`.

`analyst`, `architect`, `coder`, `tdd-engineer`, `frontend-engineer` and `qa-engineer` do not check
a CPG's freshness; a specialist run standalone gets no check at all. Before dispatching a unit whose
specialist will likely consult one, first-guess the graph key (`cpg_<component>`,
`skills/cpg-analysis/SKILL.md` §1) and, if it exists, run the freshness recipe
(`skills/cpg-analysis/references/freshness.md`, via `mcp__cypher__query`). State the result in the
brief — `CPG: <graph>, built <builtAt>, fresh` / `..., stale — <reason>` / `no CPG found` — so the
specialist doesn't re-derive it. This check is the authoritative one: the CPG report from
`ensure-environment.sh` only flags graphs, never certifies them, and its silence is not "fresh now".

**A stale or absent CPG the task genuinely leans on is a unit, not a caveat**: dispatch `graph-dba`
to rebuild it, freshness evidence in the brief, and sequence the dependent unit behind it. The
rebuild is never yours to run (a multi-minute Joern run with a guarded load step). A unit leaning
only lightly on structure may proceed on a stale graph; say which you chose and why.
