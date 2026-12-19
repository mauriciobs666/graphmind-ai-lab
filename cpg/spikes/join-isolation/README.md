# join-isolation (spike, UNWIRED)

A pure scanner that says whether a read is isolated from a write inside one Cypher text
(`docs/plans/connected-code-graph-p3-a8-join.md` §3.1), plus an offline pre-flight tool that applies it to the query
texts of a commit's join sites. **Not part of any build:** nothing under `ccg/`, `clients/`, `eval/` or `extractors/`
imports it, and the default `testpaths` (`tests`) do not collect it.

Why it lives here: the stakeholder waived the dry-run noise clause (the walk-keyed measurement gave 756/177 = 4.271
against the limit of 4). `ccg/embedded.py` is in `ASSEMBLY_CODE`, so wiring the scanner there would change the
snapshotId and break the held-out run, which must read the existing dev store.

Files: `isolation.py` (the scanner, moved verbatim from `ccg/embedded.py`: `isolations`, `isolations_across`),
`isolation_preflight.py` (the tool, moved from `eval/tools/`), `tests/`.

Open analyst findings (`docs/reviews/connected-code-graph-p3-a8-join.md`, Pass 2):
- F8: a literal `SKIP`/`LIMIT` on rows still multiplied by an optional read is reported isolated. Pinned by an
  `xfail(strict=True)` test; not fixed here.
- F9 (minor): the mandatory-`MATCH` break in `_iso_sweep` is untested (shielded or dead); open.

Run the tests: `cd cpg && .venv/bin/python -m pytest -q -p no:cacheprovider spikes/join-isolation/tests`
