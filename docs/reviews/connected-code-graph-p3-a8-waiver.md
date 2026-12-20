# Review: `score --waive noise=...` (census-noise waiver, dev run only)

> **Status:** archived · **Owner:** `analyst` · **Tracks:** C-1001 (P3 A8)

## Scope & verdict

Uncommitted diff of `cpg/eval/tools/data_score.py` (`parse_waive`, `apply_waiver`, `_go_is_sound`, `guard`, `score`, `main`), `cpg/tests/test_data_score.py` (appended), and the `cpg/README.md` clause. I read the whole `guard` → `require_dev_result` → `score` → `main` path, executed forged inputs against `_go_is_sound` and `parse_waive`, ran the suite, and mutated a COPY of the tree in the scratchpad. I did not read the excluded documents, the held-out data, or any store.

**Verdict: approve with suggestions.** No hole found that spends the held-out list wrongly or lets a non-noise failure through a report the scorer itself produced. The weaknesses are in what a hand-edited report or a careless operator can do. Those are the same trust level as the existing plain-GO check, plus one binding that is weaker than it looks (F1).

CPG: considered, not relevant — a single-file Python tool change, read directly; the repo's `cpg_*` graphs index other code.

## Checks run

- `cd cpg && .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_data_score.py tests/test_gate.py`: 143 passed.
- Mutants on a copy (`$SCRATCH/m/cpg`, original untouched), `test_data_score.py` only:
  - Non-noise-reason check removed: killed (the gate-run forgery test).
  - `>` changed to `>=` in the figure comparison: killed (4 tests).
  - Gate-run refusal removed: killed.
  - Labels-hash check removed: killed.
  - GO branch no longer rejecting a `waived` field: killed.
- Reachability, by `git grep` and a read of each file:
  - `verdict` of a dev report is read only in `_go_is_sound`, called from `guard`.
  - `require_dev_result` reads `fingerprint`, `keySha256` and `snapshotId`, not `verdict`.
  - `gate_run.py`, `gate.py`, `ac24_smoke.py` never import `data_score` or read a dev-score report (`ac24_smoke` takes a different dev result).
- `data_score.py` is not in `gate.HARNESS_FILES` (executed: False; entry points are `gate.py`/`gate_run.py`, neither imports it), and no test pins its hash. It is in `FINGERPRINT_PATHS`, so a dev report made before this change fails `dev.get("fingerprint") != now` and is also NO-GO. Run 4's report is refused at the gate on both counts. A new dev report from a clean committed tree carries `fingerprint` unchanged by the waiver fields, so the held-out check works (covered by the CLI test and `test_a_go_waived_dev_report_opens_the_gate_run...`).

## Answers to the brief

1. **Combinations.** Held-out noise waiver: impossible. `score` raises on `waive is not None and gate_run` before any figure is read, and `guard` rejects `mode != "dev"` reports. Forged `GO-WAIVED` reports I executed:
   - A plain GO carrying `waived`, `verdictBeforeWaiver`, or reasons: rejected.
   - A reason that does not start with `wrong-possible`: rejected, and `r.startswith` is applied per element of a list.
   - `waived` as a tuple, a blank ref, a missing `gate`, or `reasons` as a string: rejected.
   - `reasons` as a dict, a `waived[0]` with no figure, `named`, or `labelsSha256`: **accepted** (F2).
   - `parse_waive` rejects an uppercase hash, a space in a piece, a negative or float number, a `/` count other than one, an empty ref, a zero denominator and a missing piece. A colon in the ref works (`rpartition` twice). A superscript digit raises `ValueError`, which `main` turns into exit 4, so it fails closed. A trailing newline passes the `$` regex (F4).
   - Huge integers are exact Python ints: no overflow, no float. `realListed == 0` with `wrongPossible > 0` is refused as "worse".
2. **`--gate-run`.** `--waive` exists only on the `score` subparser (argparse rejects it on `ask`/`export`). `main` passes it to `score`, which refuses under `gate_run`; mutant 3 is killed. A repeated `--waive` takes the last value silently (argparse default; F4).
3. **`_go_is_sound` coverage.** One consumer (`guard`), and it is applied there.
4. **Fingerprint and pins.** As above.
5. **Tests and mutants.** As above.

## Findings

### F1 (minor, design): the "no worse than num/den" bound is not an independent bound

`apply_waiver` compares the measured figure with a `num/den` that the operator types on the same command line (`data_score.py` `apply_waiver`). Typing `1000/1` always passes. The real bindings are the labels hash (also operator-chosen: any labels file's own hash passes) and the clean-tree fingerprint. So the waiver is procedural, not mechanical: nothing ties `ref` to an existing, committed decision, and nothing ties `num/den` to the stakeholder's 771/177.
Suggestion: either (a) accept this and say so in the README clause ("records, does not authorise"), or (b) pin the stakeholder figure and labels hash in a committed decision file that `--waive` reads by path. Prefer (b) only if a cheap file already exists. The report already records `named`, so the audit trail is intact either way.

### F2 (minor): `_go_is_sound` accepts a hand-edited GO-WAIVED with a sloppy shape

It does not require `reasons` to be a `list`, and does not check `waived[0].figure`/`named`/`labelsSha256` exist or that the figure is within `named`. Examples that return True: `reasons` as `{"wrong-possible x": 1}`; `waived: [{"gate": "census-noise", "ref": "r"}]`. This is no weaker than a forged plain GO (the report has no seal; `keySha256`, `snapshotId` and `fingerprint` are the only bindings), so it is not a blocker. Cheap tightening: `isinstance(dev["reasons"], list)` and `isinstance(w[0].get("figure"), Mapping)` and the figure ints satisfy `wrongPossible > 4*realListed`. Add a test that mutates each (the current forged list does not cover these two shapes).

### F3 (nit, test): no test pins that a waived report's `fingerprint` survives

The held-out test reuses a dev report and swaps its verdict fields; it does not run `score --waive` and then the held-out `ask` on its output. Execution of the pieces shows it works, but the end-to-end seam (waive CLI output → gate-run guard) is only covered piecewise.

### F4 (nit): CLI edges

`_SHA` ends in `$`, which matches before a trailing newline, so `...<sha>\n` parses and then fails later as "labels are not the ones". Use `\Z` or `fullmatch`. A repeated `--waive` silently keeps the last; `action="store"` is fine, but two waivers on one line are not an error. Non-ASCII digits (`٥`) are accepted by `isdigit` and are harmless; `²` ends as exit 4.

## What's solid

- The waiver is applied after, not instead of, the verdict: the original reasons and `verdictBeforeWaiver` are kept, the limit stays 4, and `GO` carries no waiver fields.
- Non-noise reasons, missing labels (`fig is None`), and a GO are all refused with the reasons named.
- The held-out path has no waiver code at all beyond the explicit refusal; the five mutants I tried all turn the suite red.
- Exit code 0 for `GO-WAIVED` is the only change in `main`'s return logic and is covered by the CLI test.

## Open questions

- Does the stakeholder's waiver need to bind the figure mechanically (F1b), or is the recorded `ref` plus the committed diff enough for the one-shot held-out run?
