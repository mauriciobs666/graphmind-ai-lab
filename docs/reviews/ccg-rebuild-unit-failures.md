# ccg: four units that a rebuild could not build: review

> **Status:** archived · **Owner:** `analyst` · **Tracks:** `C-1001`

## Scope and verdict

The uncommitted diff of `cpg`, `dev-env` and four documents, against `docs/plans/ccg-rebuild-unit-failures-coordination.md`.

**Verdict: approve with suggestions.** No finding meets the bar for "needs changes".

CPG: considered, not relevant — small diff, read in full.

## Findings (all minor or nit; backlog)

- **S1 minor, executed, not from this diff.** A decomposed (non-NFC) character in a Python f-string's text (`Resolver.element`, `fmt_piece`) still fails the whole unit: `BundleError in valueSet`, "string is not NFC". `lit`'s backtick branch has the same gap. Apply NFC in both.
- **S2 minor, executed on a planted fact.** A JS *function* name with `\n` still fails its unit (`bundle:invalid`): the collapse covers types only. Whether Joern emits such a name was not checked.
- **S3 minor, executed.** A JS literal written as an escaped pair (`"\ud83d\ude00"`, a valid emoji) becomes unknown, because Python reads two lone surrogates. Conservative, not wrong; join pairs first.
- **S4 nit, executed.** `failed_record_type` names the previous record when `loads` meets an unparsable line. `build_unit` does not call `loads`, so the report is unaffected; the docstring overstates.
- **S5 nit, read.** `RefreshReport.lines` and the `cpg/README.md` report row still say "counts, codes and ids"; class and record type are now there too.

## Answers

1. **Leak, raise, wrong type: none found.** The detail is a class name plus a member of `RECORD_TYPES`; planted text never appeared. Malformed records did not raise (executed). In the validator frames I read, the bound record is the failing one.
2. **No mismatch (read).** Carried and reused units have no build result, so no detail. A gate refusal follows a good build, whose detail is `None`; so does the bind-key line, which changes only `fresh` units.
3. **Ids.** `Pick<\n A>` and `Pick< A>` in one file stay two symbols (`#2`, executed). The schema rejects every qname with `\n`, so no stored id can change. `\r`, tab, `\v`, `\x85`, `\x1c` and U+2028 pass the schema and stay as written; `\r\n` is collapsed (executed). The type-span lookup still uses the raw name (read).
4. **Unknown.** Joined values and templates keep an explicit unknown part (executed). `encodable` is false for every non-string; those give unknown as before, and bool and int stay constants (executed). A name bound to such a string leaves a `ref` with no constant record, which the packs read as unknown (`ccg/packrt/extract.py:133`, read).
5. **Clients.** JSON unit fields are unchanged and the longer line sits in `report` (read). dev-env matches line prefixes, and its masking leaves the detail intact (executed).
6. **Full rebuild.** Nothing in the diff was found that could spoil one. The implementer's record shows all four units building and validating from the saved Joern output; its copy of `ccg` and `extractors` equals the tree (compared; the run itself not repeated). S1 and S2 can still fail a unit, now named in the report. No real rebuild has been run.

## Checks run

76 selected tests of the changed modules passed; no whole suite, and the dev-env tests were not run. The implementer's mutant log shows every listed mutant killed (read). "3 h 22 min" matches the recorded run (12,133 s); that the machine was busy is not recorded there.
