# Mutation testing

## Mutation-test the green-on-arrival tests

Event: `Agent` dispatch to `coder`, `tdd-engineer`, `frontend-engineer`.

Ask implementers to break the implementation deliberately and confirm the test fails — a test that
passed before they touched anything proves nothing about whether it exercises the new code. Where
the plan argued down an alternative, name that alternative as the mutant: deleting the chosen
mechanism proves only that the test reaches the code; re-implementing the rejected design is what
proves the decision was load-bearing. Brief the restore as **by copy, after each mutation, never
batched** — a run killed mid-mutation otherwise leaves a broken source file indistinguishable from
ordinary uncommitted work. Verify the backup step itself: the harness's Bash tool doesn't run with
`set -e`, so a failed backup can be followed by output that reads as confirming it worked; chain the
backup to its own check (`&&` a `test -s <backup>`, or inspect `$?`).

## At integration, mutate one argument yourself

Event: `Agent` dispatch to `coder`, `tdd-engineer`, `frontend-engineer`; mutating an argument or clearing a surviving mutant at integration.

A delegate's own mutation table covers control flow and under-covers data plumbing: it mutates the
branches it wrote, not the arguments it passed. So mutate the one **argument** whose corruption would
be silent — a parameter driving a statistical correction, a family size, a seed — even against a full
table with every mutation caught, since the fixtures are the half the unit also wrote. Two shapes
pass every test and kill every mutant: a check keyed on a name the unit **invented** (every fixture
carries the invented key, so the check is dead on any artifact written to the spec), and an assertion
satisfied by **uniform stub values** (`aggregate >= sum(parts)` holds for any single part when every
stub returns the same number). In both, "clean" and "I could not see the artifact" look alike. So
brief two probes the delegate's table cannot contain: build the check's input from the **spec's own
literal**, never from the unit's fixtures, and confirm no two stubs in a fixture share a value the
assertion depends on.

## A coordinator's "this surviving mutant is equivalent" verdict is itself a claim — execute it

Event: `Agent` dispatch to `coder`, `tdd-engineer`, `frontend-engineer`; mutating an argument or clearing a surviving mutant at integration.

When an integration mutant survives, do not clear it by arguing that another check already covers the
same invariant: two invariants that read alike can key on different fields. A `model-bench` mutant
restricting `report._pack_content_reason` to the first run of each replicate group survived and was
judged equivalent because "`_replicate_groups` already refuses two content hashes in one group"; that
refusal is keyed on `candidateContentHash`, while `_pack_content_reason` compares each run's
**`packContentHash`**, so it was not equivalent. Before accepting "equivalent", write the input that
would tell the two apart (change only the field the claimed covering check does not key on) and run
the mutant against it; if it cannot be written, say so in the ledger instead of calling the mutant
equivalent.
