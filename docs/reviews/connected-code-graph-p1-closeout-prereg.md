# Review: the CO-6b pre-registration record (`ccg-prereg-v1` / `ac5-gate-1`)

> **Status:** archived · **Owner:** `analyst` · **Tracks:** C-1001 (P1 close-out, CO-6b)

**Scope.** The uncommitted last line of `cpg/eval/preregistration.jsonl` (id `ccg-prereg-v1`, stratum `ac5-gate-1`) and its note `docs/plans/connected-code-graph-p1-closeout-prereg.md`, against the committed tree (HEAD `273f9858`), `docs/plans/connected-code-graph-p1-closeout.md` (CO-6b row, §3.5, §7, §9), `docs/plans/connected-code-graph-p1-gate-marker-ml.md` (last section), the ledger `docs/plans/connected-code-graph-coordination.md` and the decision log `docs/requirements/connected-code-graph.md`. No held-out file, no `~/.local/share/ccg-eval/`, no `freeze-check`, no `gate.py run`. Dev gold was read (builder-visible). Not run: the full suite, mutants on `gate.py`/`withheld_shapes.py`.

**Verdict: approve with suggestions.** Every pin recomputes, every verbatim string diffs clean, the bound and table recompute. No blocker. Three majors (M1-M3) concern what the record lets a reader believe or a gate skip; the record is uncommitted, so amending it costs nothing before R and a new F after. Fix M1-M3 before R.

CPG: considered, not relevant — a pre-registration record checked by recomputation, diffing and a read of the harness's record binding, not by a code-graph question.

**Stopping condition (falsifiable).** This review closes the record when, at the record commit R: (a) `git diff db7f7f45 R -- cpg` lists only `cpg/eval/preregistration.jsonl`; (b) the Appendix A script prints `True` for every row against `git show R:...`; (c) the record names the no-workaround scan and a re-run reproduces its stated counts (M1); (d) M2 and M3 are either text in the record or a recorded stakeholder answer. It is wrong if any (a)/(b) value differs at R, or if a `gate_run run` dry refusal list shows a freeze-check or noise-bar check I did not find (M3: none exists in `gate.py`/`gate_run.py`).

## Findings

### M1 (major) The no-workaround scan is not reproducible from the record, and its stated count does not match its stated definition
Criterion item 2 says "the scan and its result go in the record". The record has the result (473 literals, 136 files, 3 hits) and no scan: no script, path or sha. I re-ran with several definitions (Appendix B):

- `473` is **not** reproduced by "ids, qnames, paths, contract keys": that gives 341 over http+mcp+scripts, 489 over all five dev strata. It is reproduced exactly (473) only by the union of ids, paths, qnames, locators, **basenames and tails** over http+mcp+scripts+**wiring**. Under that wider definition the hit set is wider than three (`run.sh` in 6 files, `<script>` in 3, `AGENTS.md`).
- Product-file definitions give 136 files (the three directories, as the author), 134 (no `.md`, no tests), 321 (all non-eval/tests/spikes non-`.md` under `cpg/`). Ids: **0 hits** under every definition and under the added-lines diff since `511b14cf` (a superset of "since the dev gold was first run"). Qnames: 0. Strict path literals: 2 (gated strata) to 3 (with wiring): `.mcp.json`, `AGENTS.md`, `test-stamp-wiring.sh`. The author's three are exactly mine. `.mcp.json` comes from the withheld wiring stratum only.
- Spread of extra "hits" with looser literals: `mcp_tool` (a contract-kind name, 8 files), `run.sh`, `<script>`/`<module>`/`<document>` (extractor symbol names), `ensure-environment.sh` (a substring of `test-ensure-environment.sh` in the shell README, a false positive). A non-literal check (63 path segments of 5+ chars from the gated dev paths, whole-token, 134 code files) hits 12 generic words (`server`, `scripts`, `hooks`, `pipeline` = a tree-sitter node type, `claude` in a comment about `.claude/`) and `AGENTS`; none is dev-specific.

**Rulings on the three hits: none is a workaround.** (1) `.mcp.json`: the MCP config file-type name in `cpg/ccg/linker/bind.py`, `cpg/ccg/units.py`, `cpg/extractors/config/{formats,launch}.py`, `common/writer_rules.py`, since `acd3be0a` (2026-11-11); it matches `.mcp.<x>.json` generally; its only dev item is wiring, which is withheld. (2) `AGENTS.md`: the glob `**/AGENTS.md` in `cpg/ccg/system.yaml`, a declared copy of `eval-manifest.yaml`'s census scope with a test asserting equality; unchanged since 2026-11-19 (`8377c326`), no extractor code names it. (3) `test-stamp-wiring.sh`: `cpg/extractors/shell/README.md` lines 83-85, prose listing files tree-sitter rejects; no code.

Two defects remain. The criterion's letter is "finds no ... literal", and the README hit is one; the record adjudicates instead of stating a reading. The scan is a literal bound: it cannot see a shape-specific rule with no literal, which is what the §7 synthetic-tree tests are for (see below).
**Fix before R:** commit the scan (a script under `cpg/eval/` or `docs/`), pin its sha in the record, state the literal kinds and strata it ran over, and state the reading ("hits in prose are disclosed, not excused silently") so the 473 can be re-derived.

**The §7 synthetic-tree tests exist, run and can fail.** `tests/test_script_resolver.py` (45 tests, tmp-path trees), `test_co3_curl_end_to_end.py`, `test_pack_shell_http_client.py`, `test_pack_shell_mcp_call.py`, `test_shell_extractor.py`: 268 passed from `cpg/` with its venv. Mutants on a throwaway copy of HEAD (`ccg/assemble/rows.py`, restored and diffed): own-directory tier off, own-directory tier rooted at the repo, own-directory status `None`, one-segment suffix tier on, ambiguous suffix picked, tier 1 off. All six killed (first failure each time). The real tree was not touched (`git status` unchanged).

### M2 (major) Held-out items of the unbuilt shapes are asked and scored; the record's pass-probability table and the decision log read as if they were withheld
Evidence: `cpg/eval/tools/gate_run.py:623-624,676` passes `records` (after `withhold_strata`, which removes only strata) to `run_asks`; the predicate runs there only as `withheld_counts` (counts) and `check_withheld_cap`; `gate.py:1127` prints the counts beside the hits; `gate.py:1449` is the only place the predicate excuses an item, and it is the dev probe. So a held-out item of shapes B/C/I/J/K/M is asked and a miss fails the gate. That is what the verbatim statement says ("scored `not-listed`, not excused"), but it contradicts the decision-log entry "Withhold them by a build-invariant predicate" (`docs/requirements/connected-code-graph.md:797`), plan §9 ("The withheld script shapes are not a miss", `docs/plans/connected-code-graph-p1-closeout.md:143`) and the gate-marker note ("never scored"). The record follows the harness.
Consequence for the table: `r^c` (0.56 at r = 0.99) is the chance of zero misses **given no held-out item of an unbuilt shape**. On dev 10 of 49 scripts items (20%) are of those shapes, 2 of the 10 were listed only by coincidence (`docs/reviews/connected-code-graph-p1-closeout-co2.md:94`, family I). The held-out analogue count is unknown and the record rightly does not estimate it; the arithmetic is still that a mix like dev's puts about 16 of 79 scripts items there. "A first-spend miss is the likely outcome unless the true recall is above about 0.99" understates it: the shape term dominates. The cap (20 or more refuses) leaves 1-19 shape items to spend a list on.
**Fix before R:** state in the record, next to the table, that it is conditional on no unbuilt-shape item, and that any such held-out item the engine does not list is a miss. Ask the stakeholder to confirm the spend on that basis, or decide that held-out shape items are excused (a harness change: new F, new record, new rehearsal). Do not leave "withheld" in the decision log and "scored" in the harness unreconciled.

### M3 (major) "The order is forced by the harness" holds for one link only
Note §4 says the order F, R, freeze-check, rehearsal, run "is forced by the harness". What the harness enforces: the record is committed and exactly one per id (`gate.py:159-178`), its four fields equal the tree (`gate.py:183`), the record commit is an ancestor of HEAD with nothing under `cpg/` outside `cpg/eval/` and `*.md` changed since (`gate.py:1230-1245`), the dev probe carries R, the current harness shas and the gold hashes (`gate.py:1425-1437`), and the list runs once (marker). What it does not: a `freeze-check`/`check-report` run (no reference in `gate.py` or `gate_run.py`; `grep -n -i "freeze-check\|check_report"` finds none), the dev noise bars (the probe checks hits and key-errors only), the rehearsal count (`rehearsalId` was dropped; the probe is a file-level attestation, `gate.py:1466`), or "a rehearsal miss means a new F" (nothing stops asking the list after a noise miss). A freeze-check hit that moves a cluster to dev is caught only indirectly, through the gold hash.
**Fix:** in `ordering.sequence`, tag each step `harness-enforced` or `procedural`, and have the spend checklist (custodian and `teco`) require the freeze-check result, the rehearsal's noise figures against the bars and the run count before `gate_run run`. Reword note §4.

### m1 (minor) The successor-record rule is real but incomplete
`--gate-id` is required (`gate.py:1577`, `gate_run.py:793`) and the match is exact equality on `stratum` (`gate.py:171`), so `ac5-gate-1-r<k>` cannot collide. But the harness reads `kind` from the committed record (`gate.py:1265-1276`): a successor written as `kind: gate` runs as a first gate (floors 75 and 8), and the Q4 re-gate (floor 35, fresh clusters) needs `kind: re-gate`, usable `movedOut` counts and `--flags` (`gate.py:1516`). Add that to `q4.onFirstSpendMiss`.

### m2 (minor) Item 6 is honest, but its dependencies are not stated
The record does not claim item 6 met. Two gaps: the note says the stakeholder's decision of 2026-11-25 "forbids" the held-out read before freeze; ledger 1238 records only that the stakeholder chose to skip the `qa-engineer` counts read, so the permission to run `freeze-check` at R is open (the note's §6 asks it; the record's ordering step 3 presumes it). And a contact hit moves a cluster to dev after R, which changes the held-out counts (26/46/79, the cap's denominator), the dev gold and so the probe's gold hash. State that `strata` counts are as of R and that the run report carries the final ones.

### m3 (minor) A reading still open to stakeholder objection is pre-registered as settled
`scriptsReporting.hit` ("a distance-2 hit is a hit") is the recall ruling that `docs/requirements/connected-code-graph.md:804` records as "proceeding on this reading, awaiting stakeholder objection". Get the answer before R or mark it in the record.

### m4 (minor) `freeze.moves` is incomplete
A `cpg/tests/**` edit after R does not move either hash but `run_context` refuses it (it allows only `cpg/eval/` and `*.md`; `gate.py:1241-1243`). Add it. Also the `withheld` block gives no dev count for flow (28 dev items, 1 counting) though the CO-6b row asks for counts of the withheld set.

### n1 (nit) `ccg-noise-ratify-v1` — a missing file is not a defect
It is the stakeholder's requirements-log entry of 2026-11-10 (`docs/requirements/connected-code-graph.md:774`; `docs/plans/connected-code-graph-p1.md:426` says so), append-only, so a sha pin would add nothing. The bars the record's reading 3 lists (Q <= 4, possible precision >= 0.20, p90 <= 100, reduction >= 5x) match `-p1-ml.md` §5.3. Cite the log entry, not only the ML note. `s1Disclosure`'s "the record's priorPrints.notCovered" means the decision record `ccg-noise-s1-v1`; say so. The S1 disclosure ("no reduction printed") agrees with what is committed: `cpg/eval/results/co2/summary.json:108` states none was computed and no `reduction` figure appears in committed results; the scratch rehearsal logs stay uncovered, as the record says.

## What's solid (each checked)
- **Pins.** The 12 harness sha256, read from the working tree and from `HEAD:` (blobs): all equal the record. The key-error record sha (`456173…a852`) matches and the file is tracked. The three decision shas match. My import closure from `gate.py`/`gate_run.py` (11 modules plus `EVAL_COMMIT`) equals `gate.HARNESS_FILES` as a set. `coreTreeHash` and `packSetHash`: my own script over `git ls-tree`/`git show` blobs (not the working tree, not `observe_tree`) agrees at F, at HEAD and under `ensure_ascii` true and false (787 core files, 16 pack files). `git diff db7f7f45 HEAD -- cpg` is empty; F is a docs-only commit whose core tree is that of `952468dd`/`60c0cb27`. `prereg_comparison` accepts the record against my values and names `packSetHash` for a planted flip. `algorithm.version` "1.2", depth bound 2: `bfs.algorithm_version()` run in `cpg/.venv`. No ignored importable file under `cpg/ccg`, `cpg/clients`, `cpg/eval/tools`, `cpg/packs`; the only dirty path under `cpg/` is the record file.
- **Plan conformance.** The withheld-shape statement is byte-identical to §3.5 (diffed); the S1 wording and all six entry-criterion items are byte-identical to the gate-marker note; the claim sentence is. Floors 75/8, cap 0.25 (refuses at 20 or more; `gate.py:1301,1335`), gated and withheld counts (http 26/46/79, wiring 8, flow 99; dev 18/20/49, wiring 11) match the plan and the dev files. The predicate run on dev (pure call, no `run`) gives 10 withheld (B2 C2 I2 J2 K1 M1), disjoint from the three key-error ids, so 49 - 10 - 3 = 36 holds. The record keeps `minimumsNotMet` and the Q4 and S1 decisions as the ledger and log state them, and the cluster bound and table follow the user's 2026-11-25 decision (formula, c = 50 and 58).
- **Bound and table.** `c/(c+3.8416)`: 0.9286 (50), 0.9379 (58); item bounds 0.9752, 0.8713, 0.9229, 0.9536; `r^c` table recomputed: all entries agree after rounding.

## Open questions
1. May the custodian run `freeze-check` at R, and who reads its counts (m2)?
2. Confirm the spend knowing held-out unbuilt-shape items are scored (M2), or change the harness?
3. The stakeholder's answer on the recall ruling (m3).

## Appendix

### A. Independent hash script (core and pack set)
Definitions read from `ac24_smoke.py:574-605`: the array of `[relpath, sha256]` sorted by path, canonical JSON (sorted keys, `,`/`:`), sha256; core = tracked under `cpg/` minus top-level `eval|packs|tests` minus `*.md`, path relative to `cpg/`; packs = under `cpg/packs/`, relative to it. My script reads `git ls-tree -r -z REV -- cpg` and `git show REV:path`, never `observe_tree` or the working tree:
`h(pairs) = sha256(json.dumps(sorted(map(list,pairs)), separators=(",",":"), sort_keys=True, ensure_ascii=False))`. Result at `db7f7f45` and at HEAD: both equal the record (`d778b538…03bf`, `4149abd2…5aa6fe`).

### B. Scan spread (full tree at F, `cpg/ccg|extractors|packs` unless noted)
| Literal kind (dev strata) | http+mcp+scripts | + wiring + flow |
|---|---|---|
| item/anchor/impacted ids | 0 | 0 |
| qnames | 0 | 0 |
| full paths | 2 (`AGENTS.md`, `test-stamp-wiring.sh`) | 3 (+ `.mcp.json`, 7 file-pairs) |
| locators (`mcp_tool` etc.) | 8 files, field names | 47 files, field names |
| basenames / tails (>= 6 chars) | 7 / 16 files, generic or false-positive | not enumerated |
| product files 134 (no `.md`/tests) | paths: 1 (`AGENTS.md`) | |
| product files 321 (all non-eval/tests/spikes non-`.md`) | paths: 1 (`AGENTS.md`) | |
Ids also appear in `cpg/eval/results/**`, `cpg/eval/decisions/**`, `cpg/tests/test_ids.py` and `cpg/tests/golden/answer-ac1.json` (the last two as expected values for two dev anchors): outside the criterion's three directories, not product code.

## Pass 2 (the revised record; harness `4aa24d09`, HEAD `268b9b56`)

**Scope.** The revised last line of `cpg/eval/preregistration.jsonl` and note, `docs/plans/connected-code-graph-p1-closeout.md` §3.5, the committed harness change (`gate.py` `a8d6c9cb…`, `gate_run.py` `f48458a4…`) and the new untracked `cpg/eval/results/co6b/no_workaround_scan.py`. No held-out read, no `freeze-check`, no `gate.py run`.

**Verdict: approve with suggestions.** No blocker. Two minors (n2, n3) are cheap to fix before R; the pins and the exclusion change check out.

### Dispositions of Pass 1
- **M1 (scan not reproducible): fixed.** The record names the script and pins its sha (`47053e07…c7e7`, equal to my `sha256sum`); its definition is in the docstring. Run from `cpg/` with `-I` it prints 473 literals (id 261, path 84, qname 110, key 18), 137 files (the three directories plus `withheld_shapes.py`), 3 hit literals; my id/path/qname/locator scan over `withheld_shapes.py` finds none (`contract`, `python` are generic words) and my earlier spread (ids and qnames 0; 2-3 strict path hits) is unchanged because the core tree is unchanged. The letter of the criterion is now disclosed, not silently excused. Residual: the script is untracked (`git ls-files` rejects it): it must be in R, or the scan pin points at nothing.
- **M2 (held-out shape items asked and scored): fixed.** `gate.py` `withhold_shapes` drops counting scripts items the predicate names before `run_asks` (`gate_run.py:624`); counts and the cap are taken over the pre-exclusion set; `score` re-derives and refuses a mismatch. `cpg/tests/test_gate_withheld_scoring.py`, `test_gate_run.py`, `test_gate_run_grids.py`: 107 passed. Mutants on a throwaway copy (all killed): no exclusion (4 failed), counts over the kept set (4 failed), non-counting items also dropped (1 failed). The record statement, the plan §3.5 and the harness now agree: the plan sentence equals `withheldShapeStatement` byte for byte (diffed), and the harness neither asks nor scores. The `keyErrorPrecedent` field states that the two resolver-limit key-errors are not precedent (a held-out analogue is a miss).
- **M3 (ordering tags): fixed, one tag wrong.** The sequence is tagged `harness-enforced` or `procedural`; the spend checklist names what the harness does not check. Verified against code: R (one per id, `cpg/eval/`/`*.md` only after R: `gate.py:159-178,1230-1245`), probe (hits, key-errors, gold hashes, harness shas, snapshot id: `gate.py:1412-1452`), once-only marker, freeze-check and noise bars procedural (no reference in `gate.py`/`gate_run.py`). The F row is wrong (n2).
- **m1 (successor kind): fixed.** `q4.onFirstSpendMiss`: `kind: re-gate`, `movedOut`, `--gate-id`, `--flags`, floor 35: matches `gate.py:1265-1276,1516`. `onRehearsalMiss`: a new first-gate record, `kind: gate`: allowed by `gate_kind`.
- **m2 (freeze-check dependencies): fixed.** The permission is the 2026-11-25 user decision (ledger); the counts are as of the move; the order is now rehearsal then freeze-check, with a stated reason. I checked its consequence: a contact hit that moves a cluster to dev changes the dev gold, and `dev_probe_check` compares each gold sha (`gate.py:1436`), so the rehearsal is redone: enforced indirectly, as the record says. `freeze-check` writes `--out`/`--probe-map` only outside the repo (`split_manifest.py:1049-1054`).
- **m3 (recall ruling): fixed.** `scriptsReporting.hit` discloses "the stakeholder has not objected".
- **m4 (`freeze.moves`, flow dev count): fixed** (`tests/**` named; flow dev 28, counting 1).
- **n1 (ratify citation): fixed.** `noiseRatifyCitation` points at the decision-log entry with its bars.

### Pins recomputed (my own `git ls-tree`/`git show` script and `sha256sum`)
12 harness sha256 equal the record in the working tree and in `HEAD:` (`gate.py` `a8d6c9cb`, `gate_run.py` `f48458a4`, the rest unchanged); key-error file sha equal; scan script sha equal. `coreTreeHash` `d778b538…` and `packSetHash` `4149abd2…` agree at `db7f7f45` and at HEAD (787 and 16 files): the core tree at HEAD is unchanged from F, though HEAD now holds the harness commit (it is under `cpg/eval/`, outside the hash). Only `cpg/eval/preregistration.jsonl` is dirty under tracked `cpg/`, plus the untracked `cpg/eval/results/co6b/`.

### New findings
- **n2 (minor) The F tag claims a check the harness does not make.** `ordering.sequence[0]` is tagged harness-enforced with "coreCommit is an ancestor of HEAD". `grep -n coreCommit` finds no use in `gate.py`/`gate_run.py`; the harness compares only the four fields and cleanliness. Drop the clause or tag it procedural; the tree equality it implies is enforced.
- **n3 (minor) The verbatim statement says the 25% cap is "over the scored set"; the harness checks it over the counting scripts items before exclusion.** `withhold_shapes` returns `withheld_counts(records, …)` over the pre-exclusion records and `check_withheld_cap` uses that (79, refuses at 20). Over the scored set the cap would refuse at 16 withheld. `floors.withheldCap` (n 79, 20) is right; the statement (record and plan §3.5, which must stay byte-equal) is not. Reword both before R, for example "...the verdict, the floors and the bounds are over the scored set; the 25% cap is over all counting scripts items".
- **n4 (nit) R must contain `cpg/eval/results/co6b/no_workaround_scan.py`.** Untracked files under `cpg/` also make the preflight not clean.

### Stopping condition (falsifiable)
This gate closes when, at R: `git diff db7f7f45 R -- cpg` lists only `eval/` paths; my hash script prints `True` for the 12 harness files, key-error file, scan script (`git show R:…`), `coreTreeHash` and `packSetHash`; n3 is reworded identically in the record and plan §3.5 (my regex diff prints `True`); and `python3 -I eval/results/co6b/no_workaround_scan.py` from `cpg/` still prints 473/137/3. It is wrong if any of those differ at R, or if the harness gains a `freeze-check`/noise-bar check that makes a `procedural` tag false (then the tag, not the verdict, moves).

## Pass 3 (the committed record R = `f4ef2239`)

**Verdict: approve.** Every Pass 2 stopping condition holds at R; no new finding. No held-out read, no `freeze-check`, no `gate.py run`.

- **(1) Diff: met.** `git diff db7f7f45 f4ef2239 --name-only -- cpg` lists only `cpg/eval/` (preregistration, `no_workaround_scan.py`, `gate.py`, `gate_run.py`) and `cpg/tests/` paths; nothing outside.
- **(2) Pins: met.** My hash script over a `git archive f4ef2239 cpg` extraction prints `True` for the 12 harness sha256 (`gate.py` `306bad50`, `gate_run.py` `15982281`, `withheld_shapes.py` `152f1285`), the key-error file, the scan script (`47053e07`), `coreTreeHash` (787 files) and `packSetHash` (16 files), using the `ac24_smoke.py` definitions (excluded: `eval/`, `packs/`, `tests/`, `*.md`).
- **(3) Statement: met.** `withheldShapeStatement` (1011 chars, with "the 25% cap is checked over all counting scripts items before exclusion (denominator 79, refused at 20)") occurs verbatim in `git show R:docs/plans/connected-code-graph-p1-closeout.md`; the n3 wording is fixed in both.
- **(4) Scan: met.** The script needs `git ls-files`, so the bare archive cannot run it. I confirmed the `cpg/` working tree equals R (`git status --porcelain -- cpg` empty, `git diff f4ef2239 -- cpg` empty, file lists identical) and ran `python3 -I eval/results/co6b/no_workaround_scan.py` from `cpg/`: 473 literals, 137 files, 3 hit literals.
- **Pass 2 minors:** n2 fixed (`ordering.sequence[0]` says coreCommit ancestry is procedural); n3 fixed (above); n4 fixed (scan script tracked, `cpg/` clean).
- **Data-scientist Pass 2 (static):** N1 present (`devLabelling.gateIdAndSeed`: rerun reuses seed and labels, bar 3 on the largest Q; the LLM-labeller caveat is stated). N4 present (`q4.onSpentRunWithoutVerdict`; `r<k>` versus `t<j>` ordinals separated; freeze-check permission "once", successors need their own). N5 present (`clusterBound.c` counts original S47 cluster ids, 58 a first-list ceiling only). m4 present (`freezeCheckDisclosure.contactHit`: rehearsal redone, permission renewed). Falsifier: `test_gate_withheld_scoring.py`, `test_gate_run.py`, `test_gate_run_grids.py` run with `cpg/.venv/bin/pytest`: 113 passed. Not checkable statically, and still owed before the held-out ask: the labelled dev `Q_pooled`/`Q_scripts` at the final tree (at or under 4), a rehearsal with no miss, a clean freeze-check at R, and the ledger line with `c`, `w` by shape letter and the run count.

## Pass 4 (R2: `ac5-gate-1-r2`, uncommitted 12th line; HEAD `1ec4850e`)

**Verdict: approve with suggestions.** No blocker. One major (N1) must be fixed before R2 is committed; one minor, one procedural nit. No held-out read, no `freeze-check`, no `gate.py run`.

**Pins (my own `git ls-tree`/`git show` script and `sha256sum`): all equal.** The five dev-gold shas (flow, http, mcp, scripts, wiring) and `heldoutManifestSha256` (`c203baf3…`, hashed as a file, not read) equal the files; the 12 harness sha256 equal the record in the working tree and `HEAD:` (unchanged since R: `gate.py` `306bad50`, `gate_run.py` `15982281`); key-error file and scan script (`47053e07…`) equal. `coreTreeHash` `d778b538…` and `packSetHash` `4149abd2…` equal at HEAD (787 and 16 files); `git diff db7f7f45 HEAD --name-only -- cpg` lists nothing outside `cpg/eval/` and `cpg/tests/`. Only `cpg/eval/preregistration.jsonl` is dirty under `cpg/`.

**Scan on the new dev gold.** `python3 -I eval/results/co6b/no_workaround_scan.py` from `cpg/` reproduces 534 literals (id 310, path 89, qname 114, key 21), 137 files, 4 hit literals.
- **The new hit, `query`, is a generic word, not a workaround.** It is the `keyNorm` of the `mcp_tool` anchor `query` (the cypher tool) in 15 moved scripts items and 1 wiring item. The substring occurs in 26 files as English or Cypher/DSL vocabulary: `ccg/rulepack.py:411,420` (`subject == "query"`, the rule-pack `match.query` clause, added 2026-11-04, before the S47 split), error messages, store DDL, and `packs/paper-inhouse-bus/pack.yaml:30` (`match: {query: handler-ns}`, 2026-11-04). A grep for `== "query"`, `in ("query"`, `mcp__cypher`, `cypher__query` across `ccg/`, `extractors/`, `packs/` finds only those two DSL sites; no code compares a tool name to `query`. Definitions tried: substring (as the script), whole-token, quoted-equality: the spread is 26 files, 26, 2 sites, none dev-specific.
- The other three hits are as ruled in Pass 1. `ids` 0, `qnames` 0 again; my independent id/path/qname/locator scan of `withheld_shapes.py` finds none.

**Predicate on the new dev gold (pure call, `withheld_counts`, `EVAL_COMMIT` reader).** http 18, mcp 36, scripts 64 (all counting), wiring 16, flow 28 (1 counting). Scripts: 14 withheld, B 2, C 6, I 2, J 2, K 1, M 1; disjoint from the 3 key-error ids; 64 - 14 - 3 = 47 hits required. Equal to the record and the script.

**Bound and cap.** `c/(c+3.8416)`: 0.9286 (50), 0.9312 (52); `r^c` at 52: 0.59, 0.35, 0.21 (0.205), 0.07: agree. Item bounds 0.969 (120), 0.871, 0.886, 0.943: agree. Cap: 0.25 x 64 = 16, `>` refuses at 17: matches `floors.withheldCap` (n 64, 17); under it scripts keeps at least 48 and the pool 104. `check_floors_after_exclusion` exists (`gate.py:1342`) and runs after the cap check, before the lock (`gate_run.py:626`).

**Gate id.** Two names, correctly separated in `devLabelling.gateIdAndSeed`: `--gate-id` of `gate.py` and `gate_run.py` selects the record by exact `stratum` (`gate.py:159-178`), so it is `ac5-gate-1-r2`; `noise.py --gate-id` is a free string that only seeds the draw (`noise.py:180,352,400`), here `ac5-gate-1-dev-t2`. Successor rules (`kind re-gate` + `movedOut` + `--flags`; first-gate successor for a rehearsal miss or pre-marker refusal) match `gate_kind` (`gate.py:1265-1276`). The next ordinal after R2 is `r3`, as the record says.

**`heldout2/`.** `--lists` is read by `_read_lists`, which only calls `within_custodian` (any path under `~/.local/share/ccg-eval/`); no directory name is hard-coded in `gate_run.py`, so a `heldout2/` list needs no harness change. I did not list the custodian directory.

**Contact disclosure.** `contactEvent` and `supersededBecause` state: the first record's line untouched, 7 probe hashes in 4 committed files, a pure move of 3 clusters (36 counting items: mcp 16, scripts 15, wiring 5), the moved items never scored on dev (the rehearsal is their first scoring, a fix tuned on them is a dev fit), nothing inferred about contact-prone shapes, the permission renewed once. That matches ledger and user decision of 2026-11-25. Adequate.

### Stale-number sweep
Clean: pooled 120, http 26, mcp 30, scripts 64, wiring 3, dev 18/36/64/16/28, cap 17, `c <= 52` (58 declared superseded), 0.9312, 0.969/0.886/0.943. The remaining 49s are historical ("the CO-1 read of the first 49 items") and correct.

### New findings
- **N1 (major) The verbatim withheld-shape statement carries the old cap numbers.** `withheldShapeStatement` (record) and plan §3.5 are byte-identical (checked) and both say "(denominator 79, refused at 20)". With 64 counting scripts items the harness refuses at 17. The statement is the pre-registered text a reader quotes; it contradicts `floors.withheldCap` (n 64, 17) and `strata.scoredSet`. **Fix before R2:** "denominator 64, refused at 17" in both, and re-run the byte comparison. (The other two counts in the statement, "14 of 64" and "16 dev items ... 3 held-out", are right.)
- **N2 (minor)** Plan §3.5's plan-level reading still says "10 of 49 dev scripts items" for the predicate's withheld set; the statement beneath it says 14 of 64. Say "14 of 64" or name the first 49.
- **N3 (nit, procedural)** Nothing in the harness stops `--gate-id ac5-gate-1` (still a committed, unique record) with the old list. Add to `spendChecklist`: `--gate-id ac5-gate-1-r2` and `--lists` the `heldout2/` files only.
- The record's own request for a ruling on `query` is answered above (not a workaround).

### Stopping condition (falsifiable)
Closed when, at R2: `git diff db7f7f45 R2 -- cpg` lists only `cpg/eval/` and `cpg/tests/` paths; my hash script prints `True` for the 12 harness files, key-error file, scan script, the five dev golds, the manifest, `coreTreeHash`, `packSetHash`; the statement in the record equals plan §3.5 and says 64 and 17 (regex diff `True`); the scan from `cpg/` still prints 534/137/4; the pure predicate call still prints 14 of 64. Wrong if any differs at R2, or if a grep of `gate.py`/`gate_run.py` finds a check of the `ac5-gate-1` supersession (then N3 is moot).

## Pass 5 (record R3, `ac5-gate-1-r3`, before commit)

**Scope.** The uncommitted 13th (last) line of `cpg/eval/preregistration.jsonl` (stratum `ac5-gate-1-r3`, `kind: gate`, supersedes `ac5-gate-1-r2`) and the uncommitted revision of `docs/plans/connected-code-graph-p1-closeout-prereg.md` (new §5a). Executed against a `git archive` of HEAD `d6bf7c40` turned into a scratch git repo, with the working-tree record copied in; the dev-only scan and the predicate ran in the live tree, read-only. No held-out file, no custodian directory, no `freeze-check`, no `gate.py run`. Baselines: Pass 1-4 of `docs/reviews/connected-code-graph-p1-closeout-prereg.md` (method), `docs/plans/connected-code-graph-p1-noise-fix.md`, `docs/reviews/connected-code-graph-p1-noise-fix-ml.md`, `docs/reviews/connected-code-graph-p1-noise-fix-impl.md`, ledger `docs/plans/connected-code-graph-coordination.md` (2026-11-25 entries). Root `REVIEW.md` applied; `cpg/` has no `REVIEW.md`. The ML review's uncommitted Pass 2 on this same record appeared while I worked; I read it after forming the rulings below and name where it agrees.

CPG: considered, not relevant — a pre-registration record checked by recomputation, diffing and a read of the harness's record binding, not by a code-graph question.

**Verdict: needs changes.** One blocker (B1) and two majors (M1, M2); every pin, hash, count and the dev arithmetic recompute, so the fixes are text edits to a record that is still uncommitted. After R3 is committed the line cannot be edited (a new record, a new freeze and a new rehearsal), so B1 is the one that must not be frozen.

**Stopping condition (falsifiable).** This review is closed when, at the R3 commit: (a) `git diff cccf3328 R3 -- cpg` lists only `cpg/eval/preregistration.jsonl`; (b) `noiseFix.tuningIterations`, `entryCriterion.readings.4` and note §5a "Fix count" state two counters (fixes and trees) with one cap each, and no sentence of the record reads as budget for a second fix; (c) `ordering.rule`, `q4.onRehearsalMiss` and `noiseFix.stoppingRule` give exactly one route for a lost dev hit and one for a labelled-noise miss; (d) M1's figures are one model or are restated with the model named. It is wrong if a re-run of the recompute script (Appendix) prints a value other than the ones listed, or if a reader of the committed record can still name a sequence of events at t3 that yields a t4 with a fresh noise draw without the stakeholder's decision.

### Findings

### B1 (blocker): the fix budget and the stopping rule are not coherent as written, and the record has routes around "t3 is the last tree"

Ruling on the author's wording ("iterations so far 1, cap 3"): **not coherent, and not falsifiable as stated.** Evidence: `noiseFix.tuningIterations` ("so far: 1 (option A); cap 3; the stopping rule above leaves no second fix"), `entryCriterion.readings.4`, note §5a "Fix count".
1. **Two counters under one cap.** Fixes against dev noise: 1. Trees exposed on the same dev items: t1, t2, t3. The review's M3 asked for trees ("t1, t2, t3 = 3, cap 3"); the record counts fixes (1) against that cap (3). "1 of 3" reads as two more fixes allowed, in the same sentence that says none is. No event can be named that makes "1, cap 3" false, so it cannot fail. The same sentence also counts "t1, t2 and this design" as the three exposures, which makes t3 the fourth and already over the cap of 3.
2. **Two routes for the same event.** `ordering.rule` and `q4.onRehearsalMiss` say a dev item that is not a hit, a withheld shape or a key-error means "fix, a new F, a new record and a new rehearsal"; `stoppingRule` says a fifth lost hit is a stop for the stakeholder. A fifth lost hit is such an item (the four named are excused as two key-errors and two withheld shapes, so a fifth is a listing miss). The listing route yields a t4 with a fresh hash-sort noise draw, which the rule calls impossible.
3. **Second look at t3.** `devLabelling` bars re-rolling the draw on a rerun, not relabelling the t3 sample with a fresh labeller after a Q above 4 (the agreement floor's "second labeller" is for disagreement, not for a bad result). Note §7 Q5 offers the 30-40-item cost audit with no timing: an audit that finds rubric-real items after a stop is the argument for loosening A, the second fix the rule excludes.
4. "Falsified by" reads as a property of a prediction while the sentence is a gate; say "the spend stops".
**Suggested change.** Replace the three sentences with: "noise-motivated engine fixes: 1, cap 1 (none further before held-out); dev-noise trees: t1, t2, t3, cap 3, t3 is the last." Make `ordering.rule` and `q4.onRehearsalMiss` say: a lost dev hit beyond the four named stops the spend for the stakeholder (no automatic fix and new tree); add "the t3 labels are frozen once complete, a relabel only under the spot-check floor (larger Q used); any later tree, for any reason, is judged under this rule as exposure 4". Add to Q5: run only after the t3 result is recorded, descriptive, and no result changes A or the rule. The ML Pass 2 (N1, N2) reaches the same wording; its amended stopping text is usable as is. The assertion that cannot be in the same step it guards: these are text in R3, so the check is this review's stopping condition (b)-(c), run on the committed line.

### M1 (major): the held-out cost figures the stakeholder accepted do not come from one model, and the worse figure is the one dropped

`noiseFix.heldoutCost` and note §5a give "about 2 expected misses", "P(at least one) about 0.86 under a Poisson model" and "pass chance lowered 3 to 5 fold (0.35 becomes 0.07 to 0.13)". Recomputed: `1 - e^-2 = 0.865` (so the first two agree), but a Poisson mean of 2 independent misses multiplies the zero-miss pass chance by `e^-2 = 0.135`: 0.35 becomes 0.047, a **7.4-fold** cut, not 3 to 5. A 3-to-5-fold cut implies a mean of 1.1 to 1.6 independent cluster-level misses, so P(at least one) 0.67 to 0.80. The review's own route ("lower r by 0.02 to 0.04") gives `0.96^52 = 0.120` and `0.94^52 = 0.040`, so 0.04 to 0.12, 3 to 9 fold; `0.07` is `0.95^52`, a 0.03 reduction. The clustering that would justify the milder number is stated as "unverified". The ledger (2026-11-25, noise-fix entry) records the stakeholder's acceptance after hearing "0.86 / 3 to 5 fold", so the understated side is what was accepted.
**Suggested change.** State one model: either "about 2 items, item-level Poisson: pass chance 0.35 to about 0.05 (7-fold)" or "cluster-adjusted: 3 to 9 fold, range 0.04 to 0.12" with the cluster assumption named; correct `heldoutCost`, §5a and the clusterBound note before commit; send the stakeholder the corrected line and have the ledger record that the decision stands or not. I cannot say the decision changes; I can say it was taken on a range the record's own arithmetic does not reproduce.

### M2 (major): the t3 spot-check can land on reused labels and then says nothing about the new labeller

`devLabelling.agreementFloor` and note §5 draw 20 labels by hash sort over a sample whose unchanged `(anchorId, itemId, chain)` pairs reuse t2 labels (already checked 19/20 and 20/20 at t2). If the hash sort lands mostly on reused pairs, 18 of 20 passes without testing the new qa-engineer instance whose labels decide bar 3. Mixed labelling by two instances also invites drift between reused and new labels. **Suggested change:** draw the 20 so that at least 10 (or all, if fewer) come from newly labelled pairs, and state the share of reused pairs in the sample beside the Q. Same finding as ML N5.

### m1 (minor): claims stated as fact before t3 observes them, and an unlinked acceptance

- `scriptsReporting.claimRule` and note §6: "after A the dev coincident-only hits cannot exist (their route is cut)" is a prediction. A coincident hit through a non-mention distance-2 route would survive; at t2 all four came through mention chains, so the dev probe observes it. Write "are expected not to exist at t3; the probe observes".
- `claimSentence`: "lowered recall on the listing verdict by an estimated 2 expected held-out items" mixes an expected count with a loss in the past tense; the interval is 0.2 to 7. Write "expected 2 (labelled estimate, interval 0.2 to 7); observed N" and fill N after the run (ML N3).
- `noiseFix.stakeholderAcceptance` cites no home. The ledger 2026-11-25 noise-fix entry (`docs/plans/connected-code-graph-coordination.md`) is one; cite it.

### m2 (minor): a pooled Q below 1.49 stops the spend

`stoppingRule` makes a better-than-predicted Q a stop (the replay interval is a bootstrap at fixed labels; the t3 draw adds label variance). A stop on a good result costs the stakeholder a decision and protects nothing the other two conditions do not. Make it a disclosure to be explained before the spend (ML Pass 2 amended text). I did not rerun the ML review's label-variance simulation; the 1-in-20 figure is theirs.

### m3 (minor): growth-stops check on the note

Net +709 words (3,384 to 4,093). New scope: §5a and the t3 rehearsal plan. Rework growth: the opening paragraph restates `supersededBecause` (the Q figures, spot-check agreement, the option and the F2 sha) although the note says the record is the single home of those facts; §5a restates the replay figures, the sensitivity pair (3.24/3.75, 1.90/1.86), the Wilson bounds and the 0.86 / 3-to-5-fold cost, all verbatim in `noiseFix`. Two homes drift: fixing M1 now means editing both. Cite the record's field in the note and keep the readings. The "(Superseded 2026-11-25 ...)" narrative could be one clause plus a cite. No numeric threshold; reported, not blocking.

### n1 (nit): filename

`-r3` is not in the closed role set and the review family revises in place (root `AGENTS.md`, collision rule 5); this file exists because the brief asked for a new one. Fold it into `docs/reviews/connected-code-graph-p1-closeout-prereg.md` as `## Pass 5` at the next revision, or keep it.

### What I checked and what holds

Each item ran, with the result.
1. **Pins.** `git merge-base --is-ancestor cccf3328 HEAD` true; `git diff --name-only cccf3328 HEAD -- cpg` lists nothing (HEAD is a ledger commit), so the core tree equals F2's. `ac24_smoke.observe_tree` on the archive: `coreTreeHash` `dc967511…0af5` and `packSetHash` `4149abd2…` equal the record; `packSetHash` equals R2's. `bfs.ALGORITHM_VERSIONS`: 1.1 and 1.2 unchanged, 1.3 = `67939d6475b8f414b0489e17a053e0a5` (`algorithm_version()` returns 1.3 without raising, so the fingerprint pin matches the definition). All 12 `HARNESS_FILES` shas recomputed equal and the set equals the record's keys; every field except `harnessPin.keyErrorRecord.sha256` and the `noiseFix`/`entryCriterion`/prose fields is equal to R2's (a field-by-field diff of the two lines). Five dev gold shas, the held-out manifest sha, the scan script sha and the four decision-file shas recompute equal. Key-error file sha `28848412…` recomputes; 4 entries, all `confirmedBy: user`, three dated 2026-11-24 and `7fc6a23c…` dated 2026-11-25. `gate.confirmed_key_errors` requires the file to equal HEAD and the freeze commit, so R3 (which does not touch it) satisfies it.
2. **Withheld-shape statement.** Byte-identical to R2's and occurs exactly once in `docs/plans/connected-code-graph-p1-closeout.md` (§3.5); the plan is untouched, so no §3.5 edit is owed.
3. **No-workaround scan** re-run: 534 literals (id 310, path 89, qname 114, key 21), 137 files, 4 hit literals (`.mcp.json` 5 files, `AGENTS.md` 1, `query` 26, the test-stamp-wiring path 1 prose). The four changed engine files hold only `query`. The record's "none in the predicate" holds (the predicate file is among the 137 and hits nothing).
4. **Dev arithmetic.** Predicate as a pure call: 14 flagged (B 2, C 6, I 2, J 2, K 1, M 1); the four key-error ids are not flagged; `c649a7ac` is B and `d105f096` is I. 64 = 14 + 4 + 46. From the saved t2 `dev-probe.json` (scratchpad): scripts hits 54, of which 6 flagged (B, I, C×4) and the four named items; removing the four gives **50** (46 required + 4 flagged C), all 46 required items are in it. 54 = 46 + 6 + 2 and 50 + 10 + 4 = 64 hold. This is a derivation from t2; the t3 probe observes.
5. **Cap, bounds, table.** `P(w >= 17 of 64)` = 0.221 at 0.219, 0.555 at 0.267, 0.143 at 0.204; `c/(c+3.8416)` = 0.9312 at 52; item bounds 0.969 / 0.871 / 0.886 / 0.943; mcp anchor-level 0.342; `r^52` row 0.59 / 0.35 / 0.21 / 0.07; Wilson upper bounds 0.110 (n 31), 0.168 (19), 0.228 (13).
6. **Disclosures present.** Held-out cost (`heldoutCost`, note §5a, claim sentence); gold-versus-rubric (`goldVersusRubric`, claim sentence); refit statistic; "noise not measured"; the cross-script-links sentence not written; stakeholder acceptance on 2026-11-25 is in the ledger entry after "hearing the corrected 0.86/3-5 fold cost" (M1 concerns the figure heard). The stopping-rule text is Pass 1's, verbatim except the final full stop.
7. **Not-yet-earned claims.** Item 6 is explicitly not claimed met (permission for R3 not held; the R2 once-permission is unspent per the ledger and does not carry); item 2 is "never called met"; the dev Q is "not noise evidence". The remaining over-statements are in m1.
8. **Spend checklist.** `--gate-id ac5-gate-1-r3`, `heldout2/` lists only, the probe map generated under the user's authorisation at the spend with `teco` checking, the freeze-check once-permission to be renewed for exactly R3 and not held now, `verify` unable to refuse a superseded record (so procedural), the retired `heldout/` dir: all present and consistent with the ledger. The `gate_run run` flags `--lists`, `--probe-map`, `--custodian` and `split_manifest freeze-check --record/--out/--probe-map` exist, and freeze-check refuses `--out`/`--probe-map` inside the repo (read in `main`).
9. **Stale R2 strings.** `ac5-gate-1-r2` (10), `67ea5fd4` (1), `4.779` (2), `1.2` (1, "1.1 and 1.2 pins unchanged"), `R2` (10), `14 of 64` (3: the dev counts, unchanged), "54" (t2 comparisons): every one is a deliberate history citation or an unchanged count. No stale "3 key-errors", no `f4ef2239`/`db7f7f45`, no version "1.2" as the current algorithm. The note's table header, key-error row ("4"), scan, harness pin and ordering all read R3.

### Open questions

1. M1 needs the stakeholder to hear the corrected cost line (or confirm the cluster assumption) before R3 is committed; the ledger should say which.
2. The freeze-check once-permission for R3 (already the note's open question 1).

### Appendix: recompute (counts only, dev data and the record)

Scratch repo from `git archive HEAD` plus the working-tree record, `python3 -I`: `observe_tree(repo)` equals the record on `coreTreeHash` and `packSetHash`; `harness mismatch []`; `bfs.ALGORITHM_VERSIONS['1.3'] == 67939d6475b8f414b0489e17a053e0a5`; scan `files 137, hitLiterals 4, byClass {id 310, key 21, path 89, qname 114}`. Live tree: predicate `flagged 14`; t2 probe minus the four named ids `= 50` scripts hits, flagged still listed 4 (C×4). Arithmetic: `1-e^-2 = 0.8647`, `e^-2 = 0.1353` (7.39-fold), `0.35*e^-2 = 0.0474`, `0.96^52 = 0.1197`, `0.94^52 = 0.0401`, `0.95^52 = 0.0694`.

## Pass 6 (record R4, `ac5-gate-1-r4`, before commit; HEAD `df350d22`)

**Scope.** The uncommitted 14th (last) line of `cpg/eval/preregistration.jsonl` and the in-place revision of `docs/plans/connected-code-graph-p1-closeout-prereg.md` (`git diff`), against `docs/reviews/connected-code-graph-p1-gate-snapshot-rca.md`, `docs/reviews/connected-code-graph-p1-gate-content-id-impl.md`, the t3 report and the ledger. Executed in a throwaway `git clone` of HEAD with the working-tree line and note committed as a simulated R4 (the real tree untouched); no held-out file, custodian directory, `freeze-check`, `gate_run` or marker verb. Root `REVIEW.md` applied; `cpg/` has no `REVIEW.md`.

CPG: considered, not relevant — a pre-registration record checked by recomputation and by running the harness's own preflight, not by a code-graph question.

**Verdict: approve with suggestions.** Every pin recomputes and the harness accepts R4 as a record commit. One major (M1: the identity test that carries the t3 result is not falsifiable as written); minors are wording. The line is uncommitted, so M1 costs a text edit now and a new record after.

**Stopping condition (falsifiable).** Closed when, at the R4 commit: (a) `git diff --name-only <parent> R4 -- cpg` lists only `cpg/eval/preregistration.jsonl`; (b) the Appendix script prints `True` throughout against `git show R4:...`; (c) M1: record and note define the compared object identically and the record pins a hash of t3's baseline; (d) `gate.preflight`/`run_context` in a clone at R4 return label `first-contact`. Wrong if (b) or (d) differ at R4.

### Dispositions of carried items (Pass 1-5)

- Pass 5 B1 (counters/stop route): still fixed; `fixCounters` and `stoppingRule` carry two counters, one route; the R4 exception is M1/m1 below.
- Pass 5 M1 (one cost model), M2 (spot-check from new pairs): fixed at R3, text unchanged here (`heldoutCost` 7.4-fold; `agreementFloor` at least 10 of 20 new); not re-argued.
- Pass 5 m1-m3, n1: m1 (prediction wording) and m2 (Q below 1.49 a disclosure) fixed at R3 as before; m3 (growth) recurs, see m4.
- Pass 1-4 items: unchanged lines, not re-opened; the scan result re-run (below).

### Checks run (executed)

1. **Pins.** Clone at R4sim: `HARNESS_FILES` 12 and equal to the record's keys; all 12 shas equal (`gate.py` `d8b84097…`, `gate_run.py` `275c258b…`); five dev gold shas, `heldoutManifestSha256`, key-error file sha `28848412…`, scan script sha, three decision shas equal; `ac24_smoke.observe_tree(core, repo=clone)`: `coreTreeHash` `dc967511…`, `packSetHash` `4149abd2…` equal, clean, F2 ancestor; `bfs.fingerprint(bfs.definition())` `67939d64…`, `algorithm` 1.3. `git diff --name-only 31f60bf9 HEAD -- cpg` = `gate.py`, `gate_run.py`, eight `cpg/tests` files (matches `unchangedSinceR`); `git diff --name-only cccf3328 HEAD -- cpg` outside `eval/` and `tests/`: none; `cpg/ccg|packs|extractors|clients`: 0 files. Lines 1-13 byte-identical to HEAD (`cmp` of the prefix). Scan re-run: 534 literals, 137 files, 4 hit literals, predicate 14 flagged: equal.
2. **Harness acceptance.** In the clone, `preflight(…, "ac5-gate-1-r4")`: label `first-contact`, `harnessPin.differ []`, `run_context` ok. Record commit = `git log --reverse -S<line> -- cpg/eval/preregistration.jsonl` oldest hit, i.e. the commit that adds the line; `harness_pin` compares the files with `git show <that commit>:<path>`, so R4 must be the single commit adding the line, and it must change only the jsonl and `*.md` (the note does not move a pin). Same clone, `ac5-gate-1-r3`: `after-adaptation`, `run_context` refuses ("8 files under cpg/ outside cpg/eval/ changed"): the supersession is needed. Dev probe: `dev_probe_check` refuses a probe whose `recordCommit` differs (`gate.py:1462`) or that lacks `contentSnapshotId` (`:1468`), so "never the t3 probe" is harness-enforced as well as stated.
3. **Planted wrong pin.** Changing one hex digit of `harnessPin.sha256[gate.py]` in the committed line: `preflight` and `run_context` still pass (no code reads the record's table; `gate.py:1259`, `harness_pin` reads git). The table is procedural; its only check is recomputation (done, above) — see m3.

### New findings

### M1 (major): the identity test that carries the t3 result is not falsifiable as written

Evidence: `noiseFix.probeRehearsal`, note §5a "The R4 rehearsal", `entryCriterion.readings.4`; t3 artifacts under the session scratchpad.
1. **Object ambiguous.** The test is "listed `(anchorId, itemId)` set item-for-item identical", defined by its parenthetical (50, 18, 36 hits, four items): that is the hit set, 104 items. The t3 listed set is 503 answer items (`labelling/pooled/answers.jsonl`: 34 answers, 503 items; every label and Q is over those). The probe the harness writes holds only `hitIds`. A changed non-hit answer passes as "identical".
2. **Note and record disagree on chain.** The record stops on "a pair whose chain changed"; note §5a defines identity on `(anchorId, itemId)` only, reports a changed chain as information, and stops only "if the set differs". Under the note a changed chain passes, which is exactly the case where the carried label is wrong (label reuse is by the `(anchorId, itemId, chain)` triple).
3. **No durable baseline.** t3's answers, probe and labels exist only in the session scratchpad; the t3 report holds counts and says "S/ directory". The record pins no hash of t3's listed set, so the comparator's baseline can be lost, regenerated or chosen after the R4 run, and nobody can show it red.
**Suggested change (before the line is committed).** (a) Define the compared object once, in the record, as the full listed answer set: every `(anchorId, itemId, sha256 of canonical chain)` over all dev anchors (503 at t3, group members included if any), and make the note cite it. (b) Add `t3ListedSetSha256` (and the count) over the sorted triples of the t3 answers, computed now from the t3 run, and copy the t3 answers file to a durable home (a `cpg/eval/results/` path is allowed after R; the hash must be in the record). (c) The rehearsal report recomputes the hash from the R4 run's answers and compares it; this belongs in the rehearsal step, the pinned hash in the record round before it. Evidence of falsifiability: run the comparator on a copy of the t3 answers with one item deleted and one chain edited; both must read different.

### m1 (minor): "not a fourth tree" reads as a carve-out written after t3

`noiseFix.stoppingRule` ends "the one exception is the probe-producing rehearsal … not a tree while its listed set equals t3's"; the note says "is **not a fourth tree** when …". A stakeholder can read a new exposure of the dev items bought by an exception. The footing already exists: the R3 line's `devLabelling.gateIdAndSeed` defines a rerun at an unchanged tree as reusing the seed and labels, and a tree is the engine tree (F2, dev gold, key-errors), all pinned and enforced by `run_context`. Nothing is drawn or labelled at R4, and the seed stays `a965482a…` (t3's stamped id); `its own build's stamped snapshotId is not a seed` is procedural only (no harness code derives the seed). Wording: replace "the one exception" with "a rerun at the unchanged tree is not a tree (R3's `gateIdAndSeed`); the identity check is a tripwire for a build or engine difference, and any difference stops, with a second rehearsal then counting as exposure 4". It does not contradict `stoppingRule`'s counters (t1-t3, cap 3): the counter is unchanged and a difference routes to the same stop.

### m2 (minor): AC-24 residual: record consistent, but the claim sentence has no clause for it

Executed by reading every place: `entryCriterion.readings.6`, `freezeCheckDisclosure.permission`/`residualHit`, `q4.freezeCheckPermission`, `ordering.sequence[3]`/`spendChecklist`, note item 6, §4 checklist and §7 Q1 all say the R3 acceptance is not carried and is re-asked. `claimSentence` still says "a clean freeze-check at R4 means no probe literal in the path set". The R3 hit is deterministic (the ledger: same path and hash as one of the 7 at R), so R4's check most likely exits 1 again; if the user re-accepts, a report quoting "clean" describes an exit-1 check. Add to `claimSentence`: "a hit the user accepted (list, date) is named beside it".

### m3 (minor): the pin table is checked by nobody at the run

Evidence: check 3 above. The checklist makes `teco` compare `heldoutManifestSha256` and `devGoldSha256` only. Add the 12 `harnessPin.sha256` values to that comparison (the harness compares the files with git, not with the record).

### m4 (minor): growth-stops check on the note

Net +468 words (3,078 to 3,546). New scope: the R4 reason, probe identity, the rehearsal bullet. Rework/restatement: §1 "The probe's identity" restates `harnessBehaviour.probeIdentity` (the input list and the excluded fields); the opening paragraph restates `supersededBecause` (the RCA figures); the t3 Q figures (2.555, 3.437) now appear in §4 and §5a and twice in the record. Cite the record's field and keep the readings. No numeric threshold; not blocking.

### n1 (nit): small stale or overstated text

`ordering.recordCommitContents` "harness shas of its parent": `harness_pin` reads the record commit itself. Note item 6 "No builder reads held-out material after R3" should read R4 (record `afterR` says "after R"). `harnessBehaviour.probeIdentity` "a different commit … changes the content id": the inputs are `packSetHash` and `codeHash`, not a commit; the commit binding is the probe's `recordCommit`. `ordering.rule` omits the R4 rehearsal (`q4.onRehearsalMiss` has it).

### What holds

R3-era mechanics: `--dev-probe` path (the R4 rehearsal's probe), `--gate-id ac5-gate-1-r4`, no seed from the new stamped id, the two refused attempts named beside the run count and not counted, the supersession list (`-r3` not runnable), denominators (50/64, 18, 36, 14 + 4 + 46, successor `r5`) all read R4; no `rehearsalId` field exists in the record or harness. Key-error count 4 and the no-workaround result are current.

### Proposed REVIEW.md lines (proposals only; target: root `REVIEW.md`, "Always check")

- "A procedural check that carries a prior result forward (a labelled Q, a probe, a label reuse) states the object compared and its granularity, pins a hash of the baseline in the record before commit, keeps the baseline outside session scratch, and is shown red on a planted deletion and a planted edit." Source: Pass 6 M1.
- "A pin table in a record that no code reads is rechecked by recomputation at the run, and the review plants one wrong value through the real harness to say so." Source: Pass 6 check 3 / m3. No prune: nothing in the file is now enforced elsewhere.

### Appendix: recompute (counts and hashes only)

Clone `git clone` of HEAD plus the working-tree line and note committed; `python3 -I`: `G.HARNESS_FILES` 12, all `sha256(file) == record`, `observe_tree` equal, `bfs.fingerprint` `67939d6475b8f414b0489e17a053e0a5`; `preflight` r4: `first-contact`, `differ []`; r3: `after-adaptation`, differ `gate.py`, `gate_run.py`; planted `d8b840971913d278…` in the pin: still `first-contact`. t3 answers: 34 answers, 503 items, 503 distinct `(anchorId, subject, chain-hash12)` triples, 0 groups.

## Pass 7 (R4 revised in place; the comparator `cpg/eval/results/co9-t3/`, `cpg/tests/test_compare_listed.py`)

**Scope.** Line 14 of `cpg/eval/preregistration.jsonl` and the reading as revised, the new untracked comparator, baseline and test. Executed on copies and in two throwaway clones; no gate verb, marker, freeze-check, service or held-out file. CPG: considered, not relevant (recomputation and harness execution). **Verdict: approve with suggestions.** M1 is closed for the label pair but leaves a Q-relevant gap (new M1'); two commit-order text fixes (m5, m6) before the line is committed.

### Dispositions of Pass 6

- **M1 (identity test):** fixed in substance. The object is one definition (every listed item incl. group members, `[anchorId, noise.item_id, sha256(canonical chain)]`), the record pins `t3ListedSet` (503, `374a2d47…`), the baseline is a repo file, record and reading say any difference stops. My independent recompute (own `item_id` map, own canonical JSON, sorted lines) gives 503 and `374a2d47d2354901d0dc3daa2acec5289fb34c5917b4a49ae2d7bccc978da905`, and the baseline file equals my body byte for byte. The key matches how labels are keyed (`unchanged.py`: `(anchorId, noise.item_id)` plus canonical `chain`). Planted on a copy (comparator exit): original 0; deleted item 1; added item 1; duplicate 1; edited symbolId 1; edited unitId 1; chain edit 1; chain reorder 1; anchor edit 1; answer order reversed 0 (intended); **status 0, distance 0, subject.lineStart 0, item moved into a group 0**. See M1' and m7.
- **m1 (carve-out wording):** fixed. `stoppingRule` now says a rerun at the unchanged tree is not a tree (`devLabelling.gateIdAndSeed`) and a second rehearsal after a stop counts as exposure 4; the "one exception" is gone.
- **m2 (claim sentence):** fixed. `claimSentence` names an accepted hit with list and date.
- **m3 (pin table unchecked):** fixed. `spendChecklist` has `teco` compare the 12 `harnessPin.sha256` values; `recordCommitContents` says the table is read by no code.
- **m4 (growth):** fixed. Note 3,546 to 3,314 words (HEAD 3,078, net +236, new scope only); §1 probe identity is one sentence citing the field; the t3 Q figures are cited from `devQAtT3`.
- **n1 (stale text):** fixed in all four places (record commit, not parent; item 6 now "after R4"; `probeIdentity` binds by pack set, code state and `recordCommit`; `ordering.rule` names the R4 rehearsal).

### New findings

### M1' (major): the comparator does not read the fields the carried Q depends on

Evidence: planted status, distance and a group move all exit 0. `compare_listed.py`'s docstring says a change there "does not move a label's pair". True for the label, not for the carried Q: the noise frame is built from `status`, `distance`, `reason`, `band` and `split` per listed item (`noise-frame.jsonl` keys; `noise.split_class` reads `status`/`reason`), and Q is a ratio over those strata and over group burden. An item turned from possible to confirmed, or moved into a group, with the same id and chain keeps every label and changes Q, while the rehearsal reports "identical" and Q 2.555 carries. The hit set is still guarded by the probe, so this is the non-hit tail. Verified by planting and by reading `noise._listed`/`split_class`; not run through `build_frame`.
**Suggested change (before commit).** Add the frame fields to the triple (or a second pinned hash over `noise.build_frame(...)["frame"]` rows plus the group structure), so the definition is "everything the carried Q and labels read". Show the three plants above red. If the author wants to keep the narrow object, the record must say the carried Q is the t3 figure by decision, not recomputed, and drop "the t3 labels and Q carry" as a consequence of identity.

### m5 (minor): the input shape needs a documented converter

The comparator reads `{anchorId, items, groups}` lines. t3's file came from a scratch script (`co9-t3/prep_sample.py`: `run["answers"]` is `{anchorId: {"answer": {items, groups}} | {"harnessError": …}}`, filtered to entries with `answer`, groups defaulted to `[]`, sorted by anchor). That script is not in the repo; neither the record nor the reading says how the operator gets from `run.json` to the file. A harnessError anchor is silently dropped by that conversion (it then shows as removed items, so the comparator still fails, but the cause is hidden). Add a `--run run.json` mode to the comparator (same four lines, failing on any entry without `answer`), or a committed converter with a test, and name it in `probeRehearsal`.

### m6 (minor): commit order is correct but not written, and two claims go stale at the first commit

Simulated in clones. Commit 1 = `cpg/tests/test_compare_listed.py` + `cpg/eval/results/co9-t3/*`, commit 2 = jsonl + md: `preflight` for `ac5-gate-1-r4` is `first-contact`, `differ []`, `run_context` ok. Reverse order (R4 first, tests after): `run_context` refuses ("1 file under cpg/ outside cpg/eval/ changed after the record's commit"). So the coder's claim holds. But (a) neither the record nor the reading states the order; add it to `recordCommitContents` and the checklist; (b) `unchangedSinceR` says `git diff --name-only 31f60bf9 HEAD -- cpg` lists "gate.py, gate_run.py, eight files under cpg/tests and nothing else", and `recordCommitContents` says "nothing untracked remains under cpg/": after commit 1 the first lists nine test files plus the `eval/results/co9-t3` files, and the second is false today (untracked). Reword to the post-commit-1 state. **Skip guard:** a skip on the last case is advisable only in the narrow form (skip when zero R4 lines exist; fail on more than one), since the case reads the working-tree jsonl and is green now; a clean checkout of commit 1 would otherwise be red. A skip also makes the case unable to fail when the record goes missing, so `teco`'s post-R4 run must show 0 skipped.

### m7 (nit): the planted-change test for "outside id and chain" pins the gap

`test_a_change_outside_item_id_and_chain_is_not_read` asserts the behaviour M1' questions; it must flip with M1'.

### Checks run

`.venv/bin/python -m pytest tests/test_gate*.py tests/test_compare_listed.py` from `cpg/`: **966 passed, 15 deselected** (62.9 s), matching the coder's figure. Pins from Pass 6 still equal (no engine or harness file changed since). Not run: mutants on `compare_listed.py` beyond the planted inputs above.

### Proposed REVIEW.md line (proposal only)

Extend the Pass 6 line: "the compared object is every field the carried statistic reads (a frame's strata and group structure, not only the label key); the review plants a change in each."

## Pass 8 (R4 final; `t3ListedSet` sha256 `3c00d9ac…`, comparator with full-item hashing and `--run`)

**Scope.** Line 14 of `cpg/eval/preregistration.jsonl`, the reading, the untracked comparator/baseline/test; executed on copies and in a throwaway clone (no gate verb, marker, freeze-check, service or held-out file). CPG: considered, not relevant. **Verdict: approve.** No blocker, major or minor remains.

### Dispositions of Pass 7

- **M1' (fields Q reads):** fixed. Each entry is `[anchorId, itemId, chainSha256, itemSha256]` plus a `["group", …]` line per group. My own code (own item-id map, own canonical JSON) gives 503 entries and `3c00d9acfa12680cdbb9661d22d87703ee5ed3978d6aa7c8b43c3de454581dc1`; `listed-triples.jsonl` equals my sorted body byte for byte and `noiseFix.t3ListedSet.sha256` equals it. Planted on copies, exit: original 0; delete, add, duplicate, edited id, chain edit, **status, distance, reason, subject.lineStart, an unknown extra field, an item moved into a group, an empty extra group: all 1**; reversed answer order 0. The comparator reports `fieldsChanged`/`groupDiffs` separately.
- **m5 (converter):** fixed. `--run run.json`: on the real t3 `run-7c7636da….json` (dev rehearsal run file in the scratchpad) exit 0, identical; planted harness-error entry exit 2 with `{"identical":false,"error":…}` (not dropped); planted status edit in run.json exit 1; the reading and `probeRehearsal` name the mode.
- **m6 (commit order, stale claims):** fixed. Clone sim, commit 1 = test + `eval/results/co9-t3/*`, commit 2 = jsonl + md: `preflight` `first-contact`, `differ []`, `run_context` ok; commit 2 changes only the jsonl and the note. `test_compare_listed.py`: at commit 1 29 passed, 1 skipped (the last case, "no record yet"); after R4 **30 passed, 0 skipped**. The record states the order, the post-R4 0-skipped requirement (in `spendChecklist`) and the post-commit-1 file list (nine test files and the two results files; I count 13 files at that state).
- **m7 (test pinned the gap):** gone; the case now plants status/distance/subject/group changes red (suite below).

### Checks run

- **Build independence (t2 vs t3).** Two real runs under two HMAC keys (snapshot ids `20d29e20…` vs `a965482a…`): t2 721 items, t3 503; 503 shared by (anchor, item), **491 shared by (anchor, item, chain), 491 equal in full JSON, 0 fields differing** (per-field counter empty). The claim holds. Fields that could legitimately vary between two builds of one tree at R4: none found among the item fields (no timestamp, build id or key-derived value appears in an item). The residual is untested: t2 and t3 differ by the engine fix, so no pair of builds of the *same* tree exists; an engine tie-break that depends on build order would show as a difference and stop the spend (a stakeholder decision), not pass a changed answer.
- **Suite.** From `cpg/`, `.venv/bin/python -m pytest tests/test_gate*.py tests/test_compare_listed.py`: **982 passed, 15 deselected** (62.5 s), as the coder reports. Pins from Pass 6 unchanged (no engine or harness file changed since).
- **Growth.** Reading 3,362 words (HEAD 3,078; Pass 7 3,314): +284 over HEAD, all R4 scope (probe identity, the rehearsal bullet, the commit order); no restated facts found beyond one-clause citations.

### Stopping condition (falsifiable) and what remains

Decision-changing findings: none known. This Pass closes the review when, at the R4 commit: (a) `git diff --name-only <commit 1> R4 -- cpg` lists only `cpg/eval/preregistration.jsonl`; (b) in a clone at R4, `preflight`/`run_context` for `ac5-gate-1-r4` return `first-contact`, `differ []`; (c) `python3 -I eval/results/co9-t3/compare_listed.py --run <t3 run.json>` exits 0 and `tests/test_compare_listed.py` shows 0 skipped; (d) lines 1-13 of the jsonl equal HEAD's. It is wrong if any differs. Further passes are sweep-class (re-running (a)-(d) on the committed state) unless the R4 rehearsal's comparator exits 1, which routes to the stakeholder under `probeRehearsal`, not to this review.
