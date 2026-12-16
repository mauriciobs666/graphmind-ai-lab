# Connected code graph P1: freeze-check at R4 (`ac5-gate-1-r4`)

> **Status:** archived · **Owner:** `qa-engineer` · **Tracks:** C-1001 (P1 close-out)

Custodian run of the one authorised `split_manifest.py freeze-check` at R4 = commit `bbaf281d` (once-permission 2026-11-25, reaffirmed 2026-12-15). Counts and 12-hex hashes only. Authority: prereg `docs/plans/connected-code-graph-p1-closeout-prereg.md` §4 item 6; template `docs/test-reports/connected-code-graph-p1-freeze-check-r3-report.md`.

CPG: not applicable — a custodian run of one eval-tool verb over committed text, no code-level analysis.

## Verdict

**Not clean: exit 1, 1 hit, 0 failed files, positive control ok.** The hit is the same path and the same probe hash as at R3 (`c4e35747a8e0`; R3's custodian lookup mapped that hash to one item on the `ac24` held-out list only, none on any ac5 list). Per the instruction, the run stopped there: the custodian pin re-verifications and the S47 probe map and ledger re-derivation were **not run**, and no repair was made.

## Preconditions

- HEAD `b9dd0d27295000c9ac0002af929b45fe2992a1eb`; `git diff --name-only bbaf281d HEAD -- cpg` lists 0 files; `git status --short cpg` lists 0 entries.
- R4 line present as the last line of `cpg/eval/preregistration.jsonl` (stratum `ac5-gate-1-r4`, `kind: gate`, supersedes `ac5-gate-1-r3`).

## Command (run once, from the repo root, venv python)

```
cpg/.venv/bin/python cpg/eval/tools/split_manifest.py freeze-check --record bbaf281d --repo . \
  --heldout $H/ac5-flow.jsonl $H/ac5-http.jsonl $H/ac5-mcp.jsonl $H/ac5-reserve.jsonl $H/ac5-scripts.jsonl $H/ac5-wiring.jsonl $H/ac24.jsonl \
  --dev cpg/eval/dev/ac24-r2.jsonl cpg/eval/dev/ac24.jsonl cpg/eval/dev/ac5-flow.jsonl cpg/eval/dev/ac5-http.jsonl cpg/eval/dev/ac5-mcp.jsonl cpg/eval/dev/ac5-scripts.jsonl cpg/eval/dev/ac5-wiring.jsonl \
  --contact $C/work/contact.jsonl \
  --out $S/freeze-out.json --probe-map $S/probe-map.json --positive-control
```

`C` = the custodian root (`cf7b2042cce7`), `H` = `$C/heldout2`; `S` = the session scratchpad `fc-r4/` (outside the repo). Same lists as R3. Started once; exceeded the foreground limit and finished in the background; not repeated.

## Output (verbatim; exit status 1; stderr 0 bytes)

```
diff-paths: 1952
excluded: {"custodian-output":10,"non-p1-commits":1509}
deleted: 2
checked: 431
failed: 0
probes: 1585
hits: 1
hit: docs/plans/connected-code-graph-bundle-spec3.md c4e35747a8e0
control: ok
```

## Reading

- Hits: 1 (1 distinct probe hash) in 1 file. Per class: **AC-24: 1** (by R3's custodian lookup of this same hash); **AC-5 (http, mcp, scripts, flow, wiring, reserve): 0**. The classification is inherited from the R3 lookup of the identical hash; no new lookup was made at R4 (the `--probe-map` output is unread).
- Same id prefix as R3: **yes**, `c4e35747a8e0`. Same file as R3.
- Versus R3: probes 1585 (same), checked 431 (same), diff-paths 1952 (1942 at R3, the new commits since), other hits: none new.
- Prereg §4 item 6: the AC-24-only hit "is not carried" from R3 and is asked of the user again (`freezeCheckDisclosure.residualHit`). That ruling is the stakeholder's; the exit is not 0, so "clean" in the spend checklist is not met until it is made.

## Custodian checks not run (stop rule)

Per the instruction (stop on not clean), not performed: (1) `heldoutManifestSha256` vs `c203baf3…` and the five `devGoldSha256`; (2) the S47 probe map `s47-probe-map.json` (3 entries, `31063f1f7b62`) vs the heldout2 manifest; (3) the spend ledger c, w, reserve. Status unknown for all three at R4.

## Not done

No second freeze-check, no other held-out verb, no read of held-out content, custodian files or the `--out`/`--probe-map` outputs, no itemId printed. Nothing committed. The only repo change from this run is this report.

## Required next step

The stakeholder rules on the AC-24-only residual hit (accept as AC-5-clean as at R3, or not). If accepted, the three custodian checks above are still owed before the spend and need a go-ahead (they read custodian data); the freeze-check itself is spent for R4.

## Follow-up: custodian checks after the stakeholder's acceptance (2026-12-15)

The coordinator relayed that the stakeholder accepted the AC-24-only hit as AC-5-clean and asked for the deferred checks, counts and hashes only.

**Done (repo files only, recomputed from the bytes against the R4 record, last line of `cpg/eval/preregistration.jsonl`): 0 mismatches.**

- 12 of 12 harness file sha256 (`harnessPin.sha256`: `EVAL_COMMIT` and eleven `cpg/eval/tools/*.py`) match, including the re-pinned `gate.py` and `gate_run.py`.
- 5 of 5 `devGoldSha256` (flow, http, mcp, scripts, wiring under `cpg/eval/dev/`) match.
- The key-error record (`harnessPin.keyErrorRecord`, 4 entries) sha256 matches.
- `sha256(cpg/eval/heldout-manifest.json)` equals the record's `heldoutManifestSha256` (`c203baf3…`).

**Blocked (not run):** (1b) re-hashing the `heldout2/` files against the manifest, (2) the S47 probe map `s47-probe-map.json` against the `heldout2` manifest, (3) the ledger values (c, w, reserve, scored set, cap). Each needs an in-process read of the custodian area (`~/.local/share/ccg-eval/cf7b2042cce7`: `heldout2/`, `work/s45/match-corrected.json`, `work/s45-context.json`, `work/contact.jsonl`, `s47-probe-map.json`). The auto-mode permission check denied that read ("Unauthorized Access"), twice (an earlier `ls` and a script that would read the match and held-out files). A relayed message is not the stakeholder's own permission to the check, so I did not retry another way. The R3 script was session-scratch and is gone; it would be rewritten from the library calls `split_manifest.split(...)["probe"]`, `verify_manifest`, `gate1_problems`, `gate.withhold_strata`/`withhold_shapes`/`withheld_counts` (all read-only, no scoring verb).

To proceed, the stakeholder grants the permission (or a rule allowing reads under `~/.local/share/ccg-eval/cf7b2042cce7`) and the checks run counts-only. No mismatch was found in anything that ran; nothing committed.

## Custodian checks run (2026-12-15, user's direct "Allow, counts only")

Read-only library calls from one script (`ledger_r4.py`, session scratchpad, not in the repo); no scoring verb, no held-out content printed. Inputs: `heldout2/`, `work/s45/match-corrected.json` (419 records), `work/s45-context.json` (6 units), `work/contact.jsonl` (6 anchors), eval commit `cf7b2042cce7`. **0 mismatches.**

| Check | Result |
|---|---|
| `verify_manifest(heldout-manifest.json, heldout2/)` | 0 problems; the 7 listed files re-hashed: 7 of 7 match |
| sha256 of `cpg/eval/heldout-manifest.json` | prefix `c203baf36e55`, equals the R4 record's `heldoutManifestSha256` |
| Gate-1 split re-derived vs `backup-pre-contact-move/heldout-manifest.json` (`gate1_problems`) | 0 problems |
| S47 probe map `s47-probe-map.json` | 3 entries, sha256 prefix `31063f1f7b62`; equals `split(...)["probe"]` re-derived now: match |

**Ledger values** (gated strata http, mcp, scripts; flow flag false; list sizes http 26, mcp 30, scripts 64):

| Value | Result |
|---|---|
| Items on the three gated lists / scored after the Q8 shape exclusion | 120 / 110 |
| **c** (original S47 cluster ids holding at least one scored item; 0 unmapped) | **44** |
| sha256 of the sorted counted cluster-id list (compact JSON array) | `2d297b097e41578ca84e3fad4e1825e1e5990c164f6bf7e1bc6b34162d9ebbbe` |
| **total w** (scripts items withheld by shape, of 64 counting scripts items) | **10** |
| Cap (`check_withheld_cap`; refuses above 16) / floors after exclusion (`check_floors_after_exclusion`) | ok / ok |
| Reserve scripts items (`ac5-reserve.jsonl`, of 35 reserve items) | 25, all counting |
| Fresh scripts items available (in-scope scripts records not on any `heldout2` ac5 list, not in dev) | 0 |
| Run count | 0 (first run at `ac5-gate-1-r4`; not read from the marker area, no run made) |

Identical to the R3 ledger values (c 44, w 10, reserve 25, cluster-id sha `2d297b09…`, fresh 0, probe map `31063f1f7b62`, manifest `c203baf3…`). The fresh-items count is derived by item key membership as at R3; the run count is asserted, not read from a marker.
