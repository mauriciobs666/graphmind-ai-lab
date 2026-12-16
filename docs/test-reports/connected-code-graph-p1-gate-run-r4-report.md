# Connected code graph P1: AC-5 held-out gate run at R4 (`ac5-gate-1-r4`)

> **Status:** archived · **Owner:** `qa-engineer` · **Tracks:** C-1001 (P1 close-out)

CPG: not applicable — a black-box execution of the committed AC-5 gate harness; no code-level analysis.

## Verdict

**The gate ran once and completed; the AC-5 verdict is `fail`** (`gate.py score` exit 1; `minimumsMet` true, no blockers, no engine or harness errors). The marker was written (state `asked`) and the list is spent; no second run was made. Counts below are printed by the verbs; no held-out item was read or quoted.

## Setup

- Record `ac5-gate-1-r4` = `bbaf281d`; clone of HEAD `3e534df3` (detached), `git diff --name-only bbaf281d HEAD -- cpg` empty, `git status --short cpg` clean.
- Throwaway store `ccg-falkordb-tw-16660` (port 16660, free beforehand); private `CCG_CONFIG_DIR` and `CCG_CREDENTIALS_DIR`, both mode 700; four ACL users created with `ccg.store.acl.create_users` for `graphmind-ai-lab`. Forbidden ports and the running containers untouched.
- Probe: `~/.local/share/ccg-r4-rehearsal/dev-probe.json` (the R4 rehearsal's). Lists: `heldout2/ac5-http.jsonl,ac5-mcp.jsonl,ac5-scripts.jsonl` (comma-separated). Probe map: default.

## Commands and outputs

1. `gate_run.py run --gate-id ac5-gate-1-r4 --lists <heldout2 http,mcp,scripts> --custodian <cust> --repo <clone> --system graphmind-ai-lab --host 127.0.0.1 --port 16660 --dev-probe <R4 dev-probe.json>`: exit **0**, wall 18 min 14 s (19:02:49 to 19:21:03, store start excluded), stdout `{"asked": 44, "label": "first-contact", "records": 120}`, stderr empty. Marker taken and finalised `asked`.
2. `gate.py score --gate-id ac5-gate-1-r4 --lists <same> --run <run-<listkey>.json> --custodian <cust> --dev-probe <same> --repo <clone> --system graphmind-ai-lab --host 127.0.0.1 --port 16660`: exit **1** (verdict fail). A first invocation without `--repo/--system/--port` was refused before any scoring ("a store port is required..."), exit 2, nothing read or written; the second is the scoring run above. `score` is read-only on the run file (no `--exposure` given).

## Result (as printed by `score`)

H 110 of 110 scored (120 listed; 10 scripts items withheld by Q8 shape: B 3, C 7; flow and wiring withheld 0, by decision); engine errors 0; harness errors none; voided 0; flow flag false.

| Stratum | Items hit / n (95% interval) | Anchors hit / n (interval) |
|---|---|---|
| http | 26 / 26 (0.871 to 1.0) | 15 / 15 (0.796 to 1.0) |
| mcp | 30 / 30 (0.886 to 1.0) | 2 / 2 (0.342 to 1.0) |
| scripts | 45 / 54 (0.713 to 0.91), s 0.833 | 19 / 27 (0.515 to 0.841), s 0.704 |
| **pooled** | **101 / 110 (0.852 to 0.956), s 0.918** | **36 / 44 (0.68 to 0.905), s 0.818** |

Pooled cluster-ratio interval: R 0.918, lower 0.853 (n 44 anchors; clusterUnit anchor). Misses: 9, all in `scripts`, reason `no-qualifying-item` (9), stage none, `depthBoundCut` 5, anchorNotInGraph 0, extractionAbsent 0; triage fields all 0 and left to the gate runner and method owner. Chain length median 1, p90 1 in all strata. Out of scope 0. Preflight: first-contact, 12 harness pins equal the record, head `3e534df3`, record commit `bbaf281d`.

## State after

Store `ccg-falkordb-tw-16660` torn down (`--throwaway down`); remaining containers `festive_poitras`, `falkordb-dev`, `ccg-falkordb` (exited), `ccg-falkordb-tw-16390` (exited) untouched. Custodian root keeps the run file, answers file, marker, lock and build entries for key `5f1dd650...`. The R3 refused runs wrote none of these, so there was no clash. Nothing committed; `git status --short cpg` is empty. Scratch: session scratchpad `gate-r4/` (outputs, clone, private dirs).

## Not done

No second run, no re-score, no triage of the 9 misses, no exposure append, no read of held-out content. Triage and the claim sentence belong to the method owner and `teco`.
