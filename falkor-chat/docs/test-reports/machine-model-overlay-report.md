# Per-machine model overlay — acceptance test report

> **Status:** archived · **Owner:** `qa-engineer` · **Tracks:** GAL-F0077

## 1. Summary

**Verdict: PASS. AC1 to AC6 are met.** Two minor defects, neither blocking.

- **Tested:** 2026-12-23, commit `857de5b1` plus the uncommitted manuals, against
  `falkor-chat/docs/test-plans/machine-model-overlay.md`.
- **Code under test:** a scratch copy of the scripts, config and server code. It equals the commit
  except for the `start_falkordb.sh` stub and a docstring-only edit of `check_model_overlay.py`,
  made by someone else at 14:33 while this pass was running.
- **Baseline, green before testing:** 182 pytest tests over the overlay, providers-file and demo
  scripts, with a broken overlay in `HOME`; `test_start_agent_team.sh` PASS.
- **Providers:** all requests went to a local fake. "Received" below is what that fake logged:
  request kind, provider (told apart by dummy key) and model.

CPG: considered, not relevant — shell scripts and one small check script, driven from outside.

| AC | Verdict | Deciding evidence |
|---|---|---|
| AC1 hook route | PASS | TP-001, TP-002 |
| AC2 by hand | PASS | TP-003, TP-004, TP-005 |
| AC3 no file | PASS | TP-001, TP-006 |
| AC4 broken file | PASS | TP-001, TP-007, TP-008 |
| AC5 explicit variable | PASS | TP-009, TP-010 |
| AC6 manuals | PASS, with D-1 | TP-011 to TP-015 |

## 2. Results

"The embedder" is the shipped `text-embedding-qwen3-embedding-0.6b` on `lmstudio`. Except in TP-014,
which changes it, every server case below that ingested or posted also found the workspace pinned to it.

| ID | Result | Evidence |
|---|---|---|
| TP-001 | pass | Existing proof run once, without `--controls`: exit 0, five cases ok. Assessment in §4. |
| TP-002 | pass | Copy of this machine's real file, hook route: received `anthropic/claude-haiku-5-5` for extraction and the embedder, nothing else. |
| TP-003 | pass | `start_agent_team.sh` with FalkorDB down: one start request (`-d`), then the same two models. |
| TP-004 | pass | `start_server.sh`, FalkorDB down, default `--reload`: extraction, step and guard requests each carried that kind's own model from the file. All uvicorn processes had the file in their environment. Repeated with the real file's copy: `claude-haiku-5-5` for all three. |
| TP-005 | pass | Workflows off: the mention was answered by the file's `agent` model. |
| TP-006 | pass | Hook and both scripts: `(shared default)`, variable unset in uvicorn (hook, `start_server.sh`), only `lmstudio/qwen/qwen3-4b-2507` and the embedder received. |
| TP-007 | pass | Eight broken files on each script: exit 1, one `ERROR` naming the path and the reason, `GRAPH.LIST` empty, no provider request, no listener. |
| TP-008 | pass | `start_demo.sh` and `ensure_demo_models.sh`: the same with invalid JSON. |
| TP-009 | pass | Both scripts, with a valid, a broken and no per-machine file: the variable's extraction model was received each time. `start_agent_team.sh` printed its warning. |
| TP-010 | pass | Variable set in the session: the hook dropped it and the per-machine file was used. |
| TP-011 | pass | `opencode.local.json` first, else the shared file with a warning. All three INFO texts seen; the four scripts print the line. A missing named file (either variable, both scripts): no server, the path named. |
| TP-012 | pass | The manual's sample fails naming `OPENAI_API_KEY`, and starts once it is set. `/v1` rule, overlay `baseURL` for a chat provider and the unsupported protocol behave as written. |
| TP-013 | pass | The sample starts, with the documented `WARNING`. The copy commands work as written. All five table rows (seven broken files) refused with the listed reason, and started after the listed repair. Removing the file restored the shipped models. |
| TP-014 | pass, D-1 | Changed default plus two new `dim` entries: three starts, each naming the next entry in the documented wording, then a start that used the new embedder. The three by-hand scripts ignored a per-machine file that bring-up refuses. |
| TP-015 | pass | An `{env:}` key set in the session's shell: no server, reason in `~/.local/state/graphmind-ai-lab/agent-team-<port>.log`. As `{file:}`, the next hook run started it and the document went to the provider named for extraction. After a broken overlay was repaired, the next hook run also started it. |
| TP-016 | pass | Per-machine tier disabled: TP-004's model check went red (shipped models received). Check disabled: `reference` and `ws:acme` were created and the script did not exit. |
| TP-017 | pass | §5. |

## 3. Defects and observations

**D-1 (minor, manual; existing script behaviour): the by-hand embedding scripts need the shared
providers file, and the manual does not say so.**
`create_workspace.sh`, `pin_workspace_embedding_model.sh` and `migrate_embeddings.sh` default to
`~/.config/opencode/opencode.json`; they never look for `opencode.local.json`, which the start
scripts prefer.

- *Reproduce:* a home with only `opencode.local.json`; run
  `EMBEDDING_DIM=1024 ./scripts/create_workspace.sh nopin`, then `migrate_embeddings.sh` as in
  Walkthrough 2.
- *Expected from the manual:* the workspace is pinned; the migration runs.
- *Actual:* the first exits 0 with a `WARNING` and leaves the workspace **unpinned**; the second exits
  1, `FALKORCHAT_OPENCODE_CONFIG file not found`.
- *Reach:* this machine has `opencode.local.json` and no `opencode.json`, so both should happen here
  (inferred from the file listing, not run against the real home).
- *Suggested fix, verified:* tell the reader to set
  `FALKORCHAT_OPENCODE_CONFIG=~/.config/opencode/opencode.local.json` for these scripts. With it,
  both worked. Natural home: the last paragraph of `embedding-migration.md` Walkthrough 4.

**D-2 (minor, message text): the refusal for unparsable JSON names a variable the user never set.**
It reads `ERROR: per-machine model overlay <path>: cannot be loaded: FALKORCHAT_MODEL_CONFIG='<path>'
is not valid JSON: … Fix it, remove it, or set FALKORCHAT_MODEL_CONFIG.` The path and remedy are
right, but the text says the variable is set and then says to set it. Seen on all four scripts.

**Observations, no action required by the criteria**

- O-1: faults the check does not own surface late. With `FALKORCHAT_MODEL_CONFIG` naming a missing
  file, `start_server.sh` creates `reference` and `ws:acme` (unpinned) before uvicorn refuses. An
  unset `{env:}` key in the providers file likewise fails after the graphs exist. This matches the
  design (an explicit variable is unchecked; a providers-file fault is a `NOTE`).
- O-2: `start_server.sh` prints `http://localhost:8000` even when `UVICORN_ARGS` sets another port.

## 4. Does the existing proof prove what it says?

Yes, for its stated scope: the hook route. It reads the models a provider received, checks the store
is empty after a refusal, and each wait needs evidence that the launch began. Its limits:

- Ingestion exercises only the `extraction` chat kind; `agent`, `step` and `guard` are not driven.
- Both fake providers share one address and key, so it proves the model name, not the provider.
- Refusals cover invalid JSON and another embedder, not changed embedding settings.
- It never runs `start_server.sh` or an explicit variable.

This pass covered all four by hand. No committed test does, for the by-hand route end to end.

## 5. Isolation

Before and after were compared by snapshot: `falkordb-dev` id and start time, the pids and start times
on 8000, 8200 and 8300, `GRAPH.LIST` on 6379, the docker volumes, and size and mtime of the config
files. **All equal.** The only difference in the snapshot is one `cypher-mcp` container that had
exited. Docker's event log shows such containers ending about every 15 seconds with exit 0; this
pass starts and stops none.

- Port 6390 had no listener before the pass started, and none after.
- No document from this pass is in the live `ws:agent-team` or `ws:acme` (count 0 in each).
- No container or process of this pass is left.
- The real key and providers file were not read. The real `models.json` was read, and copied into
  scratch homes.

## 6. Not tested, and residual risk

- **Real providers.** The fake accepts any model name and key. That this machine's key, address and
  model id work is unproven here.
- **The running servers.** Those on 8000 and 8200 were not inspected or restarted, so whether they use
  the per-machine file now is unknown.
- A real reboot: it was simulated with FalkorDB down and a clean environment.
- `start_demo.sh` past its model step (needs LM Studio and an SPA build).
- Unreadable files and unsearchable directories: covered only by the unit tests.
- An edit of the file while `start_server.sh --reload` runs, a documented limit.
- For "unusable provider or reference", only the "declare the provider" repair was run, not "fix the
  name".

## 7. Recommendations

1. Fix D-1 in the manual before the next embedder migration; it is the first real use of
   Walkthrough 4.
2. Reword D-2 when `check_model_overlay.py` is next touched.
3. Consider adding one `start_server.sh` case to `test_machine_model_overlay.sh`, with a distinct
   model per kind: today nothing committed would catch a regression on that route end to end.
