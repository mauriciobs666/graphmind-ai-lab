# Per-machine model overlay — acceptance test plan

> **Status:** archived · **Owner:** `qa-engineer` · **Tracks:** GAL-F0077

## 1. Scope and objective

Acceptance pass at commit `857de5b1` plus the uncommitted manuals: a falkor-chat server started
with no session environment uses this machine's own chat models, with nothing to export.

References: `falkor-chat/docs/plans/machine-model-overlay.md` (§3 behaviour, §7 isolation),
`falkor-chat/scripts/test_machine_model_overlay.sh` (the existing proof, hook route), the three
manuals named in AC6. Unit coverage of the resolver and the check exists
(`server/tests/test_model_overlay_resolution.py`) and is not repeated.

## 2. Risks, highest first

1. The by-hand route: no test has run `start_server.sh` end to end. Its `--reload` worker is a
   second process that must inherit the choice.
2. The log names one file while requests go to another model. So the evidence is what a provider
   receives, per kind, never the log alone.
3. A refusal that comes after the workspace is written.
4. A manual step or recovery hint that does not work as written.
5. The run itself reaching a live service or a hosted provider.

## 3. Test items

Type: A = acceptance, by running the real scripts; M = manual walkthrough.

| ID | AC | Pri | Type | Steps | Expected |
|---|---|---|---|---|---|
| TP-001 | 1, 3, 4 | P1 | A | Run the existing proof once; read what it asserts | Exit 0; its claims match its assertions |
| TP-002 | 1 | P1 | A | Hook with a copy of this machine's real file; ingest a document | Fake receives the file's extraction model and the shipped embedder, only |
| TP-003 | 2 | P1 | A | `start_agent_team.sh` by hand under `env -i`, FalkorDB down at first (reboot) | FalkorDB start is requested once; same models as TP-002 |
| TP-004 | 2 | P1 | A | `start_server.sh` by hand, same conditions, default `--reload`; ingest, then `@mention` | Extraction, step and guard requests each go to that kind's model from the file |
| TP-005 | 2 | P2 | A | As TP-004 with `FALKORCHAT_WORKFLOW_ENABLED=0` | The `agent` model answers the mention |
| TP-006 | 3 | P1 | A | TP-003 and TP-004 without the file | Shipped models only; log says `shared default` |
| TP-007 | 4 | P1 | A | Both scripts, each broken file: invalid JSON, empty, dangling link, missing kind, other embedder, changed `dim`, embedding `baseURL`, undeclared provider | Exit 1, one `ERROR` naming the path, `GRAPH.LIST` empty, no request to the provider |
| TP-008 | 4 | P2 | A | `start_demo.sh` and `ensure_demo_models.sh` with invalid JSON | Same refusal |
| TP-009 | 5 | P1 | A | Both scripts with an explicit variable: with a valid file, with a broken file, without a file | The variable's models receive the requests |
| TP-010 | 5 | P2 | A | Hook launched from a shell that sets the variable | The hook strips it; the per-machine file is used |
| TP-011 | 6 | P1 | M | `llm-provider-config.md` Walkthrough 1: providers file order, the three INFO lines, a missing named file, a malformed file | As written |
| TP-012 | 6 | P2 | M | Walkthrough 2: the JSON sample, `{env:}` / `{file:}`, `/v1` rule, overlay `baseURL`, unsupported protocol | As written |
| TP-013 | 6 | P1 | M | Walkthrough 3: the sample; the copy commands; each recovery row, broken then repaired as told | Each repair starts the server |
| TP-014 | 6 | P1 | M | `embedding-migration.md` Walkthrough 4: change the shipped embedding and `dim` entries in a scratch tree, follow the text | Refusals and texts as written; one entry named per start; the by-hand scripts ignore the file |
| TP-015 | 6 | P1 | M | `team-knowledge-base.md`: hosted extraction, `{file:}` against `{env:}` keys, log path, retry by the next session | As written |
| TP-016 | — | P1 | A | Controls: disable the per-machine tier, then the check, in the scratch copy | The assertions of TP-004 and TP-007 go red |
| TP-017 | — | P1 | A | Snapshot of the live state before and after | Equal |

## 4. Environment and data

- A scratch copy of the tree, server code included, in the session scratchpad. `python` and
  `uvicorn` are wrappers around the shared venv that put the scratch code first; `pip` does nothing.
- `start_falkordb.sh` is a stub that records its call. For the reboot items the harness then starts
  its own container; the stub itself never reaches Docker.
- Every launch runs under `env -i`: scratch `HOME`, scratch ports, `DOCKER_HOST` on a dead socket, a
  proxy on a closed port for every host but `127.0.0.1`.
- One throwaway FalkorDB (`--rm --pull never`, loopback port, memory cap, no named volume) and one
  fake provider that logs path, model and authorization of every request. The keys are dummies.
- `anthropic` in these runs is the fake. The real key and the real providers file are not read.

**Entry:** the overlay unit tests and the existing proof are green, and the preflight passes (no
live port chosen, Docker unreachable from the launch environment, the stub in place).
**Exit:** every P1 item has a result with evidence, and the live state is equal.

## 5. Out of scope

- Real hosted or local models: answer quality, cost, real authentication.
- A real reboot, and `start_demo.sh` past its check (it needs LM Studio and an SPA build).
- The manuals' factual claims and `SERVER.md`, which `analyst` checks.
- Walkthroughs the feature did not touch, and Docker deployments.
