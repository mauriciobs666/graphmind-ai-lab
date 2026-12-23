# Per-machine model overlay for falkor-chat's bring-up

> **Status:** archived · **Owner:** `architect` · **Tracks:** GAL-F0077 · **Version:** 3 (2026-12-23: fault attribution, embedding rule, test and proof commands made exact) · **Extends:** `claude/docs/plans/agent-knowledge-base-strategy.md` (replaces only its §4.3 rule on the model overlay) · **Reviews:** `falkor-chat/docs/reviews/machine-model-overlay.md`

## 1. Goal and scope

A falkor-chat server started with no session environment uses this machine's chat-model choice, from an untracked file the bring-up scripts find.

Settled by the stakeholder: the hook's allowlist does not change; an explicit `FALKORCHAT_MODEL_CONFIG` wins; the shipped `config/models.json` is the fallback; a present but broken local file fails loudly and never falls back.

Out of scope: `config.py` and `modelconfig.py` (a bare `uvicorn` keeps its documented default), a per-machine embedding model, live reload.

## 2. Findings

- **Precedent.** `falkor-chat/scripts/shlib/opencode_config.sh:resolve_opencode_config` picks the providers file (variable, local, shared) and exports it.
- **The hook** (`claude/teco/hooks/ensure-environment.sh`) launches `start_agent_team.sh` under `env -i` plus its `KEEP_ENV` list, which includes `PATH`, `HOME`, `DOCKER_HOST` and `XDG_CONFIG_HOME`.
- **An overlay replaces the shipped file whole.** A missing `defaults` kind fails at first use; a missing `models` entry silently loses its settings.
- **Startup today.** `ModelGateway.from_env()` rejects invalid files only when `app.py` builds the app, after seeding.
- **Embedding.** The workspace pin (`embeddingModelOverride`) beats the overlay's default, but `embedding_migration.pin()` writes the *current overlay's* default into any unpinned workspace, and every start script runs it. The pin fixes only the model reference; `dim`, parameters and `baseURL` still come from the overlay.
- **Live state (read-only).** `ws:acme` and `ws:agent-team` are pinned to the shipped embedder. This machine's file passes every rule without a warning (prototype, synthetic providers file).

CPG: considered, not relevant — shell scripts and one small Python check.

## 3. Design

### 3.1 Location

`$HOME/.config/graphmind-ai-lab/models.json`, the current path: **no move or copy is needed.** `XDG_CONFIG_HOME` is ignored, as in the providers precedent, so the hook and any shell find the same file.

### 3.2 Resolution

New `falkor-chat/scripts/shlib/model_overlay.sh`, sourced by the four entry scripts. `resolve_model_overlay` sets the unexported `MODEL_OVERLAY_SOURCE` and prints one stderr line, `INFO: model overlay: <path> (<source>)`:

| Source | Condition | Result | `<source>` text |
|---|---|---|---|
| `env` | variable non-empty | used as is, exported, unchecked; `HOME` not read | `set by FALKORCHAT_MODEL_CONFIG` |
| `local` | the path exists (`-e` or `-L`) | exported, then checked (§3.3) | `per-machine file` |
| `shared` | nothing there, or `HOME` unset | variable **unset**; `config.py` owns the default | `shared default` |

An empty variable counts as unset. Under `start_demo.sh`, `ensure_demo_models.sh` sees `env`; its parent already checked.

### 3.3 The check, and how retrieval stays protected

New `falkor-chat/scripts/check_model_overlay.py`. The helper's `check_model_overlay <python>` runs it only for source `local`. Each entry script calls it once the venv exists and **before** anything that pins, seeds or loads. Both helper functions are called plainly, never inside `$(…)`, `if` or `||`, so `set -e` stops the script.

Rules run in order. The first failure exits 1 with one line, `ERROR: per-machine model overlay <path>: <message>`, ending in the remedy (§3.4). *Any* exception while loading or building is that step's failure, never a traceback: bad input also raises `UnicodeDecodeError`, `TypeError` and `OverflowError`.

| Rule | Passes when | `<message>` starts with |
|---|---|---|
| 1 Parse | `Overlay.load` succeeds. | `cannot be loaded` |
| 2 Kinds | `default_for` returns a value for every shipped kind. The message lists the missing ones with their shipped values. | `missing defaults` |
| 3 Embedding model | `defaults.embedding` equals the shipped value (if a role name, its first model is equal too). | `embedding model must stay` |
| 4 Embedding settings | Every shipped `models.<ref>` that declares `dim` is present and equal, ignoring `timeout` and `protocol`, which never reach the request. A `timeout` change is allowed. | `embedding settings of <ref>` |
| | For the provider of each such entry and of the embedding default, `providers.<p>.baseURL` and `.protocol` (the only keys the gateway reads) equal the shipped ones, absent included. Other providers are free. | `embedding provider <p>` |
| 5 References | The overlay builds and every `defaults` value and role resolves, against the stand-in below. | `unusable provider or reference` |

**Rule 5 and the providers file.** In order:
1. `ProviderCatalog.load` fails: print the note, skip rule 5.
2. The providers file does not declare the shipped embedding provider: exit 1 with `ERROR: providers file <path>: does not declare <p>`. The server would start, then fail at the first embedding.
3. Build `ModelGateway` from the overlay and a *stand-in* `ProviderCatalog`: the same provider ids, each with only a valid `options.baseURL`. A failure to build or resolve is the overlay's: rule 5 refuses.
4. Build it from the real catalog. A failure is the providers file's: print the note.

The note is `NOTE: providers file <path>: <error>`, exit 0: the server itself refuses that file when it needs it. An unloadable shipped file exits 1 with `ERROR: shipped model overlay <path>`.

On every exit 0, even with rule 5 skipped, one `WARNING` names each shipped `models`, `roles` or `providers` key absent from the local file: its settings no longer apply.

**The recorded rule this replaces.** `claude/docs/plans/agent-knowledge-base-strategy.md` §4.3 (from Pass 2 of its review) requires one identical overlay, only to stop a server embedding with a different model. The new rule: *chat models may differ per machine; the embedding model and its settings may not.* Still standing: no `ws:agent-team`-specific override, and no session override reaching the shared server (`claude/docs/reviews/teco-env-autostart.md` m4).

Effects: a workspace pinned to a shipped model keeps that model and its settings; bring-up pins an unpinned one to the shipped embedder. A machine that serves the same embedder at another address sets that `baseURL` in `opencode.local.json`, which owns addresses. To send only chat elsewhere, declare a second provider id.

Not detected: other weights served under the same id; a pin to a model the shipped file does not declare; an edit while `start_server.sh` runs with `--reload`. A different embedder needs `migrate_embeddings.sh` or an explicit variable, for which `start_agent_team.sh` keeps a warning naming only the embedding risk.

### 3.4 Failure behaviour

| Local file state | Detected by | When |
|---|---|---|
| Missing | — | shared default |
| Directory, dangling symlink, special file; unreadable; empty | helper (`-f`, `-r`, `-s`) | before step 1 |
| `$HOME/.config` or its `graphmind-ai-lab` exists (`-e` or `-L`) but is not a searchable directory | helper (`-d`, `-x`) | before step 1 |
| Invalid JSON, not an object, bad role | rule 1 | after the venv, before schema and pin |
| Missing kind; embedding drift; unusable provider; unknown role | rules 2-5 | same |
| Missing model settings | `WARNING` | same |
| Unknown model id | the provider's error | first call; not provable offline |

Every overlay refusal exits 1, names the path, and says to fix it, remove it, or set `FALKORCHAT_MODEL_CONFIG`. Under the hook, it is in `~/.local/state/graphmind-ai-lab/agent-team-8200.log` and the next session retries.

### 3.5 Rejected alternatives

- **Resolve in `config.py`:** tests and evals could pick the file up.
- **Merge over the shipped file:** changes the overlay contract.
- **Ignore a different local embedder:** a silent disagreement.
- **Gitignored file in the repository:** absent in other worktrees.

## 4. Consumers

| Consumer | Ruling |
|---|---|
| `start_server.sh`, `start_demo.sh`, `start_agent_team.sh`, `ensure_demo_models.sh` | Resolve and check. |
| `create_workspace.sh`, `ensure_demo_models.py` | No edit: inherit the checked path. |
| `pin_workspace_embedding_model.sh`, `migrate_embeddings.sh`, `seed_eval_corpus.sh`, `reembed_unembedded_chunks.sh`, `migrate_agent_team_wrapper.sh` | No edit: run alone, they stay on the shipped file and use only embedding settings, which §3.3 keeps identical. |
| `seed_nlq_eval_corpus.sh`, `.py` | Their printed `start_server.sh` recipe would extract with a per-machine model. Add `FALKORCHAT_MODEL_CONFIG="$PWD/config/models.json"`. |
| `test_opencode_config_resolution.py` (`Tree`), `test_start_demo_script.py` (`_run_demo`) | Copy **all** of `shlib/`, or the scripts abort. `HOME` is already temporary; `test_agent_name_handoff.py` inherits both. |
| `scripts/test_start_agent_team.sh` | Set `HOME="$T/home"` and unset both config variables. In the "no sha256sum" case, put `$T/bin` before `$NOSHA` in both `PATH` values: `$NOSHA` links all of `/usr/bin`, so the real `redis-cli` shadows the stub. |
| `server/tests/eval/*` | No edit: they use `config.py`'s default or real files, so scores stay comparable. |
| `coordination-graph/tests/fixtures/live.py`, `server/tests/conftest.py`, other server tests, `config/models.pwq-staging.json` | No edit: explicit variable. |
| `load_test.sh`, `Dockerfile`, `compose.yaml`, `rehearse_agent_team_wrapper.sh`, `claude/teco/hooks/test-ensure-environment.sh` | No edit: never source the helper. |

## 5. Build steps

Run from `falkor-chat/`. Owner: `coder`.

**B1: helper, check, unit tests.** New `scripts/shlib/model_overlay.sh`, `scripts/check_model_overlay.py`, `server/tests/test_model_overlay_resolution.py` (T1-T5). The helper returns 1 on refusal and reads `${HOME:-}`; the shipped file is `modelconfig.DEFAULT_MODEL_CONFIG_PATH`. Done: `cd server && .venv/bin/python -m pytest -q tests/test_model_overlay_resolution.py` passes.

**B2: the two plain servers.** `start_agent_team.sh`, `start_server.sh`, `test_opencode_config_resolution.py`, `test_start_agent_team.sh`, T6-T7 for both.
- Call `resolve_model_overlay` next to `resolve_opencode_config`, and `check_model_overlay "$VENV_DIR/bin/python"` between the venv and schema steps.
- `start_agent_team.sh`: replace the "Must NOT diverge" block, the variable's header entry, the warning (now only for source `env`), the banner's "do not override" and the closing "intentionally NOT exported" comment.
- `start_server.sh`: header, usage, "left unexported" comment.

Done: `./scripts/test_start_agent_team.sh` prints PASS, both pytest files pass, and `grep -nE 'NOT diverge|do not override|MODEL_CONFIG intentionally' scripts/start_agent_team.sh` prints nothing.

**B3: the demo path.** `start_demo.sh` (check between steps 2 and 3), `ensure_demo_models.sh` (check after its venv test, before `exec`), `test_start_demo_script.py`, T6-T7 for both; update both headers. Done: T8's command passes.

**B4: the isolated proof.** New `scripts/test_machine_model_overlay.sh` (§7). Done: it prints `PASS` and exits 0.

**B5: the eval recipe.** Both `seed_nlq_eval_corpus` files. Done: `grep -c 'FALKORCHAT_MODEL_CONFIG=' <file>` gives 2 for `.sh` and 1 for `.py`.

**B6: build-unit documents** (§8). Done: `grep -l 'graphmind-ai-lab/models.json' README.md AGENTS.md server/.env.example ../salesperson/README.md` lists all four.

## 6. Tests

All use a temporary `HOME`, no FalkorDB, no network.

| ID | Test | Turns red when |
|---|---|---|
| T1 | Variable over local; local over shared; shared leaves the variable unset; empty counts as unset | tiers swap, or an empty value reaches a child |
| T2 | One INFO line per source; a child process sees the value | the line is wrong, or `export` is dropped |
| T3 | `XDG_CONFIG_HOME` decoy: the `HOME` file wins. `HOME` unset: explicit works, else shared | XDG is honoured, or `set -u` aborts |
| T4 | Each helper row of §3.4 exits 1, names the path, never prints "shared default" | a broken state falls back |
| T5 | Real `modelconfig`. Each refusal prints one `ERROR` line with its own rule's message (§3.3) and no traceback. **1:** bad JSON; non-UTF-8. **2:** no `guard`. **3:** another embedder. **4:** changed `dim`; an extra parameter on that entry; `providers.lmstudio.baseURL`. **5:** undeclared provider in `defaults`; the same in an unused role; a local provider without `baseURL`; `"protocol": ["x"]` on a second provider | a rule or half of one is removed, or an exception escapes |
| | Pass silently: a chat-only change; a second provider for a chat kind; a `timeout`-only change on the embedding entry | rule 4 protects too much |
| | Providers file missing, malformed, non-UTF-8, or with an unset `{env:}`: the note names it, and a missing `ministral` entry still warns, exit 0. Without `lmstudio`: its own `ERROR`, exit 1. An overlay that repairs one broken entry and breaks another: rule 5. An unloadable shipped file (path patched): its own `ERROR`. A dummy key never appears | blame is misplaced, the warning is lost, or a key leaks |
| T6 | Each entry script in `Tree`: its first child and `uvicorn` see the local path; an explicit variable wins | a script is not wired, or exports late |
| T7 | Local file present; the stub venv `python` records its arguments and exits 1. The script exits non-zero, `check_model_overlay.py` was called, and no `create_workspace.sh`, seed, `uvicorn`, `ensure_demo_models.py` or (from `start_demo.sh`) `ensure_demo_models.sh` ran | the check is missing, late or ignored |
| T8 | **Isolation:** the script-spawning tests pass with a broken file in `HOME` | a test reads the machine's file |

T8, in `bash`; `FALKORDB_PORT=1` makes any database write impossible:

```bash
H="$(mktemp -d)"; mkdir -p "$H/.config/graphmind-ai-lab"; echo '{' >"$H/.config/graphmind-ai-lab/models.json"
export HOME="$H" FALKORDB_PORT=1; unset FALKORCHAT_MODEL_CONFIG
./scripts/test_start_agent_team.sh && cd server && .venv/bin/python -m pytest -q \
  tests/test_{model_overlay,opencode_config}_resolution.py tests/test_agent_name_handoff.py \
  tests/test_{start_demo,ensure_demo_models}_script.py
```

## 7. Isolated proof

**Scratch tree.** Copies of the real hook, `falkor-chat/scripts/`, `falkor-chat/config/` and `server/pyproject.toml`. Scripts find their paths from their own location, so none runs a repository script. The Python code and shipped `models.json` in effect are the repository's (editable install), read only. Two substitutions:
- `scripts/start_falkordb.sh` records its call and exits 1, so nothing in the tree can start a database.
- `server/.venv/bin/` holds `python` and `uvicorn` wrappers that `exec` the real venv's binaries, and a `pip` that does nothing. The shared venv is never written.

**Environment.** The hook runs under `env -i` with only `PATH`, a scratch `HOME`, `CLAUDE_PROJECT_DIR`, a separate `XDG_STATE_HOME` per case, free `AGENT_TEAM_PORT` and `FALKORDB_PORT`, and:
- `DOCKER_HOST=unix:///nonexistent.sock`, which passes `KEEP_ENV`: nothing under the hook reaches Docker.
- `http_proxy` and `https_proxy` on a closed loopback port, `no_proxy=127.0.0.1`: the transport is `urllib`, so any other host fails.

**Outside it,** the test starts a uniquely named `docker run --rm` FalkorDB on `127.0.0.1`, no named volume, and a standard-library fake provider answering `/v1/embeddings` (1024 values) and `/v1/chat/completions` (an empty extraction), logging each model. The scratch providers file declares `lmstudio` and `anthropic`, both `npm: @ai-sdk/openai-compatible`, both at the fake, with a dummy key.

**Preflight,** exit 2 before any launch: a chosen port is in use or is 3000, 6379, 6390, 8000, 8200 or 8300; `docker ps` *succeeds* under the hook's environment; or the scratch `start_falkordb.sh` is not the stub.

**Waiting.** Each wait has a time limit, and reaching it fails the case. First wait for evidence only this case's bring-up can produce: the stub's record (1), the `ERROR` line in the log (2, 3), or `/health` 200 (4, 5, after asserting that the port refuses before the launch). Cases 1-3 then wait until `fuser` reports no holder of the lock file, and only then assert. A free lock alone proves nothing: the hook returns before the launch takes it. Never probe with `flock`: it can take the lock and cancel the launch.

**Stopping.** Stop the pids `fuser` reports on the case's lock file until none is left; after 5 seconds send `SIGKILL` to the remaining ones (a server with an unreachable provider outlives `SIGTERM`). The `EXIT` trap first deletes the scratch `start_agent_team.sh`, so a launch in flight cannot start, then stops each case's holders, the fake and its own container by id.

**Cases,** in order:
1. *Dead FalkorDB port:* the stub recorded the call, and the `falkordb-dev` id and start time (or its absence) are unchanged.
2. *Invalid JSON:* the log has rule 1's message and `GRAPH.LIST` is empty.
3. *Different embedding model:* the same with rule 3's message.
4. *Valid file, extraction `anthropic/fake-chat`:* the `uvicorn` process's environment has the scratch path, and the pin equals the shipped embedding. `POST /documents` with `"producedBy": "architect"`, a seeded agent. Wait until `GET /documents/{id}` leaves `processing`: its status is `ready`, and the fake logged exactly `fake-chat` and the shipped embedder.

   Then stop the server, wait until its port refuses, and clear the fake's log, or the hook finds a healthy server and launches nothing.
5. *No file:* the log says "shared default"; after the same request with another text, the fake logged exactly the shipped extraction model and embedder. Control for 4.

## 8. Documentation

| Hit | Owner | Action |
|---|---|---|
| `falkor-chat/README.md` K-042 paragraph; `server/.env.example`; `salesperson/README.md` "Running the demo" | B6 | Name the file, the order, and that a bare `uvicorn` ignores it. |
| `falkor-chat/AGENTS.md`: "Model/provider configuration"; the demo paragraph and `SALESPERSON_DEF` trap (1), which name `qwen` as the default | B6 | Rewrite in place: order, embedding rule, defaults may differ per machine. |
| `falkor-chat/docs/SERVER.md` §1.3 (variable row), §1.7 (empty-`HOME` note), §1.8 (two files) | delegated writer, **once, at close** | Order, refusals, embedding rule, `--reload` limit. |
| `falkor-chat/docs/manuals/llm-provider-config.md`: two-files section, Walkthroughs 1-3 | `tico` | The per-machine file; its embedding provider's `baseURL` goes in the providers file. |
| `falkor-chat/docs/manuals/embedding-migration.md`: body and table | `tico` | After a shipped embedding or `dim` change, bring-up refuses until the per-machine file matches. |
| `claude/docs/manuals/team-knowledge-base.md`: "A rule specific to this workspace" | `tico` | Keep the ban; chat models may differ per machine. |
| `claude/docs/plans/agent-knowledge-base-strategy.md` | `architect` | Header pointer `Extended by:` this plan. |
| `docs/plans/python-web-quirks-kb-prod-migration.md` step 2(a) | `architect` | Also add the new `dim` entry to the per-machine file. |
| `falkor-chat/docs/HISTORY.md` | `teco`, at close | Delivery entry. |
| `falkor-chat/docs/DESIGN.md` §1.3; `claude/docs/SPEC.md`; hook comments; `config.py` error text; `claude/qa-engineer/`, `claude/data-scientist/`, `mcp-monitor/`, `kiro/`, `dashboard/`; dated records | — | No edit. |

## 9. Risks

- **A shipped change to the embedding, a `dim` entry or the set of kinds stops bring-up on machines with a file** until the line is copied. Intended; the open 4b embedder migration is the first case.
- **Hosted use.** With a hosted model in the file, the hook-started server spends unprompted, and every document ingested into `ws:agent-team` goes to that provider for extraction.
- **Later absorption** by the common gateway: `docs/requirements/llm-gateway.md` FR-14.
- **Rollback.** Revert the commits.

**Ready to implement:** B1 to B6 in order. No server code, hook or machine file changes.
