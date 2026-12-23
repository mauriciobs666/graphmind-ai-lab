# Review: per-machine model overlay plan

> **Status:** archived · **Owner:** `analyst` · **Tracks:** GAL-F0077

## Pass 1 (2026-12-23)

### Scope and verdict

Reviewed `falkor-chat/docs/plans/machine-model-overlay.md` against commit `7c6cb0c4`, the acceptance in `falkor-chat/docs/plans/machine-model-overlay-coordination.md`, root `REVIEW.md` and `falkor-chat/REVIEW.md`. The stakeholder's settled choices were not reviewed. Nothing was run against the live services except read-only queries.

**Verdict: needs changes** (1 blocker, 3 majors, 7 minors). The design is right. The blocker is in the proof's isolation and has a small, tested fix.

CPG: considered, not relevant — shell scripts and one small Python check; `cpg_falkorchat` has no freshness marker, so the code was read directly.

### Findings

#### B1 (blocker, verified) — The proof can start a second engine on the live data volume

§7 claims "It cannot reach live services" and stubs the scratch tree's `start_falkordb.sh`. That stub only covers the hook. The shim `exec`s the **real** `start_agent_team.sh`, whose `REPO_DIR` is the real repository, so its step 1 (`start_agent_team.sh:189-195`) calls the **real** `start_falkordb.sh` when the scratch FalkorDB does not answer and no `falkordb-dev` container is running.

I ran the real script with an unused `FALKORDB_PORT` and a recording `docker` stub. It issued:

`docker run --name falkordb-dev -p 26399:6379 -p 3000:3000 … -v falkordb-data:/var/lib/falkordb/data`

That is the live container name and the live volume, on the port the test writes to. If the live FalkorDB runs from `compose.yaml` instead, two engines share one volume, which `compose.yaml:12-14` says corrupts it. It needs two conditions (scratch container dead or slow, `falkordb-dev` absent), but the harm is to live data.

**Fix:** put a `docker` stub that always exits 1 first in the `PATH` given to the hook (`PATH` passes `KEEP_ENV`; the hook never calls `docker`). The test starts its own container with the real `docker`, outside that `PATH`. In my run the script then stopped at step 1 with exit 1 and nothing started. Add a case that points the hook at a dead FalkorDB port and asserts that the stub recorded the call and no container appeared; that case goes red if the stub is dropped.

#### M1 (major, verified) — A local file that passes rules 1-5 can still change where embeddings are computed

I prototyped rules 1-5 against the real `modelconfig`. A local file with `"providers": {"lmstudio": {"baseURL": "http://other:9/v1"}}` **passes**, and moves the embedding endpoint for both pinned and unpinned workspaces: the overlay's provider override wins over the providers file (`_build_provider_spec`), and the workspace pin fixes only the ref. §3.3 mentions a `baseURL` as "which the providers file can already do", but here the file the check exists to police does it. It is also likely in practice: `falkor-chat/docs/manuals/llm-provider-config.md` (Walkthrough 2) tells users to set `baseURL` in the overlay.

**Fix:** add a rule: the local `providers.<p>` entry must equal the shipped one, where `<p>` is the provider of the shipped embedding default (each provider, if that default is a role). Today's machine file has no `providers` key, so it still passes. A different embedding host stays possible in `opencode.local.json`. Add a T5 case. Full results are in the Appendix.

#### M2 (major, verified) — Settings missing from the local file are lost silently

§2 says a missing *kind* fails at first use. A missing `models` entry does not fail at all. With the shipped `lmstudio/mistralai/ministral-3-3b` entry absent from the local file, all rules pass and the resolved parameters go from `{'temperature': 0}` to `{}`. The storefront calls that model whatever the overlay's defaults are, so the demo would lose its pinned temperature with no message. The same applies to any role or model setting shipped later. Today's machine file has every entry, so nothing is wrong yet.

**Fix:** print one `WARNING` naming each shipped `models`, `roles` or `providers` key that is absent from the local file, with exit 0. State the behaviour in §3.4 and add a T5 case. This is worth more than rule 6 and can replace it (see m7).

#### M3 (major, verified) — T7 cannot fail for `ensure_demo_models.sh`

T7 stubs the venv `python` to exit 1 and asserts a non-zero exit with no `create_workspace.sh`, seed or `uvicorn`. `ensure_demo_models.sh:71` itself `exec`s that same `python`. I ran **today's** script, which has no check, under T7's conditions: exit 1, and none of the three ran. T7 already passes without the feature. It does discriminate for the other three scripts, which reach `create_workspace.sh` when the check is missing.

T5 has a related gap. Invalid JSON is refused by rule 5's `from_env()` as well as rule 1, and a missing `embedding` trips rules 2 and 3, so "a rule is removed" may not turn it red.

**Fix:** for `ensure_demo_models.sh`, have the stub record its arguments and assert that `check_model_overlay.py` ran and `ensure_demo_models.py` did not. In T5, assert each rule's own message and use an input that trips only that rule.

#### m1 (minor, verified) — A providers-file fault is reported as an overlay fault

`from_env()` also raises for a malformed providers file, an unset `{env:}`, an unreadable `{file:}` or a legacy variable. Rule 5 would print `ERROR: per-machine model overlay <path>: …` and advise fixing or removing the overlay, which does not help. It also refuses a run with both LLM consumers off, which today degrades to a pin `WARNING` (`embedding_migration.pin()`).
**Fix:** when the catalog fails to load or build, name the providers file as the cause. Skip rule 5 in that case too, as for a missing file, since the server refuses by itself when it needs providers.

#### m2 (minor, traced) — The check covers bring-up only, and `start_server.sh` reloads by default

With `--reload`, any file write under `falkor-chat/` restarts the worker, which runs `from_env()` again on the local file as it is then, unchecked. The pin still protects the model ref, but not `dim`, parameters or `baseURL`. No code change is needed.
**Fix:** say so in §3.3's "Not detected" sentence and in the `SERVER.md` §1.8 update.

#### m3 (minor, verified) — A workspace pinned to a model the shipped file does not declare is outside rule 4

With a pin to the 4b embedder, a local `models.<4b>` entry of `{"dim": 1024, "dimensions": 1024}` passes and is used. A pin naming a role would follow the local `roles`, although `pin()` never writes one. No workspace is in this state: `ws:acme` and `ws:agent-team` are both pinned to the shipped 0.6b.
**Fix:** narrow the "Pinned workspace" row to models the shipped file declares. The planned 4b migration adds that entry, so it closes the case.

#### m4 (minor, verified) — The consumer and documentation tables miss hits

My unfiltered sweep found these with no ruling:

| Hit | Suggested ruling |
|---|---|
| `falkor-chat/docs/DESIGN.md` §1.3 (live spec: "changing a model is a config-file edit") | Delegated writer at close, or an explicit no-change |
| `falkor-chat/docs/manuals/embedding-migration.md` body, not only its table: "editing this + restarting changes the global default" | `tico`: bring-up now refuses until the per-machine file matches |
| `falkor-chat/AGENTS.md`, `SALESPERSON_DEF` trap (1): falls back to the `step` default (`qwen/qwen3-4b-2507`) | B6: that default is now per machine |
| `docs/requirements/llm-gateway.md` FR-14 (falkor-chat moves onto the common gateway later) | Cite it in §9 as the open feature that will absorb this |
| `claude/docs/SPEC.md` hook table; `config.py` error text; `claude/qa-engineer/qa-testing-techniques.md`; `claude/data-scientist/lm-studio-model-notes.md`; `mcp-monitor/README.md`, `kiro/README.md`, `dashboard` guidance (all say to run `start_server.sh`) | No change: still true |

#### m5 (minor, partly verified) — T8 is undefined and larger than needed

T8 has no command, owner or comparison method, though B3 depends on it. The full suite, run twice, also writes `ws:test` and `reference-test` on the live FalkorDB at 6379. `config.py` does not change, so only tests that spawn the entry scripts can read the file: `test_opencode_config_resolution.py`, `test_start_demo_script.py`, `test_agent_name_handoff.py` and `test_ensure_demo_models_script.py`. They passed here with a temporary `HOME` (91 passed, 40 s).
**Fix:** define T8 as those four files plus the new one and `test_start_agent_team.sh`, run once with a broken file in `HOME`, all green.

#### m6 (minor, verified except where noted) — The proof's setup needs four more details

- **Finding what to stop.** The hook detaches the server, so the test has no pid, and an interrupted run can leave a bring-up that binds later. Every descendant holds the lock file open (I confirmed this with `fuser` on a `setsid nohup flock` child). Clean up with `fuser "$LOCK"` in the `EXIT` trap, until nothing holds it.
- **Waiting for a refusal.** "`/health` stays refused" is true at once. Wait for the lock to be released, then check the log and `GRAPH.LIST`.
- **One `XDG_STATE_HOME` per case.** The hook appends to one log, so an earlier case's "shared default" line could satisfy a later one.
- **The fake `anthropic` provider** must declare `npm: @ai-sdk/openai-compatible`; otherwise `_infer_protocol` picks an unsupported protocol and nothing starts. (Traced, not run.)

#### m7 (minor) — §9 understates two effects

- "Hosted cost" should also say that the text of every document ingested into `ws:agent-team` goes to the hosted provider for extraction, with no prompt.
- Rule 2 means that a new *kind* in the shipped file also stops bring-up on every machine with a local file, not only an embedding or `dim` change.

### Answers to the brief's questions

1. **Protection claim:** true for the model ref, the shipped models' `dim` and parameters, and `roles` indirection (refused by rule 3). Not true for `providers` (M1) or for pins to undeclared models (m3). `timeouts.embedding` may also differ; that affects failures, not vectors. Writes and queries resolve through the same gateway call (`embedding.py`, `services.py`, `tools.py`, `responder.py`), so they cannot diverge from each other.
2. **Superseded rule:** traced correctly. §4.3 and the Pass 2 "minor gap" both give only "a different embedding model" as the reason. The m4 citation is also correct: it concerns session environment.
3. **Order and visibility:** correct in all four scripts as designed. Only FalkorDB start-up and `pip` precede the check. `start_demo.sh` exports the path, so its `ensure_demo_models.sh` child sees source `env` and does not re-check. A plain call returning 1 stops the script under `set -e`; the helper must not be called inside `$(…)`, `if` or `||`. Under the hook the reason is only in the log, while the dashboard's `:8200` probe shows the server as down.
4. **Consumer table:** see m4. The rulings it does make are right.
5. **Tests and proof:** T1-T4 and T6 can fail for the reasons given. For T5 and T7 see M3; for T8 see m5. Proof cases 3 and 4 discriminate through the empty `GRAPH.LIST`. The proxy setting works as described: `urllib` bypasses it for `127.0.0.1` and not for other hosts. It is feasible here: 4 GB of memory available, the FalkorDB image is local, and the install stamp is current.
6. **What could be dropped:** rule 6 (replace it with M2's warning); proof case 5, which repeats T3; the "add that reason to each header" edits to the four maintenance scripts in B5; and T8's full-suite runs (m5). Rules 1-5 and the `seed_nlq_eval_corpus` recipe edit are needed.

### What's solid

- The plan's live-state claims hold: both servers use the per-machine file through an exported variable, both workspaces are pinned to the shipped embedder, and today's file passes rules 1-5.
- Refusing a different embedder, instead of quietly overriding it, matches "fails loudly".
- Leaving `config.py` alone keeps tests, evals and the container image on the shipped file.
- `HOME`-only lookup is right given `KEEP_ENV`.

### Open questions

None for the stakeholder. M1 narrows what a local file may contain, but follows from the plan's own rule that embedding settings may not differ per machine.

### Proposed REVIEW.md lines

Source: B1. Target: `falkor-chat/REVIEW.md`, "Always check", addition:

- A test or proof that runs a real bring-up script on scratch ports is run once with the scratch FalkorDB dead and a recording `docker` stub: `start_agent_team.sh`, `start_server.sh` and `start_demo.sh` then call `start_falkordb.sh`, whose defaults are the live container name and data volume.

## Pass 2 (2026-12-23)

### Scope and verdict

Reviewed the plan as revised after Pass 1, by a second reviewer, with the same baseline and standing instructions. Evidence: a prototype of rules 1-5 and the retry over the real `modelconfig` (24 inputs), the existing script tests, probes of the lock and of `DOCKER_HOST`, and a trace of every script the copied tree can run. No container, hook, start script or server was launched apart from those existing tests, so §7 itself is unrun.

**Verdict: needs changes** (2 majors, 3 minors, 2 nits; no blocker). The design and the isolation hold. Two acceptance checks cannot pass as written; both need only a few words in the plan.

**Stopping condition:** T8's command, run verbatim, exits 0 once the edits the plan lists are made; and §7 names the document's producer, a stop between cases 4 and 5, and a wait that cannot be satisfied before the bring-up starts. `teco` can check this by reading and by running `test_start_agent_team.sh` with `FALKORDB_PORT=1`; no third pass is needed.

CPG: considered, not relevant — shell scripts and one small Python check; `cpg_falkorchat` has no freshness marker, so the code was read directly.

### Pass 1 findings

- **B1: fixed, by a better form.** No copied script reaches a live service (Appendix, Pass 2 trace). With the dead `DOCKER_HOST`, `docker ps` and `docker inspect falkordb-dev` both fail here (run). Copies made at run time are byte-identical, so they still prove the real scripts.
- **M1: fixed.** Rule 4 refuses `providers.lmstudio.baseURL`, and even an empty `providers.lmstudio` (run).
- **M2: fixed.** A missing `ministral` entry warns and passes (run).
- **M3: fixed** for `ensure_demo_models.sh` and T5's per-rule messages. A gap of the same kind remains for `start_demo.sh`: P2-m1.
- **m1: fixed, by a better form.** The retry blames the overlay for a local provider without `baseURL`, which Pass 1's wording would have blamed on the providers file (run). Edges: P2-m2.
- **m2, m3, m4, m7: fixed** in §3.3, §3.3's table, §4 with §8, and §9.
- **m5: not fixed.** T8 is now defined, but cannot pass: P2-M1.
- **m6: fixed** for pids, per-case state directory and `npm`; the waiting rule is incomplete: P2-M2.

### New findings

#### P2-M1 (major, verified) — T8's command cannot pass, so B3 cannot be finished

T8 sets `FALKORDB_PORT=1` and runs `test_start_agent_team.sh`. I ran that script today with that port and a temporary `HOME`: exit 1 after 48 s, `FalkorDB did not respond at 127.0.0.1:1`. Its "no sha256sum" case uses `PATH="$NOSHA:$T/bin"`, and `$NOSHA` links all of `/usr/bin`, so the real `redis-cli` shadows the stub. The case then queries the real Docker daemon too (`docker inspect`, read-only). With the default port it passes only when the live FalkorDB answers, which also affects B2's done-condition. The four pytest files pass under T8's conditions (91 passed).

**Fix:** in §4's `test_start_agent_team.sh` row, add: put `$T/bin` before `$NOSHA` in both `PATH` values. I checked that this order finds the stub; `$T/bin` has no `sha256sum`, so the case keeps its meaning.

#### P2-M2 (major, traced; the lock part measured) — §7's cases 4 and 5 do not run as written

- **The POST is refused.** Nothing seeds a `User` in `ws:agent-team`; `seed_agent_team.sh` creates only `Agent` nodes. A `POST /documents` without `producedBy` is attributed to `u1` and raises `UnknownActorError` (400). **Fix:** send `producedBy` with a seeded agent.
- **Case 4's server is still up in case 5.** Only the `EXIT` trap stops servers. On the same port the hook sees 200 and launches nothing. **Fix:** stop the bring-up after each case, through its lock file, and clear the fake's log.
- **"Release" is already true before the launch takes the lock.** With the hook's launch line around a harmless command, the lock was free immediately afterwards in 199 of 200 tries, and `fuser` was empty in 82 of 100. The rest of the hook's run usually hides this, but not reliably. A poll with `flock -n` also took the lock from 7 of 200 launches, which then exited silently. **Fix:** wait, with a time limit, for the case's own terminal evidence (the `ERROR` line, the stub's record, or `/health`), then for `fuser` to be empty; never poll with `flock`. Give the background embedding and extraction calls a time limit too.

#### P2-m1 (minor, traced) — T5 and T7 miss four mutants

| Mutant | Why it survives | Add |
|---|---|---|
| `start_demo.sh` checks after step 3 instead of before | the stubbed child is `ensure_demo_models.sh`; T7 forbids only the `.py` | T7: `ensure_demo_models.sh` did not run |
| Rule 4 compares only `dim` | T5 changes only `dim` | an extra parameter on the embedding entry is refused |
| Rule 5 skips `roles` | T5's undeclared provider is in `defaults` | an unused role naming an undeclared provider is refused |
| Rule 4 refuses any `providers` key, or a `timeout` | no passing case has either | §3.3's second-provider recipe passes; a `timeout`-only change passes |

#### P2-m2 (minor, verified) — Inputs that rules 1 and 5 misreport

- A non-UTF-8 overlay raises `UnicodeDecodeError`, and `"protocol": ["x"]` raises `TypeError`. Neither is a `ModelConfigError`, so the script stops on a traceback without the promised message. A non-UTF-8 providers file does the same instead of giving the note. **Fix:** treat any exception from loading or building as that rule's failure.
- A providers file that parses but lacks `lmstudio` (`{}` included) builds a gateway both times, so rule 5 blames the overlay and suggests a remedy rule 4 refuses. **Fix:** if the shipped embedding provider is missing from the gateway, name the providers file and exit 1; the server would start and fail on the first embedding.
- If the providers file has a broken entry that the overlay repairs, and the overlay breaks another, the retry blames the providers file. **Fix:** print the first failure's text in the note.

None of these weakens the pin: rules 1-4 always run before the retry, so an exit 0 never lets a different embedder through.

#### P2-m3 (minor) — Two small choices are left to the coder

- Whether the missing-key `WARNING` prints when rule 5 is skipped ("after all five pass" says no). Suggest: print it, since it does not depend on the providers file.
- Rule 4 protects only the provider of the shipped embedding *default*, while the table says a pin to any model the shipped file declares keeps its settings. Suggest: use the providers of every shipped entry that declares `dim`. Today both give `lmstudio`.

#### Nits

- §7 says no script reaches the repository's copies. `falkorchat` is imported from the repository, so `DEFAULT_MODEL_CONFIG_PATH` is the real `config/models.json` (run). It is only read, but the scratch copy is not the one in effect.
- The header has no dated revision line for this revision.

### Fixes against each other, and buildability

Rule order, retry, warning and pin protection are consistent apart from the points above. Nothing rule 4 requires can appear in the warning. This machine's overlay passes every rule without a warning, using synthetic providers. B5 and B6 can be built as written; B1 needs P2-m2 and P2-m3, B2 and B3 need P2-M1, and B4 needs P2-M2. Proof cases 1-3 each go red for the reason stated (traced): without the check, bring-up reaches schema creation and `GRAPH.LIST` is not empty.

Growth-stops check: no resolution table, restated history or duplicated facts found. No earlier copy of the untracked plan was available, so growth itself was not measured.

**Unverified:** a full §7 run, including stopping by `fuser`, the closed proxy against a real host, and the fake provider's answers. Step B4 shows these.

### Proposed REVIEW.md lines

This replaces Pass 1's line, because the plan's form of the B1 fix is also valid. Source: B1 and P2-M2. Target: `falkor-chat/REVIEW.md`, "Always check", addition:

- A test or proof that runs a bring-up script on scratch ports is run once with the scratch FalkorDB dead and Docker unreachable (a recording `docker` stub, or `DOCKER_HOST` on a dead socket with a stubbed `start_falkordb.sh`): the start scripts then call `start_falkordb.sh`, whose defaults are the live container name and data volume. Its waits need evidence that the launch began, not only a free lock.

## Pass 2 addendum: late evidence from the first reviewer (2026-12-23)

This is evidence, not a second verdict: Pass 2 above is the gate. Before it was reassigned, I ran §7's design (as it stood before Pass 2's edits) in a scratch tree, with a prototype helper and check. The valid-file run and an unreachable-provider run were traced with `strace`.

**Points Pass 2 left unverified, now run**

- **Isolation holds.** The traced valid-file bring-up connected only to the scratch FalkorDB, its own port and the fake provider, never to a Docker socket. It opened nothing under the repository for writing. The `falkordb-dev` id and start time, the listeners on 8000, 8200 and 8300, the volume list, the live graph list and the venv timestamps were unchanged across the first full run.
- **The proxy guard works.** With `anthropic` pointed at another host, the calls went only to the closed proxy port.
- **All five cases gave the expected result.** With the check disabled, invalid JSON left `reference` and `ws:agent-team` in `GRAPH.LIST`, so cases 2 and 3 can fail.
- **Rule 5's stand-in catalog** (newer than Pass 2) blamed the right file on the 15 overlay and providers-file combinations I tried, including an overlay that repairs one provider and breaks another. This is a prototype; the diff review still has to judge the shipped code.

**Correction to P2-M2, first bullet (verified)**

`POST /documents` without `producedBy` returns 201, not 400. The application calls `services.ensure_actor(provider())` at startup (`app.py` lifespan), which creates the `User`. Sending `producedBy` is still fine, so the plan's case 4 works, but its parenthesis "no `User` is seeded, so without it the answer is 400" is false. **Fix:** delete it, and do not copy it into the proof script.

**New: A1 (minor, verified) — stopping a server needs a kill step**

After the unreachable-provider run, the server still held its lock 10 s after `SIGTERM`; a background retry is the likely cause (inferred). §7 stops pids "until none is left" and does not say what happens if one stays. **Fix:** after a few seconds, send `SIGKILL` to the remaining holders of this run's own lock files.

## Appendix

Prototype of rules 1-5 over the real `Overlay` and `ModelGateway`, one change at a time to the shipped file:

| Local change | Rules | Effect on embedding |
|---|---|---|
| Chat default to a hosted model | pass | none |
| `providers.lmstudio.baseURL` | **pass** | endpoint moves, pinned and unpinned |
| Extra parameter on the shipped embedding entry | rule 4 refuses | — |
| Embedding default through a role, same model | rule 3 refuses | — |
| `models.<4b>` with another `dim` and `dimensions`, workspace pinned to 4b | **pass** | `dim` and request parameters change |
| `roles.emb`, workspace pinned to `emb` | **pass** | model changes |
| `timeouts.embedding: 0.01` | pass | timeout only |
| `defaults.agent: ""` | rule 5 refuses | — |
| Shipped ministral entry removed | **pass** | none; chat parameters lost (M2) |

Pass 2 trace of the copied tree (§7):

| Script | What it can reach |
|---|---|
| hook | `REPO_DIR` from its own path; probes only the two given ports; `git` only for `cpg_*` graphs, none in the scratch store |
| `start_agent_team.sh` | `docker inspect` (dead socket), the stubbed `start_falkordb.sh`, the scratch venv's no-op `pip`, the scripts below, `uvicorn` on the given port |
| `create_workspace.sh`, `bootstrap_schema.sh`, `seed_agent_team.sh` | `redis-cli` on the host and port the hook passes explicitly |
| `pin_workspace_embedding_model.sh`, `embedding_migration.py` | the same port; the scratch providers file; the repository's `falkorchat`, read only |
| the server | the same port; the scratch providers file, whose providers both point at the fake |
