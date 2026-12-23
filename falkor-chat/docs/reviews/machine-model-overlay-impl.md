# Review: per-machine model overlay, implementation

> **Status:** archived · **Owner:** `analyst` · **Tracks:** GAL-F0077

## Pass 1 (2026-12-23)

### Scope and verdict

Reviewed the uncommitted build of steps B1 to B6 against baseline `7c6cb0c4`, `falkor-chat/docs/plans/machine-model-overlay.md` §3 to §8, the acceptance in `falkor-chat/docs/plans/machine-model-overlay-coordination.md`, root `REVIEW.md` and `falkor-chat/REVIEW.md`. `falkor-chat/docs/SERVER.md` and the manuals are left to the feature close and were not judged.

**Verdict: approve with suggestions** (no blocker, no major, 2 minors, 2 nits). The build conforms to the plan.

CPG: considered, not relevant — shell scripts and one small Python check; `cpg_falkorchat` has no freshness marker, so the code was read directly.

**Not run:** `test_machine_model_overlay.sh` itself, because this review was briefed not to start containers or launch the hook. Its cases were read; three of its parts were run alone (below). The one full green run is another agent's report. The full server suite was not run.

### Findings

#### m1 (minor, verified) — Three behaviours of the check have no test that fails without them

I ran 56 mutants of the check, the helper and the four scripts against `test_model_overlay_resolution.py` and `test_opencode_config_resolution.py`. 49 went red and 7 survived. Three survivors change behaviour (each confirmed by running shipped and mutated code on the same input):

| Mutant in `check_model_overlay.py` | Input that shows it | Shipped | Mutant |
|---|---|---|---|
| The last `except Exception` in `_check_references` (real catalog) narrowed to `ModelConfigError` | a provider's `apiKey` is `{file:…}` and that file is not UTF-8 | note, exit 0 | 39-line traceback, exit 1 |
| `local_ref != shipped_ref or` removed (rule 3) | the local embedding default is a role whose first model is the shipped one | refused | passes |
| `shipped_model` dropped from rule 4's provider set | a shipped file whose embedding entry has no `dim`, and a local `providers.lmstudio.baseURL` | refused | passes |

The first matters most: plan §3.3 says any exception while building is that step's failure, never a traceback. **Fix:** add these three inputs as T5 cases. The code is already right.

The other four survivors need no action: the check before `pip`; the check only when `pip` ran (`start_agent_team.sh`; see n1); a per-model `protocol` on the embedding entry not exempt (nothing reads it); and the one-line folding of error text, for which I found no input that differs.

#### m2 (minor, verified) — The proof's "graphs were created" assertion passes when the store does not answer

`scripts/test_machine_model_overlay.sh:303-304` tests only that `db GRAPH.LIST` printed nothing. With no server on the port, `redis-cli` prints nothing on stdout and exits 1 (run). If the 1 GB container died after the bring-up's step 1, cases 2 and 3 would still report "nothing written". The next case's `FLUSHALL` would then fail, so the script would normally still end red, but for the wrong case.

**Fix:** `graphs="$(db GRAPH.LIST)" || bad "the scratch store does not answer"`. In `--controls`, also plant one graph in the scratch store before `expect_refusal` reads the list, and require this message. The controls never reach the assertion today, because they return at `[3/5]`.

#### n1 (nit, verified) — No test pins that `start_agent_team.sh` checks when `pip` is skipped

Moving the check into the branch that runs `pip` leaves both pytest files green, and that script normally skips `pip`. The shipped placement is correct. **Fix:** in `test_start_agent_team.sh`, assert the check call on a run with a current stamp and a local file.

#### n2 (nit) — Two documentation sentences are slightly narrower than the code

- `falkor-chat/AGENTS.md` and `README.md` say "the start scripts" use the per-machine file. `ensure_demo_models.sh`, which can be run alone, does too. Name it.
- `salesperson/README.md` says the embedding *model* must be the shipped one. Its settings must be too.

### Answers to the brief: B1 to B3

1. **Blame (rule 5): correct.** 40,000 random pairs of overlay and providers file went through the shipped check and the real `ModelGateway`. They included missing, null and malformed entries, `{env:}` and `{file:}` references that were good, unset, missing and non-UTF-8, bad protocols, and roles. There were no violations of these rules: an overlay-caused failure never passes; a note appears exactly when the real gateway refuses; the overlay is never blamed for something a sound providers file would fix. Replacing the stand-in with the real catalog gave 2,432 violations in 6,000, so the probe can fail. When both files are bad, one fault is reported per run.
2. **Embedding protection: holds.** In every accepted pair that built, the reference, address, key, headers, protocol, parameters and `dim` equalled the shipped result, unpinned and pinned to the shipped model. With rule 4 removed the probe found 136 violations. The plan's stated limits remain: a pin to a model the shipped file does not declare, and timeouts. A zero timeout can make embeddings fail, but cannot change them.
3. **Order and refusal: correct in all four scripts.** With the *real* check in a stub tree, a different embedder stopped each script with exit 1 before any workspace, seed, load or server step; a chat-only change ran to the end. An explicit variable is never checked. Empty counts as unset, and an inherited `MODEL_OVERLAY_SOURCE` is dropped. Calls are plain, so `set -e` applies; adding `|| true` turns a test red in each script.
4. **Behaviour without the file: unchanged.** I ran the baseline and new versions of each script in the same stub tree and compared every child's arguments and whole environment: identical with the variable unset and with it set. An *empty* variable is now removed, as planned; before, `config.py` took it as an empty path. Only messages differ otherwise.
5. **What the stub leaves unproved:** that the real check runs from each script. The proof covers `start_agent_team.sh` only. The helper tests join the real helper to the real check, and my run in answer 3 covered the other three, so I ask for no further test.
6. **Secrets: the premise is true, and wider than reported.** With a key inside a `baseURL`, the server's own error quotes it, as does the pin step's `WARNING` (traced). The server also logs every provider's address at INFO on each *healthy* start (`modelconfig.py:544`, run), which the check does not. Both print a key pasted by mistake as `{env:<key>}` or `{file:<key>}`. An ordinary `apiKey` or header value was never printed. Under the hook both outputs go to the same log, `~/.local/state/graphmind-ai-lab/agent-team-8200.log`. The file is mode 664, but `~/.local` is 0700, so other users cannot reach it. Accepting it as a follow-up is sound; the follow-up should include the INFO line.
7. **Headers: correct, current-state only and brief.**

### Answers: B4 to B6

1. **Isolation: no path to a live service found (traced).** The hook gets only scratch values through `env -i`; `start_falkordb.sh` is a stub, and Docker is on a dead socket. Live ports are refused, including through `TEST_*_PORT`. `FLUSHALL` goes through the script's own container by name, never a port. Both providers point at the fake. On `INT`, `TERM` and `HUP`, the trap first removes the script a late launch would need. Only `SIGKILL` of the test itself would leave its container and server behind, both on scratch ports.
2. **The three things the coder never saw:**
   - *Graph assertion:* a backstop, because `[3/5]` is printed before the first write. It has the gap in m2.
   - *Closed proxy:* works. With the proof's three variables, the real embedding client reached `127.0.0.1` and was refused for `127.0.0.2` and `localhost`; without them it reached all three. It is a second barrier, so it needs no case.
   - *SIGKILL step:* works. I ran the script's own `stop_holders` on a process tree that ignores `SIGTERM`: four holders, none left after 5 s.
   - No other case can pass without its title being true, as far as I could trace.
3. **Documentation: matches the code** apart from n2. Only four product scripts source the helper; a bare `uvicorn` and the one-off scripts do not. The `falkor-chat/AGENTS.md` growth (77 words) is new scope; the file was already over the size guideline.
4. **Seed recipes: all three work when pasted from `falkor-chat/`.** I ran each as printed (the `.sh` header with its comment marks removed, the `.sh` error, the `.py` error) against a stub `start_server.sh`; all variables arrived and the overlay path existed.

### Checks run

- Plan T8's command, with a broken file in a temporary `HOME` and `FALKORDB_PORT=1`: 179 passed, and `test_start_agent_team.sh` prints PASS. The B1 to B3 files were unchanged from start to end of this review (checksums).
- Mutants, random pairs and script comparisons ran on copies outside the repository.

### What's solid

- The stand-in catalog is a simple way to assign blame.
- Comparing settings as JSON text catches `1024.0`, which Python's `==` would accept and the gateway would drop.
- The proof demonstrates its own preflight refusals before it launches anything.

### Open questions

None.

## Pass 2 (2026-12-23): feature-close check

### Scope and verdict

Baseline: the shipped diff `857de5b1`. Checked: the fixes for Pass 1; the uncommitted `falkor-chat/docs/SERVER.md` (§1.3, §1.7, §1.8); the changed parts of the three manuals; the two plan edits. This was a static check: no container or server was started, and `test_machine_model_overlay.sh` was read, not run. Whether the manuals' steps work is `qa-engineer`'s to say.

**Verdict: approve with suggestions** (no blocker, no major, 3 minors, 2 nits). The close need not wait for another pass; `teco` can check the replacement texts by reading.

CPG: considered, not relevant — documents, shell scripts and one small Python check; `cpg_falkorchat` has no freshness marker, so the code was read directly.

### Pass 1 findings

- **m1: fixed.** All three inputs are T5 cases now (`non-utf8-key-file`, `test_rule_3_a_role_does_not_stand_in_for_the_shipped_model`, `test_rule_4_covers_the_default_embedder_without_a_shipped_dim`). The mutants were not re-run.
- **m2: fixed.** `GRAPH.LIST` failing is now a failure, and the `2-graph-planted` control must go red with exactly that message (read, not run).
- **n1: fixed.** `test_start_agent_team.sh` asserts the check on a run that skips `pip`.
- **n2: fixed** in `falkor-chat/AGENTS.md`, `falkor-chat/README.md` and `salesperson/README.md`.

T8's command, with a broken file in a temporary `HOME`: 182 passed, and `test_start_agent_team.sh` prints PASS (12 cases).

### New findings

#### P2-m1 (minor, traced) — The stated reason for the embedding rule is not the real one

`SERVER.md` §1.8 and the docstring of `check_model_overlay.py` say the embedding may not differ "because other servers search the same stored vectors". Each server process serves one workspace, and in the normal setup only one server serves it. The rule is needed with a single server too: vectors stored earlier match only the model that made them. The manuals give that reason, so the three descriptions disagree here.

**Fix,** in both places: replace "because other servers search the same stored vectors" with "because stored vectors are searchable only with the model and settings that made them".

#### P2-m2 (minor, verified) — §1.8 does not say that the embedding provider's address is covered

The check refuses a per-machine `providers.lmstudio.baseURL` (run). §1.8 says only "a changed embedding model or setting", and its next paragraph presents an overlay `baseURL` as an override that always works. The manuals do state the limit. This is not an omitted contract, because §1.8 names the docstring as the home of the exact rules, but it is the case users are most likely to meet.

**Fix:** replace "a changed embedding model or setting;" with "a changed embedding model or setting, or a changed `providers` override (`baseURL`, `protocol`) for its provider, whose address belongs in the providers file;".

#### P2-m3 (minor, traced) — `start_demo.sh` prints two overlay lines, and the second looks wrong

`start_demo.sh` exports the path, so its `ensure_demo_models.sh` step prints a second line for the same file: `(set by FALKORCHAT_MODEL_CONFIG)`. The user never set that variable. `llm-provider-config.md` now sends readers to this line to find out which file is in use, and §1.8 says one line is printed.

**Fix:** in Walkthrough 1 step 4, after the three forms, add: "`start_demo.sh` prints a second line, from its model step, saying `(set by FALKORCHAT_MODEL_CONFIG)`; the first line is the one that tells you where the file came from." In §1.8, change "one `INFO: model overlay:` line on stderr names" to "each prints an `INFO: model overlay:` line on stderr naming".

#### P2-n1 (nit, verified) — The manual's error table is incomplete

- `cannot be loaded` also covers valid JSON with a bad role, so "Repair the JSON" can mislead. Use "Repair the file as the message says."
- No row covers `is not readable`, `is not a regular file` and `is not a searchable directory`. Add one: "Fix the path or its permissions."
- `ERROR: providers file <path>: does not declare lmstudio` also stops the start and has no entry. Add: "Declare that provider in the providers file."

#### P2-n2 (nit, traced) — "the server itself refuses it"

In §1.8 this is true only when an LLM consumer is on. Write "since the server itself refuses it when it needs it", as the docstring does.

### Answers

1. **`SERVER.md`:** apart from the points above, every added sentence matches the shipped scripts. No change history was added, the numbering is unchanged, and §1.3 and §1.7 are correct. Nothing else the diff changed is missing.
2. **Manuals:** the other factual claims hold. In particular, `extraction` has no workspace override; both quoted migration errors match the real output; the one-off scripts and the container use the shipped file; the hook passes no provider key; and the log path is right.
3. **Plans:** the header pointer is correct. The order in step 2(a) is right (run): the 4b entry in the per-machine file alone passes, the shipped file alone is refused, and a rollback of the shipped file passes. The stage 3 claim is true (traced): `hold` covers only a failed `exec`. After it, the script's exit 1 ends the process, the lock is freed, and each relaunch is refused until the entry is added.
4. **Agreement:** spec, manuals and docstrings agree on order, checks and consequences. They differ only in P2-m1 and P2-m2.

Growth-stops check: the added text is new scope; I found no restated history.

### Drift, not caused by this change

- `llm-provider-config.md` Walkthrough 6 says "name all four explicitly, as above", but the example sets three properties.
- `docs/plans/python-web-quirks-kb-prod-migration.md` step 2(b) cites line 137 for the `EMBEDDING_DIM` default; it is line 134 now.
- `salesperson/README.md`, manual sequence: it starts in `falkor-chat/` and then runs `cd salesperson`, which is not there.

### Proposed REVIEW.md lines

**Pass 2 line of `falkor-chat/docs/reviews/machine-model-overlay.md`: confirmed, reworded.** The proof script enforces it only for itself, not for the next such test. The text below replaces it. The second line comes from this feature: the 4b migration plan edited the shipped overlay without the per-machine step until this close.

Target: `falkor-chat/REVIEW.md`, "Always check", two additions at the end of the list:

- A test or proof that runs a real bring-up script on scratch ports is run once with the scratch FalkorDB dead and Docker unreachable (`scripts/test_machine_model_overlay.sh`, case 1, is the model): the start scripts then call `start_falkordb.sh`, whose defaults are the live container name and data volume. Its waits need evidence that the launch began, not only a free lock.
- A plan or change that edits the embedding default, a `dim` entry or the set of `defaults` kinds in `config/models.json` says when each machine's `~/.config/graphmind-ai-lab/models.json` gets the same edit. An *added* `dim` entry or kind goes there first. A *changed* embedding default or `dim` cannot: while the two files differ, in either order, every bring-up on that machine is refused, so the plan names that window.

Prune: none. m2 of Pass 1 needs no line, because root `REVIEW.md` already requires a positive control for every check.
