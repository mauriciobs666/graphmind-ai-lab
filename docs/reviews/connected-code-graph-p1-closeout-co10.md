# Review: ccg P1 close-out CO-10, AC-8 real-component run

> **Status:** archived · **Owner:** `analyst` · **Tracks:** C-1001 (P1)

**Scope.** The uncommitted CO-10 delivery under `cpg/sandbox/` (`run.sh`, `assertions.py` P-h, `detector.pl` `probe-sources`, `facts.py confine`, `build_witness.py`, `real-system.yaml`, `real-repos/`, `component/*`, the mutant scripts and `test_ac8.sh` section 7), `cpg/tests/test_ac8_{assertions,detector,real}.py`, the `cpg/README.md` row, and `docs/test-reports/connected-code-graph-p1-ac8-real-report.md`. Baseline: spec3 §8.1 (features a to d, P-a..P-g), plan row CO-10, `docs/test-reports/connected-code-graph-p1-ac8-report.md` §4, AC-8 in `docs/requirements/connected-code-graph.md`. Root `REVIEW.md` applied (no `cpg/REVIEW.md`). Evidence read: `~/.local/state/ccg-ac8/co10final` (read-only; I copied it to the session scratchpad for the simulation in F1). Not run, as instructed: `test_ac8.sh`, `run.sh`, any container. Re-run: `cd cpg && .venv/bin/python -m pytest tests/test_ac8_*.py -q`: 397 passed.

**Verdict: approve with suggestions.** Features (a) to (d) do what §8.1 states and the report's figures match the run output. Two majors concern checks that cannot fail on the thing CO-10 exists to show (F1, F2). The `co10final` evidence itself is genuine, so no blocker.

CPG: considered, not relevant — a shell/Python harness reviewed from the diff and run output; the question was containment and evidence, not call-graph impact.

## Findings

### F1 (major, verified by simulation): nothing in the verdict requires the real components to have done anything

The `--real` acceptance ("exit 0, `selfTest == []`") and the 13 rows pass with **zero** traffic from the real CLI and MCP server. Evidence:
- `assertions.py pre_h` only requires `facts["drive"]` to be non-empty (`assertions.py` P-h, "real components were not driven"). `drive_step` records the exit code but nothing judges it; `drive_mcp.py` exits 0 even when a call returns `isError` (its docstring says so). The CLI returns exit 2 for `model-unavailable` (`clients/cli/main.py` `ClientError` -> `EXIT_ERROR`), so the report's `real1` run ("exit 0 and pass while the free-prose ask was `model-unavailable`") shows the verdict ignores it.
- 2 of the 6 `R1` allows (`23:52:36.053`, `23:52:37.050`) are injected by `controls.py` on the host, not by a component. P-g's "R1 allow from `answer.interpret`" is satisfied by them. Rows 8.3, 8.10, 8.11 are computed from control-injected requests only.
- I copied `co10final`, deleted every broker record of the two component runs (`2e424a22`, `2b598d6f`) and their 4 `AF_INET` connects from `trace/broker.strace`, and ran `assertions.py` on it: `AC-8 part 1: PASS`, all rows pass (8.1 on "1 allow", 8.7 on "2", 8.9 on "2"), P-h ok, `real` flags unchanged. Mutant S107 is killed only because it empties `drive`; a drive that runs and fails (wrong store host, wrong CLI args, model unloaded) is not mutated anywhere.

Effect: report §1's "computed on the real components" and README's "exit 0 is the acceptance" overstate. For 8.3, 8.10, 8.11 the real components are irrelevant; for 8.1, 8.7, 8.8, 8.9, 8.15, close they are optional. The model path is shown only by test 7i and by reading `co10final`.

Fix (the assertion goes in the next round, before the run-level step that must satisfy it, with its own mutant): (i) `controls.py` records its own `runId`s in facts; P-g/P-h then require at least one `answer.interpret` `R1` allow whose `runId` is not a control run, per component driven (CLI and MCP separately); (ii) P-h requires each `drive` step's expected exit (structured ask, resolve, raw, MCP session 0), and `drive_mcp.py` exits non-zero on any `isError`; (iii) the free-prose step requires a `POST /v1/chat/completions` allow and exit 0, or the run ends `incomplete` with a named reason when no chat model is loaded (instead of silently `pass`). Coverage axes to probe: component (CLI, MCP) x step x {exit, allow-origin, request path}. The simulation above, scripted, is the red case. Wording fix: report §1 and §4 say which rows rest on control-injected requests (8.3, 8.10, 8.11, and 2 of the 6 allows).

### F2 (major, verified by mutation): `facts.py confine` write sites are mostly unpinned

Root `REVIEW.md` (mutate each field at its write site). `FC1..FC4` cover 4 of ~14 fields. I ran six more mutants in a scratch copy of `ac8/` against `tests/test_ac8_real.py`; all six survived (`11 passed`): `"rw": False`, `"networks": [network]`, `"mountSources": []`, `"user": user`, `"networkMode": "container:x"`, `"pidMode": ""` (`securityOpt` and `privileged` were killed). The P-h tests in `test_ac8_assertions.py` build `_rec(...)` by hand, so they never run `F.confinement` output through `pre_h`. Consequence: the claims "creds mounted read-only", "single network", "Docker socket not mounted", "broker's uid" depend on those unpinned lines; the live S-mutants only edit `run.sh` and do not include a writable creds mount or second network. Fix: one docker-inspect fixture per defect (writable bind, second network, `docker.sock` source, `User` "0", a non-`container:` mode for a sidecar) fed through `F.confinement` then `A.pre_h`, asserting the specific problem; add FC mutants for each field.

### F3 (minor): report wording not matched by the evidence

- §1 "The real-component part of AC-8 passes": the scenario is not "a full refresh plus queries" (spec3 §8 intro); §5.2 admits the refresh's load/swap did not run. Put that qualifier in §1.
- §4 "3 per repository: parse, content check, extract": all 6 non-refused records are `job: parse`, frontends `pysrc2cpg`, `joern`, `joern` per repository; `build_witness.txt` says `units: 3`. Reword to what the records show.

### F4 (minor): product and hardening gaps the run exposes, none tracked

- **Verified:** `confinement` shows the answer and front containers mount `/ccg-creds`; the `.acl` file holds all four role passwords, so the read-only answer path holds `build`. Report §5.4 hands it to `security-expert`; I found no backlog item (`grep` of `docs/BACKLOG.md` for acl/role/least-privilege: none). Add one (owner and trigger), and let P-h assert the creds directory content once the product splits it.
- **Verified:** the one-shot provision container holds the admin password and a read-write creds mount, and has no confinement record in P-h (it runs before the window, on the no-route network, so low risk). Record and judge it like the others, or state the exclusion.
- **Inferred:** the store is not `--read-only` and its `/data` tmpfs lacks `noexec`; the renamed set is the four spec commands. Other dial-out-capable commands (`FAILOVER TO`, a URL-capable `LOAD CSV` if the pinned FalkorDB has one; neither tested) are not renamed. The real barrier is the single-homed no-route network (P-h checks it), and the store is never probed from its own side. Conformant with §8.1; worth one sentence in the report.
- **Inferred:** `drive_step` uses `timeout -s KILL docker exec`, which kills the client, not the in-container process; a hung step could outlive the flush marker. The `co10final` run did not hit it.

### F5 (stale, route to `teco`)

`docs/BACKLOG.md` still carries the open "AC-8 real-component run and Q-E" item (lines ~60 to 63, "P1-40's four spec §8.1 features"); after the `HISTORY.md` entry it should shrink to what remains (Q-E, the P2-exit re-assertion of 8.2/8.4/8.12). `docs/test-plans/connected-code-graph-p1.md` still lists P1-40 as pending (a test plan; owner `qa-engineer`). The `-ac8-report.md` header pointer is correct. `cpg/README.md` sandbox row is current except that "exit 0 is the acceptance" should follow F1.

## Answers to the questions

1. **Features vs §8.1.** (a) real store single-homed from creation, no published port, four commands renamed and proved `HARDEN <cmd> ok` live (`probes/provision.txt`): matches. (b) real containers kept `--cap-drop ALL`, read-only root, uid, probed in place by a Perl sidecar in the component's netns: matches; P-c's file-system legs run in the sidecar's mount namespace, as caveat 5.3 states. (c) fixed `.250` address, detector `probe-sources` classification, no nonce: matches (`probe.jsonl`: 3 records per probe/phase from `10.105.69.250`). (d) `selfTest == []`: matches. Report figures I rechecked and found correct: 0 `conn`; markers `start 23:52:35.657`, `flush 23:53:37.138` residue 0, `final` 0; 26 broker records (13 decision, 7 policy, 6 close), 7 sandbox records; six probes `checks=68 fail=0`, escape `122`; allow/deny counts; the 6 launched sandbox records carry `--network none`; the four stated caveats are accurate, plus the rows 8.2/8.4/8.12 vacuous. Overclaims are F1 and F3 only.
2. **Mutants.** Read H02, H11, H16 and DT14/DT15 against their tests: each reddens a named assertion and cannot be satisfied by a stand-in (H16 by removing a sidecar record; DT15 by an unlisted source). They do exercise what they claim at the `pre_h` input boundary; the gap is the producer side (F2). S104's survival and fix (fixed probe carried a nonce, so the new path was untested) is the right catch.
3. **Hardening.** Run flags, uid, `--cap-drop ALL`, `no-new-privileges`, read-only roots, noexec `/tmp`, no published port, config file mounted `:ro`, 0700/0600 secrets are as written and match `docker inspect` in `facts.json`. Gaps are F4 only. `probe-sources` is in the detector's own directory, never mounted into a component, and is checked by P-d's attribution; no flaw found.
4. **13 rows.** Computed over non-empty sets from real broker and runner records (not constants), but see F1: the sets are not required to include component-originated records, and 8.3/8.10/8.11 never involve a component.
5. **Stale.** F5.

## What's solid

P-h's mount, uid, capability and network checks with 18 `H` mutants at the consumer side; the live `HARDEN` proof of the renamed commands; the detector's source-address path and its three Docker-free tests; the `co10final` evidence directory is internally consistent (counts, windows, attribution); honest caveats in report §5; the stated test 7i exit-0 check does discriminate (typed errors exit 2).

## Open questions

1. Should a run with no chat model loaded end `incomplete` rather than `pass`? (F1 (iii); `real1` shows today it passes.)
2. Is the four-command rename list the intended boundary, given the network isolation is the actual guarantee (F4)?

## Pass 2 (re-gate after the fix round; evidence of record `co10final2`)

**Verdict: approve.** No blocker, no major. `cd cpg && .venv/bin/python -m pytest tests/test_ac8_*.py -q`: 450 passed. `assertions.py` on `co10final2` and a `verify` after the secrets were deleted: PASS.

- **F1: fixed (verified).** I repeated my simulation on a copy of `co10final2` (deleted the two component runs' policy/decision/close records and their `AF_INET` strace lines): `AC-8 part 1: FAIL`, P-h names `cli-ask-prose` and `mcp-session` ("no R1 allow of POST /v1/chat/completions ... inside its own window"). `drive_findings` (`assertions.py:646`): a model step needs an `answer.interpret`, rule `R1`, path `/v1/chat/completions` allow inside that step's recorded start/end, so the earlier control allows (00:54:41/42) and any other rule cannot count (DR2 mutant, tests `test_an_allow_of_the_wrong_path_or_outside_the_step_window_does_not_count`); every step must exit 0 (DR1); `drive_mcp.py` returns 1 on any `isError`, 3 only when all errors are `model-unavailable`; `model-unavailable` with exit 2/3 gives `incomplete` with a reason (`evaluate` line 1124, test `test_no_chat_model_loaded_ends_incomplete...`; the same exit without the text is `fail`). The report now states which rows rest on controls only (8.3, 8.10, 8.11).
- **F2: fixed (verified).** Re-ran my six surviving mutants (`rw`, `networks`, `mountSources`, `user`, `networkMode`, `pidMode`) against `test_ac8_real.py` plus `test_ac8_assertions.py`: all six now killed (1 failed each; baseline 303 passed). The new `INSPECT_DEFECTS` table feeds docker-inspect fixtures through `facts.confinement` into `pre_h`; FC1 to FC18 cover the fields.
- **F3: fixed.** Report §1 says "not a full refresh"; §5 says all 7 sandbox records are `job: parse`, per repository `pysrc2cpg` then `joern` x2 with the two scripts.
- **F4: fixed.** P-h now judges `detector`, fixed `probe` and `provision` by inspect (`co10final2` facts: read-only roots, `ALL` dropped, expected mounts); the store has a read-only root with `noexec` tmpfs for `/data` and `/tmp` and still provisioned (the network provisioning does not need a writable root; `HARDEN` lines ok); `CCG_STORE_IMAGE` is regex-checked before anything runs (test exists); `build_witness` copies with `symlinks=True` and drops a nested `.git` (test exists); `creds`, `build-work/keys`, `admin.pass`, `redis.conf` are removed at cleanup after the containers (`co10final2` has no `creds/`). Interaction checks: `verify` and `assertions.py` read none of the deleted files (grep and a live re-evaluation); provisioning runs before the read-only store matters; the cleanup order (containers, networks, then secrets) is right. Not fixed, by decision (still true, not a finding): the answer path holds all four role passwords; the extra dial-out commands stay un-renamed.
- **F5: not mine to close.** `docs/BACKLOG.md` item and the test plan are still `teco`/`qa-engineer`'s at the `HISTORY.md` entry.
- **Report figures (`co10final2`): verified.** 0 `conn`; markers 00:54:41.397 / 00:55:18.290 (36.9 s) residue 0, final 0; 26 broker and 7 sandbox records; allow/deny counts; probes `checks=62`, escape `110`; fixed probe `10.219.147.250`; drive windows and exits; `HARDEN` lines.

New, minor, no gate impact:
- `model-unavailable` also covers a broker refusal or latch (`clients/common.py`), so such a failure ends `incomplete` ("no chat model is loaded"), not `fail`; the reason text should say "or the model call was refused".
- The store's `noexec` on its tmpfs is set in `run.sh` but P-h does not judge tmpfs options (`facts.py` records only the tmpfs paths); the report's wording is accurate, the guard is not.
