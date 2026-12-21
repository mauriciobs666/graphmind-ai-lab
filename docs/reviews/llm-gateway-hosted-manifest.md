# Review: hosted manifest flip, its tests, and runbook step 13d

> **Status:** active · **Owner:** `analyst` · **Tracks:** GAL-F0046

## Scope & verdict

Reviewed the uncommitted `git diff -- cpg llm-gateway` (four `cpg/` files plus `llm-gateway/deploy/RUNBOOK.md`) against `docs/plans/llm-gateway-hosted-ccg.md` (3B, 3C, 4, 6, 7) and the committed `docs/plans/llm-gateway-docker-free-store.md`. No component `REVIEW.md` exists for `cpg/` or `llm-gateway/`; root `REVIEW.md` applied (evidence bar, mutation of plumbing arguments).

**Verdict: approve with suggestions.** The flip and its tests are sound; the runbook delta has one major gap (13d's config replacement breaks the 13c smoke it tells the owner to use, and omits plan 6.6's `needs_provider_key` step) and stale prose that now contradicts the flip.

CPG: considered, not relevant — a one-line config flip, three test files and a runbook; `ccg` answered `store-error`, so grep and test runs stood in.

Run: `cd cpg && PYTHONPATH=. .venv/bin/pytest -q -p no:cacheprovider` on the three files: 205 passed. Plus 15 affected files (manifest markers, front gateway(+hosted), gateway suites fr3/fr8, broker transport/policy/forward/server/startup, units, clients, front clients, build dispatch, refresh): 1010 passed, 1 failed (`test_units.py::test_discover_units_on_the_monorepo_equals_the_committed_golden_list`). That failure is unrelated to the flip: the monorepo now has `dashboard`/`salesperson` units the golden lacks (a unit-list diff, no egress involved); it is a golden to regenerate by its owner, not caused by this diff. Not run: the full cpg suite, live/sandbox (ac8) suites.

## Findings

### Major

**M1. 13d step 1 replaces the 13a hosted block and drops the `smoke` call site and `deploy-smoke-*` bound that 13c's test needs; step 4 also omits the `needs_provider_key` test the plan requires (RUNBOOK.md:403-426; plan 6 item 6).** Evidence: 13a (RUNBOOK.md:325-351) appends `[holder]`, `[providers.anthropic]`, `[scopes.smoke]`, `[call_sites.smoke]`, `[[run_bounds]] deploy-smoke-*`. 13d says "Append ... this replaces the 13a hosted block: keep the `[holder]` and `[providers.anthropic]` tables once". "Append" to a file that already holds 13a's tables yields duplicate TOML tables (parse error, the gateway refuses the file); "replaces" implies deleting 13a's block, which removes `[call_sites.smoke]`, so 13c's `needs_provider_key` run (`LLMGATEWAY_DEPLOY_SMOKE_CALL_SITE=smoke`) cannot pass, and step 4 never runs it (plan 6.6: "the `needs_provider_key` test, then one CLI question"). Also 13a's model `claude-haiku-4-5` vs 13d's dated id differ, so the two cannot coexist. Fix: say one unambiguous thing, e.g. "edit `$SCRATCH/gateway.toml` in place: delete 13a's appended block (all of it) and append this one", or give the file as a complete heredoc; state that the 13c smoke is then not available (or keep `[scopes.smoke]`/`[call_sites.smoke]`/`deploy-smoke-*` in the block and say so); and add the `needs_provider_key` run to step 4 as plan 6.6 has it.

**M2. 13d cites the docker-free note but not its block B pass (RUNBOOK.md:396-398; the note's line 28: 13c "may rely on ... no docker-group path, no interop path, no /mnt/c write path only when block B passes").** The brief's own bar: "13c barred until the note is applied AND cite block B pass". 13d says only "until the docker-free store note ... is applied". Applied-but-block-B-red would satisfy that text. Fix: "barred until the note's block B has passed and its output is pasted back; if automount stays on, 13c carries the note's owner-accepted residual text".

### Minor

**m1. Stale prose now contradicts the flip.** (a) `llm-gateway/deploy/RUNBOOK.md:211`: "the tracked repo is `egress: local-only`, so the broker denies every hosted model call" is false after the flip (the inertness now rests on the holder having no hosted provider and no key; R7 allows the call at the broker). (b) `cpg/ccg/gateway/gateway.sample.toml:50-51`: "The tracked system's only repository is `egress: local-only`, so a hosted chain here is REFUSED ... cannot work for this system". (c) `cpg/README.md:201`: "a hosted chain is refused for the tracked system, whose only repository is local-only". (d) `cpg/tests/test_front_broker.py:1-6` docstring still says only "a local-only repository's question is allowed by R1" (the file now also tests R7/R5). Fix: rewrite each to state the current mode and cite the plan; (a) and (b)/(c) belong in the same change as the flip or at the feature close, but must not ship contradicting it. The sample's runbook-equality claim at RUNBOOK.md:207 stays true (base config has no hosted block).

**m2. The negative test's name overclaims (`test_manifest.py:73-79`).** It globs `cpg/ccg/system.yaml` plus `cpg/fixtures/*/system.yaml` (only `system1` exists) and asserts the rest are local-only. It does not see `cpg/sandbox/ac8/real-system.yaml` (a `graphmind-ai-lab` local-only repo and an `ac8-hosted` hosted repo, deliberately). That manifest is a test rig, not shipped, so coverage of "every other shipped repo" is correct in effect, but the name should say "tracked system manifest and fixture manifests", or the sandbox file be named in a comment as excluded. Not a gap in protection: `git ls-files` finds only these three system-shaped manifests (`eval/eval-manifest.yaml` is a different schema).

**m3. Commit hygiene for revert.** 13d's revert is `git revert` of the manifest commit. The flip, its three test changes and the RUNBOOK 13d text are all in one working tree; if committed together, the revert also deletes 13d. Commit 13d (and the stale-prose fixes of m1) separately from `system.yaml` + the pinned tests (the tests must travel with the flip, or the suite is red either way).

### Nit

- 13d is a `###` heading while 13a-13c are bold-less paragraphs ("13a."); anchors are consistent enough (`## 13` > `### 13d`, step 16/17 reference "13c" only). Step 17's rotation sentence (RUNBOOK.md ~508) says "if step 13c installed a real key": add "or 13d".
- 13d step 3 reuses 13c's hidden prompt but 13c's gate test (`test_agent_account_has_no_docker_access`) sits before it; say "run 13c's gate first".

## Checks that passed (evidence)

- **Flip is one line**: `cpg/ccg/system.yaml` `egress: local-only` to `hosted`, nothing else in the file.
- **No silent local-only consumer.** Unfiltered grep for `system.yaml`, `local-only`, `R5`/`R6`/`R7`/`SYSTEM_LOCAL`/`sticky` across `cpg`, `llm-gateway`, `dashboard`, `coordination-graph`, `cypher-mcp`, `skills`, `.claude`, `.mcp.json`: consumers are the tests above, `build.BuildContext` (manifest default only), `clients/common` (system id / repo ids), `ManifestMarkers`, and the broker policy. `dashboard/` and `coordination-graph/` contain no `local-only` or manifest reads; the probes check services, not the manifest. All other tests build their own manifests (`broker_helpers`, `fixtures/system1`, sandbox ac8) and passed.
- **R7 is not component-scoped** (`broker/policy.py:303-304`): any `model-call` to the hosted entry in a hosted system is allowed at the broker. Inertness before 13d rests on the holder having no hosted provider/key (so the key holder refuses), which 13d and RUNBOOK:211 should say (see m1a). Acceptable, and the plan states it.
- **Not weakened.** Compared before/after: the pinned `local-only` assertion became `hosted` and gained `egress["hosted"] ids == ["anthropic"]`; the startup tests' `restricted` marker became `unrestricted` (the intended consequence) and the old "hosted chain refused" test became a stronger pair (hosted chain allowed over the tracked manifest; refused over a copy with `egress: local-only` substituted, with a `flipped != original` guard). `test_front_broker` only adds tests.
- **Mutations I ran (in a scratch copy under the scratchpad; the tree was not touched).** (1) `system.yaml` set back to `local-only`: 6 reds (both manifest tests, both startup tests, the R7 test; plus a byte-compare test that is only red in my partial copy). (2) R5 test: dropping the added local-only repo from `mixed` goes red. (3) R7 test: changing `gatewayRunId` and the path to `/v1/other` goes red; changing `purpose` goes red in all three broker tests. (4) The `flipped` startup test goes red when the manifest is hosted both ways, and its guard rejects a no-op replace.
- **13d against plan 3B/3C/4/6:** TOML equals plan 3B line for line (window 3600/30000/10, `unmatched = "refuse"`, dated model id, `pinned_models`, `max_tokens_ceiling = 512`, `ccg-hosted-*` at 12000); `chain = ["anthropic"]` on both call sites with no fallback; run id `CCG_GATEWAY_RUN_ID=ccg-hosted-1` exported before the client; CLI only, MCP not wired; 300 of 1000 characters; never a `ccg-eval-*` id; key typed in a separate terminal, not through the agent or `!`, clipboard cleared; spend-limit note and fence order; revert order identical to 3C; SHA retake and "Change A committed" (`hosted_grammar`, `hosted_sampler`, `HOSTED_QUESTION_LIMIT` exist in `interpret.py`, which is clean in git).
- **No key-shaped literal** in the added runbook or test lines (regex for `sk-`, 32+ char tokens, `api_key`: only test names match; only `key_ref` paths appear).

## What's solid

The flip is minimal and correctly paired with tests that fail when it is reverted, and the R5 stickiness test is built from a real fixture repo rather than a hand-made one. The runbook TOML and revert are faithful to the plan, and the secrets handling is right.

## Open questions

None blocking. Decision for the owner: whether `gateway.sample.toml`'s comment (m1b) is updated now or at feature close (this is a live-doc item for the close writer).

## Pass 2

**Verdict: approve** (one nit-level suggestion, N1). Suites: the three files plus `test_gateway_manifestmarkers.py` 225 passed (cwd `cpg/`); the sample-toml tests are inside `test_gateway_startup.py` and pass. The unrelated `test_units` golden failure from pass 1 was not re-run.

Dispositions (rechecked in the current diff):
- **M1 fixed.** I built the step-3 base from the runbook heredoc and applied 13d literally: (a) 13a run, then its block deleted, chains flipped, 13d appended: parses with `tomllib` and with the real shared parser (`llmgateway.config.ConfigSource`, protected copy, no warnings); tables once; `smoke` scope, `smoke` site and the `deploy-smoke-*` bound (2000) kept; `ccg-hosted-*` 12000; holder 30000/10; both ccg chains `["anthropic"]`. (b) 13a never run: also valid. (c) Appending without deleting 13a: `Cannot declare ('holder',) twice`, which is what the new "delete 13a's whole block" instruction and the parse-check line guard against. Step 4 now runs 13c's `needs_provider_key` first.
- **M2 fixed.** 13d requires block B passed with output pasted back (note section 5); step 3 adds 13c's docker gate before the key is typed. The two are consistent (block B covers interop and `/mnt/c`, the gate test covers docker group and sockets; neither contradicts the other).
- **m1 fixed** at all four places (`RUNBOOK.md:211`, `gateway.sample.toml:50-51`, `cpg/README.md:201`, `test_front_broker.py` docstring); wording matches the flip and the R5 stickiness.
- **m2 fixed** (test renamed, comment names the excluded sandbox rig). **m3** is a commit instruction for the human, not checkable in the tree: keep `system.yaml` + the pinned tests in the manifest commit and the runbook/README/sample prose in another.
- **Nits fixed**: step 17 now says "13c or 13d"; the 13c gate is explicit in step 3.

Cross-checks of the fixes against each other:
- Barred-until-block-B, the step-3 docker gate, and steps 1-2 (config and manifest install) are ordered correctly: steps 1-2 install no key, so nothing is exposed before the gate.
- Per-command run id: the 13c smoke uses its own `deploy-smoke-*` id per command, the CLI question uses `CCG_GATEWAY_RUN_ID=ccg-hosted-1` as a prefix and unsets after; no export survives into the later shell, so nothing can carry the id to an eval run. The CLI form exists (`clients/cli/main.py:103-106`, `ask --question`).
- Revert order: key first (the standing exposure), then manifest revert, broker restart, chains back, 13d block deleted (including the `ccg-hosted-*` bound, so a local run with that id is no longer bound). Each step is valid in any intermediate state (hosted chain over a reverted manifest is `policy_refused`, offline-pinned by the startup test).

**Coder's change to the negative check** ("answered locally, call log shows no hosted call" in place of "hosted chain refused"): judged acceptable. The old check would have required re-hosting the chains after the key was removed, an extra exposure window for a check the offline test already pins. What the new check proves is the chain revert, not the manifest revert. **N1 (nit):** add one line making the manifest revert verifiable live: the `owner-files --manifest` prompt prints the installed file's sha256; compare it with `git show <revert-sha>:cpg/ccg/system.yaml | sha256sum`.
