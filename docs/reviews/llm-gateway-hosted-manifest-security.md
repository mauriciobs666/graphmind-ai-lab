# Security review: hosted manifest flip and RUNBOOK 13d

> **Status:** active · **Owner:** `security-expert` · **Tracks:** GAL-F0046 · **Extends:** `docs/plans/llm-gateway-hosted-ccg.md`

## Scope & verdict

Lens 1 (code/config) and lens 3 (secrets/operator procedure) over the uncommitted `git diff -- cpg llm-gateway`: `cpg/ccg/system.yaml` (`graphmind-ai-lab` `policy.egress: hosted`), the three pinned tests, and `llm-gateway/deploy/RUNBOOK.md` `### 13d`. Baseline: `docs/plans/llm-gateway-hosted-ccg.md` sections 2, 3, 5, 6, 9. Read-only; the three touched test files were run (205 passed); no live target, key, sudo or container.

**Verdict: approve with suggestions.** The manifest flip itself is tight (no blocker, no leak path found beyond the intended CLI free-prose route). The majors are in the runbook's operator procedure, not the policy: the run-id export can widen the route, and the no-agent-session and docker-gate rules are not carried into 13d.

CPG: considered, not relevant — a one-line manifest flip plus a runbook, traced by reading `broker/policy.py`, `manifest.py`, `front/interpret.py` and the holder's run-bound check; ccg was unavailable (`store-error`).

## Findings

### Major

**M1. `export CCG_GATEWAY_RUN_ID=ccg-hosted-1` can make the MCP route and any rig hosted-capable (runbook step 4; theoretical on env inheritance, confirmed on the code path).**
Evidence: the MCP `ask` takes a free-prose `question` (`cpg/clients/mcp/server.py:104-112`); the run id is read from the process environment at every call (`cpg/ccg/front/interpret.py:236-247`); `.mcp.json` sets no run id (confirmed), but the runbook's "the MCP route sets no run id" is a statement about `.mcp.json`, not the environment. If the shell that exports the id later starts Claude Code (or an eval rig), a child ccg server inherits it (whether Claude Code forwards the parent env to stdio servers was not verified here). The id pattern `ccg-hosted-*` is also documented in the repo, so any same-uid process in the window can send a question to Anthropic within the holder ceilings (the stated FR-8 limitation, but unremarked in 13d).
Why it matters: the plan's boundary "CLI only, one question" holds only while the id lives nowhere an agent session or eval can inherit it.
Suggestion: in step 4 replace the bare `export` with a per-command prefix (`CCG_GATEWAY_RUN_ID=ccg-hosted-1 <the ccg CLI command>`) or a subshell, in a terminal where no agent session is running, plus `unset CCG_GATEWAY_RUN_ID` and "no ccg MCP/agent session while chains are hosted; the window is the smoke, then revert". The "export before the client starts" requirement is satisfied by the prefix form.

**M2. The no-agent-session rule is not restated for 13d steps 1 to 3.**
Evidence: the preflight rule (`RUNBOOK.md` step 0) covers "steps 1-3 and 14" because the agent shares the uid that owns `$SCRATCH` and the checkout. 13d step 1 edits `$SCRATCH/gateway.toml` and re-runs `owner-files` (a step-3 operation), step 2 installs a manifest from `$SCRATCH`, and step 3 types the live key.
Why it matters: the preview-then-confirm protection of `owner-files` assumes nothing swaps the file between the human's read and root's read; the key is typed while the same-uid agent may be attached.
Suggestion: one line at the top of 13d: "No agent session runs during steps 1 to 4 (same rule as step 0)."

**M3. 13d step 3 reuses 13c's prompt without carrying 13c's docker gate.**
Evidence: 13d says 13c "stays barred until the docker-free store note is applied", then step 3 says "using the hidden prompt of 13c". 13c's own text requires `test_agent_account_has_no_docker_access` green before the key is read; plan section 6.3 makes it a precondition. A reader following 13d alone can type the key with the account still in `docker` (root-equivalent read of the key).
Suggestion: make step 3 explicit: run the 13c gate command first, continue only on green, then the `read -rs` block.

### Minor

**m1. Disclosure is partial.** 13d says a typed question "leaves the machine; nothing else does". Plan section 2 adds: the fixed interpreter system prompt, the summarize call's counts (`ccg/front/summary.py:digest`: status, direction, item/group counts derived from the graph), the question echoed into spans, and Anthropic's retention policy; revert cannot recall what was sent. Suggest one sentence: "also sent: the fixed prompt and aggregate counts of the answer; Anthropic retains per its own policy; do not type secrets or pasted source."

**m2. Revert path is ordered correctly but incomplete.** Fail-closed in both directions (confirmed: the installed manifest is read per call by the gateway, so `owner-files` first makes a hosted chain refuse; the broker, which reads once, then denies on restart). Missing: (a) when to revert (plan decision 1 says "revert after the smoke"; 13d does not say it); (b) `unset CCG_GATEWAY_RUN_ID` in every shell; (c) the 13d `[providers.anthropic]`, `[holder]` window and `ccg-hosted-*` run bound stay in `gateway.toml` after "chains back" (harmless without a key, but a later key install re-arms them; say remove or keep knowingly); (d) a closing negative check, e.g. one question with the id set must now be refused (call log shows the refusal, never bodies); (e) `$SCRATCH/gateway.toml` copy. Since the key is the standing exposure, consider moving key removal and provider-side revocation ahead of the manifest revert, or run them immediately and independently.

**m3. "create the key with a spend limit" may not be how the provider scopes limits.** Spend limits are, to my knowledge, set per workspace/organization rather than per API key (not verified live). Suggest wording "in a dedicated workspace with a spend limit and a key for that workspace only". Fence order itself matches plan section 4 (provider limit, window tokens, window releases, per-call ceiling) and the values (30000, 10, 512) match.

**m4. Step 1 ambiguity "replaces the 13a hosted block".** If the 13a `[[run_bounds]] deploy-smoke-*` and `smoke` call site are dropped, the `needs_provider_key` smoke refuses (`unmatched = "refuse"`). Say which tables stay.

### Nit

n1. `cpg/README.md:201` still says a hosted chain "is refused for the tracked system, whose only repository is local-only"; stale after the flip. Also `eval/tools/gate.py` `run_context` labels an eval `after-adaptation` when `cpg/` files change after the preregistration commit; the manifest flip and change A trigger that, so tell `data-scientist`/`analyst` if a first-contact run is still pending (eval-integrity, not security).

## Answers to the brief's questions

- **Other repos:** the manifest has one repo; every other shipped manifest is `local-only` and a test pins that (`test_manifest.py`). `policy.evaluate` runs R5 (`system_local_only`) before R7, so a second local-only repo restores the denial (`test_a_local_only_repository_added...` passes). `Policy` has no per-path override: only `egress` and windows (`manifest.py:46-51`). A per-question override only narrows (`resolve_modes`).
- **Broker reads the manifest once / stale state:** both directions fail closed, see m2.
- **Eval runs:** the holder refuses an unset id (`run_id_missing`) and an unmatched one (`run_unmatched`) under `unmatched = "refuse"` (`keyholder.py:832-838`), so an eval cannot reach Anthropic without a `ccg-hosted-*` id; the leak vector is M1's inherited env.
- **MCP route:** hosted-capable only through the environment (M1), not through `.mcp.json`.
- **Key handling:** hidden `read -rs`, never argv, `unset K`, key only in the holder file, `key_ref` path only in toml, and `git grep` finds only `sk-ant-FAKE-` literals in tests plus a suite that fails on a non-FAKE key shape (`test_gateway_suite_fr8.py:101`). No key-shaped literal in the diff. Gaps: M2, M3; the `!` prefix and separate terminal are correctly named.

## What's solid

Manifest flip is a one-line, own-commit, revertable change; R5/R6/R7 ordering and the tests (R7 allow, R5 restored by a local-only repo, startup resolution, local-only copy refused) cover it. Gateway holds a pinned dated model, per-call ceiling, window ceilings, `unmatched = "refuse"`, no fallback. The model reply is still validated against the full grammar. The runbook keeps the key out of chat, argv and history by design.

## Open questions

1. (`teco`/human) Does Claude Code forward the launching shell's environment to stdio MCP servers? Settles whether M1 is live or only hygiene.
2. (`devops`) Per-key vs per-workspace spend limit at the provider (m3).

## Pass 2 (coder's fixes; re-read `RUNBOOK.md` 13d, step 3 text, step 17, `cpg/README.md:201`; read-only)

**Verdict: approve with suggestions.** No blocker or major remains.

Dispositions:
- M1 fixed: run id is a per-command prefix, never exported, no agent session, MCP/agent barred while hosted (`CLI --question` exists, `clients/cli/main.py:106`). Residual: a same-uid process can still prefix the documented id; the no-agent-session rule is the control (stated FR-8 limit).
- M2 fixed: "No agent session runs during steps 1 to 4" at the top of 13d.
- M3 fixed: step 3 runs 13c's docker gate first, then the hidden `read -rs` prompt.
- m1 fixed: disclosure now names the prompt, aggregate counts, echo into spans, retention, irrecoverability, "type no secret".
- m2 fixed in substance: key removal and revocation first, unset, revert, toml cleanup, negative check, "right after the smoke". Residual in new finding N1.
- m3 fixed: wording tells the owner to check per key vs per workspace.
- m4 fixed: the smoke tables and `deploy-smoke-*` bound are kept explicitly; each table once; a toml parse check added.
- Nit 1 fixed (`cpg/README.md:201`, step 17 teardown also covers 13d). Nit 2 (eval `after-adaptation` label) not a runbook matter; still open for `data-scientist`/`analyst` if a first-contact run is pending.

New findings:
- **N1 (minor): the negative check is weaker than it reads.** After revert the chains are local and the 13d block (including `[holder]`, so `unmatched`) is deleted, so "one question answered locally, no new hosted call" shows a local answer, not that a hosted path is closed; the parenthetical (`policy_refused`) describes a different scenario (hosted chain over the reverted manifest, pinned only offline). Suggest also stating the key file is gone (`sudo ls /var/lib/llmholder/keys` shows no `anthropic.key`) and that the reply's provenance endpoint is `local`.
- **N2 (nit): the question is in argv and shell history.** `--question '<300 chars>'` is visible in `ps`/`/proc/*/cmdline` to same-uid processes and persists in history. Acceptable: the question is already disclosed to Anthropic by design, the runbook says type no secret, and no agent runs in the window. Suggest one clause "(the question lands in your shell history; do not put anything there you would not send)" and optionally a leading space with `HISTCONTROL=ignorespace`. The stray `unset CCG_GATEWAY_RUN_ID` after a prefixed command is a harmless no-op; keep as belt-and-braces.
- **N3 (nit): barred-until-block-B condition checks out.** Block B and its section 5 exist in `docs/plans/llm-gateway-docker-free-store.md` (lines 168, 185); the runbook requires the output pasted back. No gap, except step 3's "gate first" still tests sockets and `/etc/group` only, as that note itself says; block B is the additional assertion and is required.
- Key handling: no new step beyond 13c's; the key still never touches argv, env, history or chat. Revert order fails closed at each point (key gone, broker still hosted, calls fail for lack of a key).
