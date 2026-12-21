# ccg free-prose through Anthropic via the gateway: the smallest change set

> **Status:** active · **Owner:** `architect` · **Tracks:** GAL-F0046 · **Extends:** `docs/plans/llm-gateway.md`

`docs/plans/llm-gateway.md` stays authoritative; this note states only the delta for one goal: with the full root-owned install and a real key (runbook step 13c), ccg answers a free-prose question about this repo with `ccg_interpret`/`ccg_summarize` served by Anthropic, from the CLI. CPG: considered, not relevant — a configuration and four-file read; ccg was unavailable (store-error) anyway.

## 1. Verdict

**It cannot succeed as shipped; it needs one small ccg-side change.** Two independent 400s:

1. **Grammar.** `cpg/ccg/front/grammar/interpret.json` uses `minLength`, `maxLength` and `maxItems`. Anthropic's schema-rules page (read 2026-12-20) lists string constraints and array constraints beyond `minItems` 0/1 as 400s; `minItems: 1`, enums with `null` and `["string","null"]` are supported. The interpreter sends the whole file (`interpret.py:Interpreter.call_arguments`) and `providers/anthropic.py` forwards it raw as `output_config.format`.
2. **Sampler.** `interpret.py:SAMPLING` sends `temperature`, `top_p`, `top_k`. The adapter has wire fields for `top_p` and `top_k`, so `optional_settings` cannot drop them and FR-18 forbids the gateway editing a request. Haiku 4.5 rejects `temperature` with `top_p` (secondary sources; no live call made); Haiku 5.5 rejects all three. No config-only route exists.

## 2. Policy and exposure

- **Modes** (`cpg/ccg/manifest.py`): `local-only` or `hosted` per repository. `broker/policy.py` R5/R6 deny a model call under local-only; R7 allows a `model-call` to the manifest `hosted` entry and forwards it to the key holder. A per-question override only narrows, so only the repo's mode opens this.
- **Manifest change:** `cpg/ccg/system.yaml`, repo `graphmind-ai-lab`, `policy.egress: hosted`, as **its own commit** (the revert unit). The `anthropic` hosted entry exists. `ManifestMarkers` reads the installed copy per call; the broker reads its copy once at start, so the change applies only after `inst owner-files --manifest` from that sha and a broker restart (runbook steps 3, 9). Update the pinned `cpg/tests/test_manifest.py::test_the_proving_system_manifest_loads_with_the_fixed_repo_id_and_a_local_only_mode`; check `test_front_broker.py`, the gateway-suite and startup tests that read the tracked manifest.
- **What a hosted call sends.** Interpreter: the fixed system prompt (`prompts/interpret.txt`, invented `fx_` names) plus the **question verbatim**, so any path, symbol or route you type reaches Anthropic and is echoed in spans. Summary: counts only (`summary.py:digest`). No source, graph content or answer items leave the machine. Anthropic's own retention policy applies to the questions sent. Text recording stays off.
- **Stickiness:** a later local-only repo restores the restriction for the system scope.

## 3. Change set

**A. ccg, `cpg/ccg/front/interpret.py`** (about 40 lines plus tests):

- `hosted_grammar()`: the loaded grammar with the keywords `minLength`, `maxLength`, `maxItems` and `$schema` removed recursively **as keywords only** (a property named `maxLength` survives). `hosted_sampler()`: `{"temperature": 0, "max_tokens": 384}`. `call_arguments` takes the bound model (already read in `interpret`) and returns the hosted pair when `model.get("hosted")`, else today's values untouched.
- `grammarHash` stays the hash of the **full** file for every run: the full-grammar local validator (`Draft202012Validator(grammar())`) is the contract and still enforces every limit on a hosted reply. Only `samplingHash` is computed from the hosted sampler for a hosted run; the cache key already differs by fingerprint.
- **Question limit:** a free-prose question over 1000 characters is a `ModelError` before any send (a hosted-bound step only), so the body provably fits the run bound (section 4).
- Reword `ModelError`'s hosted-`rejected` hint (it says the grammar or sampler "may" be at fault, "neither verified") and the test that pins it: after change A a 400 means something else, so the text names the schema keywords and sampler as ruled out by design and points at the holder call log.
- Rejected: editing `interpret.json` (breaks AC-24 pre-registration), a gateway-side filter (FR-18), no `response_format` (fenced replies fail `json.loads`).

**B. Owner configuration** (human, `$SCRATCH/gateway.toml`, runbook 13a pattern; never tracked). Append to step 3's base:

```toml
[holder]
window_seconds = 3600
window_max_tokens = 30000
window_max_released = 10
unmatched = "refuse"

[providers.anthropic]
kind = "anthropic"
base_url = "https://api.anthropic.com:443"
key_ref = "/var/lib/llmholder/keys/anthropic.key"
model = "claude-haiku-4-5-20251001"
pinned_models = ["claude-haiku-4-5-20251001"]
max_tokens_ceiling = 512

[[run_bounds]]
match = "ccg-hosted-*"
max_tokens = 12000
```

and `chain = ["anthropic"]` on `ccg_interpret` and `ccg_summarize`, no fallback (a local-first chain sends the prompt locally and then to Anthropic before the mismatch check refuses it, Pass 23 m5). The dated id is used because the docs call the dateless one an alias. Call-site names are fixed in `interpret.py:CALL_SITES`, so the chain flips all ccg free prose while hosted.

**C. Revert (in order):** `git revert` the manifest commit; `inst owner-files --manifest` from that sha; restart the broker; chains back to `["lmstudio"]` via `owner-files`; `sudo rm /var/lib/llmholder/keys/anthropic.key`; revoke the key at Anthropic.

## 4. Bound sizing and the cost fences

The holder admits a call only if `run_used + max_tokens + len(body)` (body in **bytes**, `keyholder.py` reserve, `ledger.py`) is within the run bound, the window ceiling and the window release count; after the call the reservation settles to reported usage. The interpreter body is about 5.6 KB (`interpret.txt` alone is 4,050 bytes), so one interpret admission is about 6,000 bytes plus the question; a summary call about 1,000. A question counts roughly 1.5k to 2k settled tokens. Hence `ccg-hosted-*` at 12000 (one admission plus about two questions' settled usage) and `window_max_tokens` 30000.

**The run bound is not the cost cap.** The fences, in order: (1) a provider-side spend limit on the key; (2) `window_max_tokens`; (3) `window_max_released`; (4) `max_tokens_ceiling` per call; the run bound only limits one run id.

## 5. Provenance and rigs

A hosted run records `endpoint: hosted`, fingerprint `anthropic|claude-haiku-4-5-20251001`, no `quantization` (D12, "not comparable"). `eval/tools/ac24_smoke.py` fails closed on a hosted run (Pass 23 Q7). An eval cannot go hosted by accident: the holder refuses an unset run id (`run_id_missing`) and `unmatched = "refuse"` refuses an id no bound matches, so only a shell that exports a `ccg-hosted-*` id calls Anthropic. Never run an AC-24 or `ccg-eval-*` id while chains are hosted.

## 6. Preconditions, in order

1. **Prerequisite unit (`devops`, not a question):** prove and verify a way to run `ccg-falkordb` without the account in `docker`. Leaving the group needs `wsl --shutdown`, which stops every container, and afterwards the account cannot restart the store (`cpg/infra/ccg-falkordb.sh`, `cypher-mcp/docker-run.sh`); answering about this repo needs the store running and loaded (no persistence). Candidate: an owner-run `sudo` start. The store must be built before the group is left.
2. Change A and the manifest commit land, are gated, and the human commits; retake the runbook SHA (`llm-gateway/` bytes unchanged, no `/opt` reinstall).
3. The account leaves `docker`; the docker gate test passes (runbook step 0, 13c).
4. Re-install manifest and `gateway.toml` (steps 3, 13a); restart the broker with `--key-holder-socket`.
5. The key, created at Anthropic **with a spend limit**, is typed at step 13c's hidden prompt **in a separate terminal**, never through the agent or the `!` prefix (`~/.claude` stores typed text verbatim); clear the clipboard afterwards.
6. Smoke: the `needs_provider_key` test, then one CLI question of about 300 characters with `CCG_GATEWAY_RUN_ID=ccg-hosted-1` **exported before the client starts**. The MCP route is not wired (`.mcp.json` sets no run id; wiring it would make every agent session's questions hosted-capable: its own later decision), so the hosted test is CLI only.
7. A 400 (`rejected`) after change A is a finding: read the holder log (step 12; status and tokens, never bodies), suspects `$schema`/`title`; widen nothing silently.

## 7. Test strategy (red to green, `cpg/` as cwd)

1. Local goldens (`grammarHash`, `samplingHash`, request body, cache key) pinned from **independent literals**, not recomputed from the code under test.
2. Schema stripping: one planted case per composition axis (`properties`, `items`, `anyOf`, `$defs`/`$ref`, nested arrays) plus a property named `maxLength` that must survive; a test-side guard that no unsupported keyword remains anywhere in the stripped schema.
3. A hosted bound step sends no stripped keyword and only `temperature` and `max_tokens`; the validator still rejects a 4-anchor or 301-character-span reply.
4. Hosted provenance: `grammarHash` full-file, `samplingHash` hosted, cache key differs from local.
5. Question limit: 1001 characters is refused before any send; **the REAL hosted body for a maximal (1000-character, worst-case encoding) question, built through `call_arguments` and the Anthropic adapter, satisfies `max_tokens + len(body)` at most 12000, so one admission fits alone (about 6.9k for plain text, about 11.9k for 1000 control characters: fail-closed past that), and `settled + reserve(next)` fits for the 300-character smoke question (about 3 questions per run; the 2.5k settled figure is unmeasured)**.
6. Manifest flip: R7 allows a model call for the shipped manifest; a second local-only repo restores R5.
7. `git grep` finds no key-shaped string; nothing writes a key anywhere.

## 8. Decisions for the stakeholder

| # | Decision | Recommendation |
|---|---|---|
| 1 | Flip this repo to `hosted` (typed questions leave the laptop; nothing else does), as a separate revertable commit | Yes, for the smoke; revert after |
| 2 | Allow change A in `interpret.py` (ccg owner; gateway and `interpret.json` untouched) vs accept `rejected` and stop | Allow |
| 3 | Model `claude-haiku-4-5-20251001` (temperature only) vs Haiku 5.5 (empty sampler, more code) | Haiku 4.5 |
| 4 | Hosted-question limit of 1000 characters (longer questions refused, not truncated) | Yes |
| 5 | Spend-limited key, ceilings as in section 3B | Yes |
| 6 | Wire the MCP route to hosted later | Not now |

Docker is not a decision: it is the section 6 prerequisite unit.

## 9. Secrets

The real key lives only in `/var/lib/llmholder/keys/anthropic.key` (0700). No tracked file receives a key or a home-directory key path; `gateway.toml` carries only `key_ref`. Never paste the key, `.cred` files, `$SCRATCH` contents or an unredacted holder log into chat, nor into a command line, `.env` or shell history. Rotate at Anthropic if the account rejoins `docker` or a paste happens. Unverified until the smoke: `$schema`/`title` acceptance and real tokens per question.

**Ready to implement:** change A (3A, tests in 7) once decisions 1 to 4 are made; 3B to 6 are the human's runbook delta.
