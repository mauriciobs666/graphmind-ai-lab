# ccg free-prose through Anthropic via the gateway: the smallest change set

> **Status:** active · **Owner:** `architect` · **Tracks:** GAL-F0046 · **Extends:** `docs/plans/llm-gateway.md`

`docs/plans/llm-gateway.md` stays authoritative; this note states only the delta for one goal: with the full root-owned install and a real key (runbook step 13c), ccg answers a free-prose question about this repo with `ccg_interpret`/`ccg_summarize` served by Anthropic. CPG: considered, not relevant — a configuration and four-file read; ccg was unavailable (store-error) anyway.

## 1. Verdict, first

**It cannot succeed as shipped; it needs one small ccg-side change.** Two independent 400s are certain or near-certain on the shipped request:

1. **Grammar.** `cpg/ccg/front/grammar/interpret.json` uses `minLength`, `maxLength` and `maxItems` (anchors, spans, readings, `text`, `scope`). Anthropic's schema-rules page (read 2026-12-20) lists string constraints and array constraints beyond `minItems` 0/1 as "return a 400 error". `minItems: 1`, enums with `null` and `["string","null"]` are supported. The interpreter always sends the whole file (`interpret.py:Interpreter.call_arguments`), and `providers/anthropic.py` forwards it raw as `output_config.format`.
2. **Sampler.** `interpret.py:SAMPLING` sends `temperature` and `top_p` (and `top_k`). `top_p` and `top_k` have wire fields in the adapter, so `optional_settings` cannot drop them, and FR-18 forbids the gateway editing a request. Haiku 4.5 rejects `temperature` together with `top_p` (secondary sources plus Anthropic's Haiku 5.5 migration guide; I did not make a call); Haiku 5.5 rejects all three. No model I could confirm accepts the pair, so no config-only route exists.

Everything else is configuration plus human steps (sections 3 to 5).

## 2. Policy: what must change for this repo, and what leaves the laptop

- **Modes** (`cpg/ccg/manifest.py`, schema `policy.egress`): `local-only` or `hosted`, per repository. `broker/policy.py` R5/R6 deny a model call when the system or request mode is local-only; R7 allows a `model-call` to a manifest `hosted` entry and forwards it to the key holder. A per-question override can only narrow (`resolve_modes`: `hosted` over a local-only default is `P2-OVERRIDE-REFUSED`), so only the repo's mode can open this.
- **The one change:** `cpg/ccg/system.yaml`, repo `graphmind-ai-lab`, `policy.egress: local-only` to `hosted`. The `egress.hosted` entry `anthropic` (`https://api.anthropic.com:443`, `/v1/messages`) already exists. The gateway marker source `ManifestMarkers` reads the **installed** copy per call (`ccg:repo:graphmind-ai-lab` and `ccg:system:graphmind-ai-lab` become unrestricted); the broker reads its copy once at start. So the tracked change takes effect only after the human commits it, re-runs `inst owner-files --manifest` from that sha, and restarts the broker (runbook steps 3 and 9).
- **Tests pinned to `local-only`:** `cpg/tests/test_manifest.py::test_the_proving_system_manifest_loads_with_the_fixed_repo_id_and_a_local_only_mode`; check `test_front_broker.py` (uses the shipped file; its R1 case is local) and the gateway-suite and startup tests that read the tracked manifest.
- **What a hosted call sends.** Interpreter: the fixed system prompt (`prompts/interpret.txt`, only invented `fx_` names) plus the **question verbatim**; if the human types a path, symbol or route, Anthropic sees it, and the reply echoes those spans. Summary: counts only (`summary.py:digest`: status, direction, item and group counts), no name, path or snippet. **No source, graph content, file names from the store or answer items are sent.** The payload class is `repo-derived`; text recording stays off (`record_text` unset). The exposure is the questions you type.
- **Stickiness:** while this is the only repo, `hosted` makes the whole system hosted-capable. Adding a local-only repo later restores the restriction for the system scope.

## 3. Change set

**A. ccg, the one code change** (`cpg/ccg/front/interpret.py`, about 30 lines plus tests):

- `hosted_grammar()`: the loaded grammar with `minLength`, `maxLength`, `maxItems` and `$schema` removed, recursively (`$schema` removal is defensive, not verified as required). `hosted_sampler()`: `{"temperature": 0, "max_tokens": 384}`.
- `call_arguments` takes the bound model (`run.bound_model()` is already read in `interpret`) and returns the hosted pair when `model.get("hosted")`, else today's values untouched.
- The local validator (`Draft202012Validator(grammar())`) keeps the **full** grammar, so length and count limits are still enforced on every reply; a violation is today's "unusable reply" path.
- Provenance and cache key for a hosted run use the hosted grammar hash (sha256 of the stripped schema, canonical JSON) and the hosted `samplingHash`; local values and `temperatureMilli` do not change. Summary needs no change (`SETTINGS` is temperature only), but it fails on Haiku 5.5, which is why section 4 pins Haiku 4.5.
- **Rejected alternatives:** editing `interpret.json` (changes `grammarHash`, breaks the pre-registered AC-24 contract); a gateway-side filter (FR-18); sending no `response_format` (a fenced reply fails `json.loads`; no structure guarantee).
**B. Owner configuration** (human, `$SCRATCH/gateway.toml`, runbook 13a pattern; never in a tracked file). On top of step 3's base add exactly:

```toml
[holder]
window_seconds = 3600
window_max_tokens = 20000
window_max_released = 10
unmatched = "refuse"

[providers.anthropic]
kind = "anthropic"
base_url = "https://api.anthropic.com:443"
key_ref = "/var/lib/llmholder/keys/anthropic.key"
model = "claude-haiku-4-5"
pinned_models = ["claude-haiku-4-5"]
max_tokens_ceiling = 512

[[run_bounds]]
match = "ccg-hosted-*"
max_tokens = 6000
```

and set `chain = ["anthropic"]` on `ccg_interpret` and `ccg_summarize` (no fallback). A `["lmstudio","anthropic"]` chain sends the prompt locally and then to Anthropic before the endpoint-mismatch check refuses it (Pass 23 m5), and the broker's local step would also fail the post-call check. Sizing: one question is two calls (three after an unusable-reply retry), about 1.5k to 2k tokens, so 6000 per run and 10 releases an hour allow about three questions. Run: `CCG_GATEWAY_RUN_ID=ccg-hosted-1` in the shell that starts the ccg client; unset, the holder refuses (`run_id_missing`).

**C. Revert:** set both chains back to `["lmstudio"]` and re-run `owner-files`; because the call-site names are fixed in `interpret.py:CALL_SITES`, the chain flips **all** ccg free prose, including any AC-24 rig run while hosted.

## 4. Preconditions, in order

1. Human decides section 7 items; the change set A lands, is gated, and the human commits (runbook `codeok`, step 1 SHA retaken; `llm-gateway/` bytes are unchanged, so `/opt/llmgateway` needs no reinstall).
2. Docker (runbook step 0): step 13c is barred while the account is in `docker` and the container-socket test is red. The ccg store (`ccg-falkordb`) and `falkordb-dev` need Docker today, so leaving the group changes how they are started; a store already running may keep running, but starting or rebuilding one is unverified and is a question for `devops`.
3. Re-install the manifest and the full `gateway.toml` (steps 3, 13a), restart the broker with `--key-holder-socket`.
4. Create the key at Anthropic **with a low spend limit**; the holder ceilings are the second fence, not the first. Install only through the hidden prompt of step 13c; run the gate test first.
5. Smoke: step 13c's `needs_provider_key` test, then one question through the CLI or MCP `ccg` with a `ccg-hosted-*` run id.
6. A 400 is reported as class `rejected`. If it still occurs after change A, the likely suspects are `$schema`/`title`, `top_k`, or an unlisted model alias; the holder's call log (step 12) shows status and tokens, never bodies. Accept `rejected` as a finding and stop; do not widen anything silently.

## 5. Provenance and rigs

`prov["endpoint"] = "hosted"`, fingerprint `anthropic|claude-haiku-4-5`, no `quantization`: the answer schema's hosted shape, "not comparable". `eval/tools/ac24_smoke.py` requires a local `quantization` and fails closed on a hosted run (Pass 23 Q7), and `preregistration.jsonl` records local hashes that change A leaves intact; a test pins that. The hosted smoke must not be run under an AC-24 or `ccg-eval-*` id.

## 6. Test strategy (red to green, `cpg/` as cwd)

1. Local `grammarHash`, `samplingHash`, request body and cache key are byte-identical to today (pin the current values).
2. A hosted bound step sends a body whose schema contains no `minLength`, `maxLength`, `maxItems`, `$schema`; settings are `temperature` and `max_tokens` only. Update `test_front_gateway_hosted.py::test_the_interpreter_grammar_exceeds_the_anthropic_structured_output_subset...` to the new contract.
3. A hosted reply longer than a local limit (4 anchors, 301-char span) is unusable, not accepted.
4. Hosted provenance carries the hosted grammar hash; cache keys differ from the local ones.
5. `system.yaml` flip: update the pinned manifest test; broker R7 allows a model call for the shipped manifest; a second local-only repo restores R5.
6. Secrets: `git grep` for key-shaped strings stays empty; no test or doc places a key anywhere.

## 7. Decisions for the stakeholder

| # | Decision | Recommendation |
|---|---|---|
| 1 | Flip this repo to `hosted` in the tracked manifest (questions typed to ccg leave the laptop; nothing else does) | Yes, for the smoke; revert after |
| 2 | Allow change A in `interpret.py` (owner: the ccg owner; the gateway and `interpret.json` stay untouched) vs accept `rejected` and stop | Allow; otherwise the real-key test cannot pass |
| 3 | Model: `claude-haiku-4-5` (temperature only) vs Haiku 5.5 (needs an empty sampler, more code) | Haiku 4.5 |
| 4 | Docker: leave the group before the key exists, or keep it and skip 13c | Leave, after `devops` says how the store is started |
| 5 | Chain with no local fallback; gateway flips all ccg free prose while hosted | Yes |
| 6 | Spend-limited key and the ceilings in 3B | Yes, as written |

## 8. Secrets

The real key lives only in `/var/lib/llmholder/keys/anthropic.key` (holder account, 0700), typed at step 13c's hidden prompt. This plan adds no key, key path under a home or the repo, or key-shaped string to any tracked file; `gateway.toml` carries only the `key_ref` path. Never paste the key, the `.cred` files, `$SCRATCH` contents or an unredacted holder log into chat, and never put the key in a command line, `.env` or shell history. Rotate at Anthropic if the account rejoins `docker` or a paste happens.

Unverified until the live smoke: `$schema`/`title` acceptance and the token cost per question.

**Ready to implement:** change A (section 3A, tests in section 6) once decisions 1 to 3 are made; sections 3B to 5 are the human's runbook delta.
