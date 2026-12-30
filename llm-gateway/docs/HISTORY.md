# Change History — llm-gateway

> Dated log of actual changes to the `llm-gateway` component. Most recent first. The record of the units
> built before this file is `docs/plans/llm-gateway-coordination.md` (repo root).

## 2026-12-30 — Simple key mode: hosted calls with a saved key and spending limits (GAL-F0079 delivered)

**What:** `bin/simple-key` (owner commands and `check`), `bin/spend`, a Claude Code guard over the key, the
settings and the spending record, and two spending limits (month, model-bench run) without which no hosted
call is sent. model-bench runs a chat pack on Claude Haiku 5.5, and an agent may start such a run when the
owner asks; ccg's plain-language questions reach it through the broker.

**Spec:** `llm-gateway/docs/DESIGN.md` (new, the simple key mode only, by the owner's decision; the parked
parts stay in `docs/plans/llm-gateway.md`); `model-bench/docs/DESIGN.md` §1.1–1.3, §2.1–2.3, §2.6,
§2.9–2.12, §3, §3.1, §3.8–3.10, §4, §6.1, §6.4, §9–§11 and `FORMATS.md` §2.1, §2.2, §2.6, §3, §3.2, §4.1,
§4.3, §8.3. ccg has no live spec yet; `cpg/README.md` carries its hosted behaviour.

**Check:** `docs/reviews/simple-hosted-key-impl.md` Pass 24, approve with suggestions; its findings are
fixed. 19 lines from the feature's reviews were added to `REVIEW.md` and `model-bench/REVIEW.md`.

**Known limits:** the guard stops accidents and ordinary attempts, not an agent that sets out to get around
it, and it refuses less when it fails itself than FR-14 and AC-15 say (spec §5). The dashboard page (FR-16)
was not built: `GAL-F0083`.

**Record:** `docs/requirements/simple-hosted-key.md`, `docs/plans/simple-hosted-key.md`,
`docs/plans/simple-hosted-key2.md` and their two `-coordination` ledgers.
