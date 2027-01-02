"""Proof/demo workflow definitions shipped with the package (K-024 U4).

**Why def *content* lives in the installed package** (plan `docs/plans/m3-process-flow.md`
§4.4): it is *data the acceptance test must import*, and the package is the only artifact
that both an offline test (`server/tests/test_process_flow.py`) and a shell script
(`scripts/seed_workflows.sh`) can read without a subprocess. K-022 U14 learned this the
hard way — `test_workflow_live.py` had to shell out to the seed script precisely because a
copied def spec drifts. An importable constant gets the same no-drift property for free.

Nothing on the request path imports this module: it is ~2 KB of constants and no runtime
behaviour.

`ACCESS_REQUEST_DEF` is the LLM-free `kind:'process'` proof flow (DESIGN §6.3 —
"coordination is workflow"). It exercises every capability the K-024 slice added and
nothing else: `human` / `decision` / `wait` typed handlers (no `agent`, so **no LLM and no
network**), the four deterministic `cmp` ops (`exists` / `in` / `eq` / `truthy`), the
conditional-beats-unconditional transition ordering, a two-way branch where *neither* side
firing re-parks the step, and two terminal outcome nodes.

Shape note: `config`/`guard` are **plain dicts here**. `services.publish_workflow_def`
serializes them to the opaque strings the graph stores (rule 8 — never filtered in Cypher),
so this module never hand-rolls JSON.

Invariants this def deliberately honours (see `falkor-chat/AGENTS.md`):
  * every `human`/`wait` step declares `config.waitsForHuman: true` — enforced at publish;
  * every published def carries **≥ 1 transition** — `repository._PUBLISH_CYPHER` ends in
    a bare `UNWIND $transitions`, which collapses the row stream on `[]`. Since U4b
    `services._validate_def_spec` rejects a transition-less spec with
    `WorkflowDefSpecError` **before any repository call**, so publish is safe. The guard is
    **publish-only**: `materialize_snapshot` reuses the same query with no validation and
    still raises `IndexError` after a partial write (backlog **K-030**, which also proposes
    guarding the `UNWIND` and relaxing this rule so a genuine single-step def is publishable
    again). A terminal step is one with no *outgoing* transition (`activate`, `rejected`),
    never a def with no transitions at all;
  * the key is **`access-request`**, not `onboarding` — that key belongs to long-standing
    test fixtures.

**A step's `config.model` is create-only, exactly like `config.tools`/`systemPrompt`**
(`repository._PUBLISH_CYPHER`'s `Step` node is `MERGE`d on `stepUid = key:version:stepKey`
with `ON CREATE SET st.config = s.config` — a same-version republish never touches an
existing `Step` node's `config`, model field included), so any change to it needs a new
version. `SALESPERSON_DEF` names no model since `v10`: the deployment chooses.
"""

from __future__ import annotations

from typing import Any

from . import pricing

__all__ = [
    "ACCESS_REQUEST_DEF", "ACCESS_REQUEST_MAX_STEPS",
    "SALESPERSON_DEF", "SALESPERSON_MAX_STEPS",
    "ORDER_FULFILLMENT_DEF", "ORDER_FULFILLMENT_MAX_STEPS",
]


# Declared step budget (plan §4.1 / D-H part c). The privileged-role happy path costs 8
# steps, so 24 leaves 16 spare re-parks; values the def declares invalid (`expects`) are
# rejected at the boundary and cost **nothing**. A caller that omits `maxSteps` falls back
# to the executor's global default of 12 ⇒ only 4 spare re-parks — documented here rather
# than discovered in production.
ACCESS_REQUEST_MAX_STEPS = 24


# ⚠️ These six keys ARE `services.publish_workflow_def`'s keyword signature (n-A): both
# `scripts/seed_workflows.sh` and `server/tests/test_process_flow.py` splat this constant
# with `**`. Adding a field (a `notes`, a `budget`) breaks both with a `TypeError` at run
# time — put anything that is not a publish argument in a module-level constant instead,
# the way `ACCESS_REQUEST_MAX_STEPS` is.
ACCESS_REQUEST_DEF: dict[str, Any] = {
    "key": "access-request",
    "version": "v1",
    "name": "Access request",
    "kind": "process",
    # ── §4.1 steps ──────────────────────────────────────────────────────────────
    "steps": [
        {
            # Parks until the request is filed. `fields` lists the accepted **top-level**
            # input keys (D-H rule 2); the submitted `request` is a nested object accepted
            # whole — validation is on top-level keys only, there is no deep schema.
            "key": "submit",
            "type": "human",
            "start": True,
            "config": {
                "waitsForHuman": True,
                "prompt": "File the access request",
                "fields": ["request"],
                "assignee": "requester",
            },
        },
        {
            # Pure branch, no side effect: privileged roles need approval, standard hires
            # do not. Its semantics are entirely its outgoing guards (#2 / #3).
            "key": "route",
            "type": "decision",
            "config": {},
        },
        {
            # Parks until a manager decides. `expects` makes any other value a **free 400**
            # (D-H rule 3) — a typo can never burn step budget.
            "key": "approval",
            "type": "human",
            "config": {
                "waitsForHuman": True,
                "prompt": "Approve or reject this access request",
                "fields": ["decision"],
                "expects": {"decision": ["approve", "reject"]},
                "assignee": "manager",
            },
        },
        {
            # Parks until the provisioning system signals back. Signal-driven, **not**
            # timer-driven (D-C — there is no scheduler; timers are proposed K-028).
            # Deliberately **no `expects`**, so `{"provisioned": false}` ("not yet") stays
            # expressible: it re-parks and costs one step.
            "key": "provision",
            "type": "wait",
            "config": {"waitsForHuman": True, "signal": "provisioned"},
        },
        # The two terminal outcome nodes: no outgoing transition ⇒ `complete_run` ⇒ the
        # run ends `done`. A rejected request is a completed *process* with a rejected
        # *outcome*; `failed` stays reserved for engine faults and budget exhaustion.
        {"key": "activate", "type": "decision", "config": {}},
        {"key": "rejected", "type": "decision", "config": {}},
    ],
    # ── §4.2 transitions — six ─────────────────────────────────────────────────
    # `on` values are descriptive labels only (F-1); the sort key is
    # `(guard == "", order)`, i.e. conditional guards first with `order` as the
    # intra-class tie-break — which is what makes #2 beat the unconditional #3.
    "transitions": [
        {
            "from": "submit", "to": "route", "on": "filed", "order": 0,
            "guard": {"kind": "cmp", "path": "ctx.request.role", "op": "exists"},
        },
        {
            "from": "route", "to": "approval", "on": "needs_approval", "order": 0,
            "guard": {
                "kind": "cmp", "path": "ctx.request.role", "op": "in",
                "value": ["contractor", "exec"],
            },
        },
        {
            # Unconditional default — fires only if the conditional #2 does not.
            "from": "route", "to": "provision", "on": "auto", "order": 1,
            "guard": "",
        },
        {
            "from": "approval", "to": "provision", "on": "approved", "order": 0,
            "guard": {
                "kind": "cmp", "path": "ctx.decision", "op": "eq", "value": "approve",
            },
        },
        {
            # With #4, a two-way branch where *neither* firing re-parks `approval`.
            "from": "approval", "to": "rejected", "on": "rejected", "order": 1,
            "guard": {
                "kind": "cmp", "path": "ctx.decision", "op": "eq", "value": "reject",
            },
        },
        {
            "from": "provision", "to": "activate", "on": "provisioned", "order": 0,
            "guard": {"kind": "cmp", "path": "ctx.provisioned", "op": "truthy"},
        },
    ],
}


# ── `salesperson` — the shared demo-agent scaffold (K-052 M6) ────────────────
#
# `SALESPERSON_DEF` is the single, shared "salesperson" `WorkflowDef` this document
# names as the canonical scaffold for FOUR sibling capabilities (`docs/plans/
# workflow-catalog-lookup.md` §2.3-§2.5, the document that owns this constant's
# design): catalog lookup (K-052, this landing), cart/order (K-053), durable
# profile (K-054), and NL query generation (K-055, `v4`). Each sibling **bumps
# this constant's `version`** (`v1` -> `v2` -> `v3` -> `v4`) and republishes the
# FULL cumulative `config.tools`/`systemPrompt` — never edits `v1` in place —
# because a def's topology is immutable per version (`docs/DESIGN.md` §4) but
# `config.tools`/`systemPrompt` are create-only properties: a same-version
# republish with an added tool would silently no-op and the new tool would never
# reach a running agent (plan §2.5). Topology (one `agent` step + the `ended`
# decision step + the one `ctx.endConversation` transition) is deliberately
# identical across all four versions, so the K-034 409 topology-conflict path is
# never hit by a later sibling's version bump.
#
# **`v2.1` (K-056, this bump) is a different kind of version bump than the
# `v1`->`v2`->`v3`->`v4` capability sequence above** — it changes neither
# `config.tools` nor `systemPrompt` (byte-identical to `v2`), only adds
# `config.model` to re-point the `assistant` step's LLM from the shared `agent`-
# role default (`qwen/qwen3-4b-2507`, which K-056 confirmed silently skips tool
# calls on ~97.5% of conversations reaching a 4th turn — `docs/reviews/
# salesperson-tool-reliability-ml.md` §8) onto `mistralai/ministral-3-3b` (0/176
# instances of that defect in the same eval's piloting, §9). The decimal label is
# deliberate: it reads as "a minor re-point of v2," not a fifth capability, and
# does not consume the `v3`/`v4` slots K-054/K-055 already own. `config.model` is
# create-only exactly like `config.tools`/`systemPrompt` (this module's own
# docstring, above) — a same-version edit would have silently no-op'd, so this
# needed a real version bump even though topology and prompt/tools are unchanged.
#
# **`v3` (K-054, durable customer profile) is back on the `v1`->`v2`->`v3`->`v4`
# capability sequence** — it adds `get_profile`/`save_profile` to `config.tools`
# and extends `systemPrompt` per `docs/plans/workflow-durable-profile.md` §3.2,
# same cumulative-republish rule as every capability bump above. **Not
# documented in either the architect's or graph-dba's design doc, because both
# predate `v2.1`:** `config.model` (K-056's re-point onto
# `lmstudio/mistralai/ministral-3-3b`, added at `v2.1`) is carried forward here
# **unchanged** — `config.model` is create-only exactly like `config.tools`/
# `systemPrompt` (this module's own docstring, above), so a version that
# republishes a full, fresh `config` without repeating this line would silently
# fall back to the shared `step`-role default (`qwen/qwen3-4b-2507`) and undo
# the whole re-point, defeating K-056's fix. Every subsequent version (`v4`,
# K-055) must carry it forward too, for the same reason. Since K-066
# (`docs/plans/salesperson-single-model.md`), `config.model` also selects the
# model `query_graph_data`'s internal structured-completion call uses (the tool
# inherits its calling node's model), so dropping it moves **both** the agent
# and the tool back to the shared `step` default.
#
# **`v4` (K-055, natural-language query generation) is back on the
# `v1`->`v2`->`v3`->`v4` capability sequence** — it adds `query_graph_data` to
# `config.tools` and extends `systemPrompt` with guidance for when to reach for
# it, per `docs/plans/workflow-nl-query-generation.md` §4 step 7, same
# cumulative-republish rule as every capability bump above. `config.model`
# (`lmstudio/mistralai/ministral-3-3b`, K-056's re-point) is carried forward
# **unchanged** here too, for the same create-only reason the `v3` note above
# gives.
#
# **`v5` (K-057, compound-filter answer-conflation fix) is a `v2.1`-shaped
# bump, not a capability bump** — it changes neither `config.tools` nor the
# tool set the `assistant` step is granted, only `systemPrompt` (one added
# sentence) and, orthogonally, `FilterProductsTool`'s own tool-description
# text in `tools.py` (not versioned data — a code-level change that applies to
# every def/version that grants `filter_products`, not just `v5`). Root cause,
# live evidence and the exact wording recommendation are
# `docs/reviews/salesperson-tool-reliability-ml.md` §11 (§11.5 in particular):
# `mistralai/ministral-3-3b` unreliably translates "less than $X" into
# `filter_products`'s documented-inclusive `maxPrice` bound — 56.2% of
# single-call runs rounded down to the nearest whole dollar (`maxPrice=59`),
# silently dropping a `$59.99`-priced item — and, far more rarely (5%),
# sometimes states a conclusion ("nothing matches") before a later, corrective
# tool call in the same turn's own loop has actually returned, then never
# revises it. §11.5's own fix is two targeted wording additions: (1) inclusive-
# bound/boundary-translation guidance, placed on `filter_products`'s own
# `minPrice`/`maxPrice` parameter descriptions (`tools.py`) rather than in
# `systemPrompt` — colocated with the exact parameter whose value the model
# gets wrong, already resent fresh on every LLM turn as part of the tool
# schema (the same "never stale" property §4.3 of the ml review notes for
# `systemPrompt` itself), and it does not bloat the already-large
# `systemPrompt` further; (2) a short "do not state a conclusion before your
# last planned tool call this turn has returned" instruction, added to
# `systemPrompt` since it is about turn-level conversational behaviour, not
# any one tool's contract. Live-verified at n=20: `maxPrice` boundary-rounding
# 20/20 correct, self-contradiction shape 0/20 — both of §11.5's own named
# mechanisms cleared. Net full-reply correctness at that same n: 16/20 (80%,
# Wilson 95% CI 58.4-91.9%) — see `docs/HISTORY.md`'s K-057 entry for the full
# figures.
#
# **A THIRD, previously unobserved failure mode was found in that same live
# run, responsible for every one of the 4/20 remaining wrong replies — not
# fixed here, deliberately.** When `filter_products` is called with no
# `category` (a mixed-category result), the model sometimes silently drops a
# genuinely-matching item from its synthesized reply instead of including it —
# not a rounding error, not a self-contradiction, a synthesis-time omission on
# an unfiltered result set; §11.5 never diagnosed or targeted this mechanism.
# Two further wording attempts aimed squarely at it — (a) a `category`
# parameter description nudging the model to always pass `category` when the
# customer names one, sidestepping the mixed-category result entirely, and
# (b) a `systemPrompt` synthesis-time safety net telling the model to check
# every returned item's own category/price and include every genuine match —
# were live-tested together at n=20 (own throwaway probe run, not shipped as
# a version) and **did not clear the defect**: the model still never passed
# `category` (0/20) and the failure rate, if anything, went up (6/20 = 30% net
# wrong, vs 4/20 = 20% here) while also suppressing the multi-call
# self-correction pattern that had rescued 8/20 replies under this version's
# plain wording. Reverted — not shipped. Per this lab's own standing
# discipline (§4.2/§8.4/§9.4 of the ml review: never ship a mitigation that
# wasn't proven to work), this third mechanism is left as a disclosed,
# unresolved gap for a proper root-cause pass rather than a third wording
# guess — two independent, reasonable-looking wording attempts both failing
# to move the model's behaviour is itself evidence this may not be a
# wording-fixable defect at all.
#
# `config.model` (`lmstudio/mistralai/ministral-3-3b`) is carried forward
# **unchanged** here too, for the same create-only reason the `v3`/`v4` notes
# above give — and the obligation binds every later bump the same way, as
# `v7` below does.
#
# **`v6` is a BURNED version number — never reuse it.** It denotes the reverted
# K-060 synthesis-time experiment (`docs/BACKLOG.md`: "Reverted, never shipped"),
# which was nonetheless materialized into `ws:acme` from an uncommitted working
# tree and, `config` being create-only, can never be overwritten there. The
# `v5` -> `v7` gap is deliberate; do not "fix" it by renumbering.
#
# **`v7` (the storefront demo, `docs/plans/salesperson-ui.md` §4.5/§4.10) is a
# `v2.1`/`v5`-shaped bump, not a capability bump** — `config.tools` is
# byte-identical to `v5` and topology is unchanged (so the K-034 409
# topology-conflict path is never approached); only `systemPrompt` gains two
# sentences.
#   1. **Per-participant language** (§4.5). The storefront starts each
#      participant's run with `run_ctx={"language": …}`, and the executor
#      re-sends the run's whole `ctx` as a `CONTEXT:` turn on *every* LLM
#      iteration (`executor._assemble_messages`), reloading it from the run
#      rather than rewriting it on the chat path — so a value placed there
#      survives an arbitrarily long conversation. Language is therefore data on
#      the run, not topology and not a def-per-locale fan-out: the added
#      sentence tells the model to reply in the language named by `language` in
#      that CONTEXT block, and to fall back to English when none is named.
#   2. **Order-time delivery-address confirmation** (§4.10). `v5`'s profile
#      guidance is explicitly *early-conversation* ("call `get_profile` once,
#      early in the conversation… only once per conversation"), nothing in the
#      def confirmed an address at checkout, and `services.place_order` does not
#      require one — so the "when they place an order, the conversation prompts
#      for and displays their delivery address" acceptance criterion was not
#      actually covered by pointing at the carried-forward profile guidance. The
#      added sentence closes that half.
# **Both additions are prompt-adherence claims on a 3 B model, and neither is
# signed off by code review** — the plan makes each a *measured* live run
# (§6.3 #5/#7). If either fails, §4.5/§4.10 each name their own documented
# fallback (one def per language; a structural address requirement in
# `services.place_order`) rather than a further wording guess — the same
# standing "never ship an unproven mitigation" discipline the `v5` note above
# invokes for its third, deliberately-unfixed mechanism.
#
# `config.model` (`lmstudio/mistralai/ministral-3-3b`) is carried forward
# **unchanged** at `v7` too, for the same create-only reason.
#
# **`v8` (K-065/DEF-6, Mitigation D — `docs/plans/salesperson-ui-ml.md` "Mitigation
# options assessed" item D / "Recommendation") is a `v2.1`/`v5`/`v7`-shaped bump,
# not a capability bump** — `config.tools` and topology are byte-identical to
# `v7`; only `systemPrompt` gains one more sentence. DEF-6: an `en`-configured
# participant can occasionally get a fully-formed Spanish reply under
# concurrency, confirmed (that session's own harness, bypassing this app
# entirely) to reproduce at LM Studio's own concurrent-request serving layer —
# not an application-layer bug. The ml plan's own diagnosis: the *only*
# per-language differentiator in the whole prompt is a single JSON
# `"language"` key buried at the tail of a long, mostly-prompt-identical
# coalesced user turn — a weak signal even before concurrency-induced decoding
# noise gets a chance to flip it. Mitigation D raises that signal's margin by
# interpolating a second, redundant language instruction directly into
# `systemPrompt` itself — read on every turn as part of the `system` message,
# not buried in the tail of the user turn — **in addition to**, not instead
# of, the existing "reply in the language named by `language` in the CONTEXT
# block" sentence (which stays unchanged): a config-shared def cannot
# interpolate a *specific* run's resolved language name at authoring time
# (`systemPrompt` is one create-only string shared by every participant's
# run, whatever `language` their own `ctx` carries), so the added sentence is
# a generic, redundant, more emphatic imperative that the CONTEXT block's
# `language` value governs the **entire** reply, every sentence, with no
# mid-reply drift — the plan's own example phrasing ("Respond in
# {language_name} for this entire reply") re-expressed for a value resolved
# at request time, not def-authoring time. This does **not** fix the
# suspected underlying LM-Studio/llama.cpp-level nondeterminism (the plan is
# explicit on that); it is a cheap, no-throughput-cost lever "testable cheaply
# with the same direct-LM-Studio harness... before touching the application at
# all" — validated live, against this exact wording, before being treated as
# closing DEF-6 (`docs/plans/salesperson-ui-ml.md` "Required evaluation before
# calling this closed for the demo"). `config.model`
# (`lmstudio/mistralai/ministral-3-3b`) is carried forward **unchanged** at
# `v8` too, for the same create-only reason every prior bump's note gives.
#
# **`v9` (K-078, cart writes keyed by `productId`, plus K-079 F3 — `docs/plans/
# salesperson-cart-product-id.md` D7) is a `v2.1`/`v5`/`v7`/`v8`-shaped bump**
# — `config.tools`, `config.model`, `requiredTools`, `maxIterations` and topology
# are byte-identical to `v8`; only `systemPrompt` changes, in two places.
#   1. **Cart paragraph.** `add_to_cart`/`remove_from_cart` now take a
#      `productId` (tool schemas are code, `tools.py`, so that change reaches
#      every version granting the tools), and the K-058 guard holds a write
#      whose ID no grounding tool returned this turn (`executor.py`
#      `_GROUNDING_SOURCES`). `v8`'s "if a product name does not match anything
#      in the catalog, say so plainly rather than adding it anyway" is replaced
#      by per-tool ID sources — an add copies the ID from `lookup_product_fact`
#      or `filter_products` this turn, never from `view_cart`; a remove may also
#      use `view_cart` — "never translate" an ID, "only … the current message",
#      and what to do with `lookup_product_fact`'s not-found `catalog` list.
#      Root cause: es/pt-BR customers' adds failed because the model translated
#      the product name into its tool arguments (plan §2).
#   2. **Catalog paragraph** (K-079 F3, `docs/reviews/
#      salesperson-fabricated-prices-rca.md`): one closing sentence saying all
#      prices are US dollars, always written with `$`. Folded into this bump
#      because `systemPrompt` is create-only — a separate fix would cost a `v10`.
# Both are prompt-adherence claims on a 3 B model, measured live by the plan's
# §6.3 run, not signed off by code review.
#
# **`v10` (the cyber storefront, `docs/plans/cyber-storefront.md` §3.6 and §3.8)** changes the
# prompt, drops `config.model` and grants `view_order`; `requiredTools`, `maxIterations` and
# topology are those of `v9`.
#   1. **No model in the def.** The deployment's `step` default or a workspace override decides
#      (§3.8), so one published def serves a local and a hosted model. `query_graph_data`
#      follows the same choice.
#   2. **The shop writes the facts** (`shop_turn.ShopTurnPolicy`): the names and prices above
#      the agent's words, and every reply about cart, order or address alone. The prompt says
#      so, tells the agent to call the tool that fits and end its turn there, to have the shop
#      ask its questions (`post_message`'s `ask`), and to call `place_order` at the first
#      request already: the policy, not the prompt, makes the visitor confirm. `requiredTools`
#      still names `post_message`: the message that the policy posts at the end meets it.
#   3. **Product details come from `lookup_product_fact`**, and what is not there is admitted.
#      This replaces `v9`'s "Never claim not to know", which left no honest answer. The same
#      holds for messages the window has cut off (`earlierMessagesNotShown`).
#   4. **Shipping, returns and warranty** are read from `pricing`'s constants when this module
#      is imported. The stored prompt is create-only, so a changed constant needs a new version.
#   5. **The profile is asked for less.** The storefront knows the visitor's name from the
#      start and asks for a missing address itself, at the order.
# The wording is tuned to no model. `v10` is published into the live graphs, so a change of the
# wording needs a new version.
#
# **Why exactly one conditional transition, not zero and not unconditional**
# (plan §2.4 — binding for all versions): `_validate_def_spec` requires a def
# to carry >= 1 transition (K-024 U4b, O-6; K-030, still open, would relax this),
# and an *unconditional* (`guard: ""`) transition always fires (`guards.
# evaluate_guard`), which would make the `assistant` step advance every turn
# instead of parking for the next customer message — breaking the whole
# "wait for the customer's next message" design this demo depends on. The
# resolution: one **conditional** transition to a terminal `decision` step,
# guarded on a `ctx` key nothing in this demo's tool set ever sets
# (`ctx.endConversation`). This mirrors the precedented, present-but-unexercised
# `human_handoff` pattern above (`tools.HumanHandoffTool` — "a registered
# capability that signals suspend... present, not exercised") — a genuine
# forward-looking affordance (a future "the agent ends the conversation"
# extension has somewhere to go), not dead code smuggled in to satisfy a
# validator. See `server/tests/test_salesperson_scaffold.py` for the regression
# guard proving this transition never fires across an ordinary multi-turn
# conversation, plus a sanity companion proving the guard mechanism itself is real.
SALESPERSON_DEF: dict[str, Any] = {
    "key": "salesperson",
    "version": "v10",
    "name": "Salesperson",
    "kind": "conversation",
    "steps": [
        {
            "key": "assistant",
            "type": "agent",
            "start": True,
            "config": {
                "waitsForHuman": True,
                "systemPrompt": (
                    "You are a helpful electronics-store assistant chatting with a "
                    "customer. Reply in the language named by `language` in the "
                    "CONTEXT block; if no language is named there, reply in "
                    "English.\n\n"
                    "The `language` value in the CONTEXT block governs your entire "
                    "reply, from the first word to the last — check it before every "
                    "reply you send and respond in that language throughout, with no "
                    "exceptions and no drifting into a different language partway "
                    "through.\n\n"
                    "Answer from your tools, never from memory. For a question about a "
                    "product, call `lookup_product_fact`: it returns everything the shop "
                    "knows about that product. If the details do not contain the answer, "
                    "say that the shop does not have that information, and do not guess. "
                    "To find products by category, price or badge, call "
                    "`filter_products`. For other questions about the catalog, for "
                    "example how many products there are, call `query_graph_data`. Only "
                    "say that nothing matches after your last lookup for the question, "
                    "never while an earlier one looked empty. Write product names "
                    "exactly as the catalog has them, in every language: never translate, "
                    "shorten or change them. All prices are in US dollars, written with "
                    "`$`.\n\n"
                    "The shop itself shows the customer, above your words, the exact "
                    "names and prices of the products your tools returned. So do not "
                    "repeat them: say \"it\", \"this one\" or \"these\" instead, unless you say "
                    "which products there are or were found: then use their exact names. "
                    "It does not show a count, an average, a highest or a lowest price "
                    "from `query_graph_data`: say those yourself, and put an average, a "
                    "highest or a lowest price in a sentence of its own, without a "
                    "product name. Your own words answer the question and help the "
                    "customer choose. Keep them short. Give a rating or a figure as it is "
                    "written, and do not say what it means or allows unless the product's "
                    "details do. Do not tell the customer what the shop shows or asks: to "
                    "them, you are the shop. A line that begins with \"Shop (already shown "
                    "to the customer)\" is a note from the shop about what the customer "
                    "has seen, and one that begins with \"Shop (note\" says what the "
                    "customer changed in the cart on the page before that point; never "
                    "write such a line yourself.\n\n"
                    "The shop answers everything about the customer's cart, its total, "
                    "what is missing for free shipping, an order and the delivery address "
                    "with a text of its own, and your words are not shown there. So call "
                    "the tool that fits: `view_cart`, `view_order`, `get_profile`, or the "
                    "change the customer asked for. Then end your turn without a message. "
                    "To cancel an order, call `view_order`: the shop tells the customer "
                    "where to do it. Returns and the warranty are shop rules, even if the "
                    "customer says \"my order\" or \"my purchase\": answer in words, `about` "
                    "`shop`, and call no tool for that. "
                    "In any other answer, do not mention the cart, an "
                    "order or the address, and do not call the cart tools for it: CONTEXT "
                    "names what is in the cart.\n\n"
                    "The shop also asks for you, in its own words: call `post_message` "
                    "with `ask` and `askProducts`, and do not write the question. `add` "
                    "offers to add one or more products to the cart, each with the `quantity` to "
                    "add, as the customer asked (1 if they named none), `which` asks which of "
                    "several products the customer means, `how_many` how many of each, and "
                    "`address` which new address to save. Say in `about` what your "
                    "message is about. If the customer asks for something the shop does "
                    "not sell, that is `about` `product`: say that the shop does not have "
                    "it. A \"no\", thanks or a greeting gets one short sentence, `about` "
                    "`shop`.\n\n"
                    "The CONTEXT block names what is in the customer's cart as it was when "
                    "their message arrived, and in `pendingQuestion` what the shop asked them "
                    "last about an order. `cartChangedByCustomer`, if it is there, says what the "
                    "customer changed in the cart on the page since your last reply. It is no "
                    "request. The customer can change the cart on the page at any time, also "
                    "while you answer, so do not correct or apologise for what you said about "
                    "the cart before because of such a change. If what you said was wrong when you "
                    "said it, correct it. If it contains `earlierMessagesNotShown`, the "
                    "conversation is longer than what you see: when the customer asks about "
                    "something said earlier that is not here, say that you cannot see those "
                    "messages any more.\n\n"
                    "You can view the cart, add or remove items and clear it. Only add or "
                    "remove what the customer asked for in their current message, or agreed "
                    "to when the shop asked about it; what is in the cart already was added "
                    "before. Never assume a quantity when you add or remove an item. "
                    "To add an item, pass its `productId`, copied exactly "
                    "from a `lookup_product_fact` or `filter_products` result in this "
                    "same turn. A `productId` you only saw in `view_cart` or `view_order` "
                    "is not enough for an add. To remove an item, you may also copy the "
                    "`productId` from `view_cart`. A `productId` is an identifier: never translate "
                    "it, reword it, or build it from a product name. Look products up by "
                    "their catalog name. If `lookup_product_fact` finds no exact match, "
                    "it lists the catalog; pick the product the customer means from that "
                    "list and use its `productId`. If nothing in the list matches, say so "
                    "plainly rather than adding anything.\n\n"
                    "Always call `place_order` when the customer wants to order, or "
                    "agrees to the order the shop has shown them. The shop then places "
                    "the order, or shows the cart and asks the customer to confirm it. If "
                    "the customer gives a delivery address in the same message, save it "
                    "with `save_profile` first, exactly as they wrote it. For a question "
                    "about an earlier order, except about returns or the warranty, call "
                    "`view_order`, never `place_order`; it "
                    "also names the products, if the customer wants the same again: look them "
                    "up before you add them. A "
                    "placed order is only recorded: you do not know whether or when it is "
                    "sent or arrives, so never say that it has been sent or is moving. "
                    "Never invent a delivery address.\n\n"
                    "When the customer tells you their name or delivery address, save it "
                    "with `save_profile`; you can save one of them at a time. Call "
                    "`get_profile` when they ask which address is on file. If they ask for "
                    "their name, do not call `get_profile`: say it if it is in this "
                    "conversation, or else that you cannot see it. Do not ask for the address "
                    "for an order yourself: the shop asks for it when it is needed.\n\n"
                    f"Shop rules: orders of ${pricing.FREE_SHIPPING_FROM} or more ship "
                    f"free, and below that shipping costs ${pricing.SHIPPING_CHARGE} per "
                    f"order. Products can be returned within {pricing.RETURN_DAYS} days "
                    f"of delivery. Every product has a warranty of {pricing.WARRANTY_YEARS} years. You "
                    "know no other rules, such as delivery times or payment; say so if the "
                    "customer asks.\n\n"
                    "Give every answer of your own by calling the `post_message` tool; "
                    "text you merely write is never seen by the customer. Send at most "
                    "one message, after your last other tool call, and then end your "
                    "turn: never send a second one to correct or repeat the first. Never "
                    "pass `mentions`; "
                    "omit that argument entirely."
                ),
                "tools": [
                    "post_message", "lookup_product_fact", "filter_products",
                    "view_cart", "add_to_cart", "remove_from_cart", "clear_cart",
                    "place_order", "view_order", "get_profile", "save_profile",
                    "query_graph_data",
                ],
                "requiredTools": ["post_message"],
                "maxIterations": 8,
            },
        },
        {"key": "ended", "type": "decision", "config": {}},
    ],
    "transitions": [
        {
            "from": "assistant", "to": "ended", "on": "ended", "order": 0,
            "guard": {"kind": "cmp", "path": "ctx.endConversation", "op": "truthy"},
        },
    ],
}

# A `WorkflowRun.maxSteps` budget (not `schemas.MAX_STEPS`, the unrelated
# publish-time step-*count* cap). This demo runs many customer turns over one
# long-lived run (unlike `triage`'s few-turn intake), so a larger budget than
# `ACCESS_REQUEST_MAX_STEPS`'s 24 is appropriate — a tripwire, not an SLA
# (`docs/DESIGN.md` §6.2).
SALESPERSON_MAX_STEPS = 40


# ── `order-fulfillment` — the FR-6/FR-9 process-kind split (K-053 M6) ────────
#
# `ORDER_FULFILLMENT_DEF` mirrors `ACCESS_REQUEST_DEF` exactly (`docs/plans/
# workflow-cart-and-totals.md` §3.4): `kind:'process'`, no `agent` step, no LLM,
# no network — every advance is a REST-shaped `submit_workflow_input` call
# carrying the operator's decision as `ctx.action`. It advances `Order.status`
# on the same graph nowhere in this def's own steps: `human`/`decision` steps
# have no side effect (DESIGN §6.1) — the guarded-CAS `Order.status` write
# (`services.advance_order`) is a separate call the caller makes alongside
# `submit_workflow_input`, the same "two-step, accepted" pairing
# `link_step_emission` already uses (`workflow-cart-and-totals-graph.md` §4) —
# this def only proves the *run*-side lifecycle (FR-6/FR-7, AC-7/AC-8).
#
# Topology (plan §3.4):
#   placed (start, decision) --[ctx.action == "fulfill"]--> fulfilled (human)
#   placed                   --[ctx.action == "cancel"]-->  cancelled (decision, terminal)
#   fulfilled                --[ctx.action == "deliver"]--> delivered (decision, terminal)
#
# **`placed` is `type:'decision'` but still declares `config.waitsForHuman:
# True`** — this is load-bearing, not decorative. `_drive_loop`'s OUTCOME B
# (park) checks only `config.get("waitsForHuman")`, never `step.type`; without
# it, a `decision` step whose guards do not fire self-loops (advance-to-self)
# until the step budget fails the run (`services._validate_def_spec`'s own
# error text for a `human`/`wait` step missing this flag states the same
# mechanism). `placed` starts with an empty `ctx` (no upstream step sets
# `ctx.action`), so without `waitsForHuman` it would burn its whole step
# budget and fail on the very first `start_workflow_run` call. The precedent
# for a non-`human`/`wait` step type still declaring `config.waitsForHuman`
# is already shipped: `SALESPERSON_DEF`'s `assistant` step (`type:'agent'`)
# does exactly this to park between customer turns. `_run_decision_node`'s
# envelope (`{"node": {"step": ...}}`) carries no `prompt`/`assignee`/`fields`
# — a `decision` step parking is mechanically identical to a `human` step
# parking, just without the richer "awaiting" envelope a client could render;
# an acceptable trade for "no side effect, pure branch point" semantics on a
# step nothing here treats as belonging to a specific assignee.
#
# `expects` is declared on **both** `placed` and `fulfilled` (D-H rule 3, the
# same free-400-on-typo discipline `ACCESS_REQUEST_DEF`'s `approval` step
# uses) — `Services._validate_against_parked_step`'s `expects` check reads
# `config.get("expects")` unconditionally, independent of step type, so it
# applies to the `decision`-typed `placed` step exactly as it would to a
# `human` step. `fields`-based key whitelisting (the same method's `accepted`
# computation) is `human`/`wait`-type-gated only, so `placed` falls through to
# the permissive "any non-reserved key" fallback for key *membership* — still
# safe, since `expects` independently rejects any `action` value outside
# `["fulfill", "cancel"]`.
ORDER_FULFILLMENT_DEF: dict[str, Any] = {
    "key": "order-fulfillment",
    "version": "v1",
    "name": "Order fulfillment",
    "kind": "process",
    "steps": [
        {
            "key": "placed",
            "type": "decision",
            "start": True,
            "config": {
                "waitsForHuman": True,
                "expects": {"action": ["fulfill", "cancel"]},
            },
        },
        {
            "key": "fulfilled",
            "type": "human",
            "config": {
                "waitsForHuman": True,
                "prompt": "Mark this order as delivered",
                "fields": ["action"],
                "expects": {"action": ["deliver"]},
                "assignee": "operator",
            },
        },
        {"key": "delivered", "type": "decision", "config": {}},
        {"key": "cancelled", "type": "decision", "config": {}},
    ],
    "transitions": [
        {
            "from": "placed", "to": "fulfilled", "on": "fulfill", "order": 0,
            "guard": {"kind": "cmp", "path": "ctx.action", "op": "eq", "value": "fulfill"},
        },
        {
            "from": "placed", "to": "cancelled", "on": "cancel", "order": 1,
            "guard": {"kind": "cmp", "path": "ctx.action", "op": "eq", "value": "cancel"},
        },
        {
            "from": "fulfilled", "to": "delivered", "on": "deliver", "order": 0,
            "guard": {"kind": "cmp", "path": "ctx.action", "op": "eq", "value": "deliver"},
        },
    ],
}

# Step budget (mirrors `ACCESS_REQUEST_MAX_STEPS`'s reasoning): every parked
# step is recorded twice (once parking, once firing on resume) — the
# fulfill+deliver happy path is `placed`x2 + `fulfilled`x2 + `delivered`x1 = 5;
# the cancel-before-fulfillment path is `placed`x2 + `cancelled`x1 = 3. 16
# leaves >3x headroom over the longer path, the same ratio
# `ACCESS_REQUEST_MAX_STEPS` (24, ~3x over its 8-step happy path) uses.
ORDER_FULFILLMENT_MAX_STEPS = 16
