# Simple hosted key for experiments: requirements review

> **Status:** archived · **Owner:** `analyst` · **Tracks:** — · **Reviews:** `docs/requirements/simple-hosted-key.md` (Pass 1 to 3, 6), `docs/plans/simple-hosted-key.md` (Pass 4, 5), `docs/plans/simple-hosted-key2.md` (Pass 7) · **Last updated:** 2026-12-28

## Pass 1 — 2026-12-23

### Scope and verdict

**Verdict: needs changes** (1 blocker, 6 majors, 5 minors). Not ready for "Ready for design".

Reviewed: `docs/requirements/simple-hosted-key.md` as on disk with the US$1.99 default, against `docs/requirements/llm-gateway.md`, `docs/requirements/anthropic-api-adoption.md`, `docs/plans/anthropic-api-adoption-ml.md`, `model-bench/docs/DESIGN.md`, `llm-gateway/docs/BACKLOG.md`, the code of both components, the packs and the stored runs. Applied root `REVIEW.md` and `model-bench/REVIEW.md`; `llm-gateway/REVIEW.md` does not exist. The accepted key-exposure risk is not reopened.

CPG: considered, not relevant — neither `llm-gateway` nor `model-bench` has a loaded graph (only `cpg_falkorchat` is loaded).

Suites run: model-bench 3674 passed, 2 xfailed. llm-gateway 1112 passed, **1 failed** (see m4).

### Blocker

**B1. AC-4 cannot be met for the decision points under model-bench's current comparison rules (FR-6, FR-8, FR-11, AC-4).** Verified in `model-bench/modelbench/cli.py` (`_decision_point_arms`) and `model-bench/docs/DESIGN.md` §2.3, §2.4:
- An Anthropic model would run as a chat arm. `compare` refuses more than one chat arm on a decision-point pack, so it can never be set beside qwen or another local chat model.
- On the guard pack, the only chat arm accepted is the incumbent `qwen/qwen3-4b-2507`. An Anthropic arm is refused outright.
- `rank` refuses every decision-point pack.
- On join-in and message type it could appear only as the single reference beside the small decision-model candidates, and only within one session.

FR-11 keeps local behaviour as it is, so the document asks for a comparison and appears to forbid the change that would allow it. Fix: state the comparison wanted. Smallest version that serves the user story: "for a decision point, the report shows the hosted model's results beside the stored local chat models' results on the same pack version, descriptively; the requirement bars and their rules are unchanged." Say in FR-11 that this is an addition. The alternative is to accept storing the result with no comparison and narrow AC-4.

### Majors

**M1. At US$1.99, a large model stops on four of the seven packs and leaves no result (FR-7).** Estimates and prices are in the Appendix. A small model (Haiku 5.5) costs under US$0.20 on every pack. A large one (Opus 5.6) exceeds the limit on `tool-caller-shop-assistant` even with almost no thinking, and on the guard, message-type and probably join-in decision packs once it thinks a few hundred tokens per call. A stopped run is not stored as a complete result, so the owner spends about US$2 and gets nothing usable. The limit is the stakeholder's choice; the requirement should say what makes it workable:
- the owner can set the limit in the run command;
- the stop message states the amount spent, the items done and how to raise the limit.

FR-7 also lets one call pass the limit, because the check is before the call and the cost is known only after it. Say "may be exceeded by at most one call", and that a call with unknown usage (a timeout) is counted at its maximum.

**M2. Running out of credit mid-run would store a damaged result as a normal one (FR-5, FR-7, AC-3).** Out of scope makes the provider's credit the only bound across runs, so exhausted credit is an expected event. Today a failed call does not stop a run: `model-bench/modelbench/runner.py` (the `LMStudioCallFailed` handler in the single-call loop) marks the item `no_response`, continues and stores the run; `convo.py` treats a failed turn likewise. The document covers only a missing or rejected key at the start. Add to FR-5: "Exhausted credit, or a key rejected during a run, stops the run, and no complete result is stored. A temporary failure (rate limit, outage) is never scored as a wrong answer." Extend AC-3 with a credit failure injected after some items have succeeded.

**M3. "Stored and compared like a local one" hides that the settings must differ (FR-8).** Every pack fixes `temperature: 0.0` and a 256 to 1,024 token reply cap. Anthropic's migration guides say to omit `temperature` on Haiku 5.5, and that Opus 5.6 can return an error if it is sent, always thinks, and counts thinking against the reply cap. So a pack cannot run unchanged on a large model, and a reply cut off by the cap would be scored as a model failure. That defeats the second user story (tell a model limit from a problem in our system). It also meets `llm-gateway.md` FR-4, "nothing proceeds silently changed". Add to FR-8: the result records the settings actually used, names each one that differs from the pack's, and counts replies cut off by the token cap separately; the comparison shows this. AC-4 should check it.

**M4. Conflicts with `llm-gateway.md` that the decision log does not name.** This document extends that one, which stays authoritative, so an unnamed conflict leaves two rules in force. The log correctly names the two key-control entries and the deferred model-bench arms. Missing:

| In `llm-gateway.md` | Conflict here |
|---|---|
| FR-10, AC-6; log 2026-11-23 "Who enforces the hard token ceiling", 2026-11-24 "Cross-run spend" | Dollars instead of tokens, no key holder, no reservation, and "a limit across runs" out of scope. The log cites only the superseded adoption document. |
| FR-2, FR-3, AC-2 | A hosted model named by a request is refused there; FR-6 names it in the command. "Owner configuration" there means unwritable by an agent; here the mode, the key and the limit are all writable by one. Scope registration is not mentioned. |
| FR-8, FR-11, AC-5, AC-7 | Overturned in substance by the named entries, but the FRs and ACs are not listed, and AC-7 is not covered at all. |

FR-9 agrees with this document. Fix: one log entry listing these FRs and ACs as not applying to this mode, and which still do (FR-5 records, FR-7 failure classes, FR-9). Also name the 2026-11-24 deferral of tool-call translation, recorded in `llm-gateway/docs/BACKLOG.md` `GAL-F0048`, which this brings forward.

**M5. FR-1 and FR-2 disagree on what turns the mode on.** FR-1 says a call "needs only a saved key"; FR-2 adds a separate switch. The switch protects little, because a hosted run already needs a saved key and an Anthropic model named in the command. Suggested simplification: "With no saved key, nothing leaves the machine through this mode. A hosted call happens only when the owner names a hosted model in the command. Removing the key turns the mode off." That removes a setup step, which is what the stakeholder asked for.

**M6. FR-1 fixes where the code lives, and that collides with a rule nobody has decided on.** "The gateway has an experimental mode" plus "no background service" leaves model-bench only one route: loading the gateway inside its own process. model-bench is standalone with zero runtime dependencies and reads nothing outside its folder (`model-bench/docs/DESIGN.md` §1.3). The gateway's copyable client does not help, because it talks to a running service (`llm-gateway/src/llmgateway/client.py`). Fix: state FR-1 as the outcome ("a hosted call from model-bench needs only a saved key…") and give the architect the constraint: either the standalone rule holds, or the plan names the exception. Also say whether this replaces, reduces or leaves `GAL-F0051`.

### Minors

- **m1. Requirements with no acceptance check.** FR-3: file permissions, replacing and removing the key. FR-8: exact version, tokens, cost, and the family notice (AC-4 checks only "marked hosted"). FR-9: none. FR-10: the "when to move" guidance. Accepted risk: the setup-step notice. FR-4: AC-6 omits command lines, shell history and git history. Extend AC-1, AC-4 and AC-6. Rewrite FR-9 testably: "the only content sent is that of the packs in FR-6", citing the 2026-11-19 confirmation in `docs/requirements/anthropic-api-adoption.md` that `guard-judge-understanding` and `nlq-structured-query` are synthetic.
- **m2. FR-2 and AC-2 claim too much.** "Nothing leaves the machine" when "any component runs" is false with an installed key holder, and for decision-models' `claude -p` runs. Limit both to this mode.
- **m3. The accepted risk is incomplete.** It covers reading the key. An agent under the same account could also start hosted runs, raise the limit, or use the key elsewhere. The dedicated low credit bounds all of these, so only the sentence needs changing: "could read or use the key, up to its remaining credit".
- **m4. AC-9 cannot pass as written.** "Its suites pass unchanged" conflicts with adding tool calls: `llm-gateway/tests/test_providers_anthropic.py:206` pins the refusal of tools by the shared adapter. One test is also already red here: `test_ownercheck.py::test_root_owned_chain_accepted_when_root_trusted`, because `/usr/bin/env` is a symlink on this host. Say "the key holder's behaviour is unchanged, and no test of it is weakened; the adapter's tool refusal is replaced by tool support".
- **m5. The ML method note is still `active` and asks for much more.** `docs/plans/anthropic-api-adoption-ml.md` prescribes two repeats per model and pack (28 runs, about US$50), token bounds and human side-checks. An architect will find it. Add to Out of scope: "repeat runs and statistical claims about hosted models; the note's method applies only if the owner asks for a formal comparison". Its advice on settings, truncation and family bias stays useful.

### Checks asked for

**Current-state claims: all true.**
- The adapter refuses tools: `llm-gateway/src/llmgateway/providers/anthropic.py`, `build`.
- model-bench reaches LM Studio only: `modelbench/lmstudio.py`. A run also requires a live LM Studio probe and `host.json`, whichever model is named, so AC-1 should say that a hosted run works with LM Studio stopped.
- An ordinary chat model can run the three decision packs: 17 stored chat-arm runs, by up to seven local models. Running works; comparing is the problem (B1).

**The FR-8 family sentence: grounded, but "family" needs a definition.** All three packs record generator `claude-opus-4-8` and labeller `claude-sonnet-5-5` in `pack.json` and `PROVENANCE.md`. If "family" means Claude, the notice applies to every Anthropic run on these packs; if it means Opus or Sonnet, Haiku gets none. Use "any Claude model", since the ML note expects shared style and errors across the family. Then the condition is always true here and the sentence can be a plain fixed notice. The guard pack's 85 side-check items are human-curated and not covered by it.

**What could be cut.** The separate on/off switch (M5). The moving-alias rule could merge into the known-price rule: only models on the owner's price list run. Anthropic states that every model ID from generation 4.6 on is a fixed version, so aliases remain only for older models. Everything else earns its place.

**Growth-stops check.** The file is new, so all text is new scope. Two log entries need correcting in place before the flip: "Is US$10 the limit per run, or the total to spend?" is answered only with a new amount, so per-run was never confirmed, and the entry before it still says "to be confirmed at the readback" while Open questions says "None."

### What is solid

The scope is small and well bounded: one provider, one component, no new packs. FR-5 (never fall back to a local model), refusing a model with no known price, and AC-6's planted-key control are right and should stay.

### Questions for the stakeholder

1. Is US$1.99 meant per run, or as the total to spend? If per run, is it acceptable that a large model needs a higher limit on the shop-assistant pack and most decision packs?
2. For the three decision points, is a side-by-side view of Claude and the local chat models enough, without the formal pass/fail bars?

No additions or prunes to any `REVIEW.md` are proposed.

## Appendix — cost per run against US$1.99

**Prices**, per million input/output tokens, from `https://platform.claude.com/docs/en/about-claude/pricing`, fetched 2026-12-23: Haiku 5.5 US$0.10/0.50 (prompts up to 100,000 tokens), Sonnet 5.6 US$2/10, Opus 5.6 US$4/20. No caching or batch discount.

**Measured:** calls, input and output tokens of the stored `qwen/qwen3-4b-2507` chat runs, warm-up excluded. **Assumed:** Claude counts 1.5 times as many tokens for the same text (1.8 raises the totals by up to about US$0.25). Thinking tokens per call are unknown, so three levels are shown. The columns ignore the packs' reply caps, which a thinking model would need raised (M3).

| Pack | Calls | Input / output tokens | Haiku 5.5, 800 thinking | Opus 5.6, 0 / 300 / 800 thinking | Opus passes US$1.99 at |
|---|---|---|---|---|---|
| chat-responder-grounded-answers | 30 | 8,989 / 1,007 | $0.01 | $0.08 / $0.26 / $0.56 | ~3,200 per call |
| nlq-structured-query | 40 | 27,735 / 3,224 | $0.02 | $0.26 / $0.50 / $0.90 | ~2,200 per call |
| guard-judge-understanding | 85 | 20,368 / 3,516 | $0.04 | $0.23 / $0.74 / $1.59 | ~1,000 per call |
| join-in-judge-synthetic | 200 | 118,826 / 1,885 | $0.10 | $0.77 / $1.97 / $3.97 | ~300 per call |
| message-type-classifier-synthetic | 290 | 174,359 / 3,325 | $0.14 | $1.15 / $2.89 / $5.79 | ~150 per call |
| guard-judge-synthetic | 402 | 106,076 / 15,783 | $0.19 | $1.11 / $3.52 / $7.54 | ~110 per call |
| tool-caller-shop-assistant | ~188 | not stored | ~$0.15 | ~$2.3 to $6.0 in all | input alone ~$1.9 |

**Tool-caller is an estimate, not a measurement**, because its stored runs hold no token counts. The scripts have 97 turns including the two repeated ones, 91 of which need a tool call, giving about 188 calls. Input is taken as 2,500 to 3,500 tokens per call (system prompt, tool schemas and history), with 100 to 900 output tokens.

**Reading.** Small model: no pack comes near the limit. Large model: tool-caller very likely exceeds it; guard-judge-synthetic and message-type exceed it with light thinking; join-in is borderline; the other three fit. Sonnet 5.6 costs half of Opus, so it exceeds the limit on the same four packs only with heavier thinking.

**Sources for M3:** `https://platform.claude.com/docs/en/models/opus-5-6/migration-guide` and `https://platform.claude.com/docs/en/models/haiku-5-5/migration-guide`, fetched 2026-12-23. No live API call was made.

## Pass 2 — 2026-12-24

### Scope and verdict

**Verdict: needs changes** (1 new blocker, 4 new majors, 5 minors; M2, M3 and M4 from Pass 1 only partly folded in). All are wording fixes; two need a stakeholder answer. The blocker and three of the majors concern ccg or the shared mode; for model-bench only N5 and the rest of M2 to M4 remain.

Reviewed: the requirements as on disk after the 2026-12-24 rewrite, decision log included, against `docs/requirements/llm-gateway.md`, `docs/requirements/llm-gateway-usage-stats.md`, `docs/plans/llm-gateway-local-install.md` §1, the ccg front, the broker, the gateway and four status notes. The stakeholder's 2026-12-24 decisions are taken as settled. Root `REVIEW.md` applied; `llm-gateway/` and `cpg/` have none.

CPG: considered, not relevant — neither `llm-gateway` nor `cpg` has a loaded graph, and the check is a few files.

Run: llm-gateway suite 1112 passed, 1 failed (the known m4 failure); the two hosted-front test files in `cpg/` 65 passed, with `llm-gateway/src` put on the path by hand (N10). No model call was made.

### Pass 1 findings

- **B1** fixed: FR-8, FR-11 and AC-4 ask for a descriptive side-by-side view; the bars are unchanged.
- **M1** superseded: no limit now (FR-13), and Haiku stays under US$0.20 on every pack by the Pass 1 estimate.
- **M2** partly fixed: exhausted credit is in FR-5 and AC-3. **Still open (major):** a rate limit or outage. `model-bench/modelbench/runner.py:544` still marks a failed call `no_response` and stores the run. Add to FR-5 and AC-3: "A temporary failure (rate limit, outage, timeout) is never scored as a wrong answer; a run that still has one after retries is not stored as complete."
- **M3** partly fixed: settings used and cut-off replies are in FR-8. The difference from the pack's settings is not; see N6.
- **M4** partly fixed: the log entry exists for both components but is incomplete; see N1 and N7.
- **M5** fixed: no separate switch (FR-2).
- **M6** fixed: FR-1 states the standalone rule as a design constraint; backlog `GAL-F0051` states what remains.
- **m1** mostly fixed (AC-7, AC-10 to AC-12). AC-6 still omits command lines and prompts, which FR-4 names.
- **m2, m3, m4, m5** fixed (FR-2, AC-2; Accepted risk; AC-9; Out of scope).
- **Log entries on US$10 and US$5** superseded by the entry that removes the limit.

Stakeholder answers folded in: limit per run or total? → none now, both in FR-13. Side-by-side view enough? → yes (FR-8, FR-11, AC-4).

### Blocker

**N1. The ccg exception relies on a protection this mode removes (FR-12, last log entry).** The entry says hosted use for ccg "still comes only from owner configuration and local-only codebases stay refused". `llm-gateway.md` defines owner configuration as configuration an agent *cannot write*. The code gets that only from root ownership: a user-owned file is refused (verified by running `default_wiring` on one: `protected` is false). With no administrator step, an agent under the owner's account can edit the gateway configuration and ccg's manifest, so it can turn hosted use on or lift a local-only mark. "Never sent" therefore cannot be guaranteed against an agent, and both rules cannot hold. AC-21 (manifest writable only by its owner) and AC-2 (a marking stays) are not listed as set aside.

This is a consequence of the settled decisions, but the accepted risk covers only the key and the credit. No codebase is marked local-only today (`cpg/ccg/system.yaml`), so the present exposure is small. Suggested, once the stakeholder agrees (question 1):
- FR-12: "…a codebase marked local-only is refused hosted use. In this mode the mark and the configuration are files an agent could edit, so they guard against mistakes, not against an agent that changes them."
- Accepted risk: add "or turn on hosted use, or lift a local-only mark".
- FR-10, when to move: add "or a codebase that must stay local".
- Log entry: replace "owner configuration" with "the owner's configuration file, which this mode does not protect from agents", and add AC-21.

### Majors

**N2. FR-1 forbids what FR-12 requires.** FR-1 allows "no … container or background service". FR-12 keeps the egress broker, a separate process started by hand (`cpg/ccg/broker/server.py`, `main`), and ccg reads its graph from the `ccg-falkordb` container. The broker itself needs no administrator: owner protection is demanded only together with the key holder (`_parse`). Add to FR-1: "For ccg, its own broker and graph store still run as they do today, under the owner's account; the mode adds no other service."

**N3. FR-12 and AC-13 can be met by the setup they are meant to avoid.** The local claim is true: ccg's plain-language questions fail today even on a local model, because `gateway.toml` and the manifest must be root-owned (`interpret.py`, `_config`; `/etc/llmgateway` does not exist here). But two files installed with `sudo` fix that without the key holder (option B of the install note), so "without the key-holder installation" is too weak. Say "no administrator password and no root-owned file" in FR-12 and AC-13. Add a Problem line: "ccg cannot answer plain-language questions today, on any model: its configuration must be root-owned." AC-13's local half cannot run on this machine; allow "a local model or a stand-in for one".

**N4. "Never source code or graph content" is not true as written (FR-12, AC-13).** Traced in `interpret.py` (`call_arguments`) and `summary.py` (`digest`). A hosted question sends: the fixed prompt; the question word for word, up to 1,000 characters; the reply schema; and the settings. A summary, when asked for, sends a fixed prompt plus status, direction and counts. ccg adds no source and no graph content, but a question can itself hold file names, symbols or pasted code, and agents will write such questions. Suggested: "ccg sends the question as typed, its fixed instructions and reply format, and for a summary only the status, direction and counts. It adds no source code or graph content; anything typed in the question is sent."

**N5. "Haiku for everything" is not enforced (FR-6, FR-7, FR-12, AC-5).** FR-7 says Haiku is used, but the only refusal is for a model with no known price. FR-6 and FR-12 say "an Anthropic model". Once a price for Opus is added, nothing refuses it, and with no limit the model choice is the only brake inside the gateway. Suggested FR-7: "Only `claude-haiku-5-5` is allowed in this mode; any other model is refused before anything is sent. Allowing another is the owner's decision." Extend AC-5 to match. The unknown-price rule then needs no separate clause.

### Minors

- **N6. Settings (question 5 of the brief).** Haiku 5.5 does not accept ccg's settings. On the API version the gateway sends (`2023-06-01`), only `temperature` 1 is allowed; any other value returns a 400 error, and ccg sends 0. Thinking is also on by default and counts against the 384 and 200 token caps; it can be turned off. So ccg's hosted path fails on Haiku 5.5 as built. AC-13 would catch it, so this is mainly design context. Two points belong here. The packs also fix temperature 0, and `llm-gateway.md` FR-4 fails a call whose required setting cannot be honoured. Add to FR-8: "A pack setting the model does not accept is left out, and the result names each setting that differs from the pack's." Add to FR-12: "the answer records the settings actually sent"; today its provenance always reports temperature 0 (`interpret.py:446`).
- **N7. Set-aside entries and overlaps left unnamed.** (a) FR-13 reverses the "per-run … spending budgets" exclusion in `llm-gateway.md` and the cross-run one in the usage document. (b) Cost and settings are new fields: FR-5 there and `records.py` have neither, and the usage document says it adds none. (c) FR-7 brings forward the usage document's FR-5 price table, and refuses an unpriced call where that document reports it. (d) FR-5 here stops on exhausted credit, which is a temporary, fallback-eligible failure there (FR-7). One log entry can name all four. Design context: Haiku 5.5 costs five times more per token for prompts over 100,000 tokens, so one price pair per model is not enough.
- **N8. ccg has no failure or record check.** FR-5 speaks of a "run". Add: "A ccg question with a missing or rejected key, or no credit, fails with that message and no other model answers." Extend AC-13 with it, with a cost record, and with a question asked by an agent.
- **N9. Growth-stops check.** The growth is new scope (FR-12, FR-13, AC-13, the mode itself). One restated fact: the absence of a limit appears in FR-7, FR-13, Accepted risk and Out of scope. Keep it in FR-13 and Accepted risk. In FR-7, "the one falkor-chat already uses on this machine" is another component's state and can go.
- **N10. Status notes.** The four notes match the requirements on scope, order and what is parked. Corrections:
  - `llm-gateway/docs/BACKLOG.md`, `GAL-F0050` and `GAL-F0052`: "Depends on: project reopened" now reads as met. Say "the stakeholder reopens this item".
  - Same file, `GAL-I02-K0099`: "do so before any real key exists" would block the simple mode. Say "before a key is given to the key holder".
  - Same file, header: add that `GAL-F0047` is parked.
  - `llm-gateway/README.md`: "adopted by ccg" is true of the code only. Add "not usable on a machine without the root-owned configuration". Here ccg's environment also lacks the `llmgateway` package, so the first plain-language question stops at import; the plan's setup step must cover that.
  - Outside the four: `docs/BACKLOG.md:37` still says the tracked repository is local-only; `system.yaml` says hosted. The parked section of `docs/plans/llm-gateway-coordination.md` does not mention the reopening.

### What is solid

The split between gateway and component work in FR-1, the no-fallback rule, AC-6 with its planted copy, AC-10, and the decision-point view. FR-13 needs no acceptance check until its phase opens.

### For the architect

`docs/plans/llm-gateway-local-install.md` is still `active` and refuses any hosted step in a user-owned configuration (its G1). The new plan must replace that rule for this mode. The broker forwards hosted calls only to the key holder today, so ccg needs a new route there.

### Questions for the stakeholder

1. In this mode an agent could edit the files that turn hosted use on or mark a codebase local-only. Is that accepted too, with "move to the full installation" as the answer for a codebase that must stay local?
2. ccg's costs will be recorded, but the reports that would show them are parked. Is a record enough for now, or do you want one simple command that shows the total spent so far?

No additions or prunes to any `REVIEW.md` are proposed.

**Sources for N6 and N7**, fetched 2026-12-24: `https://platform.claude.com/docs/en/build-with-claude/thinking/reference/configuration` (sampling and thinking tables), `https://platform.claude.com/docs/en/models/haiku-5-5/migration-guide`, `https://platform.claude.com/docs/en/about-claude/pricing`.

## Pass 3 — 2026-12-24

### Scope and verdict

**Verdict: approve with suggestions** (no blocker, 3 new majors, 5 minors). The majors are wording fixes to FR-14 and AC-15; fold them in before the flip to "Ready for design". They need no further pass unless question 1 changes the scope.

Narrow pass: only what changed since Pass 2, against `docs/requirements/dashboard.md`, `docs/requirements/dashboard-initiatives.md`, `docs/requirements/llm-gateway-usage-stats.md`, the ccg broker client and manifest, the repo's Claude Code settings, and the Claude Code documentation. No suite was re-run: no code changed. No hosted call was made.

CPG: considered, not relevant — a requirements pass over documents and settings; no loaded graph covers the components.

### Earlier findings

- **N1** fixed in substance: FR-14, AC-15 and Risk replace the root-owned protection with a guard. Two texts remain, see P4.
- **N2** fixed: FR-1 names ccg's broker and graph store.
- **N3** fixed: the Problem line, FR-12 and AC-13 say no root-owned file; a stand-in is allowed.
- **N4** fixed: FR-12 lists what is sent and says that anything typed is sent.
- **N5** fixed: FR-7 and AC-5. FR-6 and FR-12 still say "an Anthropic model"; "Haiku" would match.
- **N6** fixed: FR-8, FR-12, AC-7.
- **N7** fixed by the new log entry, except for the two overlaps FR-15 and FR-16 add (P5).
- **N8** fixed: FR-5, AC-13.
- **N9** fixed.
- **N10** fixed in the README and the backlog. Not fixed: `docs/BACKLOG.md:37` (still "local-only") and the parked section of `docs/plans/llm-gateway-coordination.md`.
- **M2** fixed: FR-5, AC-3. **M3** fixed: FR-8, AC-7. **M4** fixed, apart from P4. **m1** fixed: AC-6.

Stakeholder answers folded in: may agents change the hosted settings or use the key? → no, only ccg spends (FR-14). How strongly held? → a guard in the agent tool (Risk). How is spending seen? → one command, the dashboard if possible (FR-15, FR-16).

### Is FR-14 achievable?

Yes, without an administrator step on this machine. ccg's broker is a separate process that agents reach over a socket, so it can hold the key while the agent never sees it. I tested that shape with a fake key: a process denied the file still got its answer from the process that held it. The documented limits decide the wording:
- Read and Edit deny rules cover the file tools and recognised commands such as `cat` and `sed`. They do not stop a script that opens the file itself. Command rules match text, so another spelling gets past them.
- A hook can block a command before it runs, delegated agents included. By default a hook that crashes or times out lets the command through; it must be set to block on failure.
- The sandbox does stop scripts, but on WSL2 it also blocks the socket ccg's command line needs. Its programs are installed here; a new machine needs `sudo` for them. MCP servers run outside it, so agents asking ccg over MCP are unaffected.

### Majors

**P1. AC-15 asks for more than such a guard can promise.** "Ordinary shell commands" is undefined, and a one-line script is ordinary for an agent. Suggested: "…tries by its file tools, or by a shell command that names the key file, the settings or the hosted run…". Add: "If the guard itself fails, the attempt is refused." Also add the guard's own settings to what an agent may not change, in FR-14 and AC-15; otherwise the first step around it is to edit it.

**P2. Which process reads the key, and who starts it, is unstated (FR-12, FR-14, AC-15).** The broker is started by hand. If an agent starts it, as when agents bring up the environment, the agent's own child process reads the key. Suggested FR-14: "For ccg, only its broker reads the key, and the owner starts the broker from their own terminal." The cost is that hosted ccg stays down after a restart until the owner does so (question 1). AC-15 should say the agent's question is answered "over MCP, with the broker running"; the command line can be added if the design allows it.

**P3. FR-14 blocks legitimate work as written.**
- The local-only mark lives in `cpg/ccg/system.yaml`, a tracked file that agents maintain (5 commits). "Never changes" it cannot hold, and a branch switch changes it too. Suggested: "The settings the mode obeys, the local-only marks included, are kept outside the repository; a change to a tracked file takes effect only when the owner applies it."
- Agents must test this feature with a fake key and a stand-in endpoint (AC-6). Add: "A test against a stand-in endpoint is not a hosted run." The live checks in AC-1 and AC-4, seven packs, are then the owner's to start.

### Minors

- **P4. What N1 leaves.** The set-aside entry still relies on "owner configuration", which `llm-gateway.md` defines as a file an agent cannot write. The log is append-only, so add: "2026-12-24 — What protects ccg's hosted settings in this mode? → The guard of FR-14, not root-owned files. Corrects the entry on rules set aside for ccg: AC-21 and the reinstall step of AC-2 of `docs/requirements/llm-gateway.md` do not apply." FR-10 also needs a change, because AC-12 tests the documentation it describes: add "or a codebase that must stay local".
- **P5. FR-15 and FR-16 against the neighbouring documents.** Compatible, with three gaps. (a) The usage document excludes a dashboard, and FR-15 brings forward a small part of its FR-1; name both in the log. (b) The dashboard's Summary shows only problems (its FR-4), so say "on a page other than the Summary". Its rules on 60-second freshness and on naming an unreadable source apply. (c) A call whose usage is unknown, such as a timeout, should be counted as unknown, not as zero; add to FR-15 and AC-14.
- **P6. Phases.** AC-15 mixes steps: the guard is due before the first key is saved, but its ccg clause can only pass in the second step. Mark that clause "[second step]". FR-15 has no phase; say "from the first step on". The Intent lists FR-1 to FR-12 only.
- **P7. Reach of the guard.** It covers Claude Code only. The repo also has OpenCode and Kiro agents. Add to Risk: "Agents in other tools are not covered."
- **P8. Backlog.** `GAL-F0079` should also list `.claude/` and `dashboard/` under Touches.

### Growth-stops check

The growth, about 680 words, is new scope (FR-14 to FR-16, AC-14, AC-15) and its log entries. No rework growth and no restated history. Editorial: FR-14 to FR-16 follow a blank line after FR-12, and FR-13 sits between FR-7 and FR-8.

### Questions for the stakeholder

1. To keep the key away from agents, you would start ccg's broker yourself in your own terminal, again after each restart. Is that acceptable, or may an agent start it through one fixed script?

"Starting a hosted model-bench run is the owner's alone" is consistent with the rest and stays for the readback. Its consequence, worth saying there: with no local chat model, agents cannot run any chat benchmark.

No additions or prunes to any `REVIEW.md` are proposed.

**Sources**, fetched 2026-12-24: `https://code.claude.com/docs/en/permissions`, `/permission-modes`, `/hooks`, `/sandboxing`, `/sandbox-setup`, `/sandbox-reference` and `/settings-reference` on the same site.

## Pass 4 — 2026-12-24 (reviews the plan)

### Scope and verdict

**Verdict: needs changes** (1 blocker, 6 majors, 8 minors). The design is sound and the phase order is right. The blocker is a small change to who records ccg's calls; settle it before U2, which defines the table. U1 can start once R3 is settled.

This pass reviews `docs/plans/simple-hosted-key.md`, not the requirements, against `docs/requirements/simple-hosted-key.md` (including the broker-start change made after Pass 3) and `docs/requirements/dev-environment-switch.md`. Code read: the gateway engine, transport, records, adapter, configuration and holder checks; model-bench's runner, fingerprint and command line; ccg's broker, front and gateway wiring. Root and `model-bench/REVIEW.md` applied; `llm-gateway/` and `cpg/` have none. A security review of the guard and the key runs separately.

CPG: considered, not relevant — no loaded graph covers `llm-gateway/`, `model-bench/` or `cpg/`.

Run: small probes named in the findings. No suite was run, because no code changed. No hosted call was made.

### Blocker

**R1. ccg's spending is recorded by the asker, not by the process that spends (§3.3, §3.5, §3.6; FR-7, FR-15).** `SpendTap` runs in ccg's front, while the broker holds the key and sends the call. FR-7 asks for tokens and cost of *every* hosted call and FR-15 for the total. The plan itself says a script that talks to the broker is missing from the spend command, so both fail as written. An ordinary case fails too: the broker may wait 300 s for a reply (`cpg/ccg/broker/framing.py:19`), and if the asking session ends in that time, the call is paid for and never recorded.

Fix: the broker's exchanger records the call, and the front does not.
- The exchanger already holds the request body, the reply and its usage. It writes to the same `simple_key_calls` table with the standard library's `sqlite3`; no gateway import is needed. Table shape and prices join the shared case table that already keeps the two copies equal.
- It inserts the row as "unknown" before sending and fills in the usage after. No row, no send. A crash then leaves an unknown, not a gap. Use the same order for model-bench.
- Component is `ccg`. Today the gateway would record `answer.interpret` and `answer.summarize`, which is not what "per component" means to the owner.
- Both sides use the same home-based path. The gateway's default follows `XDG_STATE_HOME`, which the broker's closed environment drops.
- FR-13's later limit then has its total where ccg's calls are sent.

Test: a client that bypasses the front, and one killed mid-call, both appear in the spend command. Checked: a store opened by today's code keeps working after another connection adds a table. The recording design itself is a proposal, not run.

### Majors

**R2. FR-14's text does not match the design; change the text (§3.6, §7).** Both readings are acceptable, but the requirement should say them.
- *Start command.* A guard cannot see which program called the entry point, and the environment's command is still being specified, so step 2 could not close under the present text. Suggested: "an agent only through the broker's one fixed entry point, which the environment's start command also uses and which never shows it the key". End of AC-15: "also when an agent started the broker through that entry point".
- *Settings and code.* The plan makes the allowed model, prices and provider address constants in tracked code, then exempts code from the rule. Suggested: "The configuration the mode obeys (which model a component uses, the local-only marks, the confirmed packs) is kept outside the repository; a change to a tracked copy takes effect only when the owner applies it. The allowed model, its prices and the provider's address are fixed in the program code, which runs from the repository."
- *Risk* must then add: "The broker and model-bench run from the repository, so code changed by an agent runs with access to the key at the next start." This goes to the stakeholder (question 1).

**R3. The guard refuses the project's own work (§3.2 rule 3, U2, U4, U9).** Read against the rule's text:
- `model-bench/setup.sh --hosted` names `model-bench` and an option starting `--ho`, so no agent can install or test step 1. Rename the option, for example `--with-gateway`.
- `git add llm-gateway/bin/simple-key` names `bin/simple-key`. U9 edits that file after the guard is installed.
- A search or commit message that mentions `--hosted-model` beside `model-bench` is refused. §7 admits this side effect only for the key directory.

Fix: match the command being run, not any mention. Put the owner command's logic in a module so later edits do not touch `bin/simple-key`. Add these as allowed cases to the U1 tests, with one refused case for each form that does run the command. The security review should confirm the final rule.

**R4. "Local models work before any setup" is false (§3.6; AC-13).** The broker would start on the tracked manifest, but ccg's front still needs a gateway configuration. With neither the simple files nor `/etc/llmgateway`, a question stops with "no usable owner configuration" (run against the current code). The broker would report ready while no question can be answered. Fix: say so in the plan; `start` and `status` print "not set up: the owner runs `simple-key apply-ccg`"; in §6 the "no setup" case checks that message, and the local answer is tested after `apply-ccg --model local`.

**R5. The spend command does not run as written (§3.3, §5 step 6; FR-15).** `python -m llmgateway.spend` fails here: there is no `python`, and with `python3` the module is not found. `llm-gateway/run.sh` needs a virtual environment that does not exist and that no owner step creates. Fix: a standard-library script such as `llm-gateway/bin/spend`, which finds its own source as `bin/service.py` does, and stays outside the guard's list. U2's done-condition runs that exact command from the repository root.

**R6. A stale applied copy fails without saying why (§3.5).** The broker and the front read the owner's copy of `system.yaml`; ccg's clients and refresh read the tracked file (`cpg/clients/common.py:67`, `cpg/ccg/refresh.py:83`). A repository added to the tracked file is unknown to the copy, so hosted questions about it are refused until the owner applies again. Agents maintain that file. Fix: `start` and `status` compare the parts that matter (`egress`, and each repository's id and policy, not the exclusion lists) and print "settings changed, the owner has not applied them". The refusal message says the same.

**R7. The owner's one-time setup is longer than it needs to be, and one part is missing (§5, §6).** As written: guard, check, fake key, real key, model-bench setup, seven pack confirmations, apply. §6 also wants a missing, a crashing and a hanging guard checked in a real session; only the owner could stage that, and §5 does not list it. Suggested:
- one `simple-key setup` that installs the guard, checks it, saves a generated fake key and applies ccg's settings (in step 2), with the single commands kept for repairs; `simple-key key` then saves the real key, only after the proof;
- one `confirm-content` that lists all packs and asks once, repeated only for a changed pack;
- an agent runs the model-bench setup, as §5 already allows for ccg;
- the three broken-guard checks run by an agent in a throwaway Claude Code configuration, before the owner is involved.

The owner is left with: the key at Anthropic, `setup`, one short proof, `key`, one confirmation.

### Minors

- **R8. "The key-holder path sends the same bytes" is true for ccg, not in general.** ccg sends only a system and a user message and no tools. But leaving out an empty assistant message, and joining tool messages, changes the body without the new keys: today the empty message is sent (run). The 429 spend-cap rule also changes that path from `rate_limit` to `out_of_credit`, so a configured retry no longer happens. Apply all three only when a new provider key asks for it, and put an empty assistant turn in the U3 byte comparison.
- **R9. Cut `retry-after`.** Three waits of 2, 8 and 30 s meet FR-5, and the broker drops that header anyway, so it would work only for model-bench. That removes a field from a shared type.
- **R10. `stop` does not say what happens when 10 s are not enough.** The broker waits up to 5 s for each open call in turn (`server.py`, `shutdown`), so three calls can exceed it. Name a non-zero exit code and the message "still stopping, N s waited", and give `start` one for "not ready". `GAL-F0080` FR-1 and FR-2 need both. Otherwise the entry point fits that document. Whether agents may stop it is that document's open question 2.
- **R11. Order.** The requirements say ccg comes once model-bench works; the plan lets U7 to U9 start after U3. State that they start after step 1 is accepted, or that the coordinator may overlap them.
- **R12. Hosted latency is undefined.** The runner stores a wall-clock time per call and `compare` prints it. With waits of up to 40 s inside one call, define it as the last attempt only, or withhold it.
- **R13. Answer schema 1.5.** Version labels carry rules, and 1.4 is only for reviews (`cpg/ccg/answer.py:78-112`). Say that 1.5 follows the 1.3 rules, and test each plain-language use case with it (inferred from reading).
- **R14. Closing.** "Step 1 can close" conflicts with root `AGENTS.md`, where the backlog item closes once. Say "is delivered".
- **R15. Pointers.** `docs/plans/llm-gateway.md` has no `Extended by:` for this plan. `docs/plans/llm-gateway-local-install.md` is still `active` with a rule this plan reverses, and its build was abandoned; mark it superseded.

### Claims checked

- **Confirmed in code:** the transport seam and hosted gate; `ConfigSource` accepting other owners; retries without waits; the runner's two caught failures, with every other exception ending the run unstored; a failure without a status leaving the scoring; schema 1 accepting a profile with new field names; the broker's rule R7, lock and restart in a closed environment; the ban on importing the gateway.
- **The added cost table is safe** for running programs (run, see R1). Reading the store read-only also works, but leaves two small side files (`-wal`, `-shm`) beside it; this check left them beside the real, empty store.
- **Confirmed in documentation:** Haiku prices and the 100,000-token step, thinking on by default and able to be turned off, sampling settings to be left out; `onFailure: "block"` from Claude Code 2.1.295, and user hooks firing for delegated agents. `CLAUDE_CODE_CHILD_SESSION=1` is set in this agent's shell.

### Coverage

Every FR and AC of steps 1 and 2 has a unit and a test. The gaps are the ones above: FR-7, FR-15 and AC-14 for ccg (R1, R5), AC-13 without setup (R4), AC-15's broken-guard check (R7). The guard comes before any key. Step 1 stands alone; step 2 does once R2 is folded in.

### Over-building

Apart from R7 and R9, little to cut. The side-by-side view, `settingsSent`, the pack confirmation and the two copies of the key rules each follow from a requirement or from the broker's isolation. U11 is rightly optional.

### Growth-stops check

First version of the plan, so there is no rework growth. One fact has two homes: the exposure in §3.6 and again in §7; keep §3.6. The requirements' growth since Pass 3 is new scope (broker start) with its log entry.

### Questions for the stakeholder

1. Starting the broker with no step from you means it runs whatever broker code is in the repository, including changes an agent has just made, with access to the key. Is that accepted, on the same footing as the rest of the Risk paragraph?
2. The guard is installed for your whole user account, so it checks agents in your other projects too. If it breaks, agents there also stop until you repair it. Is that acceptable?
3. Closing this feature requires, under the repository's rules, a first full specification of `llm-gateway/` and of `cpg/`, although the gateway's own close is parked. Do it now, or allow this feature to close without them?

No additions or prunes to any `REVIEW.md` are proposed.

**Sources**, fetched 2026-12-24: `https://code.claude.com/docs/en/hooks`, `https://platform.claude.com/docs/en/models/haiku-5-5/migration-guide`, `https://platform.claude.com/docs/en/about-claude/pricing`.

## Pass 5 — 2026-12-24 (reviews the revised plan)

### Scope and verdict

**Verdict: approve with suggestions** (no blocker, 1 major, 5 minors). **U1 can start** as far as this review goes; the guard's rules are the security review's to judge. S1 to S3 belong in the plan before U2, U7 and U8 are built, S4 before U1's tests are written.

Reviewed: `docs/plans/simple-hosted-key.md` as revised, the changed FR-14, FR-15, AC-15, Risk and log of `docs/requirements/simple-hosted-key.md`, and today's `docs/requirements/dev-environment-switch.md`. Root and `model-bench/REVIEW.md` applied. No suite was run (no code changed) and no hosted call was made.

CPG: considered, not relevant — no loaded graph covers `llm-gateway/`, `model-bench/` or `cpg/`.

### Pass 4 findings

- **R1** fixed: the sender writes its own row before sending (§3.3, §3.5; AC-14 tests). See S2 for what is left.
- **R2** fixed in FR-14, AC-15 and Risk.
- **R3** fixed: §3.2 judges what a command runs, each row with a near miss; the setup option is `--with-gateway`.
- **R4** fixed: §2 and §3.6 state it, and `start` says "not set up".
- **R5** fixed: `python3 llm-gateway/bin/spend`, run from the repository root in U2.
- **R6** fixed: §3.5 compares only `egress` and each repository's id and policy.
- **R7** fixed: one `setup`, one confirmation, and the broken-guard proof done by an agent in U1.
- **R8** fixed: everything new hangs on `wire_profile`; without it the existing tests stay unchanged.
- **R9** fixed: the header handling is gone. **R10** fixed: exit codes, and one 8 s limit for all open calls.
- **R11** fixed (§1). **R12** fixed: no speed figures; stored results already allow a missing timing. **R13** fixed (§3.5). **R14** fixed.
- **R15** not fixed, correctly left out of the plan. Still owed by `architect` or `teco`: `Extended by: docs/plans/simple-hosted-key.md` in the header of `docs/plans/llm-gateway.md`; `superseded` plus `Superseded by:` in `docs/plans/llm-gateway-local-install.md`, with the matching `Supersedes:` here.

Stakeholder answers folded in: does hosted ccg pause on uncommitted broker code? → yes (FR-14, AC-15, §3.6). May the guard cover all projects? → yes (FR-14, Risk, §3.2). First full specifications? → left to `teco`'s close; the plan rightly no longer mentions them.

### Major

**S1. After a pause, nobody is assigned to turn hosted use back on, and the notice may not reach the asker (§3.5, §3.6, §5, §7).** `start` only *says* that a paused broker's code is now clean. The environment's start command leaves a running service as it is, so ccg stays paused after a commit until someone runs `restart`. "Afterwards nothing recurs" is then untrue for the owner in practice. The reason can also get lost: the gateway engine keeps the refusal code and drops the reply's body, where `simpleKeyReason` is, so today's `ModelRun._fail` would report only `body_invalid` (`engine.py:_interpret`, `interpret.py:_fail`).

Fix, with no owner step:
- the refusal message ends with the remedy: "commit the change, then run `cpg/infra/ccg-broker.sh restart`; an agent may do this";
- `status` and `start` print the same command;
- U9 reads `simpleKeyReason` in the front's `_Tap`, which does see the whole reply, before the generic refusal text;
- the U10 text tells whoever commits a change to the broker's code to restart it;
- the AC-15 test in U8 starts from the message an MCP client receives, not from the broker's reply.

### Minors

- **S2. Three edges of the spending record.** Nothing is missed or counted twice: the question and the summary are one row each, every retry has its own, and the gateway's older store is not read by the spend command. Still to state:
  - *Completing the row fails after a paid reply:* return the reply, leave the row unknown, and do not send again.
  - *Order:* write the row last before sending, after the key, body and address checks, so a refused call leaves no row.
  - *A provider refusal (401, 402, 429):* it carries no usage, so three waits on a rate limit add up to four "unknown" calls. Show them as "refused by the provider", using `http_status`, apart from the true unknowns.
  - Set a wait for a locked database, since the broker and model-bench may write at once.
- **S3. Fit with the environment document.** The verbs, exit codes, 10 s limit and simultaneous starts fit. Three gaps:
  - the lock covers only `start`; use one lock for `start`, `stop` and `restart`, because FR-6 there says they never overlap;
  - FR-2 there waits, lists, and asks before cutting work off, while this `stop` cuts calls off after 8 s. Reading `status` first is workable, since ccg's calls are short, but give the open-call count a fixed form such as `open=2` and test it;
  - after `restart` exits 5, the old broker ends and none runs. The message should say to run `start` again.
- **S4. The model-bench commands do not run as written (§3.4, §5).** There is no `model-bench` program on this machine; the entry is `model-bench/run.sh`, or `python -m modelbench`. Write the owner's steps 5 and 6 with `model-bench/run.sh`, and name both forms in the guard's "running model-bench" row and in U1's tests.
- **S5. Suggested order for step 7.** `setup` applies Haiku to ccg and restarts the broker. If the broker's code is uncommitted then, hosted use stays paused right after setup. U10 should commit U7 to U9 first, and `setup` should end by showing the broker's status line.
- **S6. Growth-stops check.** The growth, about 760 words, is new scope: the pause, `restart` and exit codes, the exact request check, guard removal, the fuller guard table. No finding is cited by history and there is no resolution table. Two facts have two homes: the pause (§3.6, §7) and "no question is answered without setup" (§2, §3.6); keep §3.6. The requirements' growth is new scope with log entries.

### Checked

- **The uncommitted-code check works as designed.** I ran the comparison through `ccg/gitsafe.py` on the listed files: 16 files, about 5 ms, all equal to the last commit. The list of modules the broker loads matches §2. In a linked git worktree that helper refuses, so hosted use would be paused there, which is the safe side.
- **Ordinary work seldom triggers the pause:** six commits to those files since late November, none in the last days.
- **The owner's steps are each needed.** Steps 1, 2, 4, 5 and 7 change something only the owner may change, step 3 is the go-ahead before a real key, and step 6 is the use itself. Afterwards only a changed pack or changed ccg settings bring the owner back, once S1 is folded in.
- **Requirements against plan:** the changed FR-14, FR-15 and AC-15 each have a design and a test.

### Questions for the stakeholder

None.

No additions or prunes to any `REVIEW.md` are proposed.

## Pass 6 — 2026-12-28 (reviews the third step in the requirements)

### Scope and verdict

**Verdict: approve with suggestions** (no blocker, 1 major, 3 minors). **Ready for design** once T1 to T4, all wording, are folded in; that needs no further pass. No question has to go back to the stakeholder.

Narrow pass: the uncommitted change of 2026-12-28 to `docs/requirements/simple-hosted-key.md` (FR-13, FR-14, AC-16), against the rest of the document, the plan, and the code of the gateway's simple mode, the hosted run, ccg's broker and the guard. Findings come from reading; no suite was run (no code changed) and no hosted call was made.

CPG: considered, not relevant — no loaded graph covers `llm-gateway/`, `model-bench/` or `cpg/`.

### Major

**T1. FR-14 forbids what it now allows, and FR-2 still says only the owner starts a run.** A model-bench run reads the key inside its own process (`simplekey.py:SimpleKeyTransport.exchange`, `hosted.py:_KeyFilter`). Started by an agent, that process is the agent's, while FR-14 says "An agent never reads or uses the key". Taken literally, it needs a separate service, which FR-1 rules out. The code refuses today in three places: the guard's `HOSTED_RUN`, `hosted.py:_refuse_unless_allowed` and `simplekey.py:read_key`.

Suggested wording:
- FR-14: "An agent never reads the key or calls the provider with it itself; in a run it starts, the model-bench program reads the key and never shows it."
- FR-2: "only when the owner, or an agent at the owner's request (FR-14), names a hosted model in the run command".
- Risk: a run started by an agent reads the key under the agent's session, so one of the two layers that stop an agent's own script is loosened for this path. The limits stop accidents too: an agent that sets out to can edit the spending record or the limit's code.

This follows from what the stakeholder accepted (agents start runs; the guard stops ordinary attempts only). Tell him; it need not be asked.

### Minors

- **T2. AC-16 leaves out two cases that FR-13 states.** It tests only the run's own limit in mid-run: write "reaches its limit or the month's". It does not test a run and ccg counting together: write "Given the month's total, both components together, at its limit".
- **T3. "For one run or for good" does not fit the monthly limit.** Write: "the run limit for one run or for good, the monthly limit for good". A raised monthly limit then stays until the owner lowers it. Also add the limits to FR-14's list of settings kept outside the repository, since the agent-refusal in AC-16 depends on it.
- **T4. Decision log.** "Overturns in part the rule that only the owner starts them" should name its entry, 2026-12-24 "Who may start a hosted model-bench run?". The last entry asks two questions in one; the readback is a separate line.

### Cases the architect can settle

| Case | Suggested rule |
|---|---|
| Call of unknown cost | Counts toward both limits at the most it could have cost (request size plus reply cap), never as zero; `spend` still shows it as unknown. A call the provider refused counts zero. |
| When a limit is "reached" | Checked before every call, retries included. The last call may pass it, by about a cent at most at a normal prompt size. |
| Two runs at once, or a run and ccg | Each run has its own limit. The month's check and the new row share one write transaction, which `SpendLog` already opens. |
| Month boundary | Calendar month in the machine's local time, by when the call was sent; a run across midnight counts in both months. The clock is a test input. |
| Limit reached between a ccg question and its summary | The answer is given without the summary. Today a failed summary loses the whole answer (`front/__init__.py:answer`, `summary.py:summarize`). |
| Spending record missing or unreadable | Unreadable: refuse. Missing: counts as zero, so the guard should refuse agents changing or deleting it; today it does not cover `~/.local/state/llmgateway/`. |

### Feasible, with three costs that do not show

- **A stopped run keeps nothing today.** `hosted.py` holds the replies in memory and drops them when the run stops. They need a file of their own, which `compare`, `rank` and `side-by-side` never read as a result.
- **The limit is written twice**, because the broker cannot import the gateway. The shared case table `llm-gateway/tests/simple_key_cases.json` is the place to hold the two equal.
- **One owner step:** the guard must allow an agent's hosted run and still refuse `confirm-content` and any limit option, so the owner reinstalls it once with `llm-gateway/bin/simple-key guard`. Ship it after the limits work, as FR-14 says. `read_key` should keep refusing agent sessions by default and open only for model-bench's hosted run.

**The amounts fit.** Every pack is estimated below US$0.25 on Haiku with thinking off: the largest, tool-caller, at about US$0.15 (Pass 1 appendix; an estimate, not measured). The two stored runs of the 30-item pack cost US$0.003 each, and all 62 calls recorded so far US$0.006.

### Checked

- **No contradiction** with FR-5, FR-7, FR-9, AC-3, AC-5 or Out of scope. AC-15 conflicts only where AC-16 says it replaces it. FR-1's "later" and Risk's "Until FR-13" still read correctly.
- **Testable:** FR-13, FR-14 and AC-16 can be tested with a stand-in endpoint, a test clock and a planted key. "The owner asked for it" is rightly stated as an instruction, not a check.
- **Growth-stops check:** all growth is new scope with log entries; FR-13 and the user story are replaced in place. No rework growth.

### Questions for the stakeholder

None.

No additions or prunes to any `REVIEW.md` are proposed.

## Pass 7 — 2026-12-28 (reviews the plan of the third step, `docs/plans/simple-hosted-key2.md`)

### Scope and verdict

**Verdict: approve with suggestions** (no blocker, 2 majors, 5 minors). Fold M1 and M2 in before L1 starts; neither needs a further pass.

Reviewed: the uncommitted plan against FR-2, FR-13, FR-14, AC-16 and Risk as committed in `7c6127ef`, and against the simple mode, `spend.py`, the hosted run, ccg's broker and front, and the guard. Static reading and searches only: no suite, no hosted call, no `ccg` question.

CPG: considered, not relevant — no loaded graph covers `llm-gateway/`, `model-bench/` or `cpg/`.

### Majors

**M1. The run limit has no way from the command to the check** (§3.1, §3.2, §4, §7; read).
- The check is in the gateway, but `--limit-usd` is parsed in `model-bench/modelbench/cli.py`. `hosted.py:_run_confirmed` builds `SimpleKeyClient(COMPONENT, run_id=..., **options)`, and neither `RunConfig` nor `SpendLog.begin` carries a limit. §7 counts "one client argument", which is `agent_may_run`.
- §3.1 also leaves open how the gateway tells a model-bench call from another call with a `run_id` (ccg's rows can have one).
- L1 (gateway) and L3 (model-bench) are separate units, so each would invent half of the contract.
- Fix, in §3.1: name the argument (for example `SimpleKeyClient(..., run_limit_nanousd=None)`, `None` meaning the owner's value or the default), say that the run limit applies to component `model-bench` only, and give it to L1 with a test that another component with a `run_id` has none.

**M2. Two ways to spend past a limit by accident are not ruled out** (§3.1; read).
- *Writing one value can drop the other.* `_write_private` replaces the whole file. A `simple-key limit --run 0.50` that writes only `run_nanousd` puts a lowered month limit, `--month 0` included, back to US$10 without a word.
- *Values are not defined.* Python's `json` accepts `NaN` and `Infinity`, `float("nan")` parses from the command line, and `spent >= nan` is never true: no limit at all.
- Fix, in §3.1: a value is a whole number of billionths, 0 or more (not `true`); the command takes a finite decimal, 0 or more, and keeps the value it was not given. Add both to L1's done-when and the bad values to the shared limits-file cases.

### Minors

- **m1. Default constants and FR-14** (§3.1; question below). FR-13 gives the two amounts, so constants satisfy it. FR-14 lists "the limits" among the configuration "kept outside the repository", where "a change to a tracked copy takes effect only when the owner applies it", and fixes in code only the model, prices and address. A default in code is a tracked copy that applies at the next run. Risk ("the limit's code") makes the plan's reading defensible, not certain. If the stakeholder agrees, FR-14 adds the default limits to what is fixed in code.
- **m2. Cut: the summary catch** (§3.3 second paragraph, the two summary cases of L2, `front/__init__.py` in L2). The plan says no ccg client asks for a summary, and a search of `cpg/clients/` agrees. A parsed question without one opens no model run, so it already answers at the limit, which is all AC-16 asks. This drops the rule that Pass 6 suggested for this case; record it as a backlog line for the day a client asks.
- **m3. Possible cut: `bound_nanousd` and record version 2** (§3.2). Count every row of unknown cost at the flat 11,000,000 that the plan already uses for old rows. It is a true ceiling up to 100,000 prompt tokens (100,000 × 100 + 1,024 × 500 = 10,512,000), far above any ccg or model-bench request. It removes the column, the upgrade, the two-version reader, the L1/L2 coupling and the rollback step. Cost: a run stops after about 23 unknown calls in place of many more, and a broker not restarted keeps spending without the month check, so L2's restart carries that. The architect's choice.
- **m4. Tests AC-16 still lacks** (§4, §5).
  - L2: at the month limit a hosted ccg question is refused with zero connections and no new row, and works after a raise and in the next month. "Rows reach the limit together" does not say this.
  - L4: a stand-in run with the session variable set stops at its limit; the planted key is also absent from the `results/stopped/` file.
  - §5: `confirm-content` and `--limit-usd` are refused by the code too, so the agent's probe passes with a broken guard. Require the words `Refused by the hosted-key guard`.
- **m5. The results folder does not reach `hosted.py`** (§3.4; read). `cli.py:_cmd_run_hosted` calls `run_hosted_pack(pack, cfg, client_options=options)` without `root`. Say that L3 passes the resolved `--root`.

### Checked

- **§2** holds as written: the two records and their version refusal, the three refusals of an agent's run, `_KeyFilter`, the lost summary answer and the guard's gap.
- **Key and guard:** no finding. No model-bench option other than the new one starts `--l` (search). `simple-key limit` is refused by the installed guard (`simple_key` allows `check` and `--help`). The install's test calls only read, so L4 does not break them.
- **L4 ordering:** agents get a direct command only after the owner installs the new guard, which also protects the record. The code layer opens at L4's commit, after the limits have passed review.
- **Limit logic:** the check inside the row's transaction covers concurrent runs, ccg and retries; `len(body) + 1024` with `max_tokens` bounds a call.
- **Test isolation:** the gateway's, model-bench's and ccg's test homes and subprocess launchers redirect the password database, so no test reads the owner's `limits.json`.
- **Amounts:** nothing new against Pass 6's estimate; the two stored hosted runs cost about US$0.003 each.
- **Growth-stops check:** a new successor document, all new scope; no restated requirements or rework growth.

### Question for the stakeholder

- May the two default amounts (US$0.25 and US$10) be written in the program code, which an agent can edit, with your own changes kept in a file outside it? Recommended: yes. The other choice is one more step of yours before any hosted call.

No additions or prunes to any `REVIEW.md` are proposed.
