# Simple hosted key for experiments: requirements review

> **Status:** active · **Owner:** `analyst` · **Tracks:** — · **Reviews:** `docs/requirements/simple-hosted-key.md` · **Last updated:** 2026-12-24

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
