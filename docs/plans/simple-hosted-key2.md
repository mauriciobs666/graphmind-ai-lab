# Simple hosted key: spending limits and agent-started runs

> **Status:** archived · **Owner:** `architect` · **Tracks:** GAL-F0079 · **Extends:** `docs/plans/simple-hosted-key.md` · **Item:** `GAL-F0079`

## 1. Goal and scope

The third step of `docs/requirements/simple-hosted-key.md` (FR-13, FR-14, AC-16): a limit of US$0.25 per model-bench run and US$10 per calendar month, then model-bench runs that an agent starts on the owner's request. The first plan's design stays except where this one states a change.

Left out: reserving a call's cost before the limit is reached, a cost forecast before a run, warnings near a limit, limits in `bin/spend` or on the dashboard, keeping replies of runs stopped for other reasons, resuming a stopped run, a history of limit changes, keeping an answer whose summary is refused at a limit (no ccg client asks for a summary yet), the key-holder path, and protection against an agent that sets out to edit the record or the code (the requirements' Risk).

CPG: considered, not relevant — no loaded graph covers `llm-gateway/`, `model-bench/` or `cpg/`.

## 2. What the code does today

- `llm-gateway/src/llmgateway/simplekey.py:SpendLog.begin` writes each call's row under `BEGIN IMMEDIATE`, before sending, retries included. `cpg/ccg/broker/simplekey.py` repeats it. Both refuse a record whose `user_version` is not 1.
- `llm-gateway/src/llmgateway/spend.py` already says which calls without a cost the provider refused (`_REFUSED`).
- Three places refuse an agent's run: `read_key`, `model-bench/modelbench/hosted.py:_refuse_unless_allowed` and the guard (`hosted_guard.py:Walker.model_bench`). `hosted.py:_KeyFilter.look` also calls `read_key` and silently ignores the refusal.
- A stopped run drops its replies (`hosted.py:_run_confirmed`). `results.py` reads results only from `results/runs/`.
- The guard does not cover `~/.local/state/llmgateway/`, where the record is.

## 3. Design

### 3.1 Limits

- **The amounts exist only in the gateway's configuration**, `~/.config/llmgateway/simple/limits.json` (`run_nanousd`, `month_nanousd`), written with the key's private-file rules; the guard already keeps agents out. Gateway and broker hold no default and read it for every call. A value is a whole number of billionths, 0 or more (not `true`).
- **No file, or a value missing:** every hosted call, ccg's included, is refused as `limits-not-set`, before any row or connection. `--limit-usd` does not stand in for a stored value. A file that is unsafe, unreadable or has any other content is refused as `limits-unreadable`.
- **Setting and changing:** for good, `llm-gateway/bin/simple-key limit [--run US$] [--month US$]` (no option shows what is set). It writes only a file that has both values: a value not given is taken from the stored file, and when there is none to take (no file, value missing, file unreadable) it writes nothing and names the command with both. For one run, `model-bench/run.sh run ... --hosted-model claude-haiku-5-5 --limit-usd US$`. Each `US$` is a finite decimal, 0 or more; anything else (`nan`, `inf`, negative) is refused. Both commands are refused in an agent's session; `simple-key limit` also needs a terminal and is already refused by the installed guard. 0 stops all hosted calls (`--month 0`).
- **Who has which limit:** every call has the month's; a call of component `model-bench`, and of no other, also has its run's (rows with that `run_id`), so ccg has none. The value travels as `--limit-usd` → `hosted.py:run_hosted_pack(..., run_limit_nanousd=None)` → `SimpleKeyClient(..., run_limit_nanousd=None)` → transport → `SpendLog.begin`; `None` means the stored value.

### 3.2 The check

Inside the transaction that adds the row: sum what counts, and refuse when **spent ≥ limit**. So it runs before every attempt, and concurrent runs and ccg cannot miss each other: a call in flight already counts. The call that crosses the line goes through, so a total passes a limit by at most one call (about a cent at a normal prompt size). A refusal leaves no row and sends nothing.

**What a row counts:**

| Row | Counts |
|---|---|
| cost known | the cost |
| refused by the provider (the `spend.py` rule) | 0 |
| anything else: in flight, timeout, crash, another model | its `bound_nanousd` |
| the same, with no bound (written before this step) | 11,000,000 (US$0.011) |

`bound_nanousd` is `cost_nanousd(len(body) + 1024, max_tokens)`: a token is at least one byte, and the margin covers text the provider adds for tools. `bin/spend` still shows such calls as unknown.

**Month:** the calendar month in the machine's local time, by the row's `ts` (when it was sent). The clock is a test input. A run across midnight counts in both months, and wholly in its run limit.

**The record** becomes version 2: `begin` adds the column `bound_nanousd` to a version 1 file in the same transaction. From then on a process still running old code refuses to send. Before the upgrade it would send without a check, so L2 restarts the broker (exit 0; after exit 5, `start`). `spend.py` reads versions 1 and 2. A record that cannot be read refuses the call (`not-recorded`); a missing one counts as zero, so §3.5 protects it.

**Failures:** `HostedStopped` gains `run-limit`, `month-limit`, `limits-not-set` and `limits-unreadable`, never retried. A limit message gives the limit, the amount counted (an estimate) and the owner's remedy: `--limit-usd` or `simple-key limit --run`; `simple-key limit --month` or wait for next month. `limits-not-set` reads: "hosted use is off: the spending limits are not set. The owner sets both with `llm-gateway/bin/simple-key limit --run <US$> --month <US$>`." `limits-unreadable` names the file and the same command. Each fits 300 characters. In model-bench the last two are refusals before anything is sent (`hosted.py:_NOTHING_SENT`, exit 4).

### 3.3 ccg

The broker repeats §3.1 and §3.2 and refuses with `simpleKeyReason` `month-limit`, `limits-not-set` or `limits-unreadable`, with the gateway's message (all `holderRefusal: key_missing`, which is final); `front/interpret.py:_REFUSED` learns the three. `tests/simple_key_cases.json` holds the two sides equal: limits-file cases (no file, `{}`, one value, bad values: refused with which reason; both values: accepted), bound, what each row counts, month start, and the version 2 table with its upgrade.

A question the parsers resolve opens no model run, so it still answers at the limit.

### 3.4 A stopped run's replies

On `run-limit` or `month-limit` with at least one reply, model-bench writes `model-bench/results/stopped/<runId>.txt` (git-ignored): first line `STOPPED RUN - NOT A RESULT`, then reason, pack, model and counted cost, then each kept reply with item id, turn, how it ended, text and tool calls, control characters escaped. It is plain text outside `results/runs/`, so no report can read it; the owner opens the file. `cli.py:_cmd_run_hosted` passes the resolved `--root` to `run_hosted_pack`. The stop message names the file (and says so if it could not be written). Exit codes as today: 4 when refused before anything was sent, else 3.

### 3.5 Letting an agent start a run (last unit)

- `read_key` still refuses an agent's session by default. `SimpleKeyClient(..., agent_may_run=True)`, passed only by `hosted.py`, opens it, `_KeyFilter` included (without that it would stop removing the key from replies).
- `_refuse_unless_allowed` no longer refuses an agent's session, except with `--limit-usd`. `confirm-content` and every `simple-key` command stay refused.
- Guard, model-bench row: refuse `confirm-content` and any option starting `--l` (no other model-bench option does); allow `--hosted-model`.
- Guard, new protection: `~/.local/state/llmgateway/` gets the refusals the settings files have (change, delete, move, a recursive change of a parent; reading allowed). No new settings entry.
- "The owner asked for it" is an instruction, written in `model-bench/AGENTS.md`: an agent starts a hosted run only when the owner asked for that run.

## 4. Build units

In order; each is committed with its suites green and tested only against stand-ins with temporary key, record and limits paths. Existing tests that send need a limits file in their fixtures: L1 adds it for the gateway and model-bench, L2 for ccg.

| Unit | Change | Done when |
|---|---|---|
| **L1 Gateway** | `simplekey.py` (limits, version 2, check, reasons), `spend.py`, `limit` in `simplekey_cli.py` and its line in `setup` (§5), the shared cases | a stand-in call is refused at each limit with zero connections; raised limit and next month work; two processes at the line send one call; each row of §3.2's table; no file and either value missing send nothing and name the command; broken limits file (bad values included) and record refuse; `limit` refuses a bad value, keeps the one not given, and with one value and none stored writes nothing; `setup` prints the command only while the limits are not set; another component with a `run_id` has no run limit; `limit` refused in an agent session and without a terminal |
| **L2 ccg** | `broker/simplekey.py`, `front/interpret.py`; then `cpg/infra/ccg-broker.sh restart` | shared cases pass; gateway and broker rows in one record reach the month limit together; with no limits, and at the month limit, a hosted question is refused with its message, zero connections and no new row, and works after a raise and in the next month; a parsed question still answers |
| **L3 model-bench** | `--limit-usd` in `cli.py` (refused without `--hosted-model`); stop handling and the replies file in `hosted.py`; `.gitignore`; READMEs for limits in `llm-gateway/`, `model-bench/`, `cpg/` | a stand-in run stops at its limit and at the month's, stores no record, writes the file; `compare`, `rank`, `side-by-side` output is unchanged by it; no limits set, or a month already at the limit, refuses with exit 4; a bad `--limit-usd` value is refused |
| **L4 Agent runs** | §3.5 in `simplekey.py`, `hosted.py`, `hosted_guard.py`; guard test rows and messages; `AGENTS.md`/README wording | with the session variable set: a stand-in run completes and another stops at its limit; a planted key is absent from output, record, result and the `results/stopped/` file; `confirm-content`, `--limit-usd`, `simple-key limit` and a direct `read_key` are refused; guard cases refuse each form and allow `--hosted-model` and `bin/spend` |

L1 and L2 go back to back: after a new-code hosted call upgrades the record, ccg's hosted calls are refused until L2 is in and the broker restarted. **L4 starts only when L1 to L3 have passed review.** The installed guard keeps refusing agents until the owner reinstalls it.

Implementers: `tdd-engineer` for L1, L2, L4; `coder` for L3. Reviews: `analyst` on each, `security-expert` on L1 and L4, `cobb` on the guard change.

AC-16 is covered by L1 to L3 (limits) and L4 (agent runs). At close, the live-spec sections the first plan lists for `model-bench/` are updated with these changes.

## 5. The owner's steps

Two commands, each once, in your own terminal at the repository root; no password, and `setup` need not be run again.

**1. After L1 is committed and reviewed:**

```
llm-gateway/bin/simple-key limit --run 0.25 --month 10
```

From L1 until you run it, hosted model-bench runs are refused, and hosted ccg questions are too once the broker runs L2's code. ccg's questions that need no model, and local models, keep working.

**2. After L4 is committed and reviewed:**

```
llm-gateway/bin/simple-key guard
```

Answer its one question. Until then only agent-started runs are refused; your runs and ccg work within the limits.

After it, an agent confirms harmlessly that `confirm-content`, `--limit-usd` and a `touch` of the record are refused with the words `Refused by the hosted-key guard` (the code refuses the first two by itself, so a plain refusal proves nothing). To change a limit later, run command 1 with the new amount.

**A new machine:** `setup` asks for and writes no amount. Its only change is to print command 1, with placeholders, while the limits are not set.

## 6. Risks and open questions

- A guard that is installed but broken refuses agents' tools everywhere, as before; `simple-key guard` runs the guard's test calls before installing it.
- An agent can start many runs; only the month limit bounds the sum.
- A damaged record stops all hosted use until the owner moves it aside, which restarts the month at zero. The README says so.
- The estimate, not Anthropic's bill, is what is limited; the low-credit key stays the outer bound.
- Rollback: revert L4 and run `simple-key guard`. The version 2 record stays; code before L1 would refuse it, so reverting L1 or L2 means moving the record aside.

Open questions for the stakeholder: none.

## 7. Ready to implement

Start with L1. New contracts: record version 2, `limits.json`, `simple-key limit`, `--limit-usd`, `results/stopped/`, four stop reasons, three broker refusal reasons, two client arguments and the changed guard.
