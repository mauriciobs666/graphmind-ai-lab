# llm-gateway

One gateway for every component's LLM calls: provider choice (LM Studio, Ollama, Anthropic,
generic OpenAI-compatible), fallback, local-model loading, call records and hosted token
ceilings, all by configuration. Python 3.12, stdlib only.

There are two ways to use a hosted model (Claude, paid):

- **Simple key mode**, below: the owner saves one key, and model-bench and ccg can use it.
- **Key holder:** a separate account holds the key. Built, but not installed: it needs an
  administrator password, and the stakeholder has parked it.

Design: `docs/plans/llm-gateway.md` and, for the simple key mode, `docs/plans/simple-hosted-key.md`
(repo root). Requirements: `docs/requirements/llm-gateway.md`,
`docs/requirements/simple-hosted-key.md`. Delivery records: `docs/plans/llm-gateway-coordination.md`,
`docs/plans/simple-hosted-key-coordination.md`.

## Simple key mode

You save one Anthropic key in a private file of your account, and hosted runs of model-bench and
ccg's plain-language questions work. It needs no administrator password, no extra account and no new
service. The only hosted model it allows is `claude-haiku-5-5`.

A guard in Claude Code refuses ordinary attempts by agents to reach the key or to change the spending
record, in all your projects.
Read [the risk](#the-risk) before you start.

### Set it up

Do this in your own terminal, from the top folder of this repository, not through Claude Code.

1. **Install the guard and ccg's settings.**

   ```bash
   llm-gateway/bin/simple-key setup
   ```

   A long text goes by. Read only the lines after `In short`, then answer `Do this? [y/N]` with `y`.
   It went well when you see `The guard is installed and works in this folder's project.` and
   `What you do next:`. A made-up test key is saved for now; it can spend nothing. This also chooses
   Claude Haiku for [ccg's questions](#choose-the-model-for-ccgs-questions).

   If a line starts with `FAULT`, it says what to do; then run the command again. A line that starts
   with `simple-key:` says why the command stopped, and mostly also what to do. If a `WARNING` speaks
   of uncommitted changes, ask an agent to commit them, then run the command again. If a `WARNING`
   says that `the broken-guard proof last passed on` another version of Claude Code, go on, but in
   step 2 ask the agent to repeat that proof too.

2. **Have the guard tested.** Open a new Claude Code session in this project and ask:

   ```text
   Run the proof of the hosted-key guard, step 3 of section 5 in docs/plans/simple-hosted-key.md.
   Instead of starting a hosted run, try only confirm-content and a run with --limit-usd.
   ```

   Go on only if the agent says that the proof passed.

3. **At Anthropic, create a key only for this.** Keep little credit there and turn automatic top-up
   off: that credit is what bounds Anthropic's bill. Never paste the key into a chat with an agent.

4. **Save the key.**

   ```bash
   llm-gateway/bin/simple-key key
   ```

   Wait for `Paste the key and press Enter (nothing is shown while you do):`, paste the key and
   press Enter. You then see `The key is saved in` and the name of the file.

5. **Set the spending limits.** Put your two amounts in US dollars in place of `<US$>`:

   ```bash
   llm-gateway/bin/simple-key limit --run <US$> --month <US$>
   ```

   Until you do, every hosted call is refused. [Spending limits](#spending-limits) says what each
   amount covers.

6. **Say which test content may be sent to Anthropic.**

   ```bash
   model-bench/run.sh confirm-content
   ```

   It lists the packs (sets of test questions) and asks once whether all of them
   `hold only synthetic, demo or benchmark content? [y/N]`. Answer `y` if that is so. You then see
   `Confirmed:` and their number.

   If it says that the LLM gateway `is not installed here`, ask an agent to run
   `model-bench/setup.sh --with-gateway`, then try again.

7. **Run a pack, whenever you want.** Each run costs money.

   ```bash
   model-bench/run.sh run --pack chat-responder-grounded-answers --hosted-model claude-haiku-5-5
   ```

   You see lines such as `model-bench: 2 of 30 items done` and at the end `stored:` with the name of
   the result. If it stops, it says why, and no result is stored. `model-bench/README.md`, "Hosted
   runs", lists the other packs and says how to read a result.

Only step 7 is repeated, by you or by an agent that you ask to run a pack. Do step 6 again when a run says that a pack `is not confirmed`: it is new
or has changed.

### Choose the model for ccg's questions

`setup` applies ccg's settings: Claude Haiku the first time, afterwards the model you have. To change
the model, in your own terminal:

```bash
llm-gateway/bin/simple-key apply-ccg --model local   # LM Studio: costs nothing, needs no key
llm-gateway/bin/simple-key apply-ccg --model haiku   # Claude Haiku: each question costs money
```

It shows what changes and asks `Use these settings for ccg? [y/N]`. With Haiku, a question that an
agent asks costs money too, and goes to Anthropic as it is typed, without source code. Answer `n` if
you do not expect a line that says one of these:

- a codebase was local-only until now: it was kept from Anthropic before;
- the list of addresses that ccg's broker may use changes.

If ccg's broker (the program that sends its questions) is running, a change of these permissions
restarts it; a change of the model alone does not. You need not start it: an agent may. The line
`ccg's broker:` shows its state, and a line under it says what is to be done, if anything. If it says
that hosted use is paused, an agent can end that; the local model still works.

Run `llm-gateway/bin/simple-key setup` again when ccg says that its settings are not set up, cannot be
used, or changed and are not applied. It does only what is missing and keeps your model; when it
cannot tell which one you had, it says so and proposes Claude Haiku. If something is wrong with ccg's
settings, `setup` still installs the guard, leaves ccg as it is, and says at the end what to do.

### Spending limits

There are two limits, on the cost this mode estimates, not on Anthropic's bill. You set both; there
is no built-in amount.

```bash
llm-gateway/bin/simple-key limit --run <US$> --month <US$>   # set both
llm-gateway/bin/simple-key limit --month <US$>               # change one, keep the other
llm-gateway/bin/simple-key limit                             # show what is set
```

- **`--month`:** all hosted calls of this mode, model-bench's and ccg's together, in the calendar
  month by this machine's clock. `0` stops them all.
- **`--run`:** one model-bench run. For a single run, `--limit-usd <US$>` on a run command of your
  own stands in its place. ccg's questions have no run limit.

A call is refused once what is already counted has reached the limit, so a total can pass it by one
call. A call of unknown cost, such as after a timeout, counts as the most it can have cost. At a
limit a run stops and stores no result; its replies so far are kept (`model-bench/README.md`,
"Hosted runs"). At the month's limit ccg still answers what needs no model. Only you change a limit;
the next month starts at zero.

The counts are in the spending record, `~/.local/state/llmgateway/simple-key.sqlite3`, which the
guard keeps agents from changing, moving or deleting. **If that file
is damaged, all hosted use stops until you move it aside, and the month's count then starts again at
zero.**

### See what it cost

```bash
python3 llm-gateway/bin/spend
```

It shows calls, tokens and estimated US$, in total and for each component. `refused` counts calls
that Anthropic answered with an error, except a few kinds of error that count as `unknown`. `unknown`
counts calls whose cost is not known, for example after a timeout; the real cost may then be higher.
Anthropic's own bill is what counts. Agents may run this command too.

### Replace or remove the key

- **Replace:** `llm-gateway/bin/simple-key key` again, with the new key.
- **Remove:** `llm-gateway/bin/simple-key key --remove`. It asks nothing.

Neither switches the old key off. It works until you revoke it at Anthropic, in the Anthropic
Console under API keys.

**If someone or something may have seen the key, revoke it at Anthropic first.** Then create a new
one and save it.

### When agents stop working, or to check the guard

If the guard breaks, agents in **all** your projects usually lose their file and command tools until
you repair it. That is on purpose. If its file is missing, they report
`can't open file '…/.claude/hooks/hosted_guard.py'`.

It can also stop without a sign: when its file is empty, or when Claude Code's settings contain a
mistake or switch it off. Agents then work on without the guard. So run `check` after you change
those settings and after an update of Claude Code. It does not look at the settings of other projects.

```bash
llm-gateway/bin/simple-key check   # says what is wrong; changes nothing
llm-gateway/bin/simple-key guard   # installs or repairs the guard
```

Run `check` first and do what each `FAULT` line says. Mostly that is `guard`: run it in your own
terminal and answer `y`. If agents still cannot work, [take everything out](#take-everything-out).
They then work again, without the guard and without hosted runs.

### Take everything out

In this order:

```bash
llm-gateway/bin/simple-key key --remove
llm-gateway/bin/simple-key guard --remove
```

The second command refuses while a real key is saved. Then revoke the key at Anthropic.

Some files stay. None of them holds the key you saved: the spending record, the spending limits
(`~/.config/llmgateway/simple/limits.json`), the list of packs you confirmed, ccg's settings, and
copies of Claude Code's settings
(`~/.claude/settings.json.bak-simple-key-…`). A copy holds whatever your settings held at that time.

### The risk

- **A run that an agent starts reads the key in the agent's session.** The model-bench program reads
  it and does not show it. That the agent starts a run only when you asked is a rule agents follow,
  which nothing checks. Your limits stop accidents, not an agent that sets out to edit the spending
  record or the code.
- **The guard stops accidents and ordinary attempts, not an agent that sets out to get around it.**
  Agents run under your account. A script that opens the key file gets through, and so does a change
  to the program that uses the key. If that is not enough for you, the
  [key holder](#when-to-move-to-the-key-holder) is the answer.
- **If the guard breaks, agents can stop working in all your projects** until you repair it or take it
  out. It can also [stop without a sign](#when-agents-stop-working-or-to-check-the-guard).
- **It covers only Claude Code.** Agents in other tools are not stopped.
- **The [spending limits](#spending-limits) work on an estimate.** Only the credit at Anthropic
  bounds what Anthropic charges. That is why the key is a separate one, with little credit and no
  automatic top-up.

### When to move to the key holder

Move when one of these is true:

- other people use the system;
- it handles real data;
- the key has significant credit;
- a codebase must stay local.

The key holder keeps the key in a separate account. It needs an administrator password:
`llm-gateway/deploy/RUNBOOK.md`.

## Parts

| Part | Where | State |
|---|---|---|
| Shared types, failure classes | `src/llmgateway/types.py`, `failures.py` | built |
| Owner-protected configuration | `ownercheck.py`, `config.py` | built |
| Call records, scope policy, run bound | `records.py`, `policy.py` | built |
| Engine (retry, fallback), transport, providers | `engine.py`, `transport.py`, `providers/` | built; a caller process reaches local providers directly and hosted ones through the holder |
| Model loading (on demand, explicit, strict) | `load.py` | built |
| Key holder, ledger, framing, installer | `keyholder.py`, `ledger.py`, `framing.py`, `bin/keyholder.py`, `deploy/install.sh` | built |
| Service and single-file client | `service.py`, `bin/service.py`, `client.py` | built |
| Simple key mode: calls, spending record, owner commands, guard | `simplekey.py`, `spend.py`, `simplekey_cli.py`, `bin/simple-key`, `bin/spend`, `guard/hosted_guard.py` | built |
| Holder-backed transport | `transport.py` (`HolderTransport`) | built |
| ccg egress-broker transport and holder forward | `cpg/ccg/gateway/`, `cpg/ccg/broker/holderclient.py` | built (in `cpg/`) |
| ccg `ModelRun` swap | `cpg/ccg/front/interpret.py` | built (in `cpg/`) |
| Cross-component suites | `cpg/tests/test_gateway_suite_fr*.py` | built |
| Tier-2 run against a real root-owned install | `deploy/install.sh` | parked; needs a human `sudo` |

Not supported: embeddings, a grammar field on `Request`, and tools on an Anthropic provider without
`wire_profile = "haiku-5-5"` (the simple key mode sets it).

## Run

```bash
llm-gateway/setup.sh                  # create llm-gateway/.venv, install `.[dev]`
cd llm-gateway && .venv/bin/pytest    # run the suite with this folder as the working directory
llm-gateway/run.sh -c 'import llmgateway; print(llmgateway.__version__)'
```

Without `setup.sh`, `cd llm-gateway && ../model-bench/.venv/bin/pytest -q -p no:cacheprovider`
works. `pytest -m live` (real LM Studio/Ollama) and `-m deploy` (real root-owned install) are
opt-in. The holder and service run from the root-owned code root `/opt/llmgateway` after a human
runs `deploy/install.sh` with `sudo`, never from this checkout.
