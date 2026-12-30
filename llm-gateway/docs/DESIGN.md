# llm-gateway — simple key mode

> **Status:** active · **Owner:** `coder` · **Tracks:** GAL-F0079 · **Item:** `GAL-F0079`

The live spec of the **simple key mode** only: hosted calls with one saved key, without the
key-holder installation. The rest of the gateway (configuration, providers, fallback, key holder,
service, client) is parked and described by `docs/plans/llm-gateway.md` (repo root), not here.
Set-up steps, messages and repair are in `llm-gateway/README.md`, "Simple key mode".

## 1. Commands

| Command | What it does |
|---|---|
| `bin/simple-key setup` | installs the guard, saves a made-up test key when no key is saved, applies ccg's settings; asks once |
| `bin/simple-key key` | saves or replaces the real key, typed hidden; refuses while `check` finds a fault |
| `bin/simple-key key --remove` | deletes the saved key, without a question |
| `bin/simple-key guard [--remove]` | installs or repairs the guard, or takes it out; removal is refused while a real key is saved |
| `bin/simple-key apply-ccg --model haiku\|local` | chooses the model of ccg's questions and applies its settings |
| `bin/simple-key limit [--run US$] [--month US$]` | sets the spending limits; with no amount, shows them |
| `bin/simple-key check` | says what is wrong with the guard; changes nothing; exit `1` on a fault |
| `bin/spend` | calls, tokens, estimated US$, refused and unknown calls, per component and in total; changes nothing |

**Who may run them.** `check`, `--help` and `spend` are open to anyone. Every other `simple-key`
command is the owner's: it needs a terminal and refuses an agent's session, and the guard refuses it
to agents. model-bench's `confirm-content` is the owner's in the same way; `--limit-usd` is refused
to an agent's session and by the guard. A
hosted model-bench run may be started by an agent; that the owner asked for it is a rule agents
follow, which nothing checks.

## 2. Files

All under the owner's home, taken from the password database, not from `HOME`.

| File | Holds |
|---|---|
| `~/.config/llmgateway/simple/simple-mode.key` | the key |
| `~/.config/llmgateway/simple/limits.json` | the two limits |
| `~/.config/llmgateway/simple/confirmed.json` | the content the owner confirmed for sending |
| `~/.config/llmgateway/simple/ccg-system.yaml`, `gateway.toml` | ccg's applied settings |
| `~/.local/state/llmgateway/simple-key.sqlite3` | the spending record |
| `~/.claude/hooks/hosted_guard.py`, entries in `~/.claude/settings.json` | the guard |

A change to a tracked copy of ccg's settings counts only after `setup` or `apply-ccg`.

## 3. What a hosted call is

- **One model and address:** `claude-haiku-5-5` at `https://api.anthropic.com`, both fixed in the
  program code. Any other model is refused before anything is sent. A reply that reports another
  model is not used.
- **The key** is read for every call, so a replaced or removed one counts at once. It is used only
  from an own regular file that is no link, is closed to other accounts, is outside any git work
  tree and holds one key. The test key is never sent to Anthropic. The key is removed from replies
  and error messages.
- **The record.** A row is written before the call is sent, and completed from the reply: component,
  run id, model, settings, tokens, estimated cost, price date, HTTP status, stop reason. It holds no
  prompt or reply text. A call that cannot be recorded is not sent, so a damaged record stops all
  hosted use until the owner moves it aside, and the month's count then starts at zero.
- **Cost** is an estimate at prices fixed in the program code.
- Nothing falls back to another model.

## 4. Spending limits

Two amounts, set by the owner; the code has no default. **While either is unset or the file cannot
be read, every hosted call is refused**, with a message that names the command that sets them.

- **Month:** all calls of the mode in the calendar month of the machine's local time.
- **Run:** one model-bench run. `--limit-usd` replaces it for one run. ccg has no run limit.

A call is refused, unsent, once what is counted has reached a limit, so a total can pass it by one
call. A call counts its estimated cost. One that the provider refused with an error status counts
nothing, except `408`, `504` and `524`. Any other call of unknown cost, one in flight included,
counts the most it can have cost.

## 5. The guard

A Claude Code hook on tool calls, in every project of the owner's account, with deny rules for the
key folder and the settings. It is one file, installed from the last commit, and needs no
administrator password. It refuses an agent:

- naming or reading the key folder, or going recursively through a parent of it;
- changing the user-level Claude Code settings or the guard, or writing a setting that turns hooks
  off into a Claude Code settings file;
- starting Claude Code without the guard;
- changing the spending record;
- the owner's commands of §1, and starting ccg's broker with the saved key other than through
  `cpg/infra/ccg-broker.sh`.

A shell command it cannot parse, or cannot judge within its limits of time and size, is refused only
when its text names the key folder; any other failure to judge a call refuses it. It stops accidents and ordinary attempts, not an agent that sets out to get
around it: a script that opens the key file gets through. Agents in other tools are not covered. It
can stop working without a sign (an empty guard file, or settings that Claude Code rejects or that
switch hooks off), which `check` reports for this project.

## 6. What consumers get

- **model-bench** (`model-bench/docs/DESIGN.md` §3.10): calls through `llmgateway.simplekey` with
  tool calls, no sampling parameter and thinking off; up to three retries of a rate limit, outage,
  timeout or lost connection; the month and run limits; content confirmation per component, id and
  hash. It reads the key in its own process, in an agent's session too.
- **ccg's broker** (`cpg/README.md`, "Plain-language questions" and "Egress broker"): its own copy
  of the key, price, record and month-limit rules, over the same files. It sends only ccg's question
  and summary requests. Only the broker reads ccg's key; the owner or an agent starts it.
