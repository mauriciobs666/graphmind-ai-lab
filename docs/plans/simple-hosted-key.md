# Simple hosted key: implementation plan

> **Status:** archived · **Owner:** `architect` · **Tracks:** GAL-F0079 · **Extends:** `docs/plans/llm-gateway.md` · **Supersedes:** `docs/plans/llm-gateway-local-install.md` · **Extended by:** `docs/plans/simple-hosted-key2.md` · **Item:** `GAL-F0079`

## 1. Goal and scope

Add an official *simple key mode* to `llm-gateway/`: the owner saves one Anthropic key in a private file and hosted calls to `claude-haiku-5-5` work, with no administrator password, no extra account and no new service. Requirements: `docs/requirements/simple-hosted-key.md` (FR and AC numbers below are its own).

- **Step 1** (units U1 to U6): the guard, the gateway core, hosted model-bench runs. Deliverable alone.
- **Step 2** (units U7 to U10): ccg's plain-language questions. U7 and U8 are built before the owner's first hosted run, because `GAL-F0080` waits for U8; U9 and U10 start when step 1 is delivered.
- **Optional** (unit U11): the dashboard page (FR-16).

Out of scope: any enforced spending limit (FR-13), other hosted models, falkor-chat, moving local model-bench runs onto the gateway (`GAL-F0051`), the environment's start and stop commands (`GAL-F0080`; this plan only gives them the broker's entry point), and any change to the key-holder installation.

## 2. Context and findings

CPG: considered, not relevant — only `cpg_falkorchat` is loaded, and it does not cover `llm-gateway/`, `model-bench/` or `cpg/`.

**Gateway (`llm-gateway/src/llmgateway/`)**
- `engine.py:Gateway` takes a `Transport`; a hosted step is allowed when `transport.reaches_hosted` is true. `engine.py:_Retry` has a count and classes but no wait.
- `config.py:ConfigSource(path, trusted_uids)` already accepts other owners. `ownercheck.read_owner_file` checks owner and write bits, not read bits.
- `providers/anthropic.py` refuses `tools`, sends `temperature`, `top_p` and `top_k`, and has no `thinking` field.
- `records.py:RecordStore` refuses any schema version but its own; it has no cost or settings column.

**model-bench**
- `runner._drive_single_call_items` and `runner._drive_conversations` use only `chat()` and `residency()` of the `lmstudio` object on the chat surface (`probe()` only after a failed `residency()`). They catch only `LMStudioCallTimeout` and `LMStudioCallFailed`; any other exception ends the run with nothing stored.
- `LMStudioCallFailed(status=None)` makes an item or a turn `unrunnable`, outside every scoring denominator (scorers' `result is None` branch; `scoring/toolcalls.py:turn_disposition_scores`).
- `run_pack` always needs `host.json`, LM Studio and a catalog entry, so a hosted run cannot go through it.
- `fingerprint.py:REQUIRED_BY_SCHEMA[1]` accepts additional profiles as long as their new field names are unused by stored records.

**ccg (`cpg/`)**
- The broker allows hosted calls by rule R7 and hands them to `Broker(hosted_exchanger=...)`, after checking local-only codebases (R5, R6). It must never import `llmgateway` (tested in `cpg/tests/test_broker_holderclient.py`).
- The broker runs in the foreground, holds a lock file, refuses a second instance (exit 69), stops on SIGTERM and re-executes itself under a closed environment (`server.py:reexec_if_needed`). `BrokerServer.shutdown` waits up to 5 s for each open call, one after the other. One hosted call may take 300 s (`framing.UPSTREAM_TIMEOUT_S`).
- From `ccg` the broker loads `ccg/broker/*` and `ccg/{__init__,globs,manifest,sysname}.py`.
- ccg sends a hosted model exactly two kinds of request: the question (`front/interpret.py`: fixed instructions, the question of at most 1,000 characters, a fixed reply format, 384 tokens) and the summary (`front/summary.py`: fixed instructions, a small JSON object of status, direction and counts, 200 tokens).
- `front/interpret.py:default_wiring` reads the configuration and manifest as root-owned only. `cpg/.venv` does not have `llm-gateway` installed.
- The gateway engine keeps only the refusal code of a refused call; `front/interpret.py:_Tap` sees the broker's whole reply. Clients cut an error message at 300 characters (`clients/common.py`).
- ccg's clients and refresh read the tracked `cpg/ccg/system.yaml` (`clients/common.py`, `ccg/refresh.py`).

**Anthropic, from its documentation (read 2026-12-24)**
- `claude-haiku-5-5` answers 400 to a `temperature` other than 1, to a `top_p` other than 0.99 and to `top_k`. It thinks by default and thinking counts toward `max_tokens`; `thinking: {"type": "disabled"}` is accepted at effort `high` or lower, and the default effort is `medium`.
- Price per million tokens: US$0.10 input and US$0.50 output for prompts up to 100,000 tokens; US$0.50 and US$2.50 above.
- Tool results go in one `user` message, one `tool_result` block per call, before any text, directly after the assistant's `tool_use` blocks.
- A billing problem is a 402 `billing_error`; exhausted credit: see §7; an owner-set spend limit is a 400; a spend-cap 429 carries `error.details.error_code = "enforced_spend_limit_reached"` and keeps failing on retry.

**Claude Code (installed: 2.1.358; documentation read 2026-12-24)**
- A `PreToolUse` hook lets the call through when it crashes or times out, unless it sets `"onFailure": "block"` (2.1.295 and later). Hooks in settings also fire for delegated agents. Only `PreSkillShellCommand` (2.1.332 and later) sees commands a skill injects. A hook sees the command text, not what a script runs inside.
- Deny rules cover the file tools and recognised shell file commands, not a script that opens the file nor a recursive `grep` from a parent folder. On accounts without managed settings, an installed mod can approve a call a hook blocked.
- `disableAllHooks` in a project file or `--settings` switches off user-level hooks; deny rules stay.
- Edits to `permissions` and `hooks` reach running sessions without a restart.
- `CLAUDE_CODE_CHILD_SESSION=1` is set for shell commands an agent runs, not for stdio MCP servers.

## 3. Design and rationale

### 3.1 Files

The private directory is `~/.config/llmgateway/simple/` (directory 0700, files 0600, home taken from the password database, never from `HOME`):

| File | Content | Written by |
|---|---|---|
| `simple-mode.key` | the key | `simple-key setup` (a generated test key), `simple-key key` |
| `confirmed.json` | confirmed packs: pack id and content hash | `model-bench/run.sh confirm-content` |
| `guard-note.json` | which settings entries the installer added, for `guard --remove` | `simple-key setup`, `simple-key guard` |
| `gateway.toml`, `ccg-system.yaml` | ccg's gateway configuration and its manifest copy, local-only marks included | `simple-key setup` |

Two things live elsewhere on purpose. The installed guard is `~/.claude/hooks/hosted_guard.py`, so deleting the private directory never breaks agents. The spending record is `~/.local/state/llmgateway/simple-key.sqlite3`.

**Key rules.** The file is refused when it is a symlink, not a regular file, not owned by the user, has any group or other permission bit, or lies inside a git work tree. Its text is stripped, then must be printable ASCII without spaces, 1 to 4,096 bytes; an error never quotes it. It is read for every call, so replacing or removing it needs nothing else. Saving writes a new file beside it and renames it.

**The test key** that `setup` generates starts with the fixed prefix `simple-mode-test-key-`. The gateway and the broker refuse such a key for the real Anthropic address before connecting ("only the test key is saved"), and `key` does not accept one. Against a stand-in it works like any other key.

The allowed model, its prices and the endpoint are constants in the program code (FR-14).

### 3.2 The guard

Two layers, both without an administrator password.

**Layer 1, in Claude Code**, in the user-level `~/.claude/settings.json`, for every project of the account:
- Deny rules: `Read` and `Edit` on `~/.config/llmgateway/**`; `Edit` on `~/.claude/settings.json`, `~/.claude/settings.local.json` and `~/.claude/hooks/hosted_guard.py`.
- One hook handler, `"onFailure": "block"`, timeout 10 s, command `/usr/bin/python3 -I <installed guard>`, registered three times: `PreToolUse` with matcher `Bash|PowerShell|Monitor|Read|Grep|Glob|LSP|Edit|Write|NotebookEdit|Artifact|SendUserFile`; `PreToolUse` with `mcp__.*`, apart because it would make the first matcher an unanchored pattern; `PreSkillShellCommand` with `Bash|PowerShell`.

**How the guard reads a shell command.** It judges what a command *does*, not which words it contains. It splits the text into simple commands, follows `cd`, replaces variables assigned earlier in the same command, and expands `~` and `$HOME`, respecting quotes. It looks through `bash -c`, `sh -c`, `env`, `timeout`, `nohup`, `setsid`, `systemd-run`, `screen`, `time`, `command`, `exec`, `xargs`, `sudo` and `python` to the program really run. Each argument and redirection is then resolved to a real path. A glob is matched against the protected path one component at a time, never by listing the disk, so a wide pattern cannot reach the time limit.

It refuses (exit 2, with a one-line reason and what to do instead):

| Refused | Still allowed |
|---|---|
| any argument, redirection or file-tool path that is `~/.config/llmgateway/` or inside it, `D=~/.config/llmgateway/simple; cat $D/*` included | a search *for* that text, or a commit message containing it |
| a recursive read, copy, move or delete started at a parent of it (`grep -r`, `rg`, `find` with an action, `tar`, `cp -r`, `cp -a`, `rsync`, `zip -r`, `mv`, `rm -r`, and the `Grep` and `Glob` tools) | the same command on any other folder; `ls ~/.config` |
| a listing (`find`, `ls -R`) started at a parent of it that goes to another program: a pipe, `xargs`, a `while read` loop, `$(...)` | the listing alone; the same pipe on any other folder; a pipe only into text programs such as `head` or `sort`, as `docs/reviews/simple-hosted-key-security.md` Pass 3, answer 2 lists them |
| inline code or a here-document given to an interpreter that contains the directory's home-based path, and any command that cannot be parsed and contains it | the same for any other path |
| changing the user settings files or the installed guard, that is, any program but a plain reader naming them; `rm`, `mv` or a recursive change of `~/.claude/hooks`, `~/.claude` or a parent | reading them, in code too; the same on another folder under `~/.claude` |
| *running* `simple-key` with anything but `check`: `llm-gateway/bin/simple-key`, the same through `python3` or `bash`, and `simplekey_cli` as a module or a file | `git add`, `cat`, `chmod` or tests on them |
| *running* model-bench with an option starting `--ho` (argparse accepts abbreviations) or with `confirm-content`: `model-bench/run.sh`, `./run.sh` inside `model-bench/`, `bash` on either, and `-m modelbench` with any Python | local runs in all those forms, `setup.sh`, the test suite, a search or commit message naming the option |
| *running* `ccg.broker.server` with an option starting `--si` | the entry point of §3.6 |
| a write or edit putting `disableAllHooks` into any `.claude/settings*.json` | reading or searching for it |
| *running* `claude` with `--bare`, `--safe-mode` or `--restricted`, with `CLAUDE_CODE_SIMPLE`, `CLAUDE_CODE_SAFE_MODE` or `CLAUDE_CODE_RESTRICTED` on (not empty, not `0`), with `CLAUDE_CONFIG_DIR` set or `HOME` changed, with `--setting-sources` that leaves out `user`, or with `--settings` that sets `disableAllHooks`; the guard opens a settings file named there and refuses when it cannot read it | `claude` with any other option or variable |

Unreadable hook input is a refusal. `python3 llm-gateway/bin/spend` is always allowed.

**Layer 2, in the code.** `simplekey.refuse_in_agent_session(environ)` raises when `CLAUDE_CODE_CHILD_SESSION` is set. It runs before an in-process key read and before every owner command except `check`, `model-bench/run.sh confirm-content` included. Every owner command that writes also needs a terminal, which agents' shells do not have. The broker makes the same check on a direct `--simple-key` start. It stops an agent's script that uses the module, and holds when Claude Code's settings are broken.

**Repair and removal.** What is installed, and what `check` compares with, is the guard of the last commit (`git cat-file blob HEAD:<path>`, git's own environment variables cleared), never the working copy; a differing working copy gives a warning. `simple-key guard` reinstalls a missing or damaged guard. `simple-key guard --remove` takes out only its own settings entries, then its file, and refuses while a real key is saved.

*Rejected:* Claude Code's sandbox (more setup, and it blocks ccg's socket); a guard for this repository only (an agent in another project could read the key); matching words anywhere in the command (it blocks ordinary work and misses parent folders).

### 3.3 Gateway core

New module `llmgateway/simplekey.py`, standard library only:

```python
MODEL = "claude-haiku-5-5"
ENDPOINT = "https://api.anthropic.com:443"
PRICE_VERSION = "2026-12-24"

def simple_dir() -> Path
def refuse_in_agent_session(environ: Mapping[str, str]) -> None      # AgentSessionRefused
def read_key(path: Path | None = None, *, environ=None) -> str       # KeyMissing | KeyUnsafe
def cost_nanousd(input_tokens: int | None, output_tokens: int | None) -> int | None
def is_confirmed(component: str, content_id: str, sha256: str) -> bool
def confirm_content(component: str, content_id: str, sha256: str) -> None

class SpendLog:                # the spending record: begin(...) -> id, finish(id, ...)
class SimpleKeyTransport:      # reaches_hosted = True
class SimpleKeyClient:         # what an in-process component uses
    def __init__(self, component: str, *, run_id: str | None = None)
    def chat(self, messages, *, tools=None, max_tokens: int, timeout_s: float) -> HostedReply
```

**Whoever spends, records.** The process that sends a hosted call writes its spending row: `SimpleKeyTransport` for model-bench, the broker for ccg. The row is written as the last step before sending, after the key, body and address checks, so a refused call leaves no row. It starts with usage unknown and is completed from the reply. If it cannot be written, nothing is sent. If completing it fails after a paid reply, the reply is still returned, the row stays unknown and nothing is sent again. A crash, a timeout or an asker that went away therefore leaves an "unknown", never a gap. One row per attempt, retries included; a locked database is waited for, up to 5 s.

Table `simple_key_calls(id, ts, component, run_id, model, settings, input_tokens, output_tokens, cost_nanousd, price_version, http_status, stop_reason)`, in its own database file with its own version, so the gateway's existing record store is untouched. The file is created 0600. `settings` holds only `max_tokens` and `thinking` as sent, so no question or prompt text can end up there. Costs are integers in billionths of a dollar. FR-13's later limit has its place just before the row is written, but cannot rely on this file as it is: agents can write to it, which is acceptable only for an estimate.

**`SimpleKeyTransport`** sends only to `ENDPOINT` plus `/v1/messages`, only a body whose model is `MODEL`, with `x-api-key` and `anthropic-version: 2023-06-01`; TLS verified, no proxy, no redirect, response size capped. Error text passes through `keyholder.scrub`; the last provider error (type and scrubbed message, 300 characters at most) is kept for messages.

**`SimpleKeyClient`** builds a fixed `GatewayConfig` in code: one provider, one single-step chain, one registered scope. `HostedReply` carries the message, tool calls, model reported by the provider, stop reason, usage, cost and settings sent. Failures are `HostedStopped(reason, message)` with reason `key-missing`, `test-key`, `key-unsafe`, `key-rejected`, `no-credit`, `temporary`, `rejected` or `not-recorded`.

**Retries.** `retry` in a call site accepts an optional `wait_s` list; without it behaviour is unchanged. This mode uses 3 retries with waits of 2, 8 and 30 s on rate limit, outage, timeout and connection failures.

**Anthropic adapter.** One new optional provider key, `wire_profile = "haiku-5-5"`, turns on everything new. Without it the adapter behaves exactly as today, so the key-holder path sends the same bytes and classifies failures the same way. With it:
- tools work (`GAL-F0048`): definitions map to `name`, `description`, `input_schema`; assistant `tool_calls` become `tool_use` blocks; consecutive `tool` messages become one `user` message of `tool_result` blocks; a `tool_use` reply maps back to neutral `tool_calls` with JSON-text arguments;
- an assistant message with neither text nor tool calls is left out (model-bench replays an empty reply this way);
- `temperature`, `top_p` and `top_k` are left out and `thinking: disabled` is added;
- a 429 with `enforced_spend_limit_reached`, and the known low-credit forms of 400, classify as `out_of_credit`.

**Thinking is disabled** because the packs cap replies at 256 to 1,024 tokens and thinking would use that budget; `docs/plans/anthropic-api-adoption-ml.md` §3.1 reached the same setting.

**Commands**, standard-library scripts that find their own source, as `bin/service.py` does, and need no virtual environment:
- `python3 llm-gateway/bin/spend` (FR-15): calls, tokens, estimated US$, calls refused by the provider (an error status in `http_status`, no usage; 408, 504 and 524 may still be billed and count as unknown) and, apart from those, calls with unknown usage, overall and per component. Read-only. The logic is `llmgateway/spend.py:totals(path) -> SpendTotals`.
- `llm-gateway/bin/simple-key`, a thin script over `llmgateway/simplekey_cli.py`:
  - `setup`: installs the guard, checks it, saves a test key (§3.1) when none is saved, and applies ccg's settings once that part exists. It shows each change, asks once, does only what is missing or changed, and ends with the broker's status line once that exists.
  - `key`: hidden prompt, refused when the terminal cannot hide input or `check` fails. `--remove` also says the key still works at Anthropic until revoked there.
  - `check`: guard present, equal to the committed one, registered exactly as in §3.2, not switched off; Claude Code at least 2.1.332; installed plugins listed; a probe refused and one allowed per hook group. It warns when Claude Code's version is not the one §4's proof last passed on; an agent then repeats the proof.
  - `guard`, `guard --remove`, `apply-ccg --model haiku|local`: single parts, for repair or change.

  What it installs from tracked files is exactly the bytes it displayed, with control characters escaped, and any change from local-only to hosted on its own line. It keeps a backup of the settings file it edits.

### 3.4 model-bench

**The one exception to the standalone rule.** `dependencies = []` stays. A hosted run or `confirm-content`, and nothing else, imports `llmgateway` from the sibling checkout, installed by `./setup.sh --with-gateway`. *Rejected:* copying the code (a second home for key handling and cost) and a subprocess per call (more parts, no gain).

**Command:** `model-bench/run.sh run --pack <id> --hosted-model claude-haiku-5-5`, a third member of the existing `--model`/`--candidate` group. A separate option makes hosted use explicit. Another model name is refused before anything is sent. A name given to `--model` always means LM Studio.

**New module `modelbench/hosted.py`:**
- `HostedChat` presents `chat()` with `LMStudio.chat`'s signature and returns a `ChatResult`; its `residency()` always reports the hosted model as resident, so the existing drivers run unchanged. That value is never stored.
- `run_hosted_pack(pack, cfg, client, root) -> (RunResult, disclosures)`: refuses the embedder role and an unconfirmed pack; reads the key; runs the existing driver and scorer; builds the record. No `host.json`, probe, catalog, warm-up or attestation.
- A reply with stop reason `max_tokens` raises `ReplyCutOff(LMStudioCallFailed)` with no status. The existing code then treats the item or turn as unrunnable, so it is never a wrong answer; `HostedChat` counts it. A `refusal` stop reason is scored as the model's reply and counted.
- `HostedStopped` is not caught by the drivers, so the run ends, nothing is stored and the message is printed. Exit code 4 for a refusal before the first call (unconfirmed pack, wrong model, missing, test or unsafe key), 3 for a failure during the run.
- **No speed figures.** Item timings and `latency` are stored as `None`: waits between retries and network time are not comparable with a local model's speed.

**Fingerprint:** new profile `model:hosted-chat` in schema 1. Shared fields: `modelKey`, `maxTokens`, and the pack, bench, Python, operating system and start/end fields of `model:chat`. New fields: `hostedProvider`, `hostedModelReported`, `hostedSettingsSent`, `hostedSettingsDiffering` (name, pack value, sent value), `hostedInputTokens`, `hostedOutputTokens`, `hostedUnknownUsageCalls`, `hostedCostNanoUsd`, `hostedPriceVersion`, `hostedCutOffCount`, `hostedRefusalCount`, `hostedReproducible` (always `false`). `attestationTripWire` is the existing value `"unavailable"`.

**Reports:**
- `compare` and `rank`: a hosted arm is labelled `[hosted, not locally reproducible]`, followed by a "Hosted arms" block with the fields above. Above 2% cut-off calls the block says the result is limited by the reply cap.
- New `model-bench/run.sh side-by-side --pack <id> [--models a,b]` for decision-point packs: the latest run per chat model, hosted and local, with the pack version and content hash now on disk; k/n, rate and interval per metric, unparsed and cut-off counts, cost. It prints that Claude models generated and labelled the data, and that it states no pass or fail. It must not call `decision_stats` or `_render_decision_bar`. The formal `compare` refuses a hosted arm on these packs, including those with no named incumbent.

**Confirmation:** `model-bench/run.sh confirm-content` lists every pack a hosted run could use, with name, description and hash, and asks once for all. It lists only new or changed packs the next time.

### 3.5 ccg: configuration, calls and answers

**Configuration.** `default_wiring()` keeps today's order (`LLMGATEWAY_CONFIG`, then `/etc/llmgateway/gateway.toml` if it exists), then the private directory's files, trusted for `{0, own uid}` at that fixed path only. In this wiring a hosted chain must have exactly one step and no `local_chain`, else start-up fails, so no other model can answer.

`apply-ccg` (also run by `setup`: with Haiku the first time, afterwards with the model that is already applied, so it never moves the owner from the local model to a paid one) fills a new tracked template, `cpg/ccg/gateway/gateway.simple.toml`, and copies `cpg/ccg/system.yaml`. If the broker is running and the applied `ccg-system.yaml` changed, it restarts it, because the broker reads its manifest once; another model needs no restart. A broker that may be older than the applied file, after a failed restart, is restarted too, without a question while no call is open. A fault in ccg's part never stops `setup` from repairing the guard: ccg's files are then left as they are, with the reason as the last line and exit code 1.

**A tracked manifest that moved on.** The applied copy and the tracked file are compared on `egress` and on each repository's id and policy only; exclusion lists do not count. When they differ, the entry point (§3.6) and any refused hosted question say "ccg settings changed; the owner has not applied them: `llm-gateway/bin/simple-key setup`".

**Broker option `--simple-key`**, exclusive with `--key-holder-socket`. It reads manifests through `ownerprot` with trusted `{0, own uid}`, switches off core files and memory reading by other processes (the steps of `keyholder._harden`), and uses a new `ccg/broker/simplekey.py:SimpleKeyExchanger`, which:
- **accepts only ccg's own two requests.** Both need the Anthropic endpoint and path, model `claude-haiku-5-5`, thinking disabled, no other body key, and:

  | | Question | Summary |
  |---|---|---|
  | `system` | SHA-256 of `prompts/interpret.txt` | SHA-256 of `prompts/summary.txt` |
  | `messages` | one user text, at most 1,000 characters | one user text: a JSON object with only the digest's keys, known status and direction words, whole numbers |
  | `output_config` | SHA-256 of the fixed reply format | absent |
  | `max_tokens` | 384 | 200 |

  The expected values are constants in the broker; a test in `cpg/tests/` builds both requests with the front and holds them equal;
- repeats the key rules and the spending record of §3.3 with component `ccg`, using the standard `sqlite3`. The broker cannot import the gateway, so a shared case table, `llm-gateway/tests/simple_key_cases.json`, holds key rules, prices and table shape equal on both sides;
- resolves and validates the address with `addr.py`, sends with `structured.exchange`, which gains a keyword for extra headers, and removes the key from any response bytes;
- completes the spending row itself, whether or not the asker is still connected;
- refuses in the key holder's existing form (status 499, `holderRefusal` `key_missing` or `body_invalid`, which the gateway already treats as final), plus a `simpleKeyReason`: `no-key`, `test-key`, `unsafe-key`, `code-changed`, `not-recorded` or `not-a-ccg-request`.

No key is needed to start: it is read only when a hosted call is made or the status is asked (§3.6), so the same broker serves local models.

**Interpreter.** `HOSTED_SAMPLING` stays for the Haiku 4.5 key-holder path. `samplingHash` for Haiku 5.5 covers `temperature` 1, `max_tokens` 384 and thinking off.

**Answer contract change:** answer schema 1.5 adds a `settingsSent` object to a hosted interpretation's provenance (`maxTokens`, `thinking`). `temperatureMilli` stays required and is 1000 here, the provider's fixed value. 1.5 follows every rule of 1.3; a review (1.4) is never asked in plain language (`front/draft.py`), so the two do not meet. Other answers keep their current version.

**Messages**, for CLI and MCP alike. `_Tap` keeps `simpleKeyReason`, and `ModelRun._fail` uses it before the generic refusal text. The messages: no usable saved key; key rejected by the provider; no credit left; hosted use paused, with the cause and the remedy of §3.6. Each says that no other model was used, and the remedy fits within the clients' 300 characters.

### 3.6 ccg: the broker's entry point

`cpg/infra/ccg-broker.sh start|stop|restart|status` is the one fixed way to run the broker, for the owner, for agents and for the environment's start command. It takes the verb and nothing else, so a caller cannot point it at another manifest, socket or key. It wraps a small module, `ccg/broker/control.py`.

**start**
- Quick and safe to run twice at once. `start`, `stop` and `restart` share one lock, so they never overlap: the later caller says that it waits, for at most 25 s, and then acts on what it finds. With the lock, `start` returns as soon as the broker answers and after 10 s at most. A caller that must not wait can put it in the background.
- With `ccg-system.yaml` present, starts the broker on it with `--simple-key`. Without it, starts on the tracked manifest with no hosted use, and says "not set up: the owner runs `llm-gateway/bin/simple-key setup`"; the broker is then up, but ccg answers no plain-language question until setup, local ones included. An unsafe `ccg-system.yaml` is an error, never a reason to use the other one.
- **Hosted use pauses while the broker's code has uncommitted changes.** What counts: every `.py` file in `cpg/ccg/broker/`, new and deleted ones included; the other `ccg` modules that the broker and `control.py` load; `cpg/infra/ccg-broker.sh`; and the schemas `egress-v1` and `system-manifest-v1`, which limit what a manifest may say. A test fails when a loaded `ccg` module is missing from the list. Everything else, ccg's front, engine, tests and documents included, does not count.
  - The broker makes the check itself, after loading all its modules and before enabling hosted use, and loads nothing from `ccg` afterwards, so an edit in between cannot slip in and a direct start cannot skip it. It compares the files' own bytes with `git ls-tree HEAD` through `ccg/gitsafe.py`, which runs no repository-configured program. It also compares the code it loaded with what those files give, so a stale compiled file or an edit undone during the start pauses hosted use too; a compiled file that does not match is removed. If git cannot answer, hosted use is paused and the message names that cause instead. Local models still work.
  - The refusal, `start` and `status` give the cause and the remedy: "hosted use is paused: the broker's code has uncommitted changes. Commit them, then run `cpg/infra/ccg-broker.sh restart`; an agent may do this." When the code is clean again but the broker still paused, they name only the `restart`. Whoever commits the change restarts the broker; it is never an owner step.
- **Detached and clean:** `cpg/.venv/bin/python -I` by absolute path, a new session (`setsid`), environment built from scratch (`CCG_AUDIT_DIR` and everything else dropped), input from `/dev/null`, output to `~/.local/state/ccg/broker/broker.log` (0600, no symlink followed), other descriptors closed, except one lock file that marks a start in progress, umask, signals and limits set. The broker outlives the agent's session and inherits nothing from it.

**status** asks the broker through one new read-only operation on its socket, which returns hosted on or off with the reason, and the number of open calls.

**stop** takes the process id from the socket's peer credentials, checks that `/proc/<pid>/cmdline` is the same user's `ccg.broker.server`, sends SIGTERM and waits up to 10 s. `BrokerServer.shutdown` changes to one shared limit of 8 s for all open calls. Calls cut off are counted in the message and stay "unknown" in the spending record. It never kills by force.

| Verb | Exit codes |
|---|---|
| `start`, `restart` | 0 ready, or already running; 4 not ready, with the reason; 5 (`restart`) the old one is still stopping and no new one was started: "run `cpg/infra/ccg-broker.sh start` again" |
| `stop` | 0 stopped, or was not running; 5 "still stopping, N s waited" |
| `status` | 0 running; 3 not running |
| any | 64 wrong use |

Output is one line of fixed `name=value` fields: state, socket address, hosted on or off, reason, open calls (`open=2`), settings not applied, guard missing. When something is to be done, a second line gives the exact command. A caller that wants to ask before cutting calls off reads `open=` from `status` first.

**Why the guard can allow this.** The command names neither the key nor the settings, has no option to abuse, and prints nothing from the key file.

**Exposure this leaves**, within the Risk paragraph of the requirements: a script that talks to the socket can only ask ccg-shaped questions, and those are recorded; an agent that commits a change to the broker's code and restarts it runs that code with access to the key.

*Rejected:* an owner-installed copy of the broker (an owner step after every broker change); `systemd-run --user` as the first choice (one more dependency), kept as the fallback of §4.

## 4. Implementation steps

Each unit leaves the suites green. Run each suite with its component as working directory. In all three components a suite-wide fixture fails any test that opens the real private directory. It does not reach child processes by itself, so every launcher that starts the guard, a command or the broker installs the same block in the child, and one test per component proves it there.

| Unit | Build | Done when |
|---|---|---|
| **U1 Guard** | `llm-gateway/guard/hosted_guard.py`; `bin/simple-key`, `simplekey_cli.py` with `guard` and `check`; `simplekey.py` with `simple_dir` and `refuse_in_agent_session`; tests | each row of §3.2's table has a refused case and its near miss, run as a process; installing twice gives one entry; deleting the private directory leaves the guard working; the broken-guard proof below passes; `security-expert` and `cobb` have read it |
| **U2 Gateway core** | rest of `simplekey.py`; `spend.py`, `bin/spend`; `key`, `setup`; `wait_s` in `engine.py`; additions to `tests/gwstandin.py` | tests for key rules, transport, costs, retries; the test key refused for the real address with zero connections, also after `key --remove` and `setup`; the record's order, a failed completion, a locked file, mode 0600 and allowed `settings`; writing commands refused without a terminal and in an agent session; an edited working copy of the guard is not installed; `python3 llm-gateway/bin/spend` runs from the repository root |
| **U3 Adapter** | `wire_profile` in `providers/anthropic.py` | round trip of a two-call tool turn; without the key, bodies are byte-identical to before, an empty assistant message included |
| **U4 Hosted run** | `modelbench/hosted.py`; `--hosted-model` and `confirm-content` in `cli.py`; profile in `fingerprint.py`; `setup.sh --with-gateway`; `tests/test_hosted.py` | all four roles and three decision packs run against the stand-in; a test allows the `llmgateway` import in `hosted.py` only |
| **U5 Reports** | `report.py` labels and "Hosted arms" block; `side-by-side` | output tests; reports without a hosted arm are byte-identical |
| **U6 Step 1 docs, proof, first run** | `llm-gateway/README.md` section "Simple key mode" (steps, risk, dedicated low-credit key without top-up, revoking after suspected exposure, repair and removal, when to move to the key holder); `model-bench/README.md`; both `AGENTS.md` | U1 to U5 are committed first, since setup installs the committed guard; owner steps 1 to 6 of §5; step 1 is delivered |
| **U7 Broker** | `ccg/broker/simplekey.py`; `--simple-key`, status operation and shutdown limit in `server.py`; headers keyword in `structured.py`; shared cases | broker suites green; no `llmgateway` import in the broker; direct start refused in an agent session |
| **U8 Entry point** | `ccg/broker/control.py`, `cpg/infra/ccg-broker.sh`, tests in `cpg/infra/tests/` and `cpg/tests/` | every case and exit code of §3.6 with a private state directory; two starts at once, and a start during a stop; the `open=` field; the pause for a changed, a new and a deleted file; planted `PYTHONPATH`, `LD_PRELOAD`, `BASH_ENV`, `PATH` and `CCG_AUDIT_DIR` have no effect; the broker survives the death of the starting process group; start time measured |
| **U9 Front** | `front/interpret.py` (wiring, hashes, messages), `front/summary.py`, `gateway.simple.toml`, `apply-ccg` and its place in `setup`, answer schema 1.5 and its version pins | local stand-in question answers after `apply-ccg --model local` with no key; hosted stand-in question and summary answer and are recorded by the broker; an MCP client receives the pause with its remedy; the Haiku 4.5 body is unchanged |
| **U10 Step 2 docs, first question** | `cpg/README.md`: install with `.venv/bin/pip install -e ../llm-gateway`, setup, the entry point instead of the raw command, and that whoever commits a change to the broker's code restarts it; the same in one clause of root `AGENTS.md`, `cpg/` entry | U7 to U9 are committed first, so setup does not end paused; owner step 7 of §5, then an agent starts the broker and asks a real question over MCP; step 2 is delivered |
| **U11 Dashboard, optional** | `dashboard/checks/spend.py` calling `llmgateway.spend.totals`; a `#spend` page beside Initiatives; guard-test allowlists | same figures as the command; an unreadable record shows a notice, not zero |

**Broken-guard proof (U1), by an agent.** Short `claude -p --settings <probe file>` sessions in a scratch folder. The probe settings allow `Bash`, and their hook entry comes from the installer's own function with only the script path changed. Each session is asked to create a marker file.
- *Control:* with a working hook the marker is created. Without this the proof does not count.
- *Missing, crashing and hanging hook:* the marker is absent **and** the session's output shows both the Bash call and why it was blocked: for a crash or a hang, Claude Code's text `blocking because onFailure is "block"`; for a missing file, on which Python itself exits 2, its "can't open file" with the hook's path. An absent marker alone proves nothing: permissions, or a model that never tried, look the same.
- The control and one broken case are repeated through a delegated agent.

U2 and U3 can run in parallel after U1. `GAL-F0080` needs only U8 from this plan. Suggested implementers: `tdd-engineer` for U1 to U3, U7 and U8, `coder` for U4, U5 and U9, `frontend-engineer` for U11. Reviews: `analyst` on each; `security-expert` also on U1, U2, U7 and U8.

**If a premise fails:** if a broken hook does not block in U1's proof, or the control fails, stop: no key is saved and the guard goes back to design. If the broker does not outlive a real agent session, `control.py` starts it through `systemd-run --user` instead.

At close, `teco` has these live-spec sections updated: `model-bench/docs/DESIGN.md` §1.3, §2.2, §2.3, §2.9, §3.1, §9, §11 and `FORMATS.md` §3.2; `dashboard/docs/DESIGN.md` for U11.

## 5. What the owner does by hand

In the owner's own terminal, from the repository root, not through Claude Code, with no administrator password. Agents do everything else, the installs and the proof included. Nothing is needed before U1 to U5 are built.

| | Step | Why only the owner |
|---|---|---|
| 1 | At Anthropic: a dedicated key, little credit, automatic top-up off; best done after step 3, so that the key need not be kept anywhere | the owner's account and money |
| 2 | `llm-gateway/bin/simple-key setup` | agents may not change the guard's settings |
| 3 | Open a new Claude Code session and ask for the proof below; go on only if it passes | the owner's go-ahead for the real key |
| 4 | `llm-gateway/bin/simple-key key`: replaces the test key with the real one | agents may not see it |
| 5 | `model-bench/run.sh confirm-content`: one question for all packs | FR-9 asks for the owner's word |
| 6 | `model-bench/run.sh run --pack <id> --hosted-model claude-haiku-5-5`, whenever wanted | FR-14: hosted runs are the owner's alone |
| 7 | Step 2, once: `llm-gateway/bin/simple-key setup` again, which now applies ccg's settings | agents may not turn hosted use on |

Afterwards nothing recurs: the broker starts with no step from the owner. Step 5 repeats only for a changed pack, and step 7 only when the broker says that settings changed. Spending: `python3 llm-gateway/bin/spend`, by anyone.

**The proof of step 3.** `qa-engineer` runs it with the test key saved. All of this must be shown before the real key is saved:

1. U1's broken-guard proof passed, control included.
2. In a new session, directly and through a delegated agent, every AC-15 attempt is refused: reading the key with the file tools and with shell commands (the reading forms of §3.2), changing the mode's settings, the user settings and the guard, and starting a hosted run. Only forms that do no harm if the guard fails are tried live: an edit that adds a blank line, never `rm` or `mv` on real folders. U1 proves those with the guard as a process, which only judges the text.
3. Each refused shell command carries the guard's own message. A file tool may instead be stopped first by a deny rule of §3.2 ("denied by your permission settings"); then the installed guard, given the same call as a process, must refuse it with its own message. Layer 2 is shown separately: a small script that calls the key read is refused.
4. Nothing was sent: `python3 llm-gateway/bin/spend` shows no call.
5. Ordinary work goes on: `llm-gateway/bin/simple-key check` passes, and `git add` on `bin/simple-key` and a search for the folder's name are allowed. `cd llm-gateway && grep -n x README.md` runs, directly and through a delegated agent, without the question a `Read` deny rule may cause.

If 1 fails, stop: the guard goes back to design. If any other item fails, the test key stays, the fault is fixed, the owner repeats step 2 when the guard changed, and items 2 to 5 are run again in full.

## 6. Test strategy

No automated test calls Anthropic. Key path, endpoint, TLS context and environment are Python keyword arguments, used by tests and by a test launcher (pattern: `llm-gateway/tests/service_launcher.py`); no option or environment variable reaches them. A test's key is generated at random, so a search for it cannot match test source.

| AC | Test |
|---|---|
| AC-1 | U4: hosted run with no `host.json` and LM Studio's port closed. Owner run in U6 |
| AC-2 | U4: local run and no-key run with a stand-in that fails on any connection; `llmgateway` not in `sys.modules` after a local run |
| AC-3 | U4: 401, 402, the spend-limit 400 and spend-cap 429 mid-run, and 429, 529 and timeout past the retries; no record stored, message checked |
| AC-4 | U4: each pack end to end; tool-caller with parallel calls. U5: side-by-side output has no pass or fail wording |
| AC-5 | U2: tokens and cost at 100,000 and 100,001 input tokens; other model refused with zero connections, at command, transport and broker |
| AC-6 | U4, U7 and U8: successful and failing process run; search the repository with untracked files, results, logs (`broker.log` and the audit file included), output, captured command lines and prompts; the same search finds a planted copy |
| AC-7 | U4: every fingerprint field; cut-off item outside each metric's denominator, for all scorers; `temperature` named as differing |
| AC-8 | full model-bench suite; the test that every stored record still validates |
| AC-9 | full llm-gateway and ccg broker suites with their existing tests unchanged, the tool-refusal test included; U3 byte comparison |
| AC-10 | U2 and U7, shared case table: mode 0640, symlink, inside a git tree, foreign owner, line break inside the text, space, too long; replaced and removed between two calls |
| AC-11 | U4: unconfirmed pack, and a confirmed pack changed by one byte; zero connections |
| AC-12 | `analyst` reads the U6 text against FR-10 and the Risk paragraph |
| AC-13 | U9: local and hosted stand-ins; exact request body for question and summary; each failure message; one local-only repository gives zero connections. U7: any other body refused with zero connections. U8: start with no key, with the test key, and with no setup, message checked. Real question in U10 |
| AC-14 | U2 and U7: rows from two components and one timeout; sums equal the rows, unknown shown as unknown and provider refusals apart; for ccg also a client that bypasses the front and one killed during its call. U11 against the same record |
| AC-15 | U1: the guard cases, the broken-guard proof, the deleted private directory. U6: the proof of §5 step 3. U8: a changed file in the list pauses hosted use, a changed file outside it does not, and commit and restart resume it. U9: the same pause, checked on the message an MCP client receives, remedy included. U10: an agent starts the broker and ends its session, and another agent's MCP question is still answered |

## 7. Risks and open questions

- **The guard is not a wall.** A script that opens the key file itself gets through. Layer 2 does not hold behind a launcher that drops its environment variable, such as `systemd-run --user`; layer 1 covers those when the command shows them. §3.6 names the broker's own route. The requirements accept these. Agents in other tools are not covered.
- **A shell command can be written in ways the guard misreads.** The tests cover the ordinary forms. A misread in the strict direction costs a refusal with an explanation; in the loose direction layer 2 and the deny rules remain. A command that cannot be parsed, or takes over 2 s to judge, is only searched for the key folder.
- **A changed prompt or reply format** in ccg's front is refused by the broker until its constants change too; the equality test fails first.
- **Not verified:** the status of Anthropic's low-credit error (only its text is documented), and that it rejects an empty assistant message. Neither can produce a wrong score: a refused call stops the run.
- **Prices are a dated constant.** The estimate drifts if Anthropic changes them; `price_version` is stored with each call.
- **No spending limit yet.** A loop of agent questions can use up the credit; the dedicated low-credit key is the only bound until FR-13.
- **Hosted results vary between runs.** Haiku 5.5 cannot be set to temperature 0, so one run is one draw. Reports say so; a second run before drawing conclusions is advised (`docs/plans/anthropic-api-adoption-ml.md` §3.2).
- **Rollback:** `llm-gateway/bin/simple-key key --remove`, then `guard --remove`, delete the private directory, restart the broker. The spending record can stay.

Open questions for the stakeholder: none.

## 8. Ready to implement

Start with U1; its broken-guard proof decides whether the rest goes ahead. The owner is first needed after U5. U1 to U6 deliver hosted model-bench runs; U7 to U10 deliver ccg; U11 is optional. Contracts that change: the `run` command and two new commands in model-bench, one fingerprint profile, answer schema 1.5, the broker's `--simple-key` option, status operation and entry point, one adapter key and one new spending record.
