# Backlog — llm-gateway

> **Status:** active · **Owner:** `coder` · **Tracks:** GAL-F0046

Forward-looking only. Delivery record: `llm-gateway/docs/HISTORY.md` (written at feature close).
Design: `docs/plans/llm-gateway.md`; requirements: `docs/requirements/llm-gateway.md`; ledger:
`docs/plans/llm-gateway-coordination.md`. Usage and statistics reports are their own feature,
`GAL-F0047` (`docs/requirements/llm-gateway-usage-stats.md`, parked), not listed here.
Priority: P1 next, P2 when touched, P3 opportunistic.

**Only the simple key mode is active** (`GAL-F0079`). The stakeholder parked the rest: no other item
below is started until they reopen it, nor are the root-owned install and its tier-2 run (ledger D14),
that install's live proof and the feature close.

## Features

### GAL-F0079 — Simple key mode

- **Status:** 🟡 in-progress
- **Priority:** high
- **Depends on:** none
- **Touches:** file:llm-gateway/**; file:model-bench/**; file:cpg/**; file:dashboard/**

Hosted calls with only a saved key and no root-owned install. Hosted model-bench runs work. ccg's
plain-language questions are built; remains, each with the owner's yes: `simple-key setup` again, the
broker's first real start, the first real question (`docs/plans/simple-hosted-key.md` §5). Then the
feature close, and the optional dashboard page (U11). Unit status:
`docs/plans/simple-hosted-key-coordination.md`.

### GAL-F0048 — Anthropic tool-call translation

- **Status:** ⚪ deferred
- **Priority:** low
- **Depends on:** GAL-F0050
- **Touches:** file:llm-gateway/src/llmgateway/providers/anthropic.py; file:falkor-chat/**

Tool calls work both ways on an Anthropic provider with `wire_profile = "haiku-5-5"`, which the simple
key mode sets; model-bench's shop-assistant pack uses it. Without the profile a call with `tools` is
refused, naming them. The key holder refuses such a body unless its `extra_body_keys` lists `thinking`
and `tools`. Remains: falkor-chat's use of it, when falkor-chat adopts the gateway.

### GAL-F0049 Embeddings
Depends on: GAL-F0050 · Priority: P2 · Touches: `llm-gateway/src/llmgateway/{client,service}.py`, providers
Embeddings are refused at first delivery (`EmbeddingsNotAvailable`; the service answers with the
refusal). FR-14 commits them as a follow-on, driven by falkor-chat's embedder. Remains: an embed
path through providers, records and the holder for hosted ones.

### GAL-F0050 — falkor-chat adopts the gateway

- **Status:** ⚪ deferred — until the stakeholder reopens this item
- **Priority:** medium
- **Depends on:** none
- **Touches:** file:falkor-chat/**

FR-14 follow-on. Must keep per-workspace resolution and fallback. Unblocks
GAL-F0049. Not started; needs its own requirements and plan.

### GAL-F0051 model-bench adopts the gateway
Depends on: GAL-F0079 · Priority: P3 · Touches: `model-bench/`
FR-14 follow-on. Hosted runs come with `GAL-F0079`. Remains: whether local runs move onto the gateway
too, keeping LM Studio run handling, load behaviour and fingerprints.

### GAL-F0052 decision-models adopts the gateway
Depends on: the stakeholder reopens this item · Priority: P3 · Touches: `decision-models/`
FR-14 follow-on. Must keep the independent generator and labeller. Not started.

## Kaizen

### GAL-I02-K0092 `keyholder log` reads the rotated file
Depends on: — · Priority: P3 · Touches: `llm-gateway/src/llmgateway/keyholder.py`
`calls.log` rotates by size to one previous file `calls.log.1`, but `read_log` opens only
`calls.log`, so a rotation hides older records from `keyholder log`. Remains: read `.1` then the
current file, with a test.

### GAL-I02-K0093 Prune ledger reservations and the call log
Depends on: — · Priority: P3 · Touches: `llm-gateway/src/llmgateway/ledger.py`
Rows in `reservations` are never pruned (run totals and the rolling window both read them); the
call log keeps one rotated file. Both are bounded only by disk. Remains: a pruning rule that
preserves run totals and the window, and a retention decision for the log.

### GAL-I02-K0094 Per-copy sha pin for `client.py` consumers
Depends on: — · Priority: P3 · Touches: `llm-gateway/src/llmgateway/client.py`, consumer tests
`tests/test_client.py` pins the source file's sha256, but a component that byte-copies the client
has no test pinning its own copy. Remains: a pin per copy so drift is caught where the copy lives.

### GAL-I02-K0095 Two client-contract tests
Depends on: — · Priority: P3 · Touches: `llm-gateway/tests/test_client.py`
Review `docs/reviews/llm-gateway.md` K3 survivors still open for the client: nothing asserts the
reply's `call_id` and `raw` fields (the OK fixture carries both) or that a `GatewayError` maps to
the refusal class. Remains: one assertion each.

### GAL-I02-K0096 Expose `close_reason` on `BrokerClient.Response`
Depends on: — · Priority: P2 · Touches: `cpg/ccg/broker/` client, `cpg/ccg/gateway/brokertransport.py`
`BrokerClient.request` drops the reply's `closeReason`, which the timeout row needs, so
`brokertransport.py` calls the private `BrokerClient._call`. Remains: expose it on the response
and drop the private call.

### GAL-I02-K0097 `HolderClient` constructor uid check
Depends on: — · Priority: P3 · Touches: `cpg/ccg/broker/holderclient.py`
Optional defence in depth: the rule holder uid differs from the broker's own uid is enforced by
the caller (`server.main`) only; the constructor does not check it. Accepted at D9b as main-only.

### GAL-I02-K0098 Tier-2 runbook residuals
Depends on: — · Priority: P3 · Touches: `llm-gateway/deploy/RUNBOOK.md`
Stated, not fixable in the runbook: `codeok` is a drift check, not a defence against a hostile
same-uid agent (it reads an agent-editable `.git/index`); gitignored executable code (`cpg/.venv`,
`__pycache__`, `.pth`, `model-bench/.venv`) is outside every check. Remains: decide whether a
root-owned copy of the test environment is worth building. (The `Secret` `==` limit is already
documented in the `Secret` docstring of `llm-gateway/tests/deploy/deploylib.py`.)

### GAL-I02-K0099 Docker-group steady state on the dev host
Depends on: human decision · Priority: P2 · Touches: dev host, `llm-gateway/deploy/RUNBOOK.md`
The agent account is in the `docker` group, which is root-equivalent, so
`test_agent_account_has_no_docker_access` fails by design and the hosted half of AC-5 cannot close
while it stays. Tools run as that account need docker (`cypher-mcp/docker-run.sh`,
`cpg/infra/ccg-falkordb.sh`). Remains: remove the account from the group and run those tools
another way, or accept AC-5 open; do so before a key is given to the key holder. Tier 2 has not run.

### GAL-I02-K0100 — Guard: known forms that pass

- **Status:** 🔵 proposed
- **Priority:** low
- **Depends on:** none
- **Touches:** file:llm-gateway/guard/hosted_guard.py; file:llm-gateway/src/llmgateway/simplekey.py

Shell forms that reach the key, the settings or a hosted run and that the guard allows. None is an
ordinary command (`docs/reviews/simple-hosted-key-security.md` Pass 4 and Pass 7). In this order:

1. **First:** `ROOT=$(cd "$(dirname model-bench/run.sh)" && pwd); systemd-run --user "$ROOT/run.sh" run
   --hosted-model x`. The guard does not follow the text of `$(… && pwd)`, and the check in the code
   does not hold behind `systemd-run`.
2. After `[ … ] && shift`, the arguments count as known although they may have moved.
3. `[ … ] && D=/tmp; cat ${D:-~/.config}/llmgateway/…`: a variable first set behind a test counts as
   always set.
4. `Path(a).copy(p)`, new in Python 3.14, is not seen as a write to the settings.
5. A bulk copy into `~/.claude` can replace the settings: `cp -r dir/. ~/.claude/`, `rsync -a`, and
   `tar -x` or `unzip` into it. Refuse when the target is exactly `~/.claude`.
6. A command that takes over 2 s to judge is only searched for the key folder (plan §7), and the limit
   `JUDGE_LIMIT_S` runs by the clock. At a load of 40 to 50 the guard let `simple-key key` through behind a
   2,000-line here-document (`test_a_long_program_after_long_code_is_still_judged`, 5 of 5 runs). Count
   processor time, within the hook's own limit of 10 s.
7. The spending record can still be changed by `find <record folder> -type f | xargs rm`, `os.chdir` into the
   folder then `os.remove`, a `glob.glob` loop, `tar -C ~/.local/state -xf`, `from sqlite3 import connect` or an
   import alias (`docs/reviews/simple-hosted-key-security.md` Pass 14 n1). With about 900,000 spaces after
   `sqlite3.connect(` the time limit is reached and a later `rm` of the record passes; `\s*+` in the pattern
   removes it. A guard change needs `simple-key guard` from the owner.
8. Wrongly refused: `shutil.rmtree` of a folder under a variable holding `~/.local` or `~/.local/state`, and
   `cp ./* ~/.local/state/` (Pass 14 n2).

Accepted, no work: a hosted run or key read put into `crontab -`, and `screen -X stuff`. An MCP tool
that writes `~/.claude/settings.json` is accepted only while none of this repository's MCP servers
writes files; look again when one does.

Also open, in `simplekey.py`: `_quotes` searches for each short text of the request with its own regular
expression, so 20,000 words take 5 s. `docs/reviews/simple-hosted-key-impl.md` Pass 7 m2 has the
replacement.

### GAL-I02-K0101 — Owner commands and limits: small open points

- **Status:** 🔵 proposed
- **Priority:** low
- **Depends on:** none
- **Touches:** file:llm-gateway/src/llmgateway/simplekey_cli.py; file:llm-gateway/src/llmgateway/simplekey.py; file:model-bench/modelbench/hosted.py

From `docs/reviews/simple-hosted-key-security.md` Pass 8 and the documentation review
(`docs/reviews/simple-hosted-key-impl.md` Pass 10 M2). None blocks a real key.

1. A key pasted while `simple-key key` is still starting (about 0.3 s), or in one paste with the
   command, is shown on the screen.
2. A second paste just after the key was accepted can reach the shell and its history. Keep input
   hidden about half a second longer.
3. The settings backups keep the `env` values of the settings. Say once that they can be deleted.
4. The setup text says that agents stop working "until you run this command again", and `check` says to
   run `guard` when a test call fails. When the files already match, `guard` changes nothing; name the
   removal as the way out.
5. A broker that was still starting when its restart failed can run on the earlier `ccg-system.yaml`, and
   the next `setup` does not notice. The gateway still reads the new file on every question. Let the
   broker report the hash of the manifest it read (`docs/reviews/simple-hosted-key-impl.md` Pass 18 m1).
6. No test holds the refusal of a double-quoted item with a `\` before its closing quote (Pass 18 m2).
7. When the earlier model cannot be told, `setup` names Haiku and its price and says how to switch to the
   local model afterwards; asking first would be better (Pass 18, nits).
8. A `max_tokens` of about 10^17 or more raises `OverflowError` from SQLite instead of a refusal; nothing is
   sent (`docs/reviews/simple-hosted-key-security.md`, n4 on `max_tokens`).
9. The stopped-run replies file has parts no test reads: a kept reply's turn and ending, the `(repeat)` and
   "of unknown cost" labels, the `SpendUnreadable` case (`docs/reviews/simple-hosted-key-impl.md`, m1 on the
   replies file).

## Defects

### GAL-I01-D0004 Unexplained ~15-minute hang in a combined cpg test run
Depends on: — · Priority: P3 · Touches: `cpg/tests/test_ac8_detector.py`, `cpg/sandbox/ac8/`
A combined run of the `cpg` suite can hang without end. Captured on 2026-12-25 after 97 minutes without
progress: a `nonce_routing_tokenless` case of `cpg/tests/test_ac8_detector.py`, pytest blocked in a pipe
read from its `cpg/sandbox/ac8/detector.pl`, about 100 open `egress.jsonl` files left by earlier cases.
Whether an earlier hang of about 15 minutes was the same is not known. Remains: give the test's read a
time limit and find why the helper does not end. Until then, run the suite file by file with `timeout`.

### GAL-I01-D0010 — Service test fails now and then with a connection reset

- **Status:** 🔵 proposed
- **Priority:** low
- **Depends on:** none
- **Touches:** file:llm-gateway/tests/test_service_ops.py

`test_connections_release_their_slot_so_the_service_keeps_answering` failed 2 of 25 runs on a busy
machine. Likely cause: the read time of 0.3 s ends before the four bytes are read, so the socket is closed
with unread data and the client gets a reset instead of an end of stream. Remains: confirm that, then
accept both ends in the test.
