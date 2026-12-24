# Backlog — llm-gateway

> **Status:** active · **Owner:** `coder` · **Tracks:** GAL-F0046

Forward-looking only. Delivery record: `llm-gateway/docs/HISTORY.md` (written at feature close).
Design: `docs/plans/llm-gateway.md`; requirements: `docs/requirements/llm-gateway.md`; ledger:
`docs/plans/llm-gateway-coordination.md`. Usage and statistics reports are their own feature,
`GAL-F0047` (`docs/requirements/llm-gateway-usage-stats.md`, parked), not listed here.
Priority: P1 next, P2 when touched, P3 opportunistic.

**Only the simple key mode is active** (`GAL-F0079`, with the parts of `GAL-F0048` and `GAL-F0051` it
needs). The stakeholder parked the rest: no other item below is started until they reopen it, nor are
the root-owned install and its tier-2 run (ledger D14), that install's live proof and the feature close.

## Features

### GAL-F0079 Simple key mode
Depends on: requirements ready for design · Priority: P1 · Touches: `llm-gateway/`, `model-bench/`, `cpg/`, `.claude/`, `dashboard/`
Hosted calls with only a saved key and no root-owned install: model-bench first, then ccg.
Plan: `docs/plans/simple-hosted-key.md`. Remains: build (`docs/plans/simple-hosted-key-coordination.md`).

### GAL-F0048 Anthropic tool-call translation
Depends on: — · Priority: P1 · Touches: `llm-gateway/src/llmgateway/providers/anthropic.py`
The Anthropic adapter refuses a call carrying `tools`, naming them (`ctx.tools is not None` fails
the call); OpenAI-style tool-call messages are not converted to content blocks. ccg sends no
tools. model-bench's shop-assistant pack needs it first (`GAL-F0079`), falkor-chat later.
Remains: tool and tool-result message conversion both ways, and tests against the stand-in.

### GAL-F0049 Embeddings
Depends on: GAL-F0050 · Priority: P2 · Touches: `llm-gateway/src/llmgateway/{client,service}.py`, providers
Embeddings are refused at first delivery (`EmbeddingsNotAvailable`; the service answers with the
refusal). FR-14 commits them as a follow-on, driven by falkor-chat's embedder. Remains: an embed
path through providers, records and the holder for hosted ones.

### GAL-F0050 falkor-chat adopts the gateway
Depends on: the stakeholder reopens this item · Priority: P2 · Touches: `falkor-chat/`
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

## Defects

### GAL-I01-D0004 Unexplained ~15-minute hang in a combined cpg test run
Depends on: — · Priority: P3 · Touches: `cpg/ccg/gateway/` tests, `cpg/tests/`
One combined run during D10 hung about 15 minutes; it was not reproduced. Remains: watch at D13;
if it recurs, capture the stuck test before killing the run.
