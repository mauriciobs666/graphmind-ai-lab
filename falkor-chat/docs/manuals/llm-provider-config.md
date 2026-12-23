# LLM Provider & Model Configuration — Manual

> **Status:** active · **Owner:** `tico` · **Tracks:** K-042 (M4)

## Who this is for

Whoever hand-edits falkor-chat's model configuration: deciding which LLM/embedding models the
system uses, adding a new provider (a new LM Studio box, a LAN host, a cloud account), giving a
particular workflow step or judge a different model than everything else, and figuring out which
model actually answered a given run. If you're authoring a workflow definition's flowchart itself
(steps, transitions, guards beyond just naming a model), see `docs/manuals/workflows.md` — this
manual covers the one field there (`config.model`) that this feature owns.

## Overview

Every place falkor-chat calls an LLM or an embedding model goes through **one shared mechanism**,
fed by **two hand-edited files**. There is no "model" setting anywhere else — not an environment
variable, not a database row you'd find by browsing.

```mermaid
flowchart LR
    OC["opencode.json\n(shared, pristine —\nsame file OpenCode reads)"] --> GW["falkor-chat's\nmodel resolver"]
    MJ["models.json\n(falkor-chat's own overlay —\ndefaults, roles, per-model settings)"] --> GW
    GW --> A["The assistant\nthat replies to @mentions"]
    GW --> S["Workflow step nodes"]
    GW --> G["Guard judges\n(the yes/no evaluators\nbetween workflow steps)"]
    GW --> E["Embeddings\n(making messages searchable)"]
    GW --> X["Extraction\n(finding names\nin added documents)"]
```

- **The shared file** (`opencode.json`, path set by `FALKORCHAT_OPENCODE_CONFIG`) is the same
  format — and can be the very same file — OpenCode itself reads. It declares **providers**
  (an endpoint + credentials) and, under each provider, the models available there. falkor-chat
  never writes to this file and doesn't require you to edit it for falkor-chat's sake — if you
  already have one for OpenCode, point falkor-chat at it as-is.
- **falkor-chat's own file** (`models.json`) is where falkor-chat-specific
  choices live: which model each of the places above uses **by default**, per-model settings
  like request timeout, and (optional) **roles** — a stable name you can re-point at a different
  model later without touching a workflow definition. One whole file is used, never a mix. The
  start scripts take the first of:
  1. the file named by `FALKORCHAT_MODEL_CONFIG`, used without the checks in Walkthrough 3;
  2. this machine's own file, `$HOME/.config/graphmind-ai-lab/models.json`, if it exists;
  3. the shipped `config/models.json`.
- A model is always named the same way everywhere: **`<provider>/<model-id>`** — e.g.
  `lmstudio/qwen/qwen3-4b-2507`. The provider id must match one declared in the shared file.
- **Changes take effect on server restart** — there is no live reload. Edit a file, restart the
  server, done.

**Who can name a model, and what wins when more than one does.** A workflow step or guard may name
its own model (or a role); whatever names nothing falls back to the default for its kind.
Independently, a **workspace** can force everything running in it, except extraction, onto a
specific model, overriding everyone's own choice:

```mermaid
flowchart TD
    Q1{"Does the workspace\nhave an override\nfor this kind?"}
    Q1 -- "yes" --> W["Use the workspace's model\n(wins outright, no exceptions)"]
    Q1 -- "no" --> Q2{"Did the step/guard/agent\nname its own model or role?"}
    Q2 -- "yes" --> Own["Use that model\n(or, if it's a role, walk its\nfallback chain — see below)"]
    Q2 -- "no" --> Def["Use the per-kind default\nfrom models.json"]
```

The workspace override is a **hard cap** — even a workflow step that explicitly names a model can
be overruled by it. That's deliberate (a workspace admin might need to force everything onto one
model temporarily), and it's why every workflow run keeps a record of **which concrete model
actually answered** (Walkthrough 7) — an overruled choice stays visible instead of silently
disappearing.

## Walkthroughs

### 1. First-time setup — pointing falkor-chat at your two files

1. If you don't already have an `opencode.json`, copy `config/opencode.example.json` and edit it:
   one `provider.<id>` block per place you can reach a model (see Walkthrough 2). If you already
   use OpenCode, you can point falkor-chat straight at your existing file — no changes needed.
2. Set `FALKORCHAT_OPENCODE_CONFIG` to that file's path. This is **required** the moment you turn
   on the AI assistant (`FALKORCHAT_ENABLE_AGENT=1`) or workflows
   (`FALKORCHAT_WORKFLOW_ENABLED=1`) — there's no built-in default. (If you leave it unset, the
   bring-up scripts — `./scripts/start_server.sh`, `start_demo.sh`, `ensure_demo_models.sh` and
   `start_agent_team.sh` — pick a local-dev default for you and say which on startup:
   `$HOME/.config/opencode/opencode.local.json` if that file exists, otherwise the shared
   `$HOME/.config/opencode/opencode.json`, with a warning. Creating that `opencode.local.json` is
   the way to fix a provider address that isn't reachable from your machine without editing the
   shared file other tools read.)
3. Optionally choose this machine's own chat models (Walkthrough 3). With no file of your own and
   `FALKORCHAT_MODEL_CONFIG` unset, falkor-chat uses the shipped `config/models.json`.
4. Start the server. The four scripts print which file they use:
   `INFO: model overlay: <path> (per-machine file)`, `(shared default)` or
   `(set by FALKORCHAT_MODEL_CONFIG)`. With a per-machine file, `start_demo.sh` prints a second
   line, from its model step, saying `(set by FALKORCHAT_MODEL_CONFIG)`; go by the first.
   If a file you named is missing, or a file in use is unreadable or malformed, **the server
   refuses to start** and the error names the path it tried — it never starts up silently
   misconfigured.

### 2. Declaring a provider and its models (the shared file)

Add a block under `provider` in the shared `opencode.json`:

```json
"provider": {
  "lmstudio": {
    "npm": "@ai-sdk/openai-compatible",
    "name": "LM Studio (local)",
    "options": { "baseURL": "http://localhost:1234/v1" },
    "models": { "qwen/qwen3-4b-2507": { "name": "Qwen3 4B 2507 (local)" } }
  },
  "openai": {
    "npm": "@ai-sdk/openai",
    "name": "OpenAI",
    "options": {
      "baseURL": "https://api.openai.com/v1",
      "apiKey": "{env:OPENAI_API_KEY}"
    },
    "models": { "gpt-4o-mini": { "name": "GPT-4o mini" } }
  }
}
```

A few things worth knowing:

- **Never write a secret literally into the file.** Use `{env:SOME_VAR}` (reads an environment
  variable at startup) or `{file:/path/to/secret}` (reads a file). falkor-chat resolves these the
  same way OpenCode does. If the variable/file isn't there, startup fails naming exactly what was
  missing and where it was referenced.
- **Every declared provider is validated the moment falkor-chat builds its model resolver —
  whether or not anything actually routes to it.** This happens at real server startup and
  identically in any script that builds the same resolver offline. A provider block left in the
  shared file with an unresolved `{env:...}`/`{file:...}` reference fails startup by name even if
  no default, role, or workflow step currently names that provider — including the `openai`
  block of the shipped cloud example (`config/opencode.cloud.example.json`, kept apart from
  `config/opencode.example.json` for this reason), whose `{env:OPENAI_API_KEY}` must resolve
  even for a deployment that only ever calls the local `lmstudio` provider. Delete or
  comment out a provider you're not using yet, or give it a real credential — don't leave it
  half-declared.
- **The `models` map under a provider is informational, not an allow-list.** You can call any
  model id your endpoint actually serves — falkor-chat doesn't check it against what's listed
  here. Only the *provider id* has to exist.
- **A local LM Studio `baseURL` without `/v1` is handled for you.** falkor-chat normalizes it
  automatically (LM Studio's convention omits `/v1`; a straight OpenAI/Anthropic-style URL that
  already ends in `/v1` is left alone). One `INFO` line per provider at startup tells you the URL
  it actually resolved to, so if a model call is going to the wrong place, that's the first thing
  to check. If the automatic rule ever guesses wrong for some endpoint, set that provider's
  `baseURL` explicitly in your **overlay** file (`providers.<id>.baseURL`) — it always wins over
  the automatic rule, and you don't have to touch the shared file to do it. The exception is the
  embedding provider (`lmstudio` as shipped): a per-machine file may not set its address, so put
  that `baseURL` in the providers file (`opencode.local.json`, Walkthrough 1).

**Three kinds of provider are supported today:** a local OpenAI-compatible endpoint (LM Studio), a
second OpenAI-compatible host anywhere on your network, and hosted cloud providers — OpenAI
natively, and Anthropic via its OpenAI-compatible base URL. A provider declared with any other
protocol fails loudly by name at startup rather than silently sending the wrong shape of request.

### 3. Setting per-kind defaults and per-model settings (the overlay)

In `models.json`:

```json
{
  "defaults": {
    "agent": "lmstudio/qwen/qwen3-4b-2507",
    "step": "lmstudio/qwen/qwen3-4b-2507",
    "guard": "lmstudio/qwen/qwen3-4b-2507",
    "embedding": "lmstudio/text-embedding-qwen3-embedding-0.6b",
    "extraction": "lmstudio/qwen/qwen3-4b-2507"
  },
  "timeouts": { "agent": 180, "step": 180, "guard": 180, "embedding": 30, "extraction": 180 },
  "models": {
    "lmstudio/text-embedding-qwen3-embedding-0.6b": { "dim": 1024 },
    "openai/gpt-4o-mini": { "timeout": 60, "temperature": 0.2 }
  }
}
```

- `defaults` is what each kind uses when nothing names a model of its own.
- `timeouts` sets a request timeout per kind; `models.<ref>` can override settings (timeout,
  temperature, and other generation parameters your provider accepts) for one specific model.
- For an **embedding** model, declare its `dim` (vector dimension) here — falkor-chat uses it to
  catch a mismatch against a workspace's search index before it ever writes a bad vector
  (Walkthrough 8).

#### Choosing this machine's own chat models

From `falkor-chat/`, copy the shipped file to this path outside the repository, then edit the copy:

```bash
mkdir -p ~/.config/graphmind-ai-lab
cp -i config/models.json ~/.config/graphmind-ai-lab/models.json
```

Under `defaults`, change `agent`, `step`, `guard` or `extraction`, using providers your providers
file declares. Leave the embedding model and its settings as shipped: stored text is searchable
only with the model that indexed it. Then restart.

The four scripts in Walkthrough 1 use this file; a bare `uvicorn`, Docker, the tests and one-off
scripts ignore it. Before choosing a hosted model, read "A rule specific to this workspace" in
`claude/docs/manuals/team-knowledge-base.md`.

A file that can't be used stops the start before any workspace is touched:

```
ERROR: per-machine model overlay <path>: <reason>. Fix it, remove it, or set FALKORCHAT_MODEL_CONFIG.
```

Removing it returns you to the shipped file. To keep it:

| The reason includes | Do this |
|---|---|
| `is empty`, `cannot be loaded` | Repair the file as the message says. |
| `is not readable`, `is not a regular file`, `is not a searchable directory` | Fix the path or its permissions. |
| `missing defaults` | Add the kinds it lists. |
| `embedding model must stay`, `embedding settings of` | Copy that entry from the shipped file. |
| `embedding provider` | Remove that line; put the address in the providers file. |
| `unusable provider or reference` | Fix the name, or declare the provider in the providers file. |

`ERROR: providers file <path>: does not declare lmstudio` also stops the start: declare
that provider in the providers file. A `WARNING` that your file `lacks shipped` entries doesn't stop
the start; copy any you need.

### 4. Naming a specific model for one workflow step or guard

A workflow step or an `llm`-kind guard names its own model inside the workflow definition itself
(the flowchart JSON — see `docs/manuals/workflows.md` for the rest of that authoring process):

```json
{ "key": "summarize", "type": "agent", "config": { "model": "openai/gpt-4o-mini" } }
```

```json
{ "kind": "llm", "text": "is this enough information to proceed?", "model": "lmstudio/qwen/qwen3-4b-2507" }
```

Leave `model` out and that step or guard uses its kind's default (Walkthrough 3) instead. This is
how you give an expensive reasoning step a strong model while a routine judging step stays on a
cheap, fast one.

When an agent step names a model (or role), the internal query the `query_graph_data` tool runs for
that step uses the same model, still capped by any workspace override. A step naming no model
behaves as before.

**A model or role a step names is checked when the workflow definition is published, not only
when it runs** — publishing fails immediately, naming the step and the unresolvable name, if it
can't be matched against your providers (Walkthrough 8).

### 5. Roles — swapping a model without republishing a workflow

Workflow definitions can't be edited in place once published (only republished as a new version —
see `docs/manuals/workflows.md`), so naming a concrete model directly means a model swap requires
a new workflow version. A **role** avoids that: a stable name you declare once in the overlay and
map to one or more models, and any step or guard can reference the role name instead of a model.

```json
"roles": {
  "reasoning": { "models": ["openai/gpt-4o-mini", "lmstudio/qwen/qwen3-4b-2507"] }
}
```

A step names the role directly — `"config": {"model": "reasoning"}` — no `/` in the name is what
tells falkor-chat it's a role rather than a `provider/model` reference. To swap what `reasoning`
means, edit the mapping in `models.json` and restart the server; every workflow that names the
role picks up the new model on its next run, with no republish.

**The list under a role doubles as a fallback chain.** If the first model's call fails (its
endpoint is down, or it errors), falkor-chat automatically tries the next one in the list, and the
one after that, before giving up. This is different from an *unresolvable* name (Walkthrough 8,
which always fails loudly, never falls back) — a fallback chain is a resilience feature you opt
into on purpose, for a model you expect might occasionally be unreachable.

### 6. Setting a workspace override

> **Heads up: there's no web UI or REST endpoint for this today.** A workspace override is set by
> running a Cypher write directly against the workspace's graph. Treat this as an operator-level
> action, not something to hand to an end user.

The four override slots are named a little differently from the "kinds" described elsewhere
in this manual, and extraction has none — this is the single easiest thing to get backwards, so
read the table before writing the query:

| To override... | ...set this property |
|---|---|
| the assistant that replies to `@mention`s | `responderModelOverride` |
| workflow step nodes | `agentModelOverride` |
| guard judges | `guardModelOverride` |
| embeddings | `embeddingModelOverride` — don't change it here, see the warning below |

> **`agentModelOverride` is not the assistant.** It is named after the workflow's "agent" step type.
> With workflows enabled, an `@mention` can start a workflow, and its reply then comes from a
> workflow step, so `agentModelOverride` decides that one. To force one model on both, set both
> properties.

This example changes only the assistant's model:

```cypher
MERGE (c:WorkspaceConfig {workspaceConfigId: 'default'})
SET c.responderModelOverride = 'openai/gpt-4o-mini',
    c.modelOverrideUpdatedAt = timestamp(),
    c.modelOverrideUpdatedBy = 'you@example.com'
```

Run it against the target workspace's own graph (`ws:<workspaceId>`), not the shared `reference`
graph. A property you leave out of the `SET` list keeps its current value. Setting one to `null`
**clears** that override (falls back to whatever the step/guard/assistant would otherwise have
used). Takes effect on the workspace's next run or reply — no restart needed (this one *is* read
live, unlike the two config files).

> **Leave `embeddingModelOverride` out of this query.** It usually holds the workspace's pinned
> embedding model, which keeps new text searchable alongside what is already stored. Clearing or
> changing it here can break search. See `docs/manuals/embedding-migration.md`.

### 7. Checking which concrete model actually answered a run

Because a role can expand to a fallback chain and a workspace override can silently overrule a
step's own choice, falkor-chat records **the concrete model that actually ran** on every workflow
step, so nothing is invisible after the fact.

```
GET /workflow-runs/{run_id}/step-runs
```

Each step in the response carries three extra fields:

- `resolvedModel` — the concrete `provider/model` that answered.
- `modelSource` — which rule decided it: `workspace`, `step` (its own named choice, including a
  role), or `default` (the per-kind default).
- `modelFallback` — `true` if a role's fallback chain had to skip past the first model to get an
  answer; absent (not `false`) when there's nothing to report.

> **This only exists for workflow runs.** If `FALKORCHAT_WORKFLOW_ENABLED` is off, an `@mention`
> reply goes through the plain assistant path directly (no workflow run underneath it), and there
> is currently **no equivalent record** of which model answered that reply — nothing in the web UI
> or the API surfaces it. If you need per-reply model visibility, that currently means running
> with workflows enabled.

The web UI's run detail panel ("Show trace") is a **different, debug-only** feature — it's empty
for most day-to-day runs (see `docs/manuals/workflows.md`). `resolvedModel`/`modelSource`/
`modelFallback` are not shown there or anywhere in the web UI today; the API above is the only way
to read them.

### 8. What happens when something's wrong

- **A workflow definition names a model or role that doesn't resolve.** Publishing it fails
  immediately (before anything is saved) with an error naming the offending step and the
  unresolvable name. Fix the name (or declare the missing provider/role) and publish again.
- **A model resolves, but fails when actually called** (endpoint down, request errors) and it's
  **not** a role with a fallback chain. The run stops in a `failed` state with the cause in its
  error message. falkor-chat never silently substitutes a different model on your behalf — if you
  want that resilience, declare the model as a role with a fallback chain (Walkthrough 5) on
  purpose.
- **An embedding model's dimension doesn't match a workspace's search index.** falkor-chat refuses
  to write anything rather than silently writing a vector that will never be found in a search —
  the failure names the model, its declared dimension, and the workspace's index dimension.
- **A config file is missing, unreadable, or malformed at startup**, or **an old-style environment
  variable is still set** (`FALKORCHAT_LLM_MODEL`, `FALKORCHAT_LLM_BASE_URL`,
  `FALKORCHAT_EMBEDDING_BASE_URL`, `FALKORCHAT_EMBEDDING_MODEL` — replaced by the two files
  described in this manual). Either way the server refuses to start, and the error says exactly
  what's wrong and what to do about it.

## FAQ / troubleshooting

**I edited `models.json` and nothing changed.** Both config files are read once at server startup
— restart the server. (The one exception is a workspace override, which is read live — see
Walkthrough 6.) If that doesn't help, check the `INFO: model overlay:` line: you may have edited
the shipped file while this machine's own is in use.

**Why did my workflow publish get rejected?** Most likely a step or guard names a model or role
that isn't declared anywhere reachable — check the error message, it names the exact step and
identifier. See Walkthrough 8.

**My run says `failed` instead of trying another model — I thought there was a fallback?**
Fallback only happens for a **role** with more than one model listed (Walkthrough 5). A model
named directly, or a role/model that can't be resolved at all, never falls back — that's
deliberate, so a bad name is never silently papered over.

**I want to see which model answered a specific `@mention` reply, and workflows are off.** There's
currently no way to see that — see the callout in Walkthrough 7. Turning on
`FALKORCHAT_WORKFLOW_ENABLED` gets you the per-step record; there's no equivalent for the plain
responder path.

**I set a workspace override but the assistant still uses its old model.** You probably set
`agentModelOverride`, which covers workflow steps. The assistant's own property is
`responderModelOverride` (Walkthrough 6's table).

**Does this work the same way when the server runs in Docker?** The two config files and the
model-resolution logic don't change under Docker — but the *paths and endpoints* you reference
inside them do (a `localhost:1234` LM Studio isn't reachable as `localhost` from inside a
container). This hasn't been verified end-to-end against a real Docker build yet — see backlog
item K-043 if you hit something that doesn't work as described here in that setup.
