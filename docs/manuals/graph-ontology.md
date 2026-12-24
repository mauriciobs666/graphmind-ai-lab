# Graph Ontology Reference — cpg, reference & ws:* graphs
> **Status:** active · **Owner:** `tico` · **Tracks:** — (—) · **Last updated:** 2026-12-18

## Who this is for

Anyone — human or agent — who is about to point a Cypher query at one of this repo's
FalkorDB graphs and wants to know **what they'll find before they go digging**: what
node types exist, what connects to what, what each property means, and which naming
convention applies. In practice that's mostly Claude Code agents using the `cypher` MCP
tool (`mcp__cypher__query(graph, cypher)`), but the same facts apply to a human running
`redis-cli GRAPH.QUERY` or `falkordb-py` by hand.

This is a **schema/ontology reference**, not a "how do I use the product" walkthrough —
if you want the process story of building and querying a Code Property Graph (who does
it, when, what guarantees you get), start with
[`docs/manuals/cpg-getting-started.md`](cpg-getting-started.md) instead; this document
picks up where that one stops describing internals, and does the same job for the other
two graph families this repo runs.

## Overview

FalkorDB holds many **independent named graphs** in one Redis instance — think of each
name as its own database. Two facts shape everything below:

- **A graph's schema lives entirely inside it.** `CALL db.labels()` and
  `CALL db.relationshipTypes()` against a graph name tell you what's actually in *that*
  graph, right now — nothing is shared or inherited from another graph.
- **Edges can never cross graphs.** A node in `ws:acme` cannot have a real relationship
  to a node in `reference` — only to another node in `ws:acme`. Where two graphs need to
  refer to each other, they do it with a plain property (a key the reader resolves with
  a second query) or by copying ("materializing") a small subgraph from one into the
  other. Keep this in mind whenever a diagram below shows two boxes that *look* like
  they could share an edge but don't.

**The three families this manual covers**, and what's actually loaded on this instance
today:

| Family | Graph key pattern | Loaded right now | Who writes it | Who reads it |
|---|---|---|---|---|
| Code Property Graph | `cpg_<component>` | `cpg_falkorchat` — the repo's live CPG, and the one every example below runs against | `graph-dba`, on demand (Joern build) | `analyst`, `architect`, `qa-engineer`, `coder` via the `cpg-analysis` skill |
| Reference catalog | `reference` | `reference` (one, global) | `falkor-chat`'s server, on workflow-def publish | `falkor-chat`'s server, materializing into workspaces |
| Workspace | `ws:<workspaceId>` | `ws:acme` (the demo workspace used throughout §4) and `ws:agent-team` (the agents' knowledge base, §2) | `falkor-chat`'s server, per workspace; the agents write `ws:agent-team` through its `ingest_document` tool | `falkor-chat`'s server + its AI participant; for `ws:agent-team`, the agents and `cobb` |

> Other `ws:<id>` graphs may be loaded alongside `ws:acme` at any given time (scratch/
> eval/test workspaces come and go) — `ws:acme` is this manual's one running example;
> the same ontology applies identically to any workspace, so there's no need to track
> the full list here. You may also see a graph key called **`identity`** mentioned in
> `falkor-chat`'s design docs (global user identity/auth) — nothing is currently loaded
> under that name, and it's out of scope here. The `connected code graph` (`ccg`,
> `cpg/README.md`) lives in its own dedicated store with its own tools, not on the
> instance the `cypher` tool reaches, and is not covered here.

> **A `cpg_*` key names the code that was scanned, not a directory that exists under
> that name today.** Guessing `cpg_<component>` (the component-directory name with
> hyphens stripped: `falkor-chat` → `cpg_falkorchat`) is the right *first* move, but it
> is a guess, not a fact — always confirm the graph you landed on actually covers the
> code you mean, because a component can be renamed or retired while a graph built from
> its old contents keeps the old name. The `CpgBuildInfo` marker (§1) answers it in one
> query — read `SOURCE_ORIGIN` for *which* directory the graph was built from and
> `SOURCE_TREE` for *which revision of it*, before you analyse the wrong codebase. Both
> are present on `cpg_falkorchat` — the graph most readers of this manual open —
> as of 2026-12-18 (`falkor-chat/server`, tree `07890883…`), but neither is guaranteed:
> older or hand-written markers can lack one or both, and the FAQ's absent-cases entry
> says what to read instead when you meet one. What never answers the question is `SOURCE_PATH`: it is
> usually a staged, throwaway copy of the source, whose path name tells you nothing
> about the content.

**Two very different naming conventions.** This is the single most common mistake when
switching between families:

| | `cpg_*` (Joern) | `reference` / `ws:*` (`falkor-chat`) |
|---|---|---|
| Node labels | `SCREAMING_SNAKE` (`METHOD`, `CALL`) | `PascalCase` (`Message`, `WorkflowRun`) |
| Relationship types | `SCREAMING_SNAKE` (`AST`, `REACHING_DEF`) | `UPPER_SNAKE` (`POSTED_BY`, `HAS_STEP`) — same convention, no divergence here |
| **Property keys** | **`UPPER_CASE`** (`m.NAME`, `m.CODE`, `m.FULL_NAME`) | **`camelCase`** (`m.msgId`, `m.createdAt`) |

A lowercase property lookup on a `cpg_*` graph (`m.name`) silently returns `null` — no
error, just an empty-looking answer. This bites everyone at least once.

**Looking inside any graph yourself, in three queries:**

```cypher
CALL db.labels() YIELD label RETURN label
CALL db.relationshipTypes() YIELD relationshipType RETURN relationshipType
MATCH (n:SomeLabel) RETURN properties(n) LIMIT 1
```

A query against a graph name that doesn't exist answers with the list of every graph
that *is* currently loaded — a quick way to check you have the right key.

## Walkthroughs

### 1. Code Property Graphs — `cpg_<component>`

**What it's for.** A structural map of one component's source code, built by
[Joern](https://docs.joern.io) and loaded into FalkorDB so it's a plain Cypher graph.
Nodes are things like methods, call sites, parameters and literals; edges capture
"calls," "contains," "this value flows into that one." See
[`cpg-getting-started.md`](cpg-getting-started.md) for the build/query *process*; this
section is the schema you'll actually query against.

**Node labels** (`cpg_falkorchat`, built by the `pysrc2cpg` frontend; the 21-label set re-checked
live 2026-12-18):

| Label | What it represents | Notable properties |
|---|---|---|
| `METHOD` | A function/method definition | `NAME`, `FULL_NAME`, `FILENAME`, `LINE_NUMBER`, `SIGNATURE`, `IS_EXTERNAL` (real boolean — `false` = first-party code) |
| `CALL` | **A call *site*** — one per call expression (not a method-to-method edge — see Gotchas) | `NAME`, `CODE`, `METHOD_FULL_NAME` (unreliable — see Gotchas), `LINE_NUMBER`, `ARGUMENT_INDEX` |
| `METHOD_PARAMETER_IN` / `METHOD_PARAMETER_OUT` | A formal parameter (in/out) | `NAME`, `INDEX`, `TYPE_FULL_NAME` |
| `METHOD_RETURN` | A method's return slot | `TYPE_FULL_NAME` |
| `IDENTIFIER` | A variable reference (a use) | `NAME`, `CODE` |
| `LOCAL` | A local variable declaration | `NAME`, `TYPE_FULL_NAME` |
| `LITERAL` | A literal value in source | `CODE` |
| `MEMBER` | A class field | `NAME`, `TYPE_FULL_NAME` |
| `FIELD_IDENTIFIER` | A `.field` access | `CODE` |
| `BLOCK` | A `{ }` statement block | `CODE` |
| `CONTROL_STRUCTURE` | `if`/`for`/`while`/etc. | `CODE`, `CONTROL_STRUCTURE_TYPE` |
| `RETURN` | A `return` statement | `CODE` |
| `TYPE_DECL` | A class/type declaration | `NAME`, `FULL_NAME`, `FILENAME` |
| `MODIFIER` | `static`/`public`/etc. tag | `MODIFIER_TYPE` |
| `METHOD_REF` | A reference to a method as a value | `METHOD_FULL_NAME` |
| `TYPE_REF` | A reference to a type as a value | `TYPE_FULL_NAME` |
| `IMPORT` | An import statement | `CODE` |
| `UNKNOWN` | A construct the frontend couldn't classify precisely | `CODE` |
| `CpgNode` | A **second label every node also carries** — not a real category, just a shared index anchor so an edge can look up any node by `id` without knowing its real label | `id` |
| `CpgBuildInfo` | One node per graph, stamped by the build pipeline with source provenance — **read it before you trust a graph**, it says which source this CPG actually covers and how fresh it is | `BUILT_AT`, `PARSED_AT`, `SOURCE_PATH`, `SOURCE_ORIGIN`, `SOURCE_COMMIT`, `SOURCE_TREE`, `SOURCE_DIRTY`, `PROVENANCE` — the full set a pipeline stamp writes; details and older shapes in the FAQ |

> Joern's generic vocabulary also documents `FILE`, `TYPE`, `NAMESPACE`,
> `NAMESPACE_BLOCK`, `META_DATA` — **confirmed absent** on `cpg_falkorchat`
> (frontend/export-configuration-dependent). Don't build a query that assumes
> they're there.

**Relationship types** (the 19-type set re-checked live on `cpg_falkorchat`, 2026-12-18):

| Type | Direction | Meaning |
|---|---|---|
| `AST` | parent → child | Syntax-tree structure — "what contains what" at the source level |
| `CONTAINS` | `METHOD` → `CALL` | Reach a method's nested call sites (the call-graph anchor — see Gotchas) |
| `CALL` | `CALL` (site) → `METHOD` (callee) | Resolved callee of a call site — **sparse**, see Gotchas |
| `ARGUMENT` | `CALL` → argument node | An argument passed at a call site |
| `RECEIVER` | `CALL` → node | The object a method is called on |
| `PARAMETER_LINK` | parameter ↔ parameter | Links an in/out parameter pair |
| `CFG` | statement → next statement | Control-flow (execution order) |
| `CDG` | predicate → statement | Control dependence ("which `if` guards this") |
| `REACHING_DEF` | def → use | Data flow — **intraprocedural only**, stops at call-site arguments |
| `DOMINATE` / `POST_DOMINATE` | node → node | Dominance relationships (compiler-analysis primitive) |
| `TRUE_BODY` / `FALSE_BODY` / `TRY_BODY` / `CATCH_BODY` / `FINALLY_BODY` | control structure → block | Which block is which branch of an `if`/`try` |
| `CONDITION` | control structure → expression | The guarding expression of an `if`/`while` |
| `REF` | identifier → declaration | Which declaration a variable reference resolves to |
| `IS_CALL_FOR_IMPORT` | `CALL` → `IMPORT` | Links a call site to the import it depends on |

```mermaid
flowchart TB
    TD["TYPE_DECL<br/>(a class)"] -->|AST| MEM["MEMBER<br/>(a field)"]
    TD -->|AST| M["METHOD"]
    M -->|AST| PIN["METHOD_PARAMETER_IN"]
    M -->|AST| BLK["BLOCK"]
    M -->|AST| MRET["METHOD_RETURN"]
    BLK -->|AST| CS["CONTROL_STRUCTURE"]
    BLK -->|AST| CALLSITE["CALL<br/>(a call-site node)"]
    M -->|CONTAINS| CALLSITE
    CALLSITE -->|ARGUMENT| ID["IDENTIFIER"]
    CALLSITE -->|ARGUMENT| LIT["LITERAL"]
    CALLSITE -->|RECEIVER| ID
    CALLSITE -->|"CALL<br/>(sparse, downstream-reliable)"| M2["METHOD<br/>(the callee)"]
    ID -->|"REACHING_DEF<br/>(intraprocedural)"| CALLSITE
    CALLSITE -->|CFG| CALLSITE2["CALL<br/>(next statement)"]
    CALLSITE -->|DOMINATE| CALLSITE2
```

**Try it:**

```cypher
// Find a method by name
MATCH (m:METHOD {NAME: 'post_message'})
RETURN m.FULL_NAME, m.FILENAME, m.LINE_NUMBER

// Its callees (downstream — reliable)
MATCH (m:METHOD {NAME: 'post_message'})-[:CONTAINS]->(c:CALL)-[:CALL]->(callee:METHOD)
RETURN DISTINCT callee.NAME, callee.FULL_NAME

// Its callers (upstream — match by name, the CALL edge is too sparse to rely on)
MATCH (caller:METHOD)-[:CONTAINS]->(:CALL {NAME: 'post_message'})
RETURN DISTINCT caller.NAME, caller.FILENAME
```

**Gotchas specific to this family:**

- **`CALL` the node and `CALL` the edge are two different things with the same name.**
  The node is one per call *expression* in the source; the edge points from that node to
  the resolved callee `METHOD`. There is no direct `(:METHOD)-[:CALL]->(:METHOD)` edge.
- **Caller resolution is sparse.** Only a minority of call sites resolve an outbound
  `CALL` edge (mostly same-object/same-file dispatch) — cross-object dispatch isn't
  resolved by this frontend. Downstream (callee) traversal is trustworthy; upstream
  (caller) traversal isn't — match on `CALL.NAME` instead, as above.
- **`METHOD_FULL_NAME` on a `CALL` node is inconsistent** — you may see a short form, a
  full path, a phantom `<returnValue>.method`, or `<unknownFullName>`. Don't join on it;
  match by `CALL.NAME` and disambiguate by the callee `METHOD`'s `FILENAME`.
- **`FILENAME` is only reliable on `METHOD` and `TYPE_DECL`.** For any other node, hop to
  its enclosing method (`(owner:METHOD)-[:CONTAINS]->(n)`) and read `owner.FILENAME` —
  it's relative to wherever the CPG was built from, not the repo root.
- Every node also carries a second label, `:CpgNode`, purely so edges can be resolved by
  `id` without knowing the target's real label — you'll rarely query it directly.

### 2. `ws:agent-team` — the agents' knowledge base

**What it's for.** A `falkor-chat` workspace (same shape as every other `ws:<id>`, §4)
used as the team's shared learning store. Agents write short notes into it as they
work, each attributed to the writing agent; `cobb` reviews those raw notes and promotes
the ones worth keeping. In this workspace, the **document-and-retrieval part of §4b is
what's populated**: it holds `Document`, `Chunk` and `Entity` nodes and almost nothing
from the chat or workflow sub-models (§4a, §4c). Writing is done through the
`mcp__falkor-chat-agent-team__ingest_document` tool, never with Cypher; reading can be
either that server's document/search tools or a plain `mcp__cypher__query`.

**What is in it** (counts as observed 2026-12-18):

| Label | Count | What it is here |
|---|---|---|
| `Document` | 580 | One note or knowledge-base article. `title`, `text`, `status` (`processing`\|`ready`\|`failed`), `sourceKind` (`agent` when an agent wrote it, `document` when a person did), `sourceFormat`, `createdAt` (**epoch milliseconds**, a number), `currentVersion` |
| `Chunk` | 1249 | A slice of a document's text, with its vector `embedding`, `seq` and `documentCurrent` |
| `Entity` | 22099 | A named thing extracted from a chunk: `name`, `nameNormalized`, `type` (`Person`, `Organization`, `Location`, `Product`, `Event`, `Concept`, `Other`) |
| `Agent` | 14 | One per writing agent: `agentId` (the agent's slug, e.g. `analyst`), `name`, `displayName` |
| `User` | 1 | A human member |
| `DocumentDeletion` | 251 | A standalone audit record left behind when a document was deleted — not connected to anything |
| `WorkspaceConfig` | 1 | The per-workspace model-override singleton (§4c) |

**Two kinds of document share the graph, and nothing but the text tells them apart.**
A **raw entry** is a note an agent has just written and nobody has verified yet; its
`text` starts with `Fact:` and continues with `Evidence:`, `Context:` and
`Suggested home:` paragraphs. Anything whose `text` does not start with `Fact:` is a
**knowledge-base article** (promoted, curated content). There is no property for the
distinction — filter on the start of `text`.

```mermaid
flowchart LR
    D["Document<br/>title, text, status,<br/>sourceKind, currentVersion"] -->|INGESTED_BY| A["Agent<br/>agentId"]
    D -->|HAS_CHUNK| C["Chunk<br/>text, embedding"]
    C -->|ABOUT| E["Entity<br/>name, type"]
    E -->|"RELATES_TO<br/>label"| E2["Entity"]
    E -->|"SAME_AS<br/>status"| E3["Entity"]
    D -->|"SUPERSEDES<br/>status"| D2["Document<br/>(older version)"]
```

| Relationship | Direction | Meaning |
|---|---|---|
| `INGESTED_BY` | `Document` → `Agent`\|`User` | Who wrote it — **the** attribution link; an agent's notes are the documents pointing at its `Agent` node |
| `HAS_CHUNK` | `Document` → `Chunk` | Chunking |
| `ABOUT` | `Chunk` → `Entity` | What a chunk mentions |
| `RELATES_TO` | `Entity` → `Entity` | A fact extracted by an LLM; the free-text predicate is the `label` property, not a separate relationship type |
| `SAME_AS` | `Entity` → `Entity` | A match between two mentions of the same thing; `status` is `pending`, `confirmed` or `rejected` |
| `SUPERSEDES` | `Document` → `Document` | A newer document replacing an older one (new → old); `status` is `pending`, `confirmed` or `rejected` |

**Try it:**

```cypher
// An agent's most recent raw (unverified) notes
MATCH (d:Document)-[:INGESTED_BY]->(:Agent {agentId: 'graph-dba'})
WHERE d.status = 'ready' AND d.text STARTS WITH 'Fact:'
RETURN d.title, d.createdAt ORDER BY d.createdAt DESC LIMIT 5

// How many raw notes each agent has written
MATCH (d:Document)-[:INGESTED_BY]->(a:Agent)
WHERE d.text STARTS WITH 'Fact:'
RETURN a.agentId, count(d) AS raw ORDER BY raw DESC
```

**Gotchas specific to this workspace:**

- **`status = 'failed'` documents exist** (38 on 2026-12-18) and still match a plain
  `MATCH (d:Document)`. Add `d.status = 'ready'` when you want only fully-processed ones.
- **A shape from the retired `kaizen_team` graph will not work here.** There is no
  `KaizenEntry` label, no `author` property and no `PRODUCED`/`MENTIONS` edge in this
  graph; attribution is the `INGESTED_BY` edge to an `Agent`.
- **The `Entity` counts are inflated by design.** Every mention is stored as its own
  `Entity`; duplicates are linked by `SAME_AS`, not merged, so count distinct
  `nameNormalized` values if you want "how many different things".
- **Don't read vectors in a query.** `Chunk.embedding` is large; return `text`, not
  the vector. For meaning-based lookup use the `search_documents` tool instead of Cypher.

### 3. `reference` — the global, read-mostly catalog

**What it's for.** The single source of truth for **workflow definitions** (reusable,
versioned templates that both conversational and business-process flows are built
from) and the storefront **product catalog** — plus a reserved `Entity` label for a
future tool/ontology catalog. It's global
(one graph, not per-workspace), replicated, and read via `GRAPH.RO_QUERY`. Nothing here
is a live chat or a live run — those live in a workspace graph (§4), which
**materializes (copies) the specific version of a definition it needs** rather than
pointing an edge across graphs (edges can't cross graphs — see Overview).

**Node labels** (verified live):

| Label | What it represents | Properties |
|---|---|---|
| `WorkflowDef` | One version of a workflow template | `key`, `version`, `name`, `kind` (`'conversation'` \| `'process'`) |
| `Step` | One step in a definition | `stepUid` (`"{defKey}:{version}:{stepKey}"`, the real identity), `key` (unique only within one def), `type` (`agent`\|`human`\|`decision`\|`wait`\|`prompt`\|`message`\|`tool`), `config` (opaque JSON string — never queried inside) |
| `Product` | A storefront catalog item (written only by `falkor-chat`'s catalog seed script) | `productId`, `name`, `nameNormalized`, `category`, `categoryNormalized`, `price` |
| `Entity` | Reserved for a future reference-data/ontology catalog | — (label exists in the schema; **currently zero live nodes**) |

**Relationship types:**

| Type | Direction | Meaning |
|---|---|---|
| `HAS_STEP` | `WorkflowDef` → `Step` | Containment — every step belonging to this def (the anchor for "list all steps," so a read doesn't degrade to a label scan) |
| `START` | `WorkflowDef` → `Step` | The entry step |
| `TRANSITION` | `Step` → `Step` | An edge-labeled state-machine transition; properties `on` (descriptive only — nothing reads it), `guard` (empty = unconditional default, or an LLM/`cmp`-comparator discriminator, opaque string), `order` (tie-break among same-class guards) |

```mermaid
flowchart LR
    WD["WorkflowDef<br/>key, version, name, kind"] -->|HAS_STEP| S1["Step"]
    WD -->|START| S1
    S1 -->|"TRANSITION<br/>on, guard, order"| S2["Step"]
    S2 -->|TRANSITION| S3["Step"]
    Prod["Product<br/>productId, name, category, price<br/>(no edges)"]
    Ent["Entity<br/>(reserved, currently empty)"]
```

**Try it** (`access-request` is sample data; if both queries return nothing, load it with
`falkor-chat/scripts/load_sample_data.sh`):

```cypher
// The entry step of a definition
MATCH (d:WorkflowDef {key: 'access-request', version: 'v1'})-[:START]->(s:Step)
RETURN s.key, s.type

// All steps and their outgoing transitions
MATCH (:WorkflowDef {key: 'access-request', version: 'v1'})-[:HAS_STEP]->(s:Step)-[:TRANSITION]->(next:Step)
RETURN s.key, next.key
```

**Gotchas specific to this family:**

- **A workspace never traverses into `reference` directly.** When a workspace first
  uses a definition, the server copies ("materializes") that version's step subgraph
  into the workspace's own graph as a `WorkflowDefSnapshot` (§4) — real local edges, no
  cross-graph reach needed at run time. `reference` stays the *intended* truth; the
  workspace's own snapshot is what actually executes.
- **Topology is immutable per version.** Re-publishing the same `key`+`version` with
  different steps/transitions/start is rejected outright — bump the version instead.
  Property-only edits (name, a step's `config` text, a guard's text) silently no-op on a
  re-publish rather than erroring.
- `Entity` is a real, indexed label with nothing in it yet — `db.labels()` reporting it
  doesn't mean there's data; check `MATCH (n:Entity) RETURN count(n)` if that matters.

### 4. `ws:<workspaceId>` — per-workspace hot path

**What it's for.** The live data for one workspace/team: chat history, the AI
participant's answers, GraphRAG retrieval corpus, and workflow runs. This is the
busiest, most-written family — one independent graph per workspace, so a problem in one
workspace can never spill into another and each can be archived/exported/deleted with
one `GRAPH.DELETE`. Everything below applies identically to every `ws:<id>` graph;
`ws:acme` is this manual's demo workspace and every example below runs against it.

Four sub-models share one graph (chat, document corpus, workflow runs, and — only in storefront workspaces — commerce). Splitting the diagrams keeps each readable.

#### 4a. Chat model

| Label | What it represents | Properties |
|---|---|---|
| `User` | A human member | `userId`, `displayName` (plus storefront-participant fields in a storefront workspace) |
| `Agent` | The AI participant — a first-class member, not a flag | `agentId`, `name` |
| `Channel` | A conversation space | `channelId` |
| `Thread` | One conversation thread inside a channel | `threadId`, `title`, `createdAt`, `updatedAt` |
| `Message` | One chat message | `msgId`, `text`, `role` (`'user'`\|`'assistant'`, **derived server-side** from the author's label — never trust a caller-supplied value), `createdAt`, `threadId` (denormalized nav metadata, deliberately unindexed), `embedding` (inline `vecf32`, see §4b) |
| `ReadCursor` | One member's read position in one thread | `cursorId` (`"{memberId}:{threadId}"`), `memberId`, `threadId`, `lastReadAt`, `lastReadMsgId` |

| Relationship | Direction | Meaning |
|---|---|---|
| `MEMBER_OF` | `User`\|`Agent` → `Channel` | Channel membership; `role`/`joinedAt` properties |
| `HAS_THREAD` | `Channel` → `Thread` | Which threads belong to a channel |
| `HEAD` / `TAIL` | `Thread` → `Message` | The first/last message — a thread stays exactly 2 edges regardless of length |
| `NEXT` | `Message` → `Message` | The thread-scoped linked list; walk from `HEAD` to read a thread in order |
| `POSTED_BY` | `Message` → `User`\|`Agent` | Author — every message must carry this or it's invisible to a thread read |
| `REPLY_TO` | `Message` → `Message` | An explicit quote/reply (optional) |
| `MENTIONS_MEMBER` | `Message` → `User`\|`Agent` | An `@mention` of a participant |
| `EMITTED` | `Message` (answer) → `Message`\|`Chunk` (seed) | The AI's citation provenance for one of its answers; properties `score`, `rank` |
| `HAS_CURSOR` | `User`\|`Agent` → `ReadCursor` | A member's own read-position record |

```mermaid
flowchart LR
    U["User"] -->|MEMBER_OF| C["Channel"]
    A["Agent"] -->|MEMBER_OF| C
    C -->|HAS_THREAD| T["Thread"]
    T -->|HEAD| M1["Message"]
    T -->|TAIL| M3["Message"]
    M1 -->|NEXT| M2["Message"]
    M2 -->|NEXT| M3
    M1 -->|POSTED_BY| U
    M2 -->|POSTED_BY| A
    M2 -->|REPLY_TO| M1
    M2 -->|MENTIONS_MEMBER| U
    M3 -->|"EMITTED<br/>score, rank"| M1
    U -->|HAS_CURSOR| RC["ReadCursor"]
```

#### 4b. Document and retrieval corpus

| Label | What it represents | Properties |
|---|---|---|
| `Document` | A source document ingested for retrieval | `documentId`, `title`, `text`, `sourceKind` (`document`\|`agent`, derived from who ingested it), `sourceFormat`, `status` (`processing`\|`ready`\|`failed`), `createdAt`, `currentVersion` (`true` until a newer version supersedes it) |
| `Chunk` | A retrievable slice of a document | `chunkId`, `text`, `seq`, `documentId`, `documentCurrent`, `embedding` (inline `vecf32`) |
| `Entity` | A named entity extracted from a chunk | `entityId`, `name`, `nameNormalized`, `type` (`Person`, `Organization`, `Location`, `Product`, `Event`, `Concept`, `Other`) |
| `DocumentDeletion` | A standalone audit record of a deleted document | `documentId`, `deletedBy`, `deletedAt` |

| Relationship | Direction | Meaning |
|---|---|---|
| `INGESTED_BY` | `Document` → `User`\|`Agent` | Who ingested it |
| `HAS_CHUNK` | `Document` → `Chunk` | Chunking |
| `ABOUT` | `Chunk` → `Entity` | What a chunk mentions |
| `RELATES_TO` | `Entity` → `Entity` | An extracted fact; the free-text predicate is the `label` property |
| `SAME_AS` | `Entity` → `Entity` | A fusion match between two mentions; `status` `pending`\|`confirmed`\|`rejected` |
| `SUPERSEDES` | `Document` → `Document` | New version → older version; `status` `pending`\|`confirmed`\|`rejected` |

```mermaid
flowchart LR
    D["Document"] -->|INGESTED_BY| WHO["User / Agent"]
    D -->|HAS_CHUNK| CH["Chunk"]
    CH -->|ABOUT| EN["Entity"]
    EN -->|"RELATES_TO<br/>label"| EN2["Entity"]
    EN -->|"SAME_AS<br/>status"| EN3["Entity"]
    D -->|"SUPERSEDES<br/>status"| D2["Document<br/>(older)"]
```

> **A workspace only has this corpus if documents were ingested into it.** On
> 2026-12-18 `ws:acme` held 29 `Document` nodes; the labels exist in the schema
> regardless, so check `count(n)`. The vector lives on both `Message` (§4a) and `Chunk`
> nodes. Entity extraction stores every mention as a new `Entity` and links
> duplicates with `SAME_AS` rather than merging them. A `Message`-to-`Entity`
> `MENTIONS` edge and a `Chunk`-to-`Message` `DERIVED_FROM` edge are not part of the
> live `ws:*` schema (neither is in `ws:acme`'s relationship types); don't build queries on them.

#### 4c. Workflow run model

| Label | What it represents | Properties |
|---|---|---|
| `WorkflowDefSnapshot` | A materialized (copied) definition version, local to this workspace | `key`, `version` |
| `Step` | A materialized step (same shape as `reference`'s `Step`) | `stepUid`, `key`, `type`, `config` |
| `WorkflowRun` | One execution of a definition | `runId`, `defKey`, `defVersion`, `status` (`running`\|`waiting`\|`done`\|`failed`), `startedAt`, `endedAt`, `ctx` (opaque string), `trace`, `maxSteps`, `stepCount`, `waitingThreadId` |
| `StepRun` | One executed step within a run | `stepRunId`, `stepKey`, `status`, `startedAt`, `endedAt`, `input`, `output` (all opaque strings) |
| `TraceEvent` | One debug-only trace record (only written on debug runs) | `traceId`, `seq`, `kind`, `at`, `payload` |

| Relationship | Direction | Meaning |
|---|---|---|
| `HAS_STEP` / `START` | `WorkflowDefSnapshot` → `Step` | Same meaning as in `reference` |
| `OF_DEF` | `WorkflowRun` → `WorkflowDefSnapshot` | Which materialized def this run is executing |
| `AT_STEP` | `WorkflowRun` → `Step` | Current position (cleared once terminal) |
| `TRIGGERED_BY` | `WorkflowRun` → `Message` | The `@mention` that started it, if any |
| `HAS_STEP_RUN` | `WorkflowRun` → `StepRun` | Membership |
| `LAST_STEP_RUN` | `WorkflowRun` → `StepRun` | Tail pointer — the last executed step, for O(1) append |
| `RAN` | `StepRun` → `Step` | Which def step this execution ran (write-only audit pointer today) |
| `NEXT` | `StepRun` → `StepRun` | Execution order — the run's own audit trail |
| `PRODUCED` | `StepRun` → `Message` | A step-emitted chat message — **distinct from `EMITTED`** (§4a) |
| `TRACED` | `StepRun` → `TraceEvent` | Debug-only trace linkage |
| `TRANSITION` | `Step` → `Step` | Same meaning as in `reference` (§3) — materialized into the workspace along with the rest of the snapshot, so a workspace's own transition graph is walkable locally without reaching back into `reference` |

```mermaid
flowchart LR
    WDS["WorkflowDefSnapshot"] -->|HAS_STEP| ST["Step"]
    WDS -->|START| ST
    ST -->|TRANSITION| ST2["Step"]
    WR["WorkflowRun<br/>runId, status, ctx"] -->|OF_DEF| WDS
    WR -->|AT_STEP| ST
    WR -->|TRIGGERED_BY| MSG["Message"]
    WR -->|HAS_STEP_RUN| SR1["StepRun"]
    WR -->|LAST_STEP_RUN| SR3["StepRun"]
    SR1 -->|RAN| ST
    SR1 -->|NEXT| SR2["StepRun"]
    SR2 -->|NEXT| SR3
    SR2 -->|PRODUCED| MSG2["Message"]
    SR1 -->|TRACED| TE["TraceEvent"]
```

**Schema also defines a singleton config label:** `WorkspaceConfig` — created lazily
(`MERGE`) the first time a workspace gets a per-kind LLM/embedding model override, as a
single `{workspaceConfigId: 'default'}` node; **zero or one node per workspace, not
guaranteed present** (e.g. `ws:acme` currently has zero — no override has been set
there; same zero-nodes-is-normal caveat as the gotchas bullet below). No relationships;
read/written by key, not traversed.

**Try it:**

```cypher
// Read a thread top to bottom (replace THREAD_ID with a real threadId, or load the sample
// data and use 'demo-welcome'; the cypher tool takes no query parameters)
MATCH (t:Thread {threadId: 'THREAD_ID'})-[:HEAD]->(first:Message)
MATCH (first)-[:NEXT*0..]->(m:Message)
RETURN m.text, m.role, m.createdAt ORDER BY m.createdAt

// Where a workflow run currently is
MATCH (r:WorkflowRun {runId: 'RUN_ID'})-[:AT_STEP]->(s:Step)
RETURN r.status, s.key, s.type
```

**Gotchas specific to this family:**

- **Not every label with a schema has live data.** `db.labels()`/index definitions can
  report a label that currently has zero nodes in a given workspace (e.g. `WorkspaceConfig`
  on `ws:acme`, or `Message` on `ws:agent-team`) — check `count(n)`, not just presence.
- **`Message.role` is derived, never trusted from a caller** — filtering
  `WHERE m.role = 'assistant'` is fast and safe precisely because it's a property, not
  something you have to re-derive by walking `POSTED_BY` every time.
- **`ctx`/`input`/`output`/`payload`/`config` are all opaque, flat strings.** FalkorDB
  stores only scalars and scalar lists (no nested maps) — never write a query that tries
  to filter *inside* one of these.
- **`WorkflowRun.status` is a property, not a label** — a run's state changes in place
  without re-labeling; the same is true of `StepRun.status`.

#### 4d. Storefront commerce (storefront workspaces only)

A workspace that serves the `salesperson` storefront also holds a small commerce model;
`ws:acme` has none of it (zero nodes on 2026-12-18); `ws:demo` is a loaded workspace that does
hold `Customer`, `Cart` and `Order` nodes. Check before relying on it.
`Customer` (`customerId` = the participant's `userId`) `-[:HAS_CART]->` `Cart`
`-[:HAS_ITEM]->` `CartItem` (`productId`, `quantity`); `Customer` `-[:PLACED]->` `Order`
(`orderId`, `status`: `placed`\|`fulfilled`\|`delivered`\|`cancelled`) `-[:HAS_LINE]->`
`OrderLine` (a price snapshot). Products themselves live in `reference` (§3), joined by
the `productId` property, never by an edge.

## FAQ / troubleshooting

**I ran `CALL db.labels()` against a graph name and got an error, not a label list.**
That graph name isn't currently loaded. The error message itself lists every graph that
*is* loaded right now — check the spelling (`ws:acme`, not `ws_acme`; `reference`, not
`ws:reference`).

**I guessed `cpg_<component>`, the graph exists and my queries run — am I looking at the
right code?** Not necessarily, and this is the one CPG mistake that gives you confident
wrong answers instead of an error. A graph key is fixed when the graph is loaded; the
directory it was built from can be renamed, moved or retired afterwards, so a key that
matches today's component name is not proof its *contents* do. One query puts the whole
marker in front of you:

```cypher
MATCH (b:CpgBuildInfo) RETURN b
```

What a pipeline stamp writes is exactly eight properties and no others: `BUILT_AT`,
`PARSED_AT`, `SOURCE_PATH`, `SOURCE_ORIGIN`, `SOURCE_COMMIT`, `SOURCE_TREE`,
`SOURCE_DIRTY`, `PROVENANCE`. Every stamp replaces the node's whole property set, so a
key added by hand (`MARKER_ORIGIN`, `MARKER_WRITTEN_AT`, `NOTE`, …) is gone after the
next rebuild; a hand-written marker is the one that carries those keys, and a non-null
`MARKER_ORIGIN` is the reliable sign of one. `SOURCE_COMMIT` and `SOURCE_TREE` are full
40-character object ids. `cpg_falkorchat` carries exactly the eight today. Graphs stamped
before 2026-09-07 carry only the four original fields (`BUILT_AT`, `SOURCE_PATH`,
`SOURCE_COMMIT`, `SOURCE_DIRTY`).

Then read it by the question you're actually asking:

| Your question | The field that answers it |
|---|---|
| *Which code is in here?* | **`SOURCE_ORIGIN`** — the repo-relative directory the graph was built from. |
| *Is it the revision I mean?* | **`SOURCE_TREE`** — compare it with the tree `git` reports for `SOURCE_ORIGIN` at `HEAD` (the exact command, and the cases it has to special-case, are in `skills/cpg-analysis/references/freshness.md`). Equal means the source is unchanged since it was captured, so the graph is current however old the build is. (If `SOURCE_DIRTY` is true the parse also took in uncommitted work, so equality only covers the committed part.) |
| *How current is the content?* | **`PARSED_AT`** — when the source snapshot was taken. Not `BUILT_AT`, which is only when the *load* finished; on a multi-hour build the two are hours apart, and `PARSED_AT` is the one that bounds what code is in here. (Absent on hand-backfilled markers — then `BUILT_AT` is your only age signal; see the next FAQ entry.) |
| *Did the parse also swallow uncommitted work?* | **`SOURCE_DIRTY`** — scoped to the source directory alone, so it says nothing about the rest of the repo. |
| *How much can I trust the four above?* | **`PROVENANCE`** — but only after checking **`MARKER_ORIGIN`** is null. `parse-root` or `source-origin` on a marker without `MARKER_ORIGIN` means the pipeline captured a real git identity *before* the parse; `none` means there wasn't one. A non-null `MARKER_ORIGIN` means a **human wrote the marker**, whatever `PROVENANCE` says (a hand-written marker can reuse a pipeline value); read its `NOTE` and follow the next FAQ entry. |

Two fields that look like answers and aren't:

- **`SOURCE_PATH` is a parse root, not an identity.** It's the filesystem path the parser
  was pointed at — frequently a staged, gitignored copy such as
  `cpg/.cpg-artifacts/build-2026-10-31/src/falkor-chat-server`, whose name tells you nothing about which
  revision it holds, and which `git log` reports zero commits for without complaining.
  Read it to see *how* the parse was scoped; never to decide whether the graph covers
  your code.
- **`SOURCE_COMMIT` on its own is weaker than `SOURCE_TREE`.** A commit tells you where
  `HEAD` was; the tree tells you what the content *was*, so comparing trees answers by
  identity rather than by counting commits that may have touched the path and reverted
  it. On a pre-2026-09-07 marker the commit is weaker still — it may name a tree that was
  never parsed at all. Compare trees when you have one; fall back to the commit only when
  you don't.

**The marker is missing `PROVENANCE`, or `SOURCE_TREE`, or isn't there at all — or
`PROVENANCE` holds a value I don't recognise. Is the graph broken?** No. Each of these
is a real, meaningful state, not a defect:

- **`PROVENANCE: 'none'`** — the build had no git identity for the source (a staged copy
  under a gitignored path is the usual reason), so the pipeline recorded *nothing* rather
  than a plausible-looking commit that would have answered "unchanged" about code it
  never saw. There is no commit, tree or dirty flag to read; `PARSED_AT` age is your
  signal. This is the honest answer, and it's the intended behaviour.
- **No `PROVENANCE` property, but a real timestamp in `BUILT_AT`** — a marker stamped
  before 2026-09-07, carrying only the four original fields. Its `SOURCE_COMMIT` and
  `SOURCE_DIRTY` were derived *after* the load and repo-wide rather than scoped to the
  source, so treat both as approximate: the commit may name a tree that was never
  parsed, and the dirty flag may be reacting to a file nowhere near the source. **No CPG
  currently loaded on this instance is in this shape** (checked 2026-12-18); you can
  still meet it on an older graph or in another repo.
- **`MARKER_ORIGIN` present (with any `PROVENANCE`, including `hand-backfilled`)** — a
  **human wrote this marker**; a pipeline stamp never carries that key, so test for it
  before reading `PROVENANCE` as a machine stamp. Expect extra keys (`MARKER_WRITTEN_AT`,
  `NOTE`, sometimes `STATUS`), and read the whole node (`MATCH (b:CpgBuildInfo) RETURN b`):
  the `NOTE` says how each value was derived. `PROVENANCE: 'hand-backfilled'` is the usual
  literal — the `SOURCE_*` values were worked out *after* the build, and `PARSED_AT` is
  normally absent because an invented one would be worse than none, so `BUILT_AT` is
  your age signal. Trust the git fields only as far as the `NOTE` evidences. **No loaded
  graph is in this shape today** (checked 2026-12-18). Such a marker does not survive a
  rebuild either: the next stamp replaces it with the eight pipeline fields.
- **`PROVENANCE` present but `SOURCE_TREE` absent** — the source wasn't committed when
  the build captured it, so there was no tree object to record (`SOURCE_DIRTY` will be
  true). `SOURCE_COMMIT` still tells you where `HEAD` was, but there is no content
  identity to compare against; fall back to `PARSED_AT` age.
- **No `CpgBuildInfo` node at all** — the graph predates the marker, or its build failed
  verification before stamping. You have no freshness signal, which is a reason for
  caution rather than something to debug.
- **`BUILT_AT` holding the literal `unknown`** — a hand-written marker for a graph whose
  provenance is genuinely unrecoverable but that is still worth keeping (a retired
  component, typically). Read the whole node for its own explanation, and treat the graph
  as a frozen snapshot.

For the full procedure — the escalating staleness checks, and the exact limits of each
field in each of these states — follow `skills/cpg-analysis/references/freshness.md`
rather than re-deriving it from the table above.

**I queried `m.name` on a `cpg_*` graph and got back nothing, even though the node
clearly has a name.** Property keys on CPG graphs are `UPPER_CASE` — you want `m.NAME`.
This is the single most common CPG mistake (see §1's naming table).

**Can I write a query that starts in `ws:acme` and traverses into `reference`?**
No — relationships can never cross graphs, by design (see Overview). To connect the two,
either resolve by a property key (`WorkflowRun.defKey`/`defVersion`) with a second
query against `reference`, or read the workspace's own materialized
`WorkflowDefSnapshot` — which is a real local copy with real local edges, and is what
actually executes.

**I want to find what a given agent has written down — where is it?**
In `ws:agent-team` (§2): the documents with an `INGESTED_BY` edge to that agent's
`Agent` node. There is no `author` property to filter on.

**`reference` shows an `Entity` label but I can't find any `Entity` nodes.**
Correct — it's a reserved label for a future tool/ontology catalog, indexed but
currently unpopulated. Not a bug.

**Where do I go for more detail than this document gives?**
- Deciding whether a CPG is fresh enough to trust (the full recipe behind the FAQ's
  provenance answers): `skills/cpg-analysis/references/freshness.md`
- CPG internals, live-verified topology gotchas: `skills/joern-cpg/references/cpg-model.md`
- CPG build/query *process*, guarantees, agent usage: `docs/manuals/cpg-getting-started.md`
- `falkor-chat`'s full design rationale (why each shape was chosen, indexes, capacity):
  `falkor-chat/docs/DESIGN.md`
- `falkor-chat`'s canonical, live-verified Cypher for every operation:
  `falkor-chat/docs/QUERIES.md`
