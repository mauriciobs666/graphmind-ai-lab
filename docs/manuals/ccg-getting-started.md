# Asking the connected code graph (ccg)

> **Status:** active · **Owner:** `tico` · **Tracks:** C-1001 (M10) · **Last updated:** 2026-12-26

## Who this is for

A developer, reviewer, tester or coordinating agent who wants to know **what a change touches** across components and languages before it ships. It is also for anyone who wants to know **which tests cover a piece of code**. You do not need to know how the graph is built. You do need a terminal, or Claude Code with the `ccg` tool connected.

This manual covers `ccg`, the *connected* code graph. It is not the older Joern graph described in `docs/manuals/cpg-getting-started.md`, which holds one `cpg_<component>` graph per component. `ccg` links those worlds: an HTTP route to the screen that calls it, an MCP tool to its callers, a test to the code it exercises.

**Which graph do I want?** Use `ccg` for questions that cross components or languages: what a change touches, which tests reach it, review of a change. Use the per-component Joern graphs (`docs/manuals/cpg-getting-started.md`) for free-form Cypher inside one component, and for data-flow and "where does this value come from" questions, which `ccg` does not follow for Python. Root-cause analysis and security analysis are not built in `ccg`.

## Overview

You ask a question about an **anchor**: a function, a file line, an HTTP route, a data label, an environment key or a config key. `ccg` replies with a list. Each entry says what it is, how far it is from your anchor, and how sure `ccg` is.

| You want to know | Ask this | Answers |
|---|---|---|
| What breaks if I change X? | `impact` | The things that depend on X: callers, consumers, readers and wired components. In Python code it can also list what X calls |
| What does X lean on? | `depends-on` | Callees, providers and data X reads |
| Which tests exercise X? | `tests-for-change` | The tests that reach X |
| Which of the code around X is tested at all? | `test-map` | Tested and untested code in X's impact, with run data where a coverage run exists |
| Is this whole change safe to merge? | `review` | Broken contracts, wiring changes and test impact of a change, asked against a **preview** of it. **Structured request only**: a plain-language "review ..." returns `not-built` |

**What is shipped.** All five are built. The `review` of a change and the data links are the newest and have the most caveats; see *Limits you should know*.

```mermaid
flowchart LR
    Q[Your question] --> F{How do you ask?}
    F -->|MCP tool in Claude Code| M[ask / resolve / refresh / preview / raw_query]
    F -->|Terminal| C["CLI: python -m clients.cli.main"]
    F -->|Plain words| P[Plain-language front<br/>inside ask --question]
    M --> E[ccg]
    C --> E
    P --> E
    E --> G[(Local store)]
    E --> A[Answer: items, status, distance,<br/>freshness of each code view]
```

## Before your first question

`ccg` reads a **local, in-memory** store called `ccg-falkordb` (`127.0.0.1:6390`). It keeps nothing on disk. **Every restart empties it, and the next question needs a rebuild first.** The store's own container is separate from the shared `falkordb-dev`.

```mermaid
flowchart TD
    S1["1. Start the store<br/>cpg/infra/ccg-falkordb.sh up"] --> S2{"Did the store just start empty?"}
    S2 -->|Yes: first time, or after any restart| S2a[Recreate the store logins<br/>see cpg/README.md, step 2]
    S2 -->|No, it is still running| S3
    S2a --> S3["2. Build the graph<br/>refresh"]
    S3 --> S4["3. Ask<br/>ask ..."]
    S4 -->|Store restarted?| S1
```

1. **Start the store** from the repo root: `cpg/infra/ccg-falkordb.sh up`. It is safe to repeat. `status` shows whether it is healthy.
2. **Build the graph** with `refresh`. It extracts every repository in the system manifest (`cpg/ccg/system.yaml`), links them and swaps the new view in. It takes as long as a full build. On this repository that is **tens of minutes** (about 36 in one measured run) or, on a busy machine, **several hours** (3 h 22 min measured once), and about 1.8 GB of memory. A later refresh of one repository can be fast, because unchanged parts are reused. Only **one refresh per system runs at a time**. A second one stops at once with `refresh-running` (CLI exit code 75) and changes nothing.
3. **Ask.**

In Claude Code the `ccg` tool is already wired in the repo's `.mcp.json`. The terminal form needs the Python environment in `cpg/.venv` (set up once: `cpg/README.md`, "Setup"). **Every terminal example in this manual assumes you ran the block below in `cpg/`, so that `ccg` means the command-line client.** Options that apply to every command, such as `--system` and `--manifest`, go **before** the subcommand: `ccg --system S ask ...`.

```bash
cd cpg
export CCG_SYSTEM=graphmind-ai-lab
alias ccg='.venv/bin/python -m clients.cli.main'    # no ccg command is installed; this alias is for your shell session
ccg refresh
```

**Store logins.** ccg reads the store with four per-system logins kept in `~/.config/ccg/keys/<system>.acl`. A fresh store has none, and because the store forgets everything on restart, **an old `.acl` file from before the restart no longer works**: the next question fails with `store-auth` (it does not just return nothing). So after every `up` on an empty store, the operator recreates the logins (there is no single command for it: `cpg/README.md`, "Running a build and an answer", step 2), and then you run `refresh`. `no-credentials` means the file is missing altogether.

## Walkthroughs

### 1. "What is affected if I change this?" (impact)

Name the anchor in plain words, or send a structured request:

```bash
# plain words: an anchor plus a use-case word (impact, depends-on, tests for, test map)
ccg ask --question 'impact GET /health' --format markdown
ccg ask --question 'impact falkorchat/app.py:240'
ccg ask --question 'depends-on falkorchat/app.py::create_app'

# structured: exact, repeatable
ccg ask --request \
  '{"useCase":"impact","anchor":{"kind":"contract","key":"GET /health","contractKind":"http"}}'
```

A bare anchor with no use-case word (`'falkorchat/app.py:240'`) runs no walk. It comes back `ambiguous`, offering "impact" and "depends-on" as two readings to choose from. Add the word to get an answer.

**Anchor shapes you can use.**

| Anchor | In plain words | Structured |
|---|---|---|
| A function | `path::symbol` or a dotted name `A.b` | `{"kind":"symbol","repo","qname"}` |
| A line in a file | `path:line` | `{"kind":"location","repo","path","line"}` |
| An HTTP route | `GET /route` (verb in upper case: `get /route` counts as free-form, walkthrough 7) | `{"kind":"contract","key","contractKind":"http"}` |
| A data point | `label X`, `relationship X`, `table x`, `env X` (name an existing one: an unknown name comes back `ambiguous`) | `{"kind":"contract",…}` |
| A config key | — | `{"kind":"config","repo","path","keyPath"}` |
| Just a name (e.g. `create_app`) | A bare name counts as **free-form**: a model reads it, which costs money with Claude Haiku (walkthrough 7). Free of charge: `impact create_app()` with the parentheses, `resolve`, or a structured request | `{"kind":"name","name"}` |
| A whole change | — (review only, walkthrough 4) | `{"kind":"change","repo","base","head"}` or `{"kind":"change","repo","patch"}` |

Not sure what a name points to? `resolve` lists the candidates with their ids without asking a question:

```bash
ccg resolve --anchor '{"kind":"name","name":"create_app"}'
```

**If the anchor matches more than one thing**, you do not get a guess. You get the error `anchor-ambiguous` listing the candidates. Pick one and ask again. A plain-language question that fits several readings comes back `ambiguous`, listing the readings, and nothing is analysed. An anchor that matches nothing differs by route: a structured request fails with the error `anchor-unresolved` (exit 2), while a plain-language question returns an answer whose status is `unresolved` (exit 0, or 3 with `--fail-on`).

```mermaid
flowchart TD
    A[Your anchor] --> R{Matches how many things?}
    R -->|exactly one| W[The walk runs]
    R -->|several| X["anchor-ambiguous / ambiguous<br/>candidates listed: choose one"]
    R -->|none| Y["unresolved<br/>check spelling, or the file may not be mapped"]
    W --> L[Items listed by repository, component,<br/>distance, then confirmed before possible]
```

### 2. Reading an answer

An answer is grouped by **repository, then component, then distance**. Distance is the number of hops from your anchor. The walk stops at distance 2 by default. If it stopped with edges left, the answer says *"Reach stopped at distance 2 with N unexplored edges"*. Each item shows its **chain**, the hops that led to it. The three things to look at:

- **Confirmed** means a resolved link: a call, a route match or a config binding that `ccg` can point to.
- **Possible** means plausible but unproven. The answer says why in a short reason, for example *matched by name only, the callee is not resolved*, *the key is built at run time*, or *taken from an example configuration*. Treat these as "check by hand", not "ignore".
- **Folded groups** collect many look-alikes. For example, other possible callees of one resolved call appear as one titled group instead of dozens of lines. They are all still listed.

Two lines near the top matter more than they look:

- **"Code views used"** lists the build of each component the answer touched (not every component): *fresh*, or *stale* (the last build failed and an older view was kept), or *not mapped* (never built). If a component you care about is stale or not mapped, an absence in the answer means nothing.
- **A flow notice**, for example *"Flow-dependent effects in python may be missing from this list…"*. `ccg` follows calls, links and wiring. For Python it does **not** follow data, return-value or control-flow edges. **An item's absence is not proof that nothing is affected.**

Output forms: `--format json` (the default, canonical), `text` or `markdown`. In a script, `--fail-on possible` exits 1 if any item is possible, and `--fail-on any` exits 1 if the answer lists anything. With `--fail-on` given, exit 3 means the question was ambiguous or unresolved (a gate never reads "I could not locate it" as clean). Without `--fail-on` such an answer exits 0. Exit 2 is an error (typed error on stderr, or a usage mistake). `--fail-on` is refused for `tests-for-change`, `test-map` and `review`.

### 3. "Which tests cover this?" (tests-for-change, test-map)

```bash
ccg ask --question 'tests for falkorchat/app.py::create_app'
ccg ask --question 'test map falkorchat/app.py::create_app' --format markdown
```

- `tests-for-change` lists the tests that reach the anchor by following calls backwards. A test reached through a confirmed hop, or seen running it in a coverage run, is **confirmed**. Others are **possible**. Confirmed tests are never cut. Possible ones are cut at 200, and the answer says how many were not listed and how near the closest one is. To page through them, add `"possibleTestsWindow":{"offset":0,"limit":200}` (limit 1 to 2000) to a structured request.
- `test-map` also classifies the code around your anchor as **tested**, **untested** or in **disagreement**. Disagreement means reached by analysis but never run by any test, or run but not reachable by analysis.
- **Run data only exists where a coverage run was loaded** and measured that directory. Otherwise the answer says *"not measured: no merged coverage run measured it"*. That is not the same as untested. A coverage run counts only at the commit it measured; any newer commit makes it **stale**, and a stale run is listed but not used. Produce one with `cpg/importers/coveragepy/run_coverage.sh` at the commit you then `refresh`.
- **What coverage cannot see is named, not hidden.** `run_coverage.sh` also measures the Python processes a test starts (launchers, and `multiprocessing` workers), credited to the test that started them. Some tests still run code coverage cannot measure (shell scripts, other interpreters, killed processes), or judge code without running it (they read what other tests recorded, or the source text). When a merged run holds such tests, the answer carries the notice *"Some tests run code that coverage cannot measure…"* (named `test-evidence-not-measured` in the JSON) and its runtime-data lines say how many tests are affected. **A function shown as untested in an answer with that notice may be exercised or judged there.**

### 4. Reviewing a change before it merges (preview + review)

A **preview** is a scratch copy of the graph with your change applied, so `ccg` can compare "before" and "after". You make one, ask against it, then drop it.

```mermaid
sequenceDiagram
    actor You
    participant ccg as ccg client
    participant S as ccg-falkordb
    You->>ccg: preview create --repo R --base main --head my-branch
    ccg->>S: build both sides, load the head side into its own graph
    Note over ccg,S: Takes as long as a full refresh: tens of minutes here, hours on a busy machine
    ccg-->>You: { overlay: ID }
    You->>ccg: ask --overlay ID  {useCase: review, anchor: change}
    ccg->>S: walk the head graph, compare with the base
    ccg-->>You: answer + change report (anchors, deleted, new, not mapped)
    You->>ccg: preview drop ID
    ccg->>S: remove the preview graph
```

**From a branch or two commits:**

```bash
ccg preview create --repo graphmind-ai-lab --base main --head my-branch   # use your repo's real branch names
# prints {"overlay": "<ID>", ...}
ccg ask --overlay <ID> --request \
  '{"useCase":"review","anchor":{"kind":"change","repo":"graphmind-ai-lab","base":"main","head":"my-branch"}}'
ccg preview drop <ID>
```

**From uncommitted work in your working tree.** `cpg/clients/ccg-patch.sh --repo . --out /tmp/x.patch` writes the patch and prints the base commit. Pass them as `preview create --repo R --base <that commit> --patch /tmp/x.patch`. Your index and files are left untouched. Use it only on a repository you trust, because it runs that repo's own git filters. More generally, a preview is for **your own un-merged work**: building one runs the code extractors over that change, and nothing stops you previewing someone else's.

**What a review tells you:**

- **Broken contracts:** an endpoint, MCP tool, data label/table or env key the base provides and the head no longer does, with who still uses it. A table counts as removed only when every place that writes or defines it is gone: dropping just its `CREATE TABLE` shows nothing. Consumers that reach it only through a key built at run time come in a separate group, marked possible.
- **Test impact:** the test map for the changed code. Functions no test reaches are flagged.
- **Configuration wiring:** wiring rows that changed, and whether each entry is still present in the head.
- **Existing untested code:** only a count, unless you add `"showExisting": true`.
- **Security:** always the line *"Security not analysed: a review does not look for security flaws."*. A review does not replace a security review.

**Preview rules:** at most **two previews** are kept per system. A third retires the least recently used, and one that is still building is never retired; if both slots are still building, the new create fails with `preview-failed`. A preview also expires after **24 hours**. Asking a retired, dropped or expired id gives `preview-expired`. If the changed symbols are not in the graph you get `no-changed-symbols`, and the report shows why. `base-not-built` means the live graph is not at the commit your change starts from (run `refresh` first), or that the preview you passed is of a different change. A review of a large change is large: the range review of a 136-unit preview took about 21 minutes and returned a 13.5 MB answer, so send it to a file.

### 5. Keeping the graph current

The graph is a **snapshot**, not live. Every answer carries its snapshot id and each component's build commit.

```bash
ccg refresh                         # everything
ccg refresh --scope graphmind-ai-lab # some repositories
ccg refresh --if-stale 10           # only if 10+ commits behind
```

The MCP `refresh` tool takes only `scope`; `--if-stale` and `--trigger` are terminal options. `--if-stale N` first checks how far each clone's head is past the stored build. It refreshes if any repository is N or more commits behind, a repository was never built, or the store cannot be read. Otherwise it prints `"refreshed": false` with the `behind` counts and exits 0. The check only reads; it changes nothing in the store. `cpg/infra/ccg-refresh-cron.sh` and `ccg-refresh-ci.sh` wrap this for cron and CI; no cron line is installed for you.

### 6. Reading the store directly (raw query)

`raw_query` (CLI: `raw --cypher '...'`) runs read-only Cypher as `ccg_raw_<system>`. The database refuses writes. It is the power-user door; use it to re-run an answer's own queries. Use `--overlay ID` to read a preview instead of the live graph. **Be careful:** the time limit (10 s) bounds wall time, not memory, and an unlucky query shape such as a cross product feeding an aggregate **can kill the store**. A kill empties it, and you then rebuild. Prefer `ask` unless you must see the raw graph.

### 7. Asking in your own words (free-form questions)

`ccg` reads the exact forms in the anchor table (walkthrough 1) by itself, alone or with one use-case word such as `impact`. That costs nothing. Any other wording is a **free-form question**, and one AI model reads it to find out what you mean:

```bash
ccg ask --question 'what breaks if I change create_app?'
```

**The owner chooses the model**, in their own terminal. Run the commands below from the top folder of the repository:

| Model | Command | Cost | Where your question goes |
|---|---|---|---|
| Claude Haiku (the first choice of `setup`) | `llm-gateway/bin/simple-key setup` once; later `llm-gateway/bin/simple-key apply-ccg --model haiku` | A little money per question, also when an agent asks. Needs the owner's saved Anthropic key | To Anthropic, exactly as typed, at most 1,000 characters |
| A local model in LM Studio | `llm-gateway/bin/simple-key apply-ccg --model local` | Nothing, no key | It stays on this computer |

- **Do not paste code or secrets into a question.** `ccg` adds no source code of its own, but with Haiku everything you type is sent.
- **The broker must be running.** It is the small program that passes your question to the model. You or an agent can start it with `cpg/infra/ccg-broker.sh start`; `cpg/infra/ccg-broker.sh status` tells its state.
- **No other model steps in.** If the chosen one cannot answer, you get `model-unavailable` with the reason (see the FAQ).
- **To see the cost so far:** `python3 llm-gateway/bin/spend`.

First-time setup, step by step: `cpg/README.md`, "Plain-language questions".

## Limits you should know

- **Python data flow is not followed.** Effects that travel through data (return values, arguments) in Python code can be missing, and the answer says so in its flow notice. Items found through such paths are *possible*.
- **Root-cause analysis and security** are not built. Asking for them returns `not-built`.
- **Code-to-data links** (database tables, graph labels, env keys) exist, but their accuracy check did not pass its gate. Treat data links as helpful leads, and confirm them.
- **Test map recall** was checked on samples, not exhaustively. In the closing check, on a 20-function and a 30-function sample, no test relation went unreported once the notice above is counted. The samples are small, and a class of tests that coverage cannot see at all was not sampled, so a function shown as untested, or a test missing from a list, can still be wrong when the notice is present. A test map classifies at most 200 functions; the rest are only counted. On a preview built from a patch, head-side run data is "not measured". Stores built before the last P3 change classify test callbacks differently: rebuild (`refresh`) after updating.
- **Review** covers broken HTTP endpoints, MCP tools, data labels/tables and env keys. It does not yet cover messaging topics or library signatures, it lists test impact for existing untested code only as a count unless asked, and it reports no security findings.
- **Free-form questions can be misread.** They were **not validated to the required accuracy** with the local model, and the accuracy with Claude Haiku has not been measured. Read the interpretation lines at the top of the answer to see what was understood, or use an exact form. How they work and what they cost: walkthrough 7.
- **Cross-language links are incomplete for some scripts.** A missing link between a script and the code it launches does not mean there is none.
- **One system per call.** The `system` argument overrides `CCG_SYSTEM` for one call.

## FAQ / troubleshooting

| What you see | What it means | What to do |
|---|---|---|
| `no-credentials` / `store-auth` | The per-system store users are missing or out of date | See *Before your first question*; the store may have been restarted and recreated |
| `store-error`, or the first question after a reboot returns nothing | The store is down or was emptied | `cpg/infra/ccg-falkordb.sh status`, then `up`, then `refresh` |
| "Some tests run code that coverage cannot measure…" | Notice on a test map or review: some untested-looking functions may be exercised or judged where coverage cannot see | Treat "untested" in that answer as "not proven tested"; check the runtime-data lines for how many tests |
| `anchor-ambiguous` | Several things match | Pick one from the listed candidates |
| `anchor-unresolved` | Nothing matches, or the file is excluded or not mapped | Check `resolve`, and check "Code views used" for a *not mapped* component |
| `refresh-running` / exit 75 | A refresh is already running | Wait; nothing was started |
| `preview-expired` | That preview was dropped, retired or is over 24 hours old | Create a new one |
| `base-not-built` | The live graph is not at your change's base commit, or the preview is of another change | `refresh`, or pass the preview built from this same change |
| `not-built` | Root-cause analysis, security, a plain-language review, a pasted diff or stack trace, a scope, or two anchors in one question | Ask impact, depends-on or tests with one anchor; ask a review as a structured request (walkthrough 4) |
| `model-unavailable` | A model had to read your question and could not. The message says why: for example the broker is not reachable, ccg's settings are not set up or not applied, the key is missing or rejected, no credit is left, or the question is longer than 1,000 characters (Haiku). With the local model, LM Studio may not be running, or has no chat model loaded | If the message names a step, do that. If the broker is not reachable: `cpg/infra/ccg-broker.sh start`. Settings, key and credit are for the owner. Or use an exact form from the anchor table, which needs no model |
| Answer is short but your anchor is Python | The flow notice applies | Check the callers by hand |
| `--fail-on` refused | It is only defined for impact and depends-on | Read the `tests-for-change`, `test-map` or `review` answer yourself |
