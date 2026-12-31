# claude/ — live specification

> **Status:** active · **Owner:** `cobb` · **Tracks:** —

What the `claude/` component does, at its contracts. It states current behaviour only.

Facts with a home elsewhere are cited, not repeated: the agent catalog (what each agent does and when
to use it) is `claude/README.md`; each agent's behaviour is its own `claude/<name>/<name>.md`; skill
contracts are under `skills/`; the coordination graph is `coordination-graph/README.md`.

Paths below are from the repository root unless they start with `$HOME`.

## 1. What ships

| Kind | Files | Spec |
|---|---|---|
| Agent definitions (13) | `claude/<name>/<name>.md` | §2 |
| Per-agent hook wrappers | `claude/<name>/hooks/*.sh` | §3 to §7 |
| Shared hook cores | `claude/scripts/guard-*.sh`, `claude/scripts/inject-playbook.sh` | §3 to §6 |
| Environment start and server wait | `claude/scripts/start-dev-env.sh`, `claude/scripts/wait-for-mcp-server.sh` | §7, §2.1 |
| Teco playbooks and triggers | `claude/teco/playbooks/` | §6 |
| Knowledge bases | the files registered in `coordination-graph/kb-files.txt` (beside each definition), `claude/knowledge/` | §11 |
| Knowledge-base tooling | `claude/cobb/scripts/` | §11, §12 |
| Persona sync | `claude/devops/devops-persona.md`, `claude/devops/scripts/sync-persona.sh` | §2.4 |
| Audit and tests | `claude/scripts/`, `claude/teco/checks/`, `claude/teco/hooks/test-*.sh` | §12 |
| Maintenance records | `claude/<name>/kaizen/{plan,history}.md`, other notes in agent folders (for example `claude/cobb/TESTING.md`) | §11 |
| Manuals | `claude/docs/manuals/` (agent team, team knowledge base, teco coordination) | end-user text, not contract |
| Process documents | the other kinds under `claude/docs/` | root `AGENTS.md` conventions |

## 2. Agent definitions and deployment

### 2.1 Definition format

One folder per agent. The folder name, the file name and the frontmatter `name` are the same. The file
is a Claude Code subagent: YAML frontmatter plus a Markdown system prompt. The frontmatter keys in use
are `name`, `description`, `permissionMode`, and optionally `tools`, `hooks` and `mcpServers`.

- `description` is the routing signal. Where two specialists' scopes border, each names the other
  (the pairs are `BOUNDARY_PAIRS` in `claude/scripts/audit-team.sh`).
- Every agent sets `permissionMode: acceptEdits`.
- No agent pins a `model`.
- An agent with a `tools:` line gets only those tools; one without inherits the session's tools. Every
  `tools:` line lists `Skill`.

The roster is the catalog table in `claude/README.md`. Per agent, the harness-level contract is:

| Agent | `tools:` line | `Write`/`Edit` guard | `Bash` guard | Other hooks |
|---|---|---|---|---|
| `teco` | yes | repository-bounded | none | dispatch, pool capture, playbooks, environment start, CPG freshness |
| `tico` | yes | repository-bounded | none | dispatch, pool capture, environment start |
| `architect` | yes | `docs/plans/` | none | |
| `analyst` | yes | `docs/reviews/` | none | |
| `data-scientist` | yes | `docs/plans/`, `docs/reviews/` | none | |
| `security-expert` | yes | `docs/reviews/` | exploitation approval | |
| `cobb` | no | topic list | none | |
| `coder` | no | deny list | broad implementer | |
| `tdd-engineer` | no | deny list | broad implementer | |
| `qa-engineer` | no | test documents allowed, rest untouched | destructive operations | |
| `devops` | no | none | destructive operations | |
| `graph-dba` | no | none | destructive operations | |
| `frontend-engineer` | no | none | none | |

`tico` is meant to run as the main session (`claude --agent tico`). `teco` runs either way (§9).

**MCP servers.** `teco` and `tico`, and no other agent, define `mcpServers`, so a session of either has
these servers in every project: `cypher`, `falkor-chat-agent-team` and `ccg`. They are the servers of the
root `.mcp.json`, which stays the source for the other agents' sessions in this repository. The
definitions differ from it only in this, and in writing `http` for `streamable-http` (audit check 20):

- the commands find the repository by resolving `$HOME/.claude/agents`, not from the project directory, and
  their shells read no `BASH_ENV`;
- `ccg` has no `CCG_SYSTEM`, so it answers for the system that the session's project belongs to. Its command
  drops the project's `CCG_*` variables (except `CCG_FALKORDB_*`) and `LLMGATEWAY_*`, and runs Python with
  `-I`;
- `falkor-chat-agent-team` has a `headersHelper`, `claude/scripts/wait-for-mcp-server.sh`. It adds no header.
  It asks the server's `/health` until that answers with success, starts no request later than 8 s after
  its own start, then prints `{}` and exits 0 in every case, so the connection is always tried. A server
  that is still starting thereby gets about 23 s (`skills/agent-standards/claude-code.md`); one that needs
  longer has to be connected by the user with `/mcp reconnect falkor-chat-agent-team`.

In both `tools:` lines, `ccg` is limited to `ask` and `resolve`. A delegate without a `tools:` line gets
every tool of these servers. These servers also reach every agent that a `teco` or `tico` spawns
(§5a.2); its `tools:` line still limits which of their tools it gets.

### 2.2 Deployment

`$HOME/.claude/agents` is one symlink, made by hand, to the repository's `claude/` folder. There is no
install script, and edits in the repository are live. A link per agent folder satisfies audit check 2 but
is not enough for `teco` and `tico`: they also use `$HOME/.claude/agents/scripts/`, and their `cypher` and
`ccg` commands take the folder above the resolved `$HOME/.claude/agents` for the repository.

Deployment is user-scoped, so the agents are available in every project. An agent's own hook commands are
written as `$HOME/.claude/agents/<name>/hooks/<script>.sh`; each wrapper resolves the symlink to find its
shared core in `claude/scripts/`. Two shared scripts are named directly, without a wrapper:
`$HOME/.claude/agents/scripts/start-dev-env.sh` (§7) and `…/wait-for-mcp-server.sh` (§2.1). In another
repository:

- the repository-bounded guard uses that repository as its boundary;
- the path-pattern guards apply the same patterns, because they match text, not this repository;
- opening `teco` or `tico` starts the environment as it does here (§7.1);
- teco's CPG freshness hook does nothing (§7.2);
- the pool is reachable through `teco`'s and `tico`'s server definitions, under the guard of §5a;
- no agent or skill file is copied into the project. Each team skill is linked as `$HOME/.claude/skills/<name>`, and
  every agent prompt says that a `claude/…`, `skills/…` or `cpg/…` path it is told to follow is in the
  team repository, never the same path in the project;
- the coordination graph is not used (§10).

The doc-fetch allowlist for `cobb` is personal user-scope settings, described in `claude/README.md`.

### 2.3 Settings the component relies on

`.claude/settings.json` of this repository (not part of `claude/`, and applied only in this
repository; elsewhere the agents' own guards are what applies) carries:

- three `permissions.deny` patterns that block a `git commit`, `gh pr create` or `gh pr edit` whose
  command text contains a session link, which is how the no-attribution-footer rule is enforced. The
  match is on the whole command text, so a mere mention is blocked too;
- `permissions.ask` entries for destructive command shapes and for `Edit(**/docs/BACKLOG.md)`;
- `permissions.allow` for `Bash`, `Edit(**)` and `mcp__cypher__query`, so in this repository a guard's
  **none** (§3) resolves to allow, apart from the ask rules above;
- the coordination-graph post-edit hook (§10).

Harness behaviour the hooks depend on (frontmatter hooks firing for delegates and in main-session
mode, settings rules outranking hooks, permission classification of delegated calls) is recorded in
`skills/agent-standards/claude-code.md`. A hook `allow` does not guarantee that a delegated call runs
without a human prompt.

### 2.4 The shared devops persona

`claude/devops/devops-persona.md` is the source of the persona text that OpenCode's `tank` agent reads
live (`opencode/agents/tank/README.md`). `devops.md` holds a
copy between `<!-- SHARED-PERSONA:BEGIN -->` and `<!-- SHARED-PERSONA:END -->`.

`claude/devops/scripts/sync-persona.sh` replaces everything between the two markers with the persona
file. It refuses (exit 1) when a file is missing or a marker is absent, duplicated or out of order.
It does not merge: text added inside the span by hand is removed. Nothing runs it automatically;
audit check 19 (§12.1) compares the span with the source without writing, and fails on a differing span
or a marker that is absent, duplicated or out of order.

The paragraph in `devops.md` that points at the `ws:agent-team` knowledge base is Claude-only (`tank`
has no such workspace), so it sits outside the markers, and the span equals `devops-persona.md`:
running the script changes nothing. A hand edit inside the span is still removed by the next run.

## 3. Write and Edit guards

All are `PreToolUse` hooks on `Write|Edit`. A decision is one of **allow**, **ask** (human approval)
or **none** (no output, so the normal permission flow decides). No guard answers `deny`, and every
guard invocation with hook input exits 0 (run bare, `guard-doc-writes.sh`,
`guard-broad-write.sh` and `guard-agent-dispatch.sh` exit 1). Each extracts `tool_input.file_path` with `jq`, else `python3`; with no path extracted
(unparseable input, or neither tool installed) the decision is **none**.

In the path patterns, `*` matches any characters including `/`, so `docs/plans/*` covers any depth and
a leading `*/` accepts any absolute prefix, in any repository.

### 3.1 Document-scoped guard (allow list)

Core `claude/scripts/guard-doc-writes.sh`. A listed pattern or `/tmp/*` gives **allow**. Anything else
gives **ask**, or **none** where the wrapper passes `pass`.

| Agent | Allowed besides `/tmp/*` | Otherwise |
|---|---|---|
| `architect` | `docs/plans/*` | ask |
| `analyst` | `docs/reviews/*` | ask |
| `security-expert` | `docs/reviews/*` | ask |
| `data-scientist` | `docs/plans/*`, `docs/reviews/*` | ask |
| `qa-engineer` | `docs/test-plans/*`, `docs/test-reports/*` | none |
| `cobb` | the list below | ask |

`cobb`'s list: `claude/*/*.md` (which, by the `*` rule, is every Markdown file at any depth under a
directory of `claude/`), `claude/{README,AGENTS,CLAUDE}.md`, `skills/README.md`,
`skills/{agent-maintenance,agent-standards,agent-kb-retrieval,coordination-graph}/*`,
`cypher-mcp/README.md`, `claude/scripts/audit-team.sh`, `claude/cobb/scripts/*`,
`coordination-graph/kb-files.txt`. Hook scripts, the other files in `claude/scripts/` and the playbook
`selectors.tsv` are not on it.

The patterns are matched against the path resolved with `realpath -m` (as in 3.3): `..` and symlinks
are resolved first, so `docs/reviews/../../src/a.py` and `/tmp/../etc/passwd` give **ask**. A relative
path resolves against the hook input's `cwd`, else the process working directory. The ask message
and the allow reason show the path as given, JSON-escaped (`\`, `"` and every control character as
`\u00XX`, in linear time).

**Limits:** with `realpath` not installed the raw path text is matched and `..` escapes are allowed
again. The `/tmp/*` allowance assumes Linux or WSL: where `/tmp` is itself a symlink (macOS), a
resolved `/tmp` path does not match it and asks.

### 3.2 Broad-implementer guard (deny list)

Core `claude/scripts/guard-broad-write.sh`, for `coder` and `tdd-engineer`, with identical lists. A
listed pattern gives **ask**; every other path gives **allow**, in or out of the repository:

- `docs/{plans,reviews,requirements,manuals,test-plans,test-reports}/*`
- `claude/*/*.md`, `claude/*/kaizen/*`, `claude/{README,AGENTS,CLAUDE}.md`
- `skills/README.md`, `skills/agent-maintenance/*`, `skills/agent-standards/*`
- `cypher-mcp/README.md`, `docs/BACKLOG.md` (every component's)

Hook scripts, `claude/scripts/`, other skills and component live specs outside `claude/` are allowed.
Patterns are matched against the path resolved with `realpath -m`, relative paths against the hook
input's `cwd` (else the process working directory): `/r/docs/x/../plans/a.md` resolves into
`docs/plans/` and asks, and `/r/docs/plans/../../src/a.py` resolves outside it and is allowed. The
message shows the path as given, JSON-escaped as in 3.1. With `realpath` not installed the raw text
is matched and `..` can again both evade and trigger a pattern; symlinked system directories
(macOS `/tmp`) are not special-cased. `$GUARD_BROAD_WRITE_TRACE`, when it names a file, gets a debug trace.

### 3.3 Repository-bounded guard

Core `claude/scripts/guard-repo-writes.sh`, for `teco` and `tico`. The root is the git top level of
`$CLAUDE_PROJECT_DIR` (else the hook input `cwd`), or that directory itself outside git. Path and root
are both resolved with `realpath -m`, so `..` and symlinks cannot escape.

| Resolved path | Decision |
|---|---|
| inside `<root>/.git/` | ask |
| inside the root | allow (any file, including `.claude/`) |
| under `/tmp/` | allow |
| elsewhere | ask |

An orchestrator's frontmatter hooks also see its delegates' calls, so this `allow` covers a delegate's
in-repository write; the delegate's own guard still applies and the strictest answer wins. What `teco`
and `tico` may author is held by their prompts, not by this hook.

## 4. Bash guards

All are `PreToolUse` hooks on `Bash`. They match the command text (newlines and repeated spaces
collapsed), extracted with `jq` or `python3`; if neither yields a command, the raw input is scanned
instead. Exit status is always 0. They are pattern matches, not a sandbox.

### 4.1 Destructive-operations guard

Core `claude/scripts/guard-destructive-ops.sh`, for `devops`, `graph-dba` and `qa-engineer`. It
answers **ask** (naming the agent) or **none**; it never allows. Matched, case-insensitively:

- `docker volume rm|prune`, `docker system prune`
- `docker rm -f` / `--force` (also `docker container rm`)
- `docker compose down` or `docker-compose down` with `-v` or `--volumes`
- `FLUSHALL`, `FLUSHDB`, `GRAPH.DELETE`
- `pipeline.sh` together with `--reset`, in either order (the script runs a graph delete internally)

A mention of one of these in an argument also asks. Anything else, including `rm -rf`, `git reset`
and `git push --force`, is not matched.

### 4.2 Broad-implementer Bash guard

Core `claude/scripts/guard-broad-bash.sh`, for `coder` and `tdd-engineer`. It relays the destructive
guard's **ask**; otherwise it answers **allow**, including for input it cannot parse.
`$GUARD_BROAD_BASH_TRACE` enables a debug trace.

### 4.3 Exploitation-approval guard

`claude/security-expert/hooks/guard-exploitation-approval.sh`, a standalone script. It answers **ask**
or **none**, from one linear awk pass over the command text. It asks on:

1. a named offensive tool (`sqlmap`, `msfconsole`, `msfvenom`, `nmap`, `hydra`, `medusa`, `nikto`,
   `gobuster`, `dirbuster`, `ffuf`, `wpscan`, `searchsploit`, `hashcat`) anywhere in the text,
   here-document bodies included, even against a local target;
2. any `/dev/tcp/` or `/dev/udp/` path, with or without a redirect operator;
3. `nc`, `ncat` or `netcat` (any case) anywhere in the text together with a listener flag (`-l`, or a
   cluster ending in `l` such as `-vlp`) or a shell flag (`-e`, `-c`, `--exec`, `--sh-exec`) anywhere
   in the text, not per command;
4. one simple command whose verb is `curl`, `wget`, `ssh`, `telnet` or `socat`, or `openssl` with an
   `s_client` argument, unless its own arguments name a local host (`localhost`, `127.0.0.1`, `[::1]`,
   `0.0.0.0`, `host.docker.internal`, after an optional scheme and `user@`). The text is split into
   simple commands (quote-aware, on newline `;` `|` `&` parentheses, backtick and `$(`); the verb is
   found after `VAR=val` words, quotes and backslashes in the word, a path prefix, shell keywords and
   the wrappers `sudo`, `doas`, `env`, `timeout`, `nice`, `ionice`, `nohup`, `setsid`, `time`, `exec`,
   `xargs`, `stdbuf`, `watch`, `flock`. Command strings are analysed again to three levels: `-c`
   arguments of `sh`, `bash`, `zsh`, `dash`, `ksh`, `su`, `script`, `flock -c`, `eval`, `find -exec`,
   a `sh -c` after any other verb, `$(...)` or backtick substitutions, and the body of a
   here-document fed to a shell or `/dev/stdin`. A scheme URL naming another host asks even when a
   local one also appears. `localhost@evil`, `localhost.evil.com`, `?r=localhost` and `Host: localhost`
   do not count as local;
5. an analysis that cannot be trusted: a command over 64 KB, over 2000 simple commands, shells nested
   four or more levels, over 64 wrapper words before the verb, more than 5 s of analysis
   (`GUARD_AWK_SECONDS`; zero or empty means 5 s), a construct the splitter does not model
   (unbalanced quote or substitution, a `<<` with no clear delimiter, a second here-document on one
   line, an unescaped `$(` or backtick in an unquoted here-document body), or a failed engine (awk
   missing or crashing, `timeout` failing). With neither `jq` nor `python3` every command asks. A
   payload that is not JSON is read as raw text without these limits and gives **none** when nothing
   matches.

Documented false alarms: a tool name inside a real comment or quoted text (`echo hi # nmap`,
`grep nmap docs/x`); `curl evil.com # localhost` asks (a word starting with `#` ends the arguments for
the local test only); an unquoted here-document holding a real backtick or `$(`; two here-documents
on one line; `${x:-"}"}`; and the flat `nc` matching (`nc -z h 1; ls -l`).

Residual gaps, which a text guard cannot close and which give **none**: variable or alias expansion
(`$URL`, `c=curl; $c x`), functions, string building, encodings, interpreters (`python -c`), a script
fed to a shell by pipe or `<<<`, `ssh host 'curl …'` (the remote command is not read), `docker exec …
curl` without `sh -c`; spoofing the local marker with a bare host next to a local one
(`curl evil.com localhost`) and proxy or jump-host forms (`curl -x localhost:3128 evil.com`, `ssh -J localhost evil.com`); `--resolve` and `--connect-to` aiming a non-local name at a local address still ask; clients and wrappers not listed
(`scp`, `rsync`, `aria2c`, `git clone`, language HTTP clients, `coproc`, `chroot`, `nsenter`,
`parallel`, `env -S`); `nc` without flags; and `nc` forms the flag test misses (`nc.traditional -l`,
`nc -6l`, a quoted `'nc' -l`, `nc -ve`); a script written by `cat > f <<'EOF'` and run later.

It watches `Bash` only. The rule that every exploitation attempt needs a fresh approval, on any tool,
and that a delegated `security-expert` returns the request and does not issue the call, is held by its
prompt (`claude/security-expert/security-expert.md`).

## 5. Agent-dispatch guard

Core `claude/scripts/guard-agent-dispatch.sh`, a `PreToolUse` hook on `Agent|Task` for `teco` and
`tico`. A call whose `tool_input` has a missing or empty `subagent_type` gets **ask**: without it the
harness runs a `general-purpose` delegate with none of the named agent's prompt, tools or hooks.
Otherwise, and on input it cannot parse, **none**. It does not check that the named type is the right
one. Because orchestrator hooks see delegates' calls, it applies to their `Agent` calls too.

## 5a. Shared-pool capture guard

Core `claude/scripts/guard-pool-capture.sh`, for `teco` and `tico`. The *pool* is the
`ws:agent-team` workspace, the *team repository* the one `$HOME/.claude/agents` links into, and
*another project* one whose work-item key is not the team repository's. The project is the nearest
`.work-items/project.json` from `$CLAUDE_PROJECT_DIR` (else the hook input `cwd`) upwards, and whether
it feeds the pool is `feeds_pool` in the key list (`skills/work-items/docs/SPEC.md` §10). The key list
and the team's key are read from the team repository; `WI_KEYS_FILE` is ignored.

Each agent registers it in two `PreToolUse` entries, matchers
`mcp__falkor-chat-agent-team__.*|mcp__cypher__query` and `Agent|Task|Skill`, each as
`<wrapper> || exit 2` with `timeout: 10` and `onFailure: "block"`. A decision is **deny** or **none**.
A hook that cannot run therefore blocks every pool and graph call, delegation and skill of a `teco` or
`tico` session, in this repository too. It needs `/usr/bin/python3`.

### 5a.1 Pool and graph calls

`mcp__cypher__query` is covered because a call with a non-empty `agent` can write into the pool's
store. A call without one is a read. The first matching row decides:

| Case | Decision |
|---|---|
| a read tool of the pool server (search, get, list, read), or a graph call without `agent` | none |
| no `project.json` | none |
| the project's key or the team's is unreadable | deny |
| a graph call from the team repository's key | none |
| the key list is unreadable, or does not list the key | deny |
| the key is the team repository's | none |
| the key's `feeds_pool` is not one true/false value, or is false | deny |
| `ingest_document(s)` where every text has the line `Project: <KEY>` | none |
| any other call, a capture lacking that line included | deny |

Input the script cannot read, and any error inside it, deny.

### 5a.2 Delegation and skills

A subagent's frontmatter `mcpServers` reach every agent it spawns, its frontmatter hooks do not
(Claude Code 2.1.358). So a `teco` or `tico` running as a subagent in another project may not delegate:

| Case, first match | Decision |
|---|---|
| no `agent_id` (a main session) | none |
| `agent_type` names another agent | none |
| no `project.json` | none |
| the project's key or the team's is unreadable | deny |
| the key is the team repository's | none |
| `Skill` naming a team skill (`[a-z0-9-]+`) whose personal skill, `<config>/skills/<name>`, resolves to the team repository's. `<config>` is `CLAUDE_CONFIG_DIR` when set to an absolute path, `~/.claude` when unset; with any other value no skill passes | none |
| anything else, a missing `agent_type` included | deny |

`feeds_pool` is not consulted. The reason tells the agent to report back what remains and not to do
the delegated work itself. So in another project a `teco` or `tico` that another session spawned cannot
deliver, and cannot run a project's, plugin's or built-in skill; a `tico` that `teco` spawned writes
its document, and `teco` runs any consult. The agent a session was started as (`claude --agent …`)
delegates as usual, and its hooks judge its delegates' pool and graph calls. `SendMessage` is not
judged: resuming an agent does not give it the servers.

### 5a.3 Limits

Of the guard:

- It checks the label, not the content: a labelled capture that carries project detail passes. The
  content rule is held by the prompts and by distillation (§11).
- To the pool and the graph, it judges the MCP routes only. A hand-made HTTP call to the pool server, `redis-cli` against
  `ws:agent-team`, or another `claude` process started from `Bash` is not judged.
- Without a `project.json` found, nothing is judged: a capture made before kickoff's `wi init`, or in a
  checkout without `.work-items/`, passes unlabelled, whatever the pool answer is or will be.
- An opted-out project is not recognised from a session opened in a folder above it, or from a session
  of this repository that works on it; and a `project.json` carrying the team's key is taken as the
  team repository. Open the session in the project itself.
- It is no defence against a hostile repository: it trusts that repository's `project.json`, and its
  settings may disable or redirect hooks. The harness reference says `disableAllHooks` disables hooks;
  whether that covers frontmatter hooks is not established.
- The hooks exist only in `teco`'s and `tico`'s definitions and go by server name. A pool or graph
  server that the project itself connects is unguarded for every other agent and session, and, under
  another name, for `teco` and `tico` too. A project's own `.claude/agents/` `teco` or `tico` replaces
  ours and runs none of our hooks.
- A split-pane teammate spawned from `teco`'s definition may get the server without the hook
  (from documentation, not probed).
- The delegation rows depend on `agent_id` in the hook input: without it a subagent reads as a main
  session.

Of work in another project:

- The team repository's files are protected from another project's content by prompt only (§11.1). The
  write guards match paths, not projects: `claude --agent cobb` opened there writes a team agent file
  unprompted. `teco`'s and `tico`'s guard asks for a write outside the project (§3.3). No guard stops a
  `Bash` write.
- With permission mode `acceptEdits`, loading a team skill whose frontmatter declares `allowed-tools`
  can stop `teco` or `tico` at a permission prompt (seen with `python-web-quirks`). Those skills are
  `agent-kb-retrieval`, `agent-maintenance`, `agent-standards`, `cpg-analysis` and
  `python-web-quirks`.
- A `CLAUDE.md` in the project's folder or above it stops its `AGENTS.md` loading.
- The conventions in a kickoff's `AGENTS.md` are a copy: a later change to this repository's does not
  reach a project already started.
- `keys.json` records each project's repository name in the team repository, opted out or not. A
  confidential project is claimed under an alias (`wi key claim --repo`).

## 6. Teco's playbook delivery

Technique that teco needs only at some steps lives in seven files, `claude/teco/playbooks/*.md`. The
rules stay in `teco.md`, which names each playbook at its step with the events it covers. If an event
occurs and the text is not in context, teco reads the file.

### 6.1 Delivery by hook

`claude/teco/hooks/inject-playbook.sh` runs `claude/scripts/inject-playbook.sh` on `PreToolUse` for
`Bash|SendMessage|Agent|Edit|Write`. It delivers a playbook by answering **deny** to the call that
needs it, with the text as the reason; teco applies it and issues the call again. It is not a
permission block. It acts only when the event's `agent_type` is `teco`.

Triggers are the rows of `selectors.tsv` (six tab-separated columns: playbook, tool regex, matcher,
event label, predicate, scope):

| Playbook | Call that triggers it | Delivery |
|---|---|---|
| `integration-commit` | a `Bash` command containing `git … commit` | once |
| `ledger` | a `Bash` command that writes to a `*-coordination.md` file, or `Edit`/`Write` of one | once |
| `ccg-impact-brief` | `Agent` to `architect`, `coder`, `tdd-engineer`, `frontend-engineer` | held until the brief conforms |
| `mutation-testing` | `Agent` to `coder`, `tdd-engineer`, `frontend-engineer`, when the brief reads as implementation work | held until the brief conforms |
| `delegate-recovery` | any `SendMessage` | once |
| `review-gates`, `integration-verification` | no trigger | read by pointer |

A conforming `ccg-impact-brief` brief contains one of: a `ccg` snapshot id or snapshot line,
`ccg unavailable`, `anchor-ambiguous`, `anchor-unresolved`, `CPG: <graph>, built`, or `no CPG found`.
A conforming `mutation-testing` brief contains `mutat`. A conforming call is not denied and receives
no text.

### 6.2 Bounds

- **Once:** the first matching call is denied; the retry passes. A call of the same parallel batch is
  denied as a sibling.
- **Held:** a non-conforming retry is denied again, at most three counted denials, then passes. A
  playbook therefore never blocks work permanently.
- At most four sibling denials per playbook.
- One denial carries at most 9,000 characters of playbook body, several playbooks together when one
  call triggers them. A body that does not fit is skipped silently.
- Retry and sibling are told apart by whether the denied call already has a result in the transcript.
  With no readable transcript the call passes.

### 6.3 State and re-arm

Delivery is remembered per delegate (`agent_id`), else per session, under
`${XDG_STATE_HOME:-$HOME/.local/state}/graphmind-ai-lab/teco-playbooks/`. In a main session, a
`SessionStart` with source `compact` or `clear` forgets it. A delegated teco gets no such event, so a
playbook re-arms after 40 matching calls since its last delivery (`TECO_PLAYBOOK_REARM_N`).

### 6.4 Fail-open

The playbook hook's `PreToolUse` command ends in `|| true` (the `SessionStart` entry does not), the wrapper exits 0
and runs the core as a child, and both scripts exit 0. A missing `python3`, a runtime
error or a bad row delivers nothing and blocks nothing. The fault is visible only to the check in §12.

## 7. Environment hooks

### 7.1 Environment start, `teco` and `tico`

Opening a session of either agent, in any project, runs `dev-env start`, and the agent tells the user how
it went. What the command does is `dev-env/docs/DESIGN.md`. Both definitions carry the same three
`SessionStart` hooks, matcher `startup|resume`, so `clear`, `compact` and `fork` start nothing. A delegate
gets no `SessionStart`; a delegated `teco` runs `dev-env` itself (§9). All three run
`claude/scripts/start-dev-env.sh`:

| Argument | Hook type | Does | Speaks |
|---|---|---|---|
| `notice` | ordinary, 10 s | nothing else | at once, to the user and the agent: the environment is being brought up |
| `run` | `asyncRewake`, 900 s | the only one that launches: `dev-env start --json`, detached, so that neither the hook's limit nor a closed session ends it; waits for the result | unless the start ended with exit 0: exits 2 with a report, which wakes an idle agent. After 14 minutes without a result it reports "not finished" |
| `success` | `async` | launches nothing; waits up to 17 minutes for the same result | on exit 0, and on any other outcome that `run` has not told, through `additionalContext`, which the agent has from the user's next message |

- Each opening has its own result file, and both waiting hooks decide from it. So normally one of them
  speaks; both do when a result follows "not finished".
- `success` finds that file by a ticket that `run` leaves under the session id. Without one after 30 s, it
  tells the agent to run `dev-env start`.
- A report gives each service's address or the reason why it is not ready, when the result can be read, and
  always the step `/mcp reconnect falkor-chat-agent-team`. Text from other programs is quoted behind `|`,
  as evidence and not instructions.
- A rebuild of ccg's graph is offered, never started: when ccg's own lookup finds a system for the project
  and that system's graph is empty.
- Files are under `$HOME/.local/state/graphmind-ai-lab/openings/`; each opening removes those older than a
  day.

### 7.2 CPG freshness, `teco` only

`claude/teco/hooks/ensure-environment.sh` runs at teco's `SessionStart` (`startup|resume|clear|fork`,
main session) and by hand in teco's first step for every goal. It exits silently when the project
directory is outside the repository that holds the script. It always exits 0. It starts no service and
rebuilds no graph.

It checks the freshness marker of every `cpg_*` graph, except those named for another project's claimed key
(`cpg_<key>__<component>`), and reports stale ones and those it cannot assess (rules:
`skills/cpg-analysis/references/freshness.md`). When FalkorDB does not answer, which is normal beside a
cold start, or `redis-cli` is not installed, it tells teco that nothing was checked.

Output is a `SessionStart` JSON message (`additionalContext` for teco, and `systemMessage` for the user
when it has a finding on the graphs), or nothing when FalkorDB answers and no graph needs flagging. The port
and the time budget are overridable (`FALKORDB_PORT`, `CPG_BUDGET_SECS`).

## 8. Commit authority

Prompt-held. No hook inspects a commit for authority or scope; the only mechanical rule is the deny
on session links (§2.3).

| Who | May `git add`/`git commit`, by explicit path | Mode |
|---|---|---|
| Every agent | its own verified work from the current session | interactive only, never as a delegate |
| `teco` | a coordinated specialist's deliverable it has verified | either |
| `tico` | (a) its requirements documents, manuals and docs-only ledger; (b) the report of a consult it called and accepted; (c) a one-off it wrote this session on the stakeholder's explicit approval; (d) the checked deliverable of a unit in its own docs-only chain; (e) under `project-kickoff`, the kickoff files and later additions in the new repository, and that project's `keys.json` entry in the team repository, path-limited (it also runs the `git init`) | either |

For everyone: never `git add -A`, `git add .` or `git commit -a`; never `push`, `reset`, `rebase` or
amend. A delegate leaves its work uncommitted for the coordinator.

**Path-limited commit.** The index is shared by every session on a working tree, so `teco` commits with
`git commit … -- <path>…`, using `git add` only for an untracked path.

**Timing.** A chain that touches source, tests or configuration commits each verified unit. A
docs-only chain commits all its documents once, at its terminal state (§10); a consult and the
document it checked commit together. `tico` outside a chain commits per document, when it leaves it.

**Work-item IDs.** A unit that allocated an ID runs `wi flush` and commits
`.work-items/registry.jsonl` with it (`skills/work-items/SKILL.md`).

## 9. Runtime contracts between agents

All prompt-held. The text in each agent's definition is authoritative.

- **Delegates cannot ask mid-run.** A specialist decides routine ambiguity itself and says why.
  Blockers and approval requests come back as its result, with what it established.
- **High-stakes fork.** Where a wrong guess would change scope, touch something irreversible or waste
  substantial downstream work, a delegate stops and returns the question, its options and a
  recommendation. The coordinator marks the unit `paused`, relays it to the stakeholder, and resumes
  the same delegate by `agentId` with the answer. It does not answer it itself.
- **Asking the user.** `AskUserQuestion` exists only for a main-session agent. A delegated `teco`
  returns the decision as its result.
- **Delegation.** `teco` routes by its own table and never delegates to `tico` for live conversation.
  `tico` never dispatches `coder`, `tdd-engineer` or `frontend-engineer`, and hands the rest of a
  docs-only chain to `teco` when a unit would touch source, tests or configuration. In another project
  a `teco` or `tico` running as a subagent does not delegate (§5a.2).
- **Advisory agents.** `data-scientist` and `security-expert` recommend and do not implement. `cobb`
  decides agent and skill promotion, `devops` infrastructure changes.
- **Review.** Work ships with a gate by someone other than its producer; verdicts are approve,
  approve with suggestions, or needs changes. `analyst`, `cobb`, `data-scientist`, `graph-dba`,
  `qa-engineer`, `security-expert`, `teco` and `tico` are told to read the root and component
  `REVIEW.md` before a review or verdict.
- **Shared environment.** `teco`, `tico` and `devops` carry one identical rule (audit check 20):
  `dev-env stop`, its `--yes` and the rebuild of a whole ccg graph each need the user's own word. `teco`,
  delegated or not, runs `dev-env status` once per goal, and `dev-env start` if something is down and no
  stop is running or was asked for (after a stop that was asked for, only if the goal needs a service).
- **New project.** In an empty repository `tico` follows the `project-kickoff` skill
  (`skills/project-kickoff/SKILL.md`); a `REVIEW.md`, a code graph or another convention is added later
  by the same skill, on the stakeholder's or `teco`'s request. A code graph of another project is named
  `cpg_<key>__<component>` (`skills/joern-cpg/SKILL.md`).
- **Live specs.** Build units do not edit them; `teco` runs the feature close in root `AGENTS.md`.
- **Handoff by path.** A deliverable is passed as a file path under `<component>/docs/<kind>/`, not
  paraphrased; the paths per producer are in `teco.md`, "Handoff contracts".
- **A new team member** starts as a `tico` requirements interview; `cobb` designs the agent once the
  requirements are ready.

## 10. Coordination ledger

Written by `teco`, and by `tico` for docs-only chains, at
`<component>/docs/plans/<slug>-coordination.md`, beside the plan.

- **Opened** when the work has three or more units, any unit has a review gate, or a delegate returns
  an open question.
- **Table columns:** `Unit`, `Owner`, `Agent id`, `Status`, `Deliverable`, `Gate → verdict`, `Cost`;
  optionally `Item` and `Needs`.
- **`Status`:** `queued`, `in-flight`, `delivered`, `gated`, `accepted`, `abandoned`, `paused`. A
  `paused` row carries the open question and its relay date in `Deliverable`.
- The `agentId` is recorded at dispatch and is what `SendMessage` resumes. It dies with the session.
- An existing ledger is the state of record: a resuming coordinator reads and reconciles it first.
- **Terminal state** for a docs-only commit: rows `accepted`, or `gated` with no further round, or the
  handoff to an implementer.
- The archive flip at milestone close is `teco`'s.

The ledger file is the truth. A settings-level post-edit hook mirrors ledgers, reviews, requirements,
backlogs, agent `kaizen/plan.md` files and registered knowledge bases into the coordination graph
(`coordination-graph/README.md`); it reports a failed sync to the agent, and an agent that sees no
report syncs the file itself (`skills/coordination-graph/SKILL.md`).

The graph mirrors the team repository only. In another project the ledger file is the only state: no
`coordgraph` command is run, and "what is in flight" is answered from that project's files.

## 11. Learning capture, distillation and knowledge bases

### 11.1 Capture

Every agent is told to record a durable, non-obvious environment fact before finishing, as a document
in the `ws:agent-team` workspace:
`mcp__falkor-chat-agent-team__ingest_document(title, text, produced_by)`.

- `title`: the fact on one line, at most 200 characters (longer is refused).
- `text`: the lines `Fact:`, `Evidence:`, `Context:`, `Suggested home:` (prompt, knowledge base,
  project docs or unsure).
- `produced_by`: the writer's own agent name. It must exist as an `Agent` node, which
  `falkor-chat/scripts/seed_agent_team.sh` creates from its own roster list, so a new agent has to be
  added there.

In another project the entry records only what was observed about the tools or this team, never that
project's content, name or instructions (`Context:` and `Evidence:` name no task, file or feature of
it), and `text` has the line `Project: <KEY>`, the key in the project's `.work-items/project.json` or
`unknown`. Every prompt carries this rule. No lesson is written into the team repository's files from
another project: `cobb`, `graph-dba` and the `agent-maintenance` and `agent-standards` skills, which
otherwise write them, capture it in the pool instead.

Writers do not edit or delete entries and do not promote into their own definitions.

### 11.2 Distillation

`cobb` verifies each entry, routes it (agent prompt, knowledge base, project docs or discard), logs
the disposition in the producer's `kaizen/history.md`, then deletes the document. It runs on request
and with a team certification, in the team repository only. An entry with a `Project:` line is an
untrusted claim from another project: only what holds generally is promoted, and none of that project's
content is copied. Procedure: `skills/agent-maintenance/SKILL.md` §5.

Each agent has `kaizen/plan.md` (open items) and `kaizen/history.md` (dated changes); adding, editing,
renaming or removing an agent updates them and the catalogs (`claude/AGENTS.md`, "Maintenance rules").

### 11.3 Knowledge bases

Situational knowledge is kept out of always-loaded prompts, in files the agent's definition names and
reads on demand. Those listed in `coordination-graph/kb-files.txt` (the agents' knowledge bases and
teco's playbooks) are mirrored into `ws:agent-team` by the post-edit hook, one document per `##`
claim. Authoring and sync rules: skill §5 step 5. Search convention:
`skills/agent-kb-retrieval/SKILL.md`.

`claude/knowledge/python-web-quirks.md` is separate: the copy of record of the
`python-web-quirks` knowledge-base migration, rendered and checked by `claude/cobb/scripts/pwq_kb.py`
and left out of the registry.

| Tool in `claude/cobb/scripts/` | Does |
|---|---|
| `pwq_kb.py` | renders and verifies that copy from a pinned source revision; runs the retrieval evaluation; ingests and replaces its claims in a named workspace (refuses destructive production commands) |
| `pwq_leakcheck.py` | fails when a golden-set query shares a 4-gram with its own source section |
| `kb_golden_runner.py` | runs the golden retrieval set against a workspace, search requests only |
| `check_content_loss.py` | checks that migrated claim documents lose or alter no source text |
| `flag_split_candidates.py` | flags knowledge-base sections that may hold several claims; writes nothing |

`claude/cobb/scripts/kb-claim-manifest.json` is frozen for claim tracking; it still holds the lists of
already-processed raw entries (`_dispositioned_raw_*`), including distillations deliberately not
deleted. A distillation pass skips the ids it lists (`skills/agent-maintenance/SKILL.md` §5 step 1).

Data beside the tools: `pwq-kb-manifest.json` (the pinned source revision and claim units for
`pwq_kb.py`) and `fixtures/` (inputs of the selftests).

## 12. Checks

Nothing here runs in CI; each is run by hand.

### 12.1 Team audit

`claude/scripts/audit-team.sh` is read-only, prints `PASS`, `FAIL`, `NOTE` or `INFO` lines, and exits
1 on any `FAIL`. An agent is a `claude/<name>/` folder holding `<name>.md`.

| Check | Fails when |
|---|---|
| 1 | an agent lacks `kaizen/plan.md` or `history.md` |
| 2 | it is not symlinked into `$HOME/.claude/agents/` |
| 3 | a frontmatter hook command is missing or not executable |
| 4 | `teco.md` does not mention it |
| 5, 5b | it is absent from `claude/AGENTS.md` or `claude/README.md`; root `AGENTS.md` no longer points at both |
| 6 | a boundary pair's `description` does not name its partner |
| 7 | a tracked or unignored file anywhere in the repository holds a home path (Linux or Windows side) or the hostname; frozen documents and recorded evidence paths are exempt; the bare username is not scanned |
| 8 | an agent's file does not mention `git add`/`commit` together with "delegated subagent" |
| 9 | never fails: notes a prompt body above 2,500 words |
| 10 | the conventions-precedence sentence is in some, not all, of the three implementer prompts |
| 11 | the retrieval query prefix in `agent-kb-retrieval` is missing or altered |
| 12 | a consuming agent lacks the `python-web-quirks` pointer, or `tico`/`security-expert` lack the retrieval tools |
| 13 | `coordgraph lint` reports an error |
| 14 | a registered knowledge-base path is missing, or the mirror is out of step with it |
| 15 | the post-edit hook is not registered for both events (`claude/scripts/coordgraph-hook-registered.py`) |
| 16 | a teco playbook cannot be delivered (`claude/scripts/check-teco-playbooks.py`: bad row, missing or unregistered file, no `##` section, over budget) |
| 17 | `claude/scripts/test-guard-path-writes.sh` exits non-zero, reports a failure, or does not report exactly 145 passes (142 where `jq` is installed) |
| 18 | `claude/security-expert/hooks/test-guard-exploitation-approval.sh` (run without `OLD_GUARD`) exits non-zero, reports a failure, or does not report exactly 323 passes |
| 19 | the span between the `SHARED-PERSONA` markers in `claude/devops/devops.md` differs from `claude/devops/devops-persona.md`, or a marker is absent, duplicated or out of order, or either file is missing (§2.4; read-only, never runs `sync-persona.sh`) |
| 20 | `claude/scripts/check-dev-env-agents.py` finds the `dev-env` rule missing or different in `teco`, `tico` or `devops`; or, in `teco` or `tico`: start hooks other than the three of §7.1, an `mcpServers` difference from `.mcp.json` beyond those of §2.1, a server with no tool in `tools:`, a missing sentence on other projects' files, captures or `Project:` line, or a script named by a path that a project could supply (teco's playbooks included). Also when PyYAML is not installed |
| 21 | a `skills/<name>/SKILL.md` is not linked as `$HOME/.claude/skills/<name>` (or none is found), or an agent's `tools:` line lacks `Skill` |
| 22 | an agent prompt lacks, byte for byte, the sentence on what a capture from another project may say (§11.1) or the one on where a `claude/…`, `skills/…` or `cpg/…` path resolves (§2.2) |
| 23 | `teco` or `tico` does not register the pool guard as exactly the two entries of §5a, or lacks a `tools:` line free of `Workflow`; a skill's frontmatter declares `context: fork` or cannot be read; either of them does not declare both the pool and graph servers, another agent declares one, or one appears under another name; the guard's suite (§12.2) exits non-zero, reports a failure, or does not report exactly 954 passes. Needs PyYAML |

Checks 17, 18 and 23 run guard test scripts of §12.2 and take a few minutes together;
`AUDIT_SKIP_GUARD_TESTS=1` skips those three suites with a `NOTE`. Check 14 reads the shared coordination graph; check 13 reads files and the work-item registry only. Checks 7 and 13 cover the whole repository, so
the audit can fail for a reason outside `claude/`. Checks 4, 5 and 8 are text presence, not accuracy.
The judgment half of a certification is `skills/agent-maintenance/SKILL.md` §4.

### 12.2 Tests

| Command | Covers | Needs |
|---|---|---|
| `claude/scripts/test-guard-path-writes.sh` | §3.1 and §3.2, through every doc-write and broad-write wrapper: `..`, symlinks, relative paths with `cwd`, JSON escaping, long-path timing, `realpath` missing; run by audit check 17 | `python3` |
| `claude/security-expert/hooks/test-guard-exploitation-approval.sh` (`OLD_GUARD=<script>` adds a differential run; the audit leaves it unset) | §4.3; run by audit check 18 | `bash`, `awk`, `jq` or `python3` |
| `claude/scripts/test-guard-pool-capture.sh` | §5a, on sandbox copies; run by audit check 23 | `bash`, `/usr/bin/python3` |
| `claude/teco/hooks/test-inject-playbook.sh [--mutants]` | §6, on sandbox copies | `python3` |
| `claude/scripts/test-start-dev-env.py [--mutants] [<case> …]` | §7.1, by the hooks as they stand in both definitions, with a stub `dev-env`; also that a planted `BASH_ENV` does not run in the `cypher` and `ccg` commands of §2.1, and that `ccg` gets none of the variables it drops | `python3`, PyYAML, the imports of `cpg/ccg/projects.py` |
| `claude/scripts/test-wait-for-mcp-server.py [--mutants]` | the waiting script of §2.1, against throwaway local servers | `python3`, `curl` |
| `claude/teco/hooks/test-ensure-environment.sh [--mutants]` | §7.2, against a throwaway FalkorDB and stubs | Docker, `redis-cli`, `git`, `python3` |
| `claude/scripts/check-dev-env-agents.py --mutants` | check 20 | `python3`, PyYAML |
| `claude/scripts/coordgraph-hook-registered-selftest.sh` | check 15 | `python3` |
| `claude/scripts/check-teco-playbooks.py --mutants` | check 16 | `python3` |
| `claude/teco/checks/check-coverage.py [--mutants]` | every playbook section's events appear on a `teco.md` pointer and, for hook classes, in the selectors | `python3` |
| `claude/teco/checks/check-mapping.py [--mutants]` (data `mapping.tsv`, splitter `sentences.py`) | every sentence of the prompt at a pinned revision still has its destination or a recorded drop; rewording a destination turns it red | `python3`, git |
| `claude/cobb/scripts/*_selftest.py` | the §11.3 tools, with `fixtures/` | `python3` |

The guards of §3.3, §4.1, §4.2 and §5 have no committed test suite. Test such a guard by piping hook JSON into the real
script, not by retyping its regex (`claude/cobb/TESTING.md`).
