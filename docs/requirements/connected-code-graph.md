# Connected code graph — Feature Requirements

> **Status:** Ready for design · **Owner:** `tico` · **Tracks:** C-1001 (M10) · **Last updated:** 2026-12-17

## Intent

The stakeholder wants the team's code graphs (CPGs) to be **connected across boundaries**, so that a
question like "if I change this server API, which storefront screens are affected?" can be answered
end to end, not stopped where one language or component hands off to another.

The underlying goal is a **robust system that can be easily queried** over that connected view. The
trigger is the stakeholder's workplace, where cross-component breakages "happen all the time". The
system must work on **any codebase**, the workplace's included, with this monorepo as the first
proving ground.

The connected view must serve **five use cases**, and the stakeholder wants to make sure the team
actually benefits from each one:

1. **Impact mapping**: list everything a change affects.
2. **Root-cause analysis**: from a symptom or error message, build a tree of hypotheses to be
   evaluated further.
3. **Code review**: for a change under review, find its impacted callers and the like.
4. **Test coverage map**: what code tests reach, and what they don't.
5. **Security**: security analysis over the connected view.

## Problem & current state

- Only one CPG is loaded today: `cpg_falkorchat` (Python, `falkor-chat/server`, built 2026-10-15).
- CPGs are built one per component and, in practice, one per language. The current frontend
  (`salesperson/`, React/TypeScript) has no CPG. The earlier Python Streamlit frontend had one
  (`cpg_salesperson`), but that app was retired and its graph is no longer loaded. Frontend coverage
  lapsed through that history, not through any recorded decision.
- Even with a CPG per language, the graphs **do not link to each other**: when one component calls
  another over HTTP (or another protocol), there is no call edge between them, so impact or data-flow
  questions stop at that boundary.
- Today's single-graph `cpg-analysis` skill already carries recipes for four of the five use cases
  (impact, RCA, code review, test gap; `skills/cpg-analysis/references/`), and `security-expert` uses
  it for data-flow analysis. All of them stop at the edge of one graph, and the stakeholder's concern
  is that the team is not getting the full benefit of any of them.
- Context for the architect (not a requirement): the installed Joern ships a JS/TS frontend
  (`jssrc2cpg`), but every `cpg-analysis` recipe and schema note is verified only on `pysrc2cpg`-built
  graphs (`skills/cpg-analysis/SKILL.md`, `skills/joern-cpg/references/cpg-model.md`).

## Guiding principles

- **Prefer FalkorDB.** FalkorDB (and Cypher) is the default store and query language, consistent
  with the rest of this lab. The architect may choose otherwise, with a stated reason.
- **Prefer Joern for the per-language code map.** Joern CPGs, the team's current toolchain, are the
  default way to map the code inside each program. The architect may use something else, or
  something alongside, with a stated reason. Stakeholder note: Joern's control-flow and
  data-dependency relationships should be used to track impacts for all use cases, not only its
  call graph. Context (not a requirement): the installed Joern ships
  frontends for all seven FR-1 languages, but builds one program in one language at a time, so
  cross-program links (FR-2, FR-22), code→data links (FR-3), config (FR-5), runtime coverage
  (FR-14), and dependency/secrets findings (FR-15) need more than Joern alone. Team recipes are
  verified only on Python CPGs.
- **Extend by addition.** New languages, protocols, data stores and in-house conventions are added,
  never designed in. Every use case benefits from each addition automatically.
- **Correctness over speed.** A slower, complete, correct answer beats a fast, partial one. No hard
  response-time limits.
- **Foundation first.** Delivery may be phased, but the shared foundation (the connected view and
  how it is queried) and these principles are settled first, so the chosen architecture suits all
  five use cases rather than only the first phase.
- **Delivery preferences (stakeholder decisions, not design).** The system grows the existing
  `cpg/` component rather than starting a new one. Plain-language questions (FR-10) are part of the
  first delivery phase. Blind answer keys for evaluation are written by an isolated agent with
  read-only code access and no view of the system's rules or output, spot-checked by the
  stakeholder (for P3's data-links key, by an independent agent in the stakeholder's place).

## User stories

- **Impact:** as a developer about to change code, I want to list everything the change affects,
  across components, languages, data, wiring and tests, so that breakages elsewhere are caught
  before they ship.
- **RCA:** as someone facing a symptom or an error message, I want a tree of plausible causes
  traced through the connected code, so that I know what to evaluate first.
- **Review:** as a reviewer, I want a change's impacted callers (and other consequences) across
  boundaries, so that I review what the change really touches, not just the diff.
- **Test map:** as a developer or QA, I want to see which code is reached by tests and which isn't,
  across boundaries, so that test gaps are visible.
- **Security:** as a security reviewer, I want security analysis that follows code across
  boundaries, so that risks spanning several components are not missed.
- As `teco` coordinating a change, I want impact answers available to the specialists I dispatch at
  the points in the development flow where they apply, so that impact is checked as part of the
  normal flow rather than on request.
- As someone adopting this on a different codebase, I want to point it at that codebase without
  hand-describing how its parts connect, so that it works beyond this monorepo.

## Functional requirements

- FR-0 — Works on any codebase, not only this monorepo: nothing about this repo's layout, languages,
  or components is assumed. This monorepo is the first proving ground. Listing which repositories
  form a system (plus exclusions) is acceptable input; describing how the parts talk to each other
  is not.
- FR-1 — Every non-deprecated component's code is represented. Languages that must be supported:
  Python, TypeScript/JavaScript, Java, Kotlin, C#/.NET, Go, C/C++ (including Arduino `.ino`
  sketches, mapped as the C++ program they are, with a sketch's several `.ino` files treated as one
  program), plus shell scripts and structured config (JSON, YAML, TOML, Compose files).
- FR-2 — Wherever one component depends on another, the two sides are linked so a question can be
  followed across that boundary. Kinds that must be covered: REST/HTTP, gRPC/RPC, messaging/events
  (publisher ↔ consumer of the same queue/topic), shared libraries (library ↔ every consumer), and
  this repo's MCP tool calls. **Tests are linked too:** each test is linked to the code it
  exercises, across boundaries.
- FR-3 — Code is linked to the stored data it reads and writes: SQL databases (tables/columns,
  migrations included), graph databases such as FalkorDB (labels/relationships), and NoSQL stores
  and caches.
- FR-4 — Agent and skill scripts/hooks under `claude/` and `skills/` are covered and linked to the
  components they call.
- FR-5 — Config and wiring files that decide which component talks to which at runtime (`.mcp.json`,
  Compose files, start scripts) are covered and reflected in the links. An agent prompt that names
  a tool, and an example/template config, count as *possible* callers with that reason; code
  snippets inside documentation do not count.
- FR-6 — All five use cases are used inside the `teco`-maintained development flow wherever they
  apply, not only on direct request.
- FR-7 — The connected view is refreshed periodically ("every so often"); it need not track every
  commit. A refresh can be triggered by a schedule, on demand (a person, agent, or `teco`), by a
  staleness threshold (the code has moved on too far since the last refresh), or by a CI event. A
  full rebuild on each refresh is acceptable. How stale the view is must be knowable when it is used.
- FR-7a — If one repository or component fails to build during a refresh, the rest still refreshes.
  The failed part keeps its last good version, and every answer touching it says that part is older
  and why. A part that has **never** built is reported as "not mapped", and anything crossing into
  it is shown as *possible* with that reason.
- FR-8 — When an impact cannot be proven (e.g. a runtime-built URL, a dynamic import), it is still
  listed, marked as *possible* with the reason for doubt. Missing a real impact is worse than a
  false alarm. An impact that depends on two unreadable queries one after the other is not listed.
  **Status (2026-11-19):** met for impacts the walk can reach by call, link and wiring edges. **Not
  met** for flow-dependent impact (through data values, return values, arguments or control
  conditions) in languages whose flow analysis is off: the shipped fallback lists 9 of 28 on the
  4-anchor dev set (in-sample screen, pooled interval optimistic because items cluster), and every
  such answer carries a notice that flow-dependent effects "may be missing from this list". Closing
  it is measured on the held-out `flow` stratum at the AC-5 gate (see
  `docs/plans/connected-code-graph-p1-flow-fallback-result-ml.md`, `docs/plans/connected-code-graph-answer-spec2.md` §5.1).
- FR-9 — Whether analysis runs locally or uses hosted services (including LLMs) is **configurable**.
  Both must be supported. Each codebase has a default setting, and a single run may override it,
  except that a codebase set to local-only can never be overridden into using hosted services. When
  local-only applies, **nothing derived from the repositories** leaves the machine — source, names,
  paths, error messages, stack traces, dependency lists. "The machine" is an explicit, configured
  allow-list of local endpoints (e.g. LM Studio on the Windows host under WSL); anything not on it
  counts as hosted. Building a local-only codebase never downloads dependencies (it uses caches
  prepared in advance, or accepts less precise analysis without them). Only two outbound fetches are
  allowed under local-only: fetching each repository from its own git remote, and refreshing the
  vulnerability database as a separate, explicitly allowed job that never sees repository content.
  Codebases not set to local-only may download dependencies during builds, but only through a
  controlled outbound path, and no service that receives the code's import names is used unless
  explicitly allowed. Under local-only, an identity provider, a hosted repository-access check, or
  the optional PR add-on may be called only if each is named on the allow-list and receives nothing
  beyond repository names and the asker's identity. Local-only is **sticky**: any answer that touches a local-only repository is
  handled entirely locally; in a system containing any local-only repository, every model call,
  including interpreting the question, is local. A weaker local model may need more rephrasing
  of questions, but never changes the facts returned.
- FR-10 — For each use case, a person can ask in plain language and get a grouped answer
  (by component; confirmed vs. possible; the reason for each link). The answer can optionally be saved
  as a written report.

**Querying:**

- FR-16 — The connected view can be queried by four kinds of client: agents (through an MCP tool),
  people in plain language, automation/CI without a person in the loop, and power users writing raw
  queries for questions no built-in answer covers.
- FR-17 — A question can start from any of: a code location (symbol name, or file + line); a change
  (diff, commit range, or branch — a PR from a hosting service is an optional add-on); a contract
  point (API route/URL, gRPC method, queue/topic, table/ column or graph label, config key); or
  failure evidence (error message, stack trace, log excerpt, test name).
- FR-18 — Asking never requires knowing which component, language, or underlying graph the code
  lives in, nor the internal structure of the stored view. Only power users' raw queries (FR-16)
  touch those internals.
- FR-19 — The same question against the same snapshot — the same code **and** the same set of
  recorded confirm/dismiss decisions (FR-28) — returns the **same facts** (the listed impacts,
  causes, gaps, findings) for every client. Plain-language wording around them may vary. This
  includes RCA's ranking: the same failure evidence yields the same hypotheses **in the same order**
  (the ranking is a stated, repeatable score). Every answer publishes its **recipe** — the exact
  queries it ran plus the name and version of the algorithm that combined them — and for a raw
  query, "same facts" means re-running that recipe on the same snapshot reproduces them. "Same
  question" means the question **as the system understood it**: every answer opens with that
  interpretation, and an ambiguous question is answered with the possible readings rather than a
  silent guess. Every answer is stamped with the code snapshot and decision state it reflects.
- FR-20 — Every reported item carries its **full chain of evidence**: each link from the starting
  point to the item, with file and line at every step, so anyone can verify it.
- FR-21 — No fixed response-time budget: time may grow with the code's size and the depth of the
  analysis. Correctness takes priority over speed (Guiding principles). The one exception: raw
  queries (FR-16) run under a configurable time limit that protects the shared store; built-in
  answers are not limited.
- FR-22 — A system may consist of **many repositories** (e.g. a front end, several services and a
  shared library, each in its own repo). Links and answers cross repository boundaries exactly as they
  cross component boundaries.
- FR-23 — Questions run against the latest refreshed snapshot, **or the latest snapshot with a
  proposed change (diff/PR) overlaid**, so un-merged work can be checked for impact and reviewed.
  The number of concurrent change previews is capped (configurable, default 2; the oldest idle one
  is retired first).
- FR-24 — Answers respect the asker's repository access: an answer includes only repositories the
  asker may read. An impact in a repository they cannot read is reported only as "affected, no
  access", with no code shown. When an agent or CI job asks, the access that applies is that of the
  person who launched it, or of a configured service identity with its own grants. What is protected
  is **content** — code, file contents, internal names; the asker may learn that something there is
  affected and how much. Raw queries (FR-16) are available only to people who can read every
  repository in the system.
- FR-25 — Raw queries (FR-16) are read-only: they can never change the stored view. This is
  enforced by the database for the raw-query credential, not only by the tool in front of it.

**Trust in links:**

- FR-28 — A designated person (a named owner or reviewer of the repository concerned, listed in a
  CODEOWNERS-style file; identified by the OS user when local — honest users only — and by the
  company identity provider when hosted) can confirm a *possible* link (FR-8) or dismiss it as a
  false alarm, with a reason. The verdict and who gave it are shown in later answers, take effect
  **immediately**, and survive refreshes (including full rebuilds). For a link between two
  repositories, an owner of either side may give the verdict, and it is shown to both sides.
- FR-29 — A dismissed link is left out of normal answers but stays listable on request ("show
  dismissed"), with who dismissed it, when, and why. A verdict — dismissal **or confirmation** —
  **expires when the code at either end of the link changes** ("change" means the enclosing
  function or config entry): the link returns as *possible*, noting the earlier verdict, for a
  fresh one. When code is renamed or moved, or its signature changes in a language where that
  means the system cannot prove it is the same code (one that allows several functions with the
  same name), the link returns as *possible* without that note, and the old verdict stays listable.
  Where sameness is still provable, a signature change counts as an ordinary change and keeps the
  note. "Moved" means the code's full (qualified) name changed; a file move that keeps the same full
  name is an ordinary change.
- FR-30 — Recording verdicts is separate from raw queries, which stay read-only (FR-25).

**Extensibility:**

- FR-26 — Each language, protocol, and data store is an addable unit. Adding one never requires
  changing the core or the units already supported, and every use case (FR-11 to FR-15) and every
  query client (FR-16) works on it automatically, with no per-use-case changes. This holds within
  the shared vocabulary of concepts (calls, endpoints, topics, tables, …); a genuinely new concept
  is a deliberate, versioned core change.
- FR-27 — A team can describe its own in-house conventions (e.g. a homegrown RPC library or event
  bus) declaratively, without changing the system's code, and the matching links appear. This
  supplements FR-0: standard, widely used libraries and frameworks are recognized with no
  description at all.

**Use cases:**

- FR-11 — **Impact mapping:** given a code element or a change, list everything it affects.
  - Impact follows **calls, data flow and control dependencies** — e.g. a changed value flowing
    into other code, or a changed condition guarding other code — not only who calls whom. Where
    data flow and control dependencies are not available (shell scripts, config, weakly supported
    languages), impact falls back to who-calls-whom reach, every such item shown as *possible* with
    the reason.
  - Each item is marked **direct or indirect** and shows its **distance** (number of links) from
    the starting point. Distance counts only links between functions, components and data (tables,
    topics, config keys and the like); steps inside one function count as zero.
  - The list is **grouped** by repository and component, then ordered by distance, with confirmed
    items before possible ones. A component is a build unit (a package or service) by default; the
    repository list may name larger groupings to use instead.
  - The **reverse question** is also answered: "what does this code depend on?", with the same
    marking and grouping.
- FR-12 — **Root-cause analysis:** accepts any of an error message, a stack trace, a log excerpt
  (possibly spanning several services), or a plain-language symptom. Produces a hypothesis tree of
  candidate causes, each traced to the code involved and **ranked by a stated score, with its
  evidence** (the factors behind each rank are shown; no claimed probabilities).
  Evaluating the ranked hypotheses is left to a person or an agent.
  - Several pieces of evidence can be given **at once** (e.g. a stack trace, a log excerpt and a
    description), and they reinforce each other.
  - Candidate causes include **config values, code↔data schema mismatches and wiring errors**
    (wrong port, wrong topic), not only code — each traced to its file or entry.
  - Causes are traced **backwards through data flow and control dependencies** — where a wrong
    value came from, which condition chose a wrong branch — not only up the call stack.
  - **Recent changes** are evidence: code changed within a window set per codebase (its own setting,
    separate from the secrets-history window) is marked, with when it changed.
  - The tree always includes an explicit **"cause may lie outside the mapped code"** branch
    (infrastructure, environment, third parties) with the evidence pointing there, rather than
    forcing a code hypothesis.
  - The asker can mark hypotheses **ruled out or confirmed** and get a re-ranked, expanded tree.
    These marks apply to that investigation only; nothing persists.
  - When the evidence matches nothing in the mapped code, the answer says so, shows what was tried,
    and suggests what further evidence would help.
- FR-13 — **Code review:** given a change under review (normally un-merged, FR-23), list across
  boundaries:
  - its impacted callers and other affected code;
  - **broken contracts of every kind** — a renamed or removed endpoint, message topic, table/column
    or graph label, MCP tool, or shared-library signature — with every consumer of the old one;
  - **test impact** — the tests that exercise the changed code, and impacted code no test reaches;
  - **security impact** — security findings (FR-15) the change introduces or touches;
  - **config and wiring** — config, start-script and Compose entries that reference what changed.

  The answer focuses on what the change **introduces or makes worse**; issues already present in
  the affected code before the change are available on request ("show existing"). A finding is
  *worse* if its severity rises or a new source or entry point now reaches the same risky spot; test
  impact is *worse* if code that tests reached before is no longer reached, or newly impacted code
  is untested.
- FR-14 — **Test coverage map:** show which code is reached by tests and which is not, from static
  analysis (following calls and links) **merged with runtime coverage data from test runs where
  available**. Places where the two disagree are shown. Runtime data must be **per test** (which
  test ran which code), not only suite-wide totals. For a project that cannot supply per-test data,
  only static coverage is shown, marked "runtime data unavailable (needs per-test coverage)".
  - "Reached" is judged at **function level**.
  - Each test is marked by **kind**: unit, integration, or end-to-end.
  - A direct question answers **"which tests does this change reach?"**, so the right tests can be
    run for a change outside a full review.
  - Untested code is **ranked by a stated risk score** — how many entry points reach it, whether it
    is security-relevant, whether it changed recently, and its complexity — with the reason shown.
  - Runtime coverage collected on a different commit from the snapshot is **flagged as stale**,
    never silently merged.
- FR-15 — **Security:** findings that follow code across boundaries, covering: untrusted input
  reaching a dangerous operation (SQL, shell, file, eval) in another component; paths to sensitive
  operations or data that skip an authorization check; secrets in code/config or flowing into logs,
  responses, or other services; known-vulnerable dependencies, stating whether the vulnerable code
  is actually reachable — at package level always, and at function level where the advisory names
  the vulnerable functions; and **risky configuration** in config, Compose and start-script files
  (e.g. a database port exposed publicly, debug mode on, a privileged container). Secrets are also
  sought in the repository's **git history**, over a window configurable per codebase (last N
  months or since a date) — a secret committed and later removed is reported, with advice to rotate
  it.
  - Every finding carries a **severity** on a four-level scale (critical, high, medium, low) with
    its reason: vulnerable dependencies map from their advisory score (or the advisory's own stated
    severity when it has no score, otherwise *high*, with that reason shown); other kinds follow
    stated rules.
  - A designated person can confirm a finding or dismiss it as a false alarm, under the same rules
    as links (FR-28, FR-29): shown with who/when/why, listable when dismissed, expiring when the
    code at the finding changes. For a finding, that code is: the functions holding the source and
    the risky spot (injection-type), the config entry (risky configuration), the enclosing function
    or entry (secret), the manifest entry (vulnerable dependency), and the functions holding the
    entry point and the sensitive operation (missing authorization).
  - The system **never stores or shows a secret's value**: a secret is identified by its location
    and a fingerprint only, from which the value cannot be recovered even for a weak secret.
    Fingerprints need not be comparable with other secret-scanning tools'.

## Out of scope

- `deprecated/`: retired components are not mapped or linked.
- Tracking every commit: periodic refresh is enough (FR-7).
- Querying past snapshots or comparing two snapshots (FR-23 covers latest + a proposed change only).
  The exceptions are the secrets scan of git history (FR-15) and RCA's recent-changes window
  (FR-12).
- Fixing what it finds: the system reports impacts, causes, gaps and risks. It does not change code
  or open tickets.
- Device-specific links for Arduino sketches (serial/USB, Bluetooth), and any device-specific work to
  link a sketch to the services it talks to. For now a sketch is mapped on its own (FR-1). These
  links can be added later as new units (FR-26).

## Acceptance criteria

_All criteria were reviewed with the stakeholder on 2026-10-26 (decisions S1–S38, then the
remaining criteria in three groups). Targets marked provisional are ratified when the phase that
builds them has measured reality. AC-1 to AC-6 exercise impact mapping (FR-11)._

- AC-1 (HTTP) — Given this monorepo, when asked what changing a `falkor-chat` server endpoint used by
  the storefront affects, then the `salesperson/` code that calls it is listed.
- AC-2 (MCP + wiring) — When asked about changing a `falkor-chat` MCP tool, then its callers (e.g.
  `kiro/`, `mcp-monitor/` configuration) and the wiring files that connect them are listed.
  At P1 the MCP half is closed; the wiring half is carried to P2 (decision log 2026-12-16).
- AC-3 (code→data) — When asked about renaming a FalkorDB label, then every function that reads or
  writes it, in any component, is listed.
- AC-4 (scripts) — When asked about changing a `cypher-mcp` tool, then the agent/skill scripts and
  hooks under `claude/`/`skills/` that call it are listed.
  At P1 this is not closed: the held-out run listed 45 of 54 scripts items. It is carried to P2,
  with its wiring half (decision log 2026-12-15 and 2026-12-16).
- AC-5 (never miss) — Given a **frozen, blind** list of at least 75 known cross-boundary impacts in
  the proving repo (written before the system sees it, never used for development), every one
  appears in the answer **individually**, with its evidence, as confirmed or possible. At least 95%
  of items shown as *confirmed* are real, and wrong *possible* items stay at or under 4 per real
  impact listed (confirmed ones included), pooled across all test answers and also reported by
  distance (provisional; ratified or adjusted once the first phase has measured the real ratio). If
  any item is missed, each miss is fixed and the test is re-run on a **new** blind list, never the
  same one. For data impacts in P3 there is one held-out run and no fix-and-re-run: a miss is
  recorded "not met" and re-run on new items at P5.
  At P1 the gate claims only that the frozen engine listed every counting item of an untouched
  draw outside the named withheld shapes, with the withheld counts beside it, never "scripts
  recall"; hits count at any distance from the gold line. Closed **"not met at P1"**: the held-out
  run at `ac5-gate-1-r4` gave `fail` (101 of 110 scored items; http 26/26, mcp 30/30, scripts
  45/54); wiring and flow are withheld; the noise clause and the 95%-confirmed clause were not
  measured on held-out. Carried to P2, where the re-gate on a new blind list is an obligation
  (`docs/test-reports/connected-code-graph-p1-closure-report.md`, AC-5 row).
- AC-6 (doubt flagged) — Given planted links of named unprovable kinds (e.g. an address built at
  runtime, a topic read from config), each is shown as *possible* with its reason, and none is
  shown as confirmed.
- AC-7 (any codebase) — Given a second, unfamiliar multi-service codebase using at least two of the
  required languages and gRPC, messaging, and a SQL database, the system builds its connected view
  without anyone hand-describing how the parts connect, and AC-5 holds there too. The candidate is
  the OpenTelemetry demo; the system's configuration is frozen before first contact and the
  first-contact result is reported as-is. A third codebase, unseen by anyone building the system,
  is held back for a later final check.
- AC-8 (configurable) — A local-only codebase sends nothing derived from its repositories to any
  endpoint outside the local allow-list, even when a run requests hosted services, and an answer
  touching it alongside a hosted repository is handled entirely locally. In a system containing a
  local-only repository, every model call, including interpreting the question, goes to an
  allow-listed local endpoint. Building a local-only codebase downloads no dependencies; its only
  outbound traffic is fetching from its own git remotes, the separate vulnerability-database job,
  and any identity, access-check or PR service named on the allow-list, which receives only
  repository names and the asker's identity. A hosted-default codebase downloads dependencies only
  through the controlled outbound path. A codebase defaulting to hosted can be run locally by a
  per-run override. Re-checked as each phase adds outbound traffic; closed only when all of it is
  built.
- AC-9 (staleness) — Every answer states when the view was last refreshed and which decision state
  (recorded verdicts) it reflects (FR-7, FR-19).
- AC-9a (refresh triggers) — A refresh starts from each of the four triggers in FR-7.
- AC-9b (partial failure) — Given a refresh where one repository fails to build, the others are
  updated, and an answer crossing the failed repository states it is from the previous refresh and
  why. Given a repository that has never built, it is reported as "not mapped" and anything crossing
  into it is shown as possible with that reason (FR-7a).
- AC-10 (in the flow) — In a `teco`-coordinated change, the specialists' briefs/reviews at the
  applicable stages carry the impact answer for the code being changed.
- AC-11 (answer forms) — For each use case, a plain-language question returns a grouped answer,
  and the same answer can be saved as a markdown report.
- AC-12 (RCA) — Given a bug seeded in the proving repo whose cause lies in a different component
  from where it surfaces, then starting from each of the four input forms the true cause appears in
  the hypothesis tree, each hypothesis cites the code involved, and the ranking shows its evidence.
  Measured over at least 40 such planted bugs: the true cause is in the top 5 for at least 70% of
  them from an error message, stack trace or log, and for at least 50% from a plain-language
  symptom, and the ranking beats a "closest to the error first" baseline (targets provisional,
  confirmed in the phase that builds RCA). Additionally: a planted cause in a config value, in a
  code↔data schema mismatch, and in wiring each appears as a hypothesis traced to its file or entry;
  a planted cause reachable only by following a value backwards through data flow is found; a
  planted recent change in the window is marked as recently changed; every tree has an "outside the
  mapped code" branch; over the bugs that have both a stack trace and a log, giving them together
  puts the true cause in the top 5 at least as often as the better single input does, never ranks it
  below where the weaker single input ranks it for any bug, and ranks it higher than either single
  input alone for at least some bugs; marking the top hypothesis ruled out yields a re-ranked tree without it; and an
  error message matching nothing (no stack frame, and no exact or full-template match) returns an
  explicit "no match" with what was tried and what to provide next, while any weak matches are
  still shown, labelled "weak matches only" (FR-12). The 40 bugs include at least 20 that produce
  both a stack trace and a log, at least 5 each with a config, a schema-mismatch and a wiring cause,
  and at least 5 infrastructure failures outside the mapped code.
- AC-13 (review) — Given one planted, un-merged change of each contract kind (an endpoint, a
  message topic, a table/column or graph label, an MCP tool, a shared-library signature), each
  review answer lists the consumers of the old contract in other components, the tests that
  exercise the changed code and any impacted code no test reaches, any security finding the change
  introduces, and the config/wiring entries that reference it. A planted pre-existing issue in the
  affected code is left out of the answer and appears under "show existing" (FR-13).
- AC-14 (test map) — The map identifies production code reached by no test, including code only
  reachable across a boundary. When per-test runtime coverage data is supplied, it is merged in and
  static/runtime disagreements are listed; otherwise the runtime half is marked unavailable. Every
  test is marked unit, integration, or end-to-end. Asking "which tests does this change reach?" for
  a planted change lists every test that exercises the changed functions, with no missing test
  undisclosed, a disclosed share of at most 3 % of the truth tests, the 200-test cap alone at most
  1 %, and the state-coupled test class declared (decision log, Q-B, Q-C, Q-D); tests reached only through unproven links are marked possible, and per-test runtime data confirms
  them. Untested functions are ranked by a stated risk score with the reason shown, built from how
  many entry points reach the code, its security relevance, whether it changed recently, and its
  complexity. Runtime coverage collected on a different commit is
  shown as stale, not merged (FR-14).
- AC-15 (security) — Given at least 10 real and 10 look-alike-safe seeded cases of each of the five
  finding kinds in FR-15, at least one spanning two components, the real ones are reported and the
  false-alarm rate on look-alikes is reported. A vulnerable dependency's report states whether the
  vulnerable code is reachable, and a reachable one is **never** reported as unreachable. Every
  finding shows a severity with its reason. A secret committed and later removed within the
  configured history window is reported, and no secret value appears anywhere in any answer or
  stored view. A dismissed false-positive finding is left out of later answers, is listable, and
  returns after the code at the finding changes.
- AC-16 (clients) — The same impact question, asked by an agent through MCP, by a person in plain
  language, by a CI script, and by re-running its published recipe as a raw query, returns the same
  facts (FR-16, FR-19).
- AC-17 (starting points) — A question starting from each of the four groups in FR-17 (e.g. a file +
  line, a branch, a queue name, a stack trace) is answered without the asker naming a component,
  language, or graph (FR-18).
- AC-18 (evidence) — Every item in every answer shows its full chain of links, with file and line at
  each step (FR-20).
- AC-19 (multi-repo + overlay) — Given a system split across at least three repositories, an impact
  question about an un-merged change in one repository lists affected code in the others (FR-22,
  FR-23).
- AC-20 (access) — An asker without read access to one of those repositories sees its impacts only
  as "affected, no access", with no code shown. The same holds when the question comes from an agent
  or CI job launched by that asker, and that asker is refused raw queries (FR-24, FR-16).
- AC-21 (read-only) — A raw query that tries to change the stored view is rejected by the database
  for the raw-query credential, and the view is unchanged (FR-25).
- AC-21a (verdicts) — A designated person dismisses a possible link with a reason; later answers
  omit it immediately, "show dismissed" lists it with who, when and why, and it is still dismissed
  after a full refresh. After the code at one end changes and the view is refreshed, the link is
  back as possible, noting the earlier dismissal. A confirmation expires the same way. After code at
  one end is renamed or moved, or has its signature changed in a language with same-name
  functions, the link is back as possible without the earlier-verdict note, and the old verdict is
  still listable; a signature change in a language without them keeps the note. On a link between two repositories,
  an owner of either side can record the verdict, and both sides see it. A person who is not
  designated for that repository cannot record a verdict (FR-28, FR-29).
- AC-22 (extension) — Adding support for one more language or protocol, using only concepts already
  in the shared vocabulary, touches no existing unit and no use case, and all five use cases then
  answer across it (FR-26).
- AC-23 (conventions) — Given a codebase using an in-house messaging library, a declarative
  description of it, with no system code changed, makes publisher↔consumer links appear (FR-27).
- AC-24 (understanding) — Given about 100 realistic plain-language questions, in both English and
  Portuguese, at least 92% are understood correctly (the interpretation shown at the top of the
  answer is right), and every ambiguous one is answered with its possible readings rather than a
  guess (FR-18, FR-19; provisional target). The target applies to the model that actually
  interprets that codebase's questions (local in any system containing a local-only repository),
  so a local-only codebase needs a local model that reaches it; if none does, a lower local
  target is set once the first phase has measured it.
- AC-25 (impact shape) — Given a planted change whose effect travels through a data flow (a changed
  return value used two calls away) and through a control dependency (a changed condition guarding
  other code), both effects are listed. Every item is marked direct or indirect with its distance,
  grouped by repository and component, then by distance, confirmed before possible. Asking the
  reverse question, "what does this depend on?", for the same function lists its dependencies the
  same way (FR-11).
  **Status (2026-11-19):** the shape half (direct/indirect, distance, grouping, reverse question) is
  as specified. The control half is **not met** for flag-false flow: the shipped fallback does not
  list the guarded point in the general case (9 of 28 dev items listed; in-sample screen), and the
  answer says flow-dependent effects "may be missing from this list". Open until the held-out `flow`
  stratum reports; the stakeholder accepted this state on 2026-11-19.
- AC-26 (Arduino; later, not phase-blocking) — Given an Arduino sketch split across several `.ino` files, with no hand-written
  function declarations, its functions and the calls between its files are mapped, and an impact
  question about one of its functions lists its callers in the other files (FR-1, FR-11).

## Open questions

None.

## Decision log

- 2026-10-22 — Which outcome does fuller CPG coverage serve: frontend-internal impact checks, a
  cross-boundary view, or completeness? → **Cross-boundary**: "I want to connect everything together."
- 2026-10-22 — Prior-decision check: no requirement, plan, backlog item, or kaizen history records a
  decision for or against cross-language/cross-component CPG linking. This is a fresh request.
- 2026-10-22 — Which boundaries must be connected (offered: storefront→server HTTP, MCP clients→MCP
  servers, code→graph data, every component)? → **Every component**: every component in the monorepo
  gets a map, joined wherever one calls another. Edge cases still open: `deprecated/`, non-component
  code, and code→data links.
- 2026-10-22 — Borderline areas (offered: code→graph data, agent & skill scripts, `deprecated/`, config
  & wiring files)? → **In:** code→graph data, agent & skill scripts (`claude/`, `skills/`), config &
  wiring files (`.mcp.json`, Compose, start scripts). **Out:** `deprecated/`.
- 2026-10-22 — Trigger / who needs it? → Cross-component breakages "happen all the time where I
  work"; the goal is "a robust system that can be easily queried to enlist all impacts". The
  workplace mention may widen the target beyond this repo; logged as Open question 1, not assumed.
- 2026-10-22 — Target codebases? → **Any codebase**; this monorepo is the first proving ground.
- 2026-10-22 — Who asks? → Incorporated **where applicable into the development flow maintained by
  `teco`**.
- 2026-10-22 — How current? → **Every so often is fine**; per-commit tracking not required. FR-7's
  "staleness knowable" clause is carried over from the existing CPG freshness practice. Confirm at
  readback.
- 2026-10-22 — Uncertain impacts? → **Over-list, flag doubt** (FR-8).
- 2026-10-22 — Confidentiality? → **Local only; a local LLM is allowed**, no hosted services (FR-9).
- 2026-10-22 — Workplace languages? → **Java/Kotlin, C#/.NET, Go, plus Python and TS/JS** (FR-1).
- 2026-10-22 — Workplace connection kinds? → **REST/HTTP, gRPC/RPC, messaging/events, shared
  libraries** (FR-2, plus this repo's MCP).
- 2026-10-22 — Data stores for code→data links? → **SQL, graph (FalkorDB etc.), NoSQL/caches** (FR-3).
- 2026-10-22 — Answer form? → **Both**: conversational answer, optionally saved as a report (FR-10).
- 2026-10-25 — Readback revision by stakeholder: the connected view must serve **five use cases**:
  impact mapping, root-cause analysis (symptom/error → hypothesis tree for further evaluation), code
  review (impacted callers etc.), test coverage map, security (FR-11 to FR-15).
- 2026-10-25 — FR-1 gains **C/C++**.
- 2026-10-25 — FR-9 reversed: previously local-only with a local LLM allowed (2026-10-22). Now
  **local or hosted, configurable**. Out-of-scope "hosted services" line dropped; AC-8 rewritten.
- 2026-10-25 — FR-2 gains **links to tests**: each test is linked to the code it exercises.
- 2026-10-25 — RCA inputs? → **All four**: error message, stack trace, log excerpt, described
  symptom. Evaluation? → **Auto-ranked first** (likelihood + evidence), then a person or agent
  evaluates (FR-12).
- 2026-10-25 — Security finding kinds? → **All four**: cross-service taint, missing auth checks,
  secrets exposure, vulnerable dependencies with reachability (FR-15).
- 2026-10-25 — Coverage evidence? → **Static + runtime**, merged, disagreements shown (FR-14).
- 2026-10-25 — FR-9 configuration level? → **Per-codebase default plus per-run override**; a
  local-only codebase can never be overridden into hosted.
- 2026-10-25 — Readback response: phasing is acceptable, **but a strong foundation and principles
  come first** so the architecture suits every use case (Guiding principles). Stakeholder opened a new
  thread on how the view is queried. Readback not yet confirmed.
- 2026-10-25 — Who queries directly? → **All four**: agents via MCP, people in plain language,
  automation/CI, power users with raw queries (FR-16).
- 2026-10-25 — Is FalkorDB + Cypher fixed? → **Prefer FalkorDB**: the default, but the architect may
  deviate with a stated reason (Guiding principles).
- 2026-10-25 — Question starting points? → **All four groups**: code locations, changes, contract
  points, failure evidence (FR-17).
- 2026-10-25 — Must askers know component/language/graph/schema? → **No, never**; only raw queries
  touch internals (FR-18).
- 2026-10-25 — Same question, same snapshot? → **Same facts, wording may vary** (FR-19).
- 2026-10-25 — Evidence per item? → **Always, full chain** with file/line per step (FR-20).
- 2026-10-25 — Speed? → **Depends on use case** (FR-21). Budgets still to be set.
- 2026-10-25 — Response-time budgets (offered three sets)? → **None of them**: "no hard limit,
  depend on actual code and analysis depth, should prioritize correctness" (FR-21, Guiding
  principles).
- 2026-10-25 — Is RCA ranking order a fixed fact? → **Hypothesis set fixed, order may shift** (FR-19).
- 2026-10-25 — Span several repositories? → **Yes, many repos** (FR-22).
- 2026-10-25 — Queryable versions? → **Latest + a proposed change overlaid** (FR-23); past snapshots
  and comparisons out of scope.
- 2026-10-25 — Respect asker's access? → **Respect repo access**; hidden repos reported only as
  "affected, no access" (FR-24).
- 2026-10-25 — Raw queries? → **Read-only** (FR-25).
- 2026-10-25 — Extensibility? → **Plug-in, and no re-teaching**: every use case and client works on a
  new unit automatically (FR-26, Guiding principles).
- 2026-10-25 — In-house conventions? → **Yes, declaratively**, no system code changes (FR-27).
- 2026-10-25 — Refresh triggers? → **All four**: schedule, on demand, staleness threshold, CI event
  (FR-7).
- 2026-10-25 — One part fails to build? → **Keep last good, mark it** (FR-7a).
- 2026-10-25 — Full or incremental? → **Full rebuild fine** (FR-7).
- 2026-10-25 — Verdicts on possible links? → **Confirm or dismiss** (FR-28).
- 2026-10-25 — Dismissed links later? → **Hidden, recoverable** via "show dismissed" (FR-29).
  The expire-on-change option was not chosen; flagged as an open question.
- 2026-10-25 — Who records verdicts? → **Designated people** per repository (FR-28).
- 2026-10-25 — Dismissal expiry? → **Yes, expires when code at either end changes**; the link returns
  as possible, noting the earlier dismissal (FR-29). Open question closed.
- 2026-10-25 — Is the HOW Joern CPG? → Requirements had not named it. Stakeholder chose **Prefer
  Joern**: the default per-language code map, deviation allowed with a stated reason (Guiding
  principles).
- 2026-10-25 — Readback: **"no fixing" confirmed** (Out of scope). Not yet Ready for design. Before
  reviewing the acceptance criteria, the stakeholder wants `architect`, `analyst`, `graph-dba`, and
  `data-scientist` to review what was agreed and suggest an implementation architecture. `tico` runs
  this as a docs-only coordination (`docs/plans/connected-code-graph-coordination.md`).
- 2026-10-26 — Expert review delivered (plan v2, `-graph` and `-ml` notes, `analyst` review:
  approve with changes). Its 38 deduplicated stakeholder decisions (review §5, S1–S38) are being
  taken theme by theme, as the AC review.
- 2026-10-26 — S7: raw queries read-only enforced by the database credential itself? → **Yes**
  (FR-25, AC-21). `graph-dba` showed the existing query tool is not reliably read-only.
- 2026-10-26 — S1: what makes a raw query "agree" with an answer? → **Re-running the answer's
  published recipe (queries + algorithm name/version) reproduces the facts** (FR-19, AC-16). A raw
  query written from scratch may legitimately differ for multi-step answers.
- 2026-10-26 — S2: what counts as "the same question"? → **The question as the system understood
  it, shown at the top of every answer**; ambiguity answered with options (FR-19). How often wording
  is understood correctly is measured separately (S15).
- 2026-10-26 — S3: may RCA order shift between runs? → **No, the order is fixed too.** Supersedes
  the 2026-10-25 "set fixed, order may shift" answer, made when model-assisted ranking was expected;
  the ranking is now a deterministic score. Reopen only if an LLM re-ranker is deliberately adopted
  (FR-19).
- 2026-10-26 — S4: do confirm/dismiss decisions count as part of "the same snapshot"? → **Yes:
  same code and same decision state**, stamped on every answer (FR-19). Decisions can then take
  effect immediately without breaking consistency (see S23).
- 2026-10-26 — S6: what does repository access protect? → **Content only** (code, contents,
  internal names); existence and count of affected items may be shown (FR-24).
- 2026-10-26 — S5: who may run raw queries? → **Only people who can read every repository in the
  system**; others get the same facts through normal answers (FR-24, FR-16). No per-access-group
  filtered views.
- 2026-10-26 — S8: how is "never miss" judged? → **Frozen blind list (≥75), each impact listed
  individually with evidence; ≥95% of confirmed items real; false-alarm cap 4:1, provisional until
  phase 1 measures it** (AC-5).
- 2026-10-26 — S9: RCA quality bar? → **≥40 planted bugs; top-5 ≥70% (≥50% from a plain
  symptom); must beat "closest to the error first"; provisional** (AC-12).
- 2026-10-26 — S10: "ranked by likelihood"? → **"Ranked by a stated score, with its evidence"**
  (FR-12); calibrated probabilities would need hundreds of labelled incidents.
- 2026-10-26 — S11: testing doubt? → **Planted unprovable links of named kinds; all possible with
  reason, none confirmed** (AC-6).
- 2026-10-26 — S12: testing security? → **≥10 real + ≥10 look-alike-safe per kind; a reachable
  vulnerable dependency is never called unreachable** (AC-15).
- 2026-10-26 — S13: reachability depth? → **Package level always; function level only where the
  advisory names the functions** (FR-15).
- 2026-10-26 — S14: the "any codebase" test? → **OpenTelemetry demo, config frozen before first
  contact, first result reported as-is; a third codebase held back** (AC-7).
- 2026-10-26 — S15: test plain-language understanding? → **Yes, new AC-24: ~100 questions, ≥92%
  understood, ambiguity answered with options; provisional**.
- 2026-10-26 — S16: does a weaker local model change facts? → **No; it may need more rephrasing
  only** (FR-9).
- 2026-10-26 — S18: may local-only builds download dependencies? → **No; pre-provisioned caches or
  less precise analysis** (FR-9). Joern's Java/Kotlin/C#/Go readers can download, and Kotlin's
  sends import names to an online service (`analyst` review B4).
- 2026-10-26 — S19: mixed local-only/hosted systems? → **Local-only is sticky per answer** (FR-9 ×
  FR-22).
- 2026-10-26 — S17: what must not leave in local-only mode, and what is "the machine"? → **Strict:
  nothing derived from the repositories (source, names, paths, messages, stack traces, dependency
  lists); "the machine" is an explicit allow-list of local endpoints** (FR-9, AC-8).
- 2026-10-26 — S20: shell/config and prompts? → **Shell scripts and structured config added to FR-1;
  a prompt naming a tool is a possible caller** (FR-1, FR-5).
- 2026-10-26 — S21: example configs and doc snippets? → **Example/template configs are possible
  callers ("example config"); documentation snippets don't count** (FR-5).
- 2026-10-26 — S22: do confirmations expire? → **Yes, same rule as dismissals; "change" = the
  enclosing function or config entry** (FR-29).
- 2026-10-26 — S23: when does a verdict take effect? → **Immediately, surviving refreshes** (FR-28).
- 2026-10-26 — S24: rename/move/signature change? → **Link returns as possible without the
  "earlier verdict" note; old verdict stays listable** (FR-29).
- 2026-10-26 — S25: who are the designated people? → **CODEOWNERS-style file; OS user locally
  (honest users only), company identity provider when hosted** (FR-28).
- 2026-10-26 — S26: whose access applies to an agent or CI job? → **The launching person's, or a
  configured service identity's own grants** (FR-24).
- 2026-10-26 — S27: who may give a verdict on a cross-repository link? → **An owner of either side;
  shown to both** (FR-28).
- 2026-10-26 — S28: a part that has never built? → **"Not mapped"; anything crossing into it is
  possible** (FR-7a).
- 2026-10-26 — S29: runtime coverage granularity? → **Per-test detail required**, not only
  suite-wide totals (FR-14). Chosen over the recommendation (totals only).
- 2026-10-26 — S30: is a list of a system's repositories "hand-describing"? → **No, it is acceptable
  input**; describing how parts talk is not (FR-0, AC-7).
- 2026-10-26 — S29 follow-up: project without per-test data? → **Static coverage only, runtime
  half marked unavailable** (FR-14).
- 2026-10-26 — S31: what is a "PR"? → **Core takes diff, commit range or branch; PR is an optional
  hosting-service add-on** (FR-17).
- 2026-10-26 — S32: "never changes the core"? → **Within the shared vocabulary; a genuinely new
  concept is a versioned core change** (FR-26).
- 2026-10-26 — S33: concurrent change previews? → **Capped, configurable, default ~4, oldest idle
  retired first** (FR-23).
- 2026-10-26 — S34: where does it live? → **Grow `cpg/`** (chosen over the recommendation of a new
  `codegraph/` component).
- 2026-10-26 — S35: plain-language questions in phase 1? → **Yes** (chosen over the recommendation
  to defer; early people-facing value accepted with an early LLM dependency).
- 2026-10-26 — S36: who writes blind answer keys? → **Isolated read-only agent, spot-checked by the
  stakeholder**.
- 2026-10-26 — S37: question languages? → **English and Portuguese** (AC-24).
- 2026-10-26 — S38: supply counts-only workplace statistics? → **No.** Workplace-scale readability
  of the "could be any endpoint" fallback is checked only on the OpenTelemetry demo and this repo;
  the risk is accepted.
- 2026-10-26 — Consistency edits following S17/S23/S29/S31: AC-8, AC-14, AC-17 and AC-21a reworded
  to match; no new decisions.
- 2026-10-26 — AC review, AC-1 to AC-4: **accepted as written**. AC-2's "listed" includes a caller
  shown as possible (e.g. `mcp-monitor`'s example config, per S21).
- 2026-10-26 — AC review, AC-9 to AC-13: **accepted, with two additions**: AC-9 also checks the
  decision-state stamp (S4); AC-9b also checks the never-built "not mapped" case (S28).
- 2026-10-26 — AC review, AC-16 to AC-23: **accepted, with three additions**: AC-20 covers agent/CI
  askers and raw-query refusal (S5, S26); AC-21a covers confirmation expiry, rename/signature change,
  and cross-repository verdicts (S22, S24, S27); AC-22 is bounded by the shared vocabulary (S32).
  AC review complete.
- 2026-10-26 — What does a code-review answer include beyond impacted callers (the earlier
  "etc.")? → **All four: broken contracts of every kind, test impact, security impact, config and
  wiring affected** (FR-13).
- 2026-10-26 — Review answer: pre-existing issues? → **New or worsened only; pre-existing on request**
  (FR-13).
- 2026-10-26 — AC-13 scope? → **One planted un-merged change per contract kind**, checking all four
  review elements and the "show existing" split (AC-13).
- 2026-10-26 — Security gaps found on re-check → **all added**: dismiss false-positive findings
  (same rules as links), severity with reason on every finding, a fifth kind for risky
  configuration, secret values never stored or shown, and secrets in git history in scope (an
  exception to latest-snapshot-only) (FR-15, Out of scope).
- 2026-10-26 — Severity scale? → **Four levels with stated rules** (dependencies map from their
  advisory score). History window? → **Configurable per codebase** (FR-15). AC-15 widened to the five
  kinds and the new rules.
- 2026-10-26 — Impact gaps on re-check → **all added**: direct/indirect with distance, grouping by
  repository/component then distance (confirmed first), and the reverse "what does this depend
  on?" question. Impact follows calls, data flow and control dependencies; stakeholder notes that
  Joern's control-flow and data-dependency relationships should serve all use cases (FR-11,
  guiding principles).
- 2026-10-26 — Test-map gaps on re-check → **added**: "which tests does this change reach?", test
  kind (unit/integration/end-to-end), risk-ranked untested code, stale runtime data flagged.
  Granularity → **function level** (FR-14).
- 2026-10-26 — AC-14 extended (test kind, tests-for-a-change, risk ranking, stale data) and new
  AC-25 (impact shape: data-flow and control-dependency effects, direct/indirect, grouping, reverse
  question) → **accepted**.
- 2026-10-26 — RCA gaps on re-check → **all seven added**: config/schema/wiring causes, backward
  tracing through data flow and control dependencies, recent changes as evidence (own per-codebase
  window), an explicit "outside the mapped code" branch, combined evidence, ruled-out/confirmed
  feedback with re-ranking (this investigation only, nothing persists), and an explicit "no match"
  answer (FR-12, AC-12, Out of scope).
- 2026-10-26 — Expert round (`data-scientist`, `docs/plans/connected-code-graph-ml.md` §8) raised
  SQ1–SQ8 → **all eight recommendations accepted**: a failed AC-5 is fixed and re-run on a new blind
  list; the 4:1 ratio counts every real impact listed, pooled, also reported by distance; AC-12's
  "reinforce each other" becomes the three-part test (replacing tico's earlier reading, which a
  correct system could fail); "no match" means no stack frame and no exact or full-template match,
  with weak matches still shown; AC-14 lists every exercising test, none missing, unproven-link ones
  marked possible; untested-code risk is a stated score with complexity as a fourth factor; AC-24's
  92% applies to each codebase's default model; AC-12's 40 bugs have a guaranteed mix.
- 2026-10-26 — Expert round (`graph-dba`, `docs/plans/connected-code-graph-graph.md` §6.5) raised
  Q-R7–Q-R11 → distance counts only links between functions, components and data (steps inside a
  function are zero); preview default **lowered from about 4 to 2** (stakeholder chose the ~18 GB
  peak over a ~32 GB machine; supersedes the earlier "default about 4"); where flow is unavailable,
  impact falls back to call-level reach shown as possible; a component is the build unit by
  default, with optional named groupings; secret fingerprints must not be reversible, even at the
  cost of cross-tool comparison (FR-11, FR-15, FR-23).
- 2026-10-26 — Expert round (`architect`, plan v3 §2.5) raised V3-Q1–V3-Q5 → **all five
  recommendations accepted**: "worse" defined for findings and test impact (FR-13); a finding's
  verdict expires when the code at its source/risky spot, config entry, enclosing function or
  manifest entry changes (FR-15 × FR-29); in a system containing any local-only repository every
  model call, interpretation included, is local; under local-only the only outbound fetches are
  each repository's own git remote and a separate vulnerability-database job that never sees
  repository content; non-local-only builds may download dependencies through a controlled path,
  with no import-name service unless explicitly allowed (FR-9).
- 2026-10-26 — Housekeeping (no new decision): the 2026-10-22 "Open question 1" (whether the target
  widens beyond this repo) was closed the same day by the "Target codebases → any codebase" entry;
  the "non-component code" edge case was closed by the "Borderline areas" entry (agent & skill
  scripts and config & wiring files in, `deprecated/` out).
- 2026-10-26 — Expert round (`analyst`, review Pass 2) raised SQ-A–SQ-G → **all seven
  recommendations accepted**: AC-8 tests every FR-9 rule and is re-checked as each phase adds
  outbound traffic; AC-24's target applies to the model actually used; a signature change drops the
  earlier-verdict note only where sameness can't be proven (FR-29, AC-21a); a missing-authorization
  finding's verdict expires on its entry-point or sensitive-operation function; under local-only an
  identity provider, access check or PR add-on may be called only if named on the allow-list and
  sent only repository names and identity (FR-9); raw queries get a configurable time limit, the
  one exception to FR-21; an advisory without a score uses its own stated severity, otherwise
  *high* (FR-15). Wording fix (no decision): FR-14's risk factors aligned with AC-14.
- 2026-10-28 — FR-29 "moved" (architect's recorded reading, plan v3.1 §2.5) → **the full
  (qualified) name changed**; a file move keeping the same full name is an ordinary change and keeps
  the earlier-verdict note.
- 2026-10-28 — Review Pass 3 P3-1: hide other same-name candidates of a resolved call when the
  language's resolved-call precision is high? → **No: they stay listed as *possible*, folded away
  in the answer** — nothing is silently dropped (FR-8).
- 2026-10-28 — Readback paused: support Arduino `.ino` files? → **Yes, for a personal project.**
  Scope? → **Sketches mapped as C++ only** (FR-1, AC-26). Device-specific links (serial/USB,
  Bluetooth, device↔service linking) are out for now and can be added later as new units (FR-26).
  The plan (v3.2) predates this and needs a small amendment.
- 2026-10-28 — Arduino priority? → **Later, not blocking**: AC-26 gates no delivery phase.
- 2026-10-28 — Readback (2026-10-22 "confirm at readback" item): keep "every answer says how stale
  its view is"? → **Yes** (FR-7). File a backlog item? → **Yes**, C-1001 in `docs/BACKLOG.md`.
- 2026-10-28 — Readback **confirmed** by the stakeholder; no open questions. Status → **Ready for
  design**.
- 2026-11-01 — Phase P2 (generality): keep it where it was? → **No: P2 is deferred to last** (scheduled last, not descoped; see the entry below on keeping the feature open).
  Order P0 → P1 → P3 → P4 → P5 → P2, then the optional Arduino slot (still needs P2's C/C++
  extractor); see `docs/plans/connected-code-graph.md` v3.4 §4 and §4.1 (FR-1, AC-26).
- 2026-11-01 — Which acceptance criteria close only at the P2 exit? → **AC-6, AC-7, AC-17 (queue
  name), AC-22, AC-23 and the final close of AC-8**, as plan §4.1 states; they stay open until P2 is
  built. Stakeholder confirmed AC-8's final close at the P2 exit and AC-23 staying there.
- 2026-11-01 — Does a language added at P2 ship only an extractor? → **No: per added language P2
  also ships its share of the five use cases** (test-run importers, trace parsers, security packs),
  so AC-22 holds across it; sizing is deferred to P2 planning (AC-22).
- 2026-11-01 — Are AC-7's gRPC, messaging and SQL strata acceptable as P2-only? → **Yes** (the
  OpenTelemetry demo remains the candidate; first contact reported as-is). The wording of AC-6, AC-7
  and AC-23 does not change (AC-6, AC-7, AC-23).
- 2026-11-01 — If P2 never runs, may the P2-dependent ACs and languages be dropped? → **No: the
  feature stays open until P2 is built.** P2 is only scheduled last and nothing is descoped. Affects
  AC-5 (OpenTelemetry strata), AC-6, AC-7, AC-8, AC-13 (topic and library-signature kinds), AC-17,
  AC-22, AC-23 and FR-1's non-Python/TS languages; closures per `docs/plans/connected-code-graph.md`
  v3.4 §4.1.
- 2026-11-19 — The pre-registered flow-fallback experiment picked the V-both walk (9 of 28 dev items listed; no walk reaches 28 of 28): accept it with FR-8 and AC-25's control half recorded as not met for flag-false flow, and ship the "may be missing from this list" notice? → **Accept + add notice.** Closing is judged on the held-out `flow` stratum at the AC-5 gate (FR-8, AC-25).
- 2026-11-24 — Log catch-up (M5 of `docs/reviews/connected-code-graph-p1-impl.md`): the entries below record decisions taken 2026-11-09..24 that change how an AC is read or closed, dated from `docs/plans/connected-code-graph-coordination.md`, detail in the cited document. **No AC or FR wording was edited by this catch-up**; where a decision below says a text must change, that is stated in its entry and the edit is still to be made.
- 2026-11-09 — Egress Q1 (does P1 fetch from a repository's git remote inside the system)? → **Option C: no in-system git fetch at P1** (the operator fetches outside); the path is deferred with a named trigger, `cpg/` is excluded from P1 scope (FR-9, AC-8); detail `docs/plans/connected-code-graph-p1.md` §6, ledger 2026-11-09. How AC-8 closes without the fetch path stays open (Q-E, unanswered at 2026-11-24).
- 2026-11-09 — Which flow-hop items are `possible` (answer-spec2 Q-1 / S-2)? → **Only flow-dependent hops**; this reverses the spec2 default and the proposal wording "every item possible" (FR-8, AC-5, AC-6); detail `docs/plans/connected-code-graph-p1-ml.md`, ledger 2026-11-09. Owed entry (1) of the ledger's 2026-11-10 list.
- 2026-11-10 — S36 spot-check: redo the 40-item sample or waive it for gate 1? → **Redo the 40-item sample** (S36, AC-5); detail `docs/plans/connected-code-graph-p1-ml.md` §9, ledger 2026-11-10; applied 2026-11-22, report `docs/test-reports/connected-code-graph-p1-s36-redo-report.md` (as named in the ledger, 2026-11-22). Owed entry (2).
- 2026-11-10 — Noise thresholds for the AC-5 gate: ratify as proposed? → **Yes** (4:1 cap, pp >= 0.20, p90 <= 100, >= 5x, next gate on, gate 1 at Q <= 4), record id `ccg-noise-ratify-v1` (AC-5, S8); detail `docs/plans/connected-code-graph-p1-ml.md` §5.3, ledger 2026-11-10. Analyst N15 asked that the AC-5 parenthetical be reworded to name the clauses overturned: **that rewording has not been made** (ledger 2026-11-10). Owed entry (3).
- 2026-11-20 — Q-AC6: what plants PM-3 and EX-1 at P1 (AC-6)? → **PM-3 = B** (Markdown list item, floor 3 kept); **EX-1 = B'** (a Markdown mention bound through a second `.mcp.example.json` URL entry, floor 2 kept, no engine change), after the user's first choice B (Python `mcp_tool`) was shown unable to bind (AC-6); detail ledger 2026-11-20, `docs/reviews/connected-code-graph-p1-56-impl.md`.
- 2026-11-21 — Q-DYN: dynamic-import fixture rows AC6-DYN-1..3 and TW-1? → **B: move to P2**; AC-6 "dynamic import" is **not met at P1** (AC-6); detail ledger 2026-11-21, `docs/test-reports/connected-code-graph-p1-closure-report.md` AC-6 section.
- 2026-11-21 — AC-9b at P1? → **Reading recorded, not a separate user answer found in the ledger**: closes at P1 only for crossings a binding chain reaches; an unbound crossing into a never-built unit is not flagged until P2 (architect's disclosed limit P1-57, "flag at close", ledger 2026-11-21); the closure report carries it as closed for a stated sub-scope (AC-9b); detail `docs/test-reports/connected-code-graph-p1-closure-report.md` AC-9b section.
- 2026-11-22 — AC-24 for the local model, after the dev entry check failed and the interpreter prompt was revised? → **Accept: not met at P1, carry on**; the prompt was revised after the first dev check (disclosed), held-out unspent, a lower local target to be set from a later measurement (AC-24; the ledger marks this "(AC-24 text)" and the AC text has **not** been edited); detail ledger 2026-11-22, `docs/test-reports/connected-code-graph-p1-closure-report.md` AC-24 section.
- 2026-11-23 — AC-5 gate scope after scripts and wiring proved unlinkable at P1? → **Narrow the gate to http + mcp** (scripts and wiring "not delivered at P1") (AC-5, AC-2, AC-4); ledger 2026-11-23.
- 2026-11-23 — Then, with held-out counts http 26 + mcp 46 = 72 counting items (3 under the 75 floor)? → **Defer the held-out AC-5 gate**; no held-out item spent, AC-5 not measured at P1 (AC-5); detail ledger 2026-11-23, `docs/test-reports/connected-code-graph-p1-heldout-strata-counts-report.md`. The 75 floor is read as applying to the later combined gate (closure report §5 item 1).
- 2026-11-23 — AC-18 "file and line at each step": do contract-point hops count? → **No: `ContractPoint` hops carry a key, not file and line, and are excluded from "each step"** (AC-18); the AC text has **not** been edited (closure report §5 item 3); ledger 2026-11-23.
- 2026-11-23 — AC-10 (Q-4): may it close at P1 on the analyst's review alone? → **Yes, flagged "behaviour unobserved"**; behaviour to be observed by a `qa-engineer` pass with a live model through the broker once available (answer of 2026-11-24, M5 round) (AC-10); ledger 2026-11-23 and 2026-11-24.
- 2026-11-23 — AC-6 example config at 2 instances (evaluation-protocol floor was cited as 3)? → **Accepted at P1** (AC-6); ledger 2026-11-23.
- 2026-11-23/24 — AC-8 host probes (host-address and `.invalid` DNS)? → On 2026-11-23 first "no, later", then the user wrote "sorry, actually i want to run" (read by the coordinator as authorising them); **confirmed as authorised by the user 2026-11-24** (M5 round, Q2) (AC-8); harness 72/72 incl. host probes, `docs/test-reports/connected-code-graph-p1-ac8-report.md`. Real-component run: the user chose "carry P1-40 to P2" on 2026-11-24 (ledger), then replaced by the next entry.
- 2026-11-24 — AC-1 with 17 of 18 dev items listed, the miss being a shell/Markdown curl URL source (DEF-1)? → **Closed for a stated sub-scope; DEF-1 carried** (AC-1); detail `docs/test-reports/connected-code-graph-p1-closing-items-report.md`, ledger 2026-11-24.
- 2026-11-24 — Where does carried P1 work go (supersedes "carried to P2" in the entries above for AC-8 real-component run, AC-5 held-out gate, AC-24 retry, scripts/wiring linking)? → **A P1 close-out unit before P3** (user, M5 round Q1); ledger 2026-11-24; the plan for it is not yet written.
- 2026-11-24 — Log catch-up 2 (P1 close-out, `docs/plans/connected-code-graph-p1-closeout.md` §1/§10; dated from `docs/plans/connected-code-graph-coordination.md`). **No AC or FR wording was edited by the entries below**; where one says a text must change, the edit is still to be made.
- 2026-11-09 — Per-system ACL users or the proposal's four fixed users? → **Per-system users** (`ccg_<role>_<system>`, option A) (FR-25, AC-21); ledger 2026-11-09/10, `docs/plans/connected-code-graph-p1-graph.md`.
- 2026-11-10 — How are the indexers' dependencies provisioned at P1? → **An operator step outside the system** (like the git fetch, egress Q1 = C): system code never runs npm/pip/uv, no new egress path at P1 (FR-9, AC-8); ledger 2026-11-10.
- 2026-11-11 — Q-ENV: environment-variable binding at P1? → **Defer to P2**; fixtures LNK-13/LNK-15 expect key-match at P1 (AC-6); ledger 2026-11-11.
- 2026-11-11 — Where do operator-provisioned indexer dependencies live? → **Convention directory `~/.local/share/ccg/provision/<system>/<unitId>/`**, no manifest key (FR-9, AC-8); ledger 2026-11-11.
- 2026-11-11 — Q-6: the AC-8 harness needs `strace`? → **Install it** (devops) (AC-8); ledger 2026-11-11.
- 2026-11-11 — P1-34 flow-availability experiment: spend the fresh draw? → **Spend** (FR-8, AC-25); ledger 2026-11-11.
- 2026-11-24 — S1 (noise bar, owed since 2026-11-21): where must the at-least-5x bar hold? → **In both the kind-wide and the key-scoped baselines**, recorded before preregistration (AC-5; extends `ccg-noise-ratify-v1` of 2026-11-10); ledger 2026-11-24, `docs/plans/connected-code-graph-p1-closeout.md` §1.
- 2026-11-24 — Wiring at the held-out AC-5 gate? → **Wiring is withheld from the first held-out spend**: its 8 held-out items stay blind and the gate is judged on http, mcp and scripts (151 counting items); the AC-2 and AC-4 wiring halves stay open. Narrows the 2026-11-23 "http + mcp" entry (AC-5, AC-2, AC-4); ledger 2026-11-24.
- 2026-11-24 — Scripts resolver tiers (own-directory tier)? → **Own-directory tier accepted as built** (a `possible`-only tier; an edge never `confirmed` on real data) (AC-5, AC-2); ledger 2026-11-24.
- 2026-11-24 — Q8: scripts shapes the P1 build does not target (Markdown bare-basename mention, front-matter hook command, script in a `bash -c` string or file read, `-m` package launch, Python-subprocess script, Python MCP call in a shell string)? → **Withhold them by a build-invariant predicate** (pure function of the gold locator, snapshot file text and language tag, in a module the engine does not import, never spent knowingly); withheld counts are reported beside hit counts; **cap: withheld share of held-out scripts items 25%** (20 or more of 79 counting items is over), and over the cap the run is not spent and the stakeholder is asked (AC-5); ledger 2026-11-24, `docs/reviews/connected-code-graph-p1-closeout-ml.md`.
- 2026-11-24 — Scoped AC-5 wording for what the gate claims? → **Approved: "the frozen engine listed every counting item of an untouched draw outside the named withheld shapes", withheld counts beside it, never "scripts recall"**; the AC-5 text itself is **not yet edited** (AC-5); ledger 2026-11-24.
- 2026-11-24 — Dev scripts item 47 (an `awk` file read, not a launch)? → **Confirmed a dev key-error** by the stakeholder; recorded in `cpg/eval/decisions/ccg-dev-key-errors-v1.json` (AC-5); ledger 2026-11-24.
- 2026-11-24 — Q9: the two dev items the resolver cannot reach (G: `mcp-monitor/run.sh` whose `$ROOT` is the caller's parent directory; H: `cypher-mcp/server.py`, a Python module target)? → **Both confirmed dev key-errors**; the record holds three entries (these two plus item 47) (AC-5); ledger 2026-11-24.
- 2026-11-24 — Q4: the first held-out spend misses an item? → **Triage, fix, then a fresh draw; the failed draw counts as burned and is stated in the report** (AC-5); ledger 2026-11-24.
- 2026-11-24 — Q1/Q-E: AC-8's real-component run? → **CO-10 runs before P3, on a real component, after the held-out gate**; supersedes the "carry P1-40 to P2" and "carried to P2" wording of the 2026-11-23/24 AC-8 entries (AC-8); ledger 2026-11-24. Which AC-8 clauses stay "vacuous until built" (plan §10 Q1 residual) is still open.
- 2026-11-24 — C1: `raw_query` can still kill the store with a Cartesian-product query (the memory cap is not a hard limit)? → **Document it as a P1 limit; any refusal is left to P4** (FR-25, AC-21); ledger 2026-11-24, `cpg/README.md`.
- 2026-11-24 — Data-scientist recall ruling: does a hit at a different distance than the gold's still count for the scripts verdict? → **Proceeding on this reading, awaiting stakeholder objection (recommended by `data-scientist` and `teco`, not yet answered by the stakeholder):** a hit counts under the letter of AC-5; hits are reported as concordant (gold distance) versus coincident (other distance); the scripts verdict does not credit only concordant hits (AC-5); `docs/plans/connected-code-graph-p1-closeout-ml.md`, ledger 2026-11-24.
- 2026-11-25 — Held-out noise at the AC-5 gate: measure it at P1? → **No: held-out noise is not measured at P1**; the claim says "noise not measured", the AC-5 noise clause stays open and carries to P2; noise is labelled on dev at the rehearsal by a non-pack-author (AC-5); ledger 2026-11-25 (CO-6b), `docs/plans/connected-code-graph-coordination.md`.
- 2026-11-25 — Freeze-check at R (`f4ef2239`) not clean (7 hits): what next? → **Follow the record's rule**: contacted clusters move to dev, a new record **R2** (`ac5-gate-1-r2`, supersedes `ac5-gate-1`), rehearsal redo, one more freeze-check at R2; the first rehearsal is superseded (AC-5); ledger 2026-11-25, `docs/plans/connected-code-graph-coordination.md`.
- 2026-11-25 — Dev noise at the R2 rehearsal exceeded the bar (labelling stable on spot-check): how to proceed? → **Design a noise fix first, then build, new record `ac5-gate-1-r3`, rehearsal t3, relabel, one freeze-check at R3, spend**; R2 is not spent (AC-5); ledger 2026-11-25, `docs/plans/connected-code-graph-p1-noise-fix.md`, `docs/reviews/connected-code-graph-p1-noise-fix-ml.md`.
- 2026-11-25 — Dev scripts item `7fc6a23c`: a key-error? → **Confirmed the fourth dev key-error** (e8c36e15, f33cbe42, f7a50995, 7fc6a23c); the record holds four entries (AC-5); ledger 2026-11-25.
- 2026-11-25 — Noise fix: accept the held-out cost of option A, first as estimated and again after the corrected single-model figure (7.4-fold cut in pass chance, about 0.05, estimates from one dev observation)? → **Accepted both times; take option A** (AC-5); ledger 2026-11-25, `docs/reviews/connected-code-graph-p1-closeout-prereg.md`.
- 2026-11-25 — R3 freeze-check (`ac5-gate-1-r3`) not clean: one hit, on the AC-24 held-out list only, none on any AC-5 list? → **Accepted as AC-5-clean**, a deviation from the record's "no probe literal anywhere" reading; the AC-24 item stays contacted and CO-11 draws a fresh one (AC-5, AC-24); ledger 2026-11-25.
- 2026-11-25 — Held-out run at R3 refused twice with nothing spent (probe cannot match a later build): what next? → **Fix the probe check** (the probe vouches for a content id excluding the per-build keyed fields; harness side), which needs a new record **R4** (`ac5-gate-1-r4`, supersedes R3), a gated review, a new dev rehearsal and a fresh freeze-check permission (AC-5); `docs/reviews/connected-code-graph-p1-gate-snapshot-rca.md`, ledger 2026-11-25.
- 2026-12-15 — R4 freeze-check not clean: one hit, same path and hash as at R3, AC-24 only, AC-5 hits 0? → **Accepted as AC-5-clean again**; R3's acceptance is not carried; the AC-24 item stays contacted and CO-11 draws a fresh one (AC-5, AC-24); `docs/test-reports/connected-code-graph-p1-freeze-check-r4-report.md`, ledger 2026-12-15.
- 2026-12-15 — AC-5 after the R4 held-out run (`fail`: 101 of 110, scripts 45 of 54, 9 misses)? → **Close AC-5 "not met at P1" and carry it to P2**; no fresh draw is spent (a re-gate is not reachable: 23 scorable fresh items against the floor of 35) (AC-5, AC-4); `docs/test-reports/connected-code-graph-p1-gate-run-r4-report.md`, `docs/test-reports/connected-code-graph-p1-regate-feasibility-report.md`, ledger 2026-12-15.
- 2026-12-15 — CO-11 (the AC-24 retry): when? → **Defer past P3, close P1 now**; AC-24 stays "not met at P1 for the local model" (2026-11-22), and the a-priori minimum is set at the start of P2 (AC-24); ledger 2026-12-15.
- 2026-12-16 — AC-1 flip from "closed for a stated sub-scope" to closed, on the evidence that DEF-1 is delivered (dev http 18 of 18, held-out http 26 of 26)? → **Confirmed closed**; overturns the 2026-11-24 sub-scope entry for AC-1 (AC-1); `docs/test-reports/connected-code-graph-p1-closure-report.md`.
- 2026-12-16 — AC-10 as "met with flagged unobserved" after the CO-12 observation with a stand-in model (six behaviours unobserved)? → **Confirmed**; completes the 2026-11-23 Q-4 entry (AC-10); `docs/test-reports/connected-code-graph-p1-ac10-observation-report.md`, `docs/reviews/connected-code-graph-p1-closeout-co12.md`.
- 2026-12-16 — Does a hit at another distance than the gold's count (the 2026-11-24 reading "awaiting stakeholder objection")? → **Accepted as stated**; the 2026-11-24 entry is no longer pending (AC-5, AC-4).
- 2026-12-16 — The gate-run `depthBoundCut` 5 against the triage's depth bound 0? → **Left unreconciled, accepted as stated** (AC-5); `docs/test-reports/connected-code-graph-p1-closure-report.md` AC-5 row.
- 2026-12-16 — Rows resting on pre-1.3 live evidence ("unchanged" rows)? → **Accepted as stated; the P1-42 live driver and P1T-19 are re-run at the start of P2** (AC-6, AC-9, AC-9b, AC-11, AC-16, AC-17, AC-18, AC-21, AC-25); closure report section 8.3.
- 2026-12-16 — Where do the wiring halves of AC-2 and AC-4 go? → **P2**; replaces "stays open" of the 2026-11-24 wiring entry (AC-2, AC-4).
- 2026-12-16 — Edit the AC-2, AC-4 and scoped AC-5 wording to say so? → **Yes, confirmed; edited 2026-12-16**, which discharges the 2026-11-24 "AC-5 text not yet edited" entry (AC-2, AC-4, AC-5).
- 2026-12-16 — The AC-5 re-gate on a new blind list? → **A P2 obligation** (AC-5).
- 2026-12-16 — Q-E (how AC-8 closes without the fetch path)? → **Carried to P2 with AC-8** (AC-8); the CO-10 real-component run is delivered (`docs/test-reports/connected-code-graph-p1-ac8-real-report.md`).
- 2026-12-16 — The R4 miss-triage document? → **Held uncommitted until P2** (AC-5, AC-4).
- 2026-12-17 — P3 Q3: for AC-5, does every function that reads or writes a data label or table count as a cross-boundary impact, even if all sit in one component? → **Yes, every one counts** (AC-5); `docs/plans/connected-code-graph-p3.md` §6.2.
- 2026-12-17 — P3 Q4: spend the held-out data list on one run only, after a passing dry run on development names, with no fix and re-run in P3, and leave unlisted an impact that depends on two unreadable queries one after the other? → **Yes**; a failed run is recorded "not met" and re-run on new items at P5. Narrows the 2026-10-22 "Over-list, flag doubt" answer (FR-8) and, for data, defers the fix-and-re-run part of the 2026-10-26 SQ1–SQ8 answer (AC-5); `docs/plans/connected-code-graph-p3.md` §6.2.
- 2026-12-17 — Do the 25-row spot-check of the P3 data-links hidden answer key? → **"no please, bring up an independent agent (architect?) to analyze and create the golden standard"**: an independent agent does the spot-check in the stakeholder's place, for this key only. Narrows the 2026-10-26 S36 entry ("spot-checked by the stakeholder"), otherwise unchanged (AC-5).
- 2026-12-18 — P3 A7 B2: a faithful build lists every unreadable query site in each label/type/table answer (137 functions: 28 census, 53 test, 34 `docs/`, 22 shell), so wrong-possible per real cannot meet 4 pooled; gate it on census code only, report tests, `docs/` and the unreadable-query group apart? → **Yes, gate on main code** (AC-5 noise clause for data impacts in P3); `docs/reviews/connected-code-graph-p3-a-impl.md` B2.
- 2026-12-19 — P3 AC-11 review use case: the plain-language front cannot name a branch, base, head or patch; what does the review use case do in this phase? → **Typed not-built + structured request**: in P3 the review is met by the structured request (`ask` with a `change` anchor and `--overlay`) saved as Markdown; a plain-language question for a change review returns a typed `not-built` answer pointing to `preview create` and the structured request; the front's input for a branch, base, head or patch (the repository/base/head/overlay design) is carried to P5. Options not chosen: build the plain-language route now; review of an existing preview ID only. Narrows AC-11 for P3 only (AC-11); `docs/plans/connected-code-graph-p3-coordination.md`.
- 2026-12-19 — P3 AC-8 re-run: the sandbox harness cannot run a preview build as built; how does the P3 re-run cover the preview and review paths? → **Narrower claim, with a pinning test**: the P3 re-run covers the model route and the read paths, including `ask --overlay` over a provisioned overlay, with no preview build in the witnessed window; a code test pins that the preview build uses the same `build_units` entrypoint the harness already witnesses; a witnessed preview build is carried to P5 with a `security-expert` review of the preview build sandbox (`docs/reviews/connected-code-graph-p3-preview-security.md`, in progress). Option not chosen: extend the harness first. Narrows the P3 re-check of AC-8 (AC-8); `docs/plans/connected-code-graph-p3-coordination.md`.
- 2026-12-19 — P3 AC-14 raise-injection result: the T8 run (`docs/test-reports/connected-code-graph-p3-c2-report.md`, D-9) found 87 of 1,024 tests that fail when a function raises missing from `tests-for-change` (8.5%; 12 of 20 functions complete), because tests that run out of process are not measured by coverage and the 200-test cap on `possible` tests hides some, and the answer did not say so; how is AC-14 closed in P3? → **Met in part**: "none missing with data merged" is not claimed; the renderer carries one sentence that untested is unproven where tests run out of process, and a head test map on a patch preview is "not measured"; P3 does not design out-of-process coverage measurement. Carried to P5 (backlog): a request flag to lift the 200-test cap and a way to list the cut `possible` tests (to measure the cap's share of D-9), and a coverage-measurement design for out-of-process tests (subprocess/shell launchers) with a re-run of the raise-injection check (AC-14, test-impact FR).
- 2026-12-19 — P3 AC-13 (change review): three narrowings are accepted as the P3 reading? → **Yes, as recommended; AC-13 is met in part in P3**: (a) no security finding (the review states "Security not analysed", `securityNotAnalysed: true`); (b) `existing` holds test impact only (a pre-existing dangling consumer or wiring entry never shows); (c) the contract kinds http, mcp_tool, data_entity (label or table), env_var, topic and library signature are carried to P2 (AC-13); `docs/test-reports/connected-code-graph-p3-d-report.md`, `docs/plans/connected-code-graph-p3.md` §3.4.
- 2026-12-19 — Reverses the 2026-12-19 entry on the AC-14 raise-injection result (decision 5, "Met in part", carry of the cap flag, cut-test listing and out-of-process coverage design to P5): does D-9 close in P3 after all (`docs/plans/connected-code-graph-p3-tests-recall.md` Q-A)? → **Yes, for both halves; D-9 closes in P3**: the classifier, the window flag and the baseline split U0/U1/Q0, and the out-of-process and shared-fixture measurement U2a to U3 are built in P3, not carried to P5 (AC-14, test-impact FR).
- 2026-12-19 — AC-14 recall reading (plan Q-B): is the literal "none missing" replaced? → **Yes, as recommended**: the recall row reads "no missing test is undisclosed, plus a disclosed share of at most 3 % of the truth tests (the cap alone at most 1 %)", because "none missing" is not reachable for shell and system-python launched tests; the fresh sample has 30 functions; the ceilings are fixed before the fresh run and not changed after it; the baseline was 8.5 %; Q1 may record AC-14 "met" only if M1 and M3 hold, otherwise "met in part" with the data (AC-14).
- 2026-12-19 — AC-14 recall reading (plan Q-C): is "cap alone at most 1 %" in AC-14's recall row read as truth tests that only the 200-test cap hides and nothing in the answer explains (class C), with the tests no run can measure disclosed by a typed notice and counted in the 3 % total (class N)? → **Yes, as recommended**; a test in the window listing but not disclosed by the typed notice as unmeasurable is not covered by N, and a test in neither the answer nor the window listing is undisclosed (AC-14); `docs/plans/connected-code-graph-p3-tests-recall.md` 2.2, 5.
- 2026-12-19 — Reverses, for one test class, the definition of "disclosed" in the 2026-12-19 entry on the AC-14 recall reading (plan Q-B): the fresh Q1 sample failed AC-14's M1 (zero undisclosed misses) with 5 function-and-test pairs, all from 3 tests of `falkor-chat/server/tests/test_storefront_api.py` that judge code by reading what other tests recorded or the source text; does M1 stay an absolute zero? → **Option 2: M1 stays zero; what counts as disclosed gains one declared "state-coupled" test class**, disclosed by the typed notice and counted in N. The predicate and its enumerated list of 20 tests **were designed from those three failing tests and widened once, before the freeze, after a static audit of the coverage-blind tests (a second source of design data), with no new draw seen**; both are fixed before the new draw. **The v2 result (U = 5, M1 fail) stays recorded as a fail, not rewritten**; the closing fresh evidence is a new draw (v3), and "met" needs M1 and M3 on v3 and on the frozen sample re-run at the same commit. **This changes the definition of "disclosed" after the first fresh result, for this one class, with the ceilings of the Q-B entry unchanged** (AC-14); `docs/plans/connected-code-graph-p3-tests-recall-state-coupled.md`.
- 2026-12-20 — AC-14 recall row (Q-B, Q-C, Q-D): met at the freeze commit `4a0b2dc5`? → **Met on the registered gates**: frozen sample (20 functions, 1,024 pairs) U 0, C 1 (0.098 %), C + N 16 (1.56 %); fresh draw v3 (30 functions, 2,404 pairs) U 0, C 0, C + N 4 (0.17 %); the v2 result (U 5, M1 fail) stays recorded as a fail. Limits: the state-coupled class (20 enumerated tests) was designed from v2's misses and widened once before the freeze, and v3 holds 2 of its pairs; the coverage-blind tests outside it are unsampled beyond the S0b audit; the frozen sample's C + N is one function (16 of its 23 tests) and is 2.30 % over distinct tests and 5.6 % inside llm-gateway; samples are 20 and 30 functions and injection truth is a lower bound, so this is not a bound on the repository's rate (AC-14); `docs/test-reports/connected-code-graph-p3-tests-recall-q1b-report.md`, `docs/reviews/connected-code-graph-p3-tests-recall.md` Pass 14.
- 2026-12-20 — Reverses the 2026-12-19 entry on the P3 AC-8 re-run ("no preview build in the witnessed window", witnessed preview carried to P5): is the witnessed preview still carried? → **No; it is delivered, with one residual**: `build_witness.py --preview` runs a real `build_preview` inside the witnessed window and real run `twprev1` passed (commit `577d5e5c`); the witnessed preview is a different preview, built into a recording store, not the one the front reads. A full-size preview also ran under the new sandbox limits (4 GB, 4 CPUs, 4096 pids), peaking at 1.27 GiB with no limit firing (`docs/test-reports/connected-code-graph-p3-tests-recall-q1b-report.md`). The AC-8 row is unchanged (it never said carried); the `security-expert` review of the preview build sandbox is not re-decided here (AC-8); `docs/HISTORY.md`.
