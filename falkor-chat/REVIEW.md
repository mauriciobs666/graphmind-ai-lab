# falkor-chat — review standing instructions

## What counts as serious

- Text the model reads (a system prompt, a tool description, a tool result, a hold or error
  message) is behavior. A change to it that invites a fabricated value, a bypass of a hold, or a
  wrong reply language is at least major unless a measurement covers it.

## Always check

- A change to a published workflow def's create-only fields (`config.tools`, `systemPrompt`,
  `config.model`) cannot be published under an old or uncommitted version name by any step in
  the order the plan runs them: a seed, `start_demo.sh`, or a re-seed after a default `pytest`
  wipes `reference`. Per `falkor-chat/AGENTS.md`, "Three traps when bumping `SALESPERSON_DEF`".
  For `salesperson` and `order-fulfillment`, `./scripts/verify_salesperson.sh` (check 6, also
  `start_demo.sh`'s preflight) shows such a publish only after the version is burned: in a plan
  review check the order; in an implementation review, a green run after the last seed is the
  evidence.
- A measured comparison (an eval, a live run, a re-run against a baseline) pins its baseline to
  an explicit commit sha, and no step of the run overwrites the file it compares against.
- In a spec check of an MCP tool's input contract, read the generated `inputSchema`
  (FastMCP `list_tools()`) and drive one violating `call_tool`, rather than reading the signature or
  docstring. A claim that an argument is untyped or unbounded, or that a bad item becomes its own
  receipt rather than failing the call, must hold in the schema and in the result.
- A change to how a model is loaded (context length, offload, quantization) in
  `scripts/` is checked for its effect on spec'd behavior (`DESIGN.md` §1.3, e.g. what an embed
  or a turn can cover), not only for the script's own contract.
- A `test_queries.sh` assertion runs a hand copy of a repository query, so it pins the copy, not the method. A contract claimed for the method needs a pytest over the real method that a mutant of the method turns red. A check that a copy matches the method reads the copy's value as bash evaluates it, from exactly one definition, never by parsing the source.
- A property added to a query that has alternative literal prefixes or branches (`$ingestedBy` / `$producedBy`) is asserted as written on every branch, not only on the default one.
- A change to an assertion helper in `scripts/test_queries.sh` re-runs `docs/reviews/test-queries-sigpipe-evidence/probe.sh` against the changed script, and the review reports its `TOTAL wrong verdicts` (0 required) together with one planted helper mutant that makes it non-zero.
- A value a compare-and-set checks (a version, a status, a key) is pinned by a test that injects a concurrent writer between the read the value came from and the CAS, ahead of any later read the code could substitute. A test that injects at the CAS itself cannot tell "carried from the read" from "re-read just before the CAS".
- A guard that proves a name is read (or unread) is checked with a planted comment-only and a
  string-only mention of the name. A regex or grep over source text counts prose: `config.X`
  is cited in docstrings across `falkorchat/`. A text match is a bound; count AST loads.
- When a change touches a query whose copies are inlined in `scripts/test_queries.sh`, the sweep that finds those copies matches a clause of the query body, never the composed status string. In an implementation review, compare each copy with the text the method actually sends, after normalizing literals and parameters.
- When a query's correctness or cost rests on a clause planning as an index scan, a pytest EXPLAINs the text the method actually sends (captured at the graph call). It asserts the presence of `Node By Index Scan | (<var>:<Label>)` for that clause. Absence of `All Node Scan` doesn't count: a `Label Scan` regression, or an error string, passes it.
- A per-query memory or size bound sized from measured reads is checked at the read's full fan-out. Per-seed aggregation scales with k (the ANN fan-out) and with each seed's edges, so a measurement with one heavy seed among k is a bound, not the worst case.
- When a query has variants (scoped/unscoped, optional clauses), EXPLAIN each variant's sent text and derive its cost terms from that plan; the bound's coverage probe varies every cardinality the plan's anchor and traversals scan, not only the axes the design named.
- A test or proof that runs a real bring-up script on scratch ports is run once with the scratch FalkorDB dead and Docker unreachable (`scripts/test_machine_model_overlay.sh`, case 6, is the model): the start scripts then call `start_falkordb.sh`, whose defaults are the live container name and data volume. Its waits need evidence that the launch began, not only a free lock.
- A plan or change that edits the embedding default, a `dim` entry or the set of `defaults` kinds in `config/models.json` says when each machine's `~/.config/graphmind-ai-lab/models.json` gets the same edit. An *added* `dim` entry or kind goes there first. A *changed* embedding default or `dim` cannot: while the two files differ, in either order, every bring-up on that machine is refused, so the plan names that window.
- A rule that replaces or drops the model's reply based on which tools ran is checked against every pair of tool results, and against each question the system prompt tells the agent to ask. A required question the rule can drop is a finding.
- A query that answers with a status string is run once with `null` for each parameter. A status that says "written" while the graph is unchanged, or that is reached only through a `CASE … ELSE`, is a finding.
- A planted fault that can send a raw value into a unique property (an id without its normalisation, a removed `strip()` or length check) runs only on a private container, never on `falkordb-dev`: such a value crashes the whole instance.
- A new raise in a read that several callers share (`get_cart`, `get_current_order`) is followed to every caller, the polled `/shop/api/state` first, and to every write that reads its answer afterwards: a saved change must not be answered with an error that means "nothing changed".
- A pattern that lets the model's words stand in for a question the shop must ask is fed questions about something else with the same words ("go ahead and …?"), and the message that stores the authorisation must end on the order question.
- A check that deletes the model's words is run on a correct answer from every tool the prompt names, aggregates included.
- Where a stored record authorises what a message showed (`Cart.shownSummary`), every writer of it has a test that changes the source before each later read, and one that no other question stores it.
- A guard against publishing a create-only definition covers every graph the script writes it to, the workspace snapshot included.
- A claim that a file or log holds no key or address is tested through the outermost writer with a provider that fails, and once with a key that `http.client` refuses (`\r` at its end); the client's own line is a bound.
- A retry added to a call someone waits for is checked against a failure that comes just before the call's own time limit, and the longest total wait is stated.
- A rule that reads the last sentence of a model's text is tried with the same question broken over lines, with "…" and as a numbered list.
- A check that corrects the model with a figure is driven through each state in which the figure's source changes (an empty cart after an order, a new cart beside an old order). The *text* of the correction is compared with that state, not only the verdict.
- Tests of a sentence check go through the entry that production calls, so that an argument the wiring drops turns one red (PC-2).
- A check of closed word forms on the agent's sentences is first fed the plainest wrong answer to every scripted line it is meant for, in each language, with the nouns of that line's own question. A set of the author's sentences is a bound.
- A tool result that asks the model to call a tool again says which arguments of the first call to keep, and what holds when nothing it offers fits.

## Evidence bar

- A reported suite count says whether the tests that wipe `reference` ran (`wf_repo` tests,
  `./scripts/test_queries.sh`; `falkor-chat/AGENTS.md`, "Key scripts"). When shared state must
  survive, run the review-safe subset (`falkor-chat/AGENTS.md`, "Probing shared graph state
  without mutating it") and name what it left unrun. A run that wipes `reference` is reported
  with its re-seed sequence.
