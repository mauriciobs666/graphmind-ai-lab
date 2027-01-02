# Review standing instructions

## What counts as serious

- In a spec-update check, a contract the shipped diff changed that the live spec omits or
  contradicts is a blocker.

## Always check

- **Growth-stops check.** On a revision of a document that root `AGENTS.md`'s growth-stops bullet
  covers, say for any growth whether it is new scope or rework, and report rework growth,
  restated history and restated facts as findings. There is no numeric threshold.
- A plan for a component with a live spec states only the change against it, citing the affected
  spec sections. Report restated spec content as a finding. Where the plan depends on behavior
  that an open (not yet closed) feature changes, it cites that feature's plan; a missing citation
  is a finding.
- A spec update is checked against the shipped code (the diff from the feature's baseline sha),
  not against the plan. It also states no change history and keeps its section numbering (root
  `AGENTS.md`, live-spec bullet).
- Every check the work relies on (a test, a pin, a guard, a gate's acceptance command, a live
  probe) can both fail and pass. Name the mutant, planted input or positive control that turns it
  red. Its expected values are never read from the constant or function it checks. A check that
  cannot fail, or cannot pass, is a finding.
- A "no X remains" check is an unfiltered sweep, and every hit is mapped to an owner: the unit
  that edits it, or an explicit no-change ruling. A filtered or path-limited sweep, or a pattern
  that matches only the already-known sites, is a bound, not proof. Run a prescribed check
  command verbatim, from the working directory it states.
- A narrowing based on "did not reproduce" re-runs the entry's original invocation, with the same
  parameters (for a tool behaviour: the same flags, `offset`/`limit` included), and records which
  form was run. A negative from a different call form is a bound, not a refutation.
- In a spec-update check, read the lines the update left unchanged too. A contradiction
  carried over from the previous text is a finding, the same as a new one.
- In a live-spec check, a fact stated in two sections of the spec set is a finding, and every
  copy is checked against the code, not only the one the change edited.
- A whole-component spec check (a catch-up or a first spec) builds its inventory from every
  shipped file, scripts and operator tooling included. It never builds it from a git-log window:
  a document edited after a feature landed can still omit that feature.
- Whether a finding should become a standing rule. If it should, propose it in your review as a
  `### Proposed REVIEW.md lines` block naming the target file and heading. Each line is an
  addition or a prune, and the review's prose states its source: the finding ID or, for a
  recurring class, the review paths and finding IDs you read. Propose a line only if it changes
  what a reviewer does. A rule that a test, CI job or hook already enforces is not added, and a
  prune names the test, CI job or hook that now enforces it. With an addition, also propose
  pruning any line in that file that is now enforced elsewhere.
- A guard that enumerates a schema or tree (OpenAPI, JSON Schema, AST) to find "every X" is checked
  with one planted X for each composition axis the format allows (nested object, array element,
  map value, `$ref`, `anyOf`/`allOf`), not only the shapes in use today. A walker that recurses
  into only some axes is a bound, not proof.
- A method or plan that runs LLM work as Claude Code subagents names what its transcript audit checks beyond tool calls: the spawn prompt (against a hashed template), `agentType`, and the injected `instructions`/`gitStatus` context. A tool-call-only audit is a finding.
- When a unit's code validates the shape of a record field that a later unit produces, the plan's record row states the shape, and the producer's done-condition feeds its output through that validator (a round trip over every role and call kind). A validator the producer is never run against fails only at the end of a live run.
- For a record another unit consumes (a ledger event, a dataset row, a key binding), mutate each field's value at its write site. A field whose value no test pins, with the expected value computed independently, is a finding.
- For code that stops a process tree (a group kill, a grace period, a timeout), plant a descendant that survives the first signal and assert it is gone afterwards; assert the grace by elapsed time. Run timing-dependent tests under CPU oversubscription before calling them stable.
- A plan step that relies on agent-harness behaviour (frontmatter fields, hook firing, transcript fields, CLI flags, tool size limits) cites a live probe or transcript for each premise. The probe runs under the production invocation's exact flags and environment. Each premise has a named pass/fail route, and a worst-case-sized smoke that goes red if the premise is false.
- A control command that shares a single-flight lock with the long-running process it controls (stop, pause, signal) is checked for reachability while that process holds the lock.
- In a plan for unattended operation, every refusal or halt the plan adds is checked against what an ordinary user action on the same machine changes (config edits, logins, other sessions). Each refusal must also show up in a status command, not only in a run's exit line.
- A fail-closed path is traced to its consumer. The guard's own failure must reach a class that halts and is distinguishable from a policy decision. A fail-closed default that the consumer counts as the actor's fault turns a broken guard into silent attrition.
- A row that keys on a missing record (no hook entry, no result, no field) is checked against every producer of that absence: a kill, batched or parallel writes, and validation before the recorder runs. Checking only the producer that motivated the row is not enough.
- In a live-spec check, each absolute word in the spec (*only*, *never*, *always*, *every*, *exactly one*, *the one*) is verified by an unfiltered grep or enumeration over the whole component, including modules added after the sentence was first written. A claim checked only against the module it was written about is a bound, not proof.
- A surviving mutant called behaviour-equivalent is checked against concurrency as well as the serial suite. If it widens a condition to a state that another actor can write (a non-terminal status, an unlocked row), plant a concurrent write in that window before accepting the equivalence.
- When two programs read the same config file (a shell parser and compose's dotenv, a script and a loader), probe each grammar axis either reader treats specially (quoting, inline comments, `$` expansion, `export`, repeated keys, CRLF, trailing delimiters, edge whitespace that one reader trims) and require that each one either refuses or renders identically in both. Parity on the shipped file alone is a bound, and so is a reviewer-proposed character class until it has been run through the same probe.
- A procedure that waits on a status flag before an irreversible step names the state in which the flag already reads "done" before the work has run (scheduled, queued, never-run defaults). It requires a counter or timestamp that proves the work ran.
- A plan step that restarts a shared stateful service has five parts. It verifies before the stop that the state was saved. It copies the saved state out. It records an inventory of every graph or key before the stop and compares it after the restart. It names a rollback that cannot persist the wrong state over the copy. Its rehearsal covers the branch where the restart succeeds with wrong data, not only the branch where it fails to start. A verify step that checks one workspace is a bound, not proof.
- A fallback written as `<command> || <fallback>` for a peer that may not answer is checked against a hang, not only an error. The probe freezes the peer (for example `docker pause`) and asserts the fallback runs within a stated time.
- A parser of free-text documents that are revised in place is run over the whole real corpus and compared with an independent probe (last statement in document order; a regex recount), differences listed per file; expected values in its corpus test come from that probe, not from the function's own output.
- A one-time rewriter of real documents is checked by a word-multiset diff, old minus new, over every real input; each lost word is mapped to an authorising decision. Planted cells whose shape the rewriter does not recognise (a bold-wrapped value, a parenthetical) must survive verbatim.
- A replace/retry flow that relies on 'new first, old removed once ready' is checked against what the *write itself* does to the old record (auto-supersede, uniqueness, cascade), and against every failure outcome of the new one; the assertion is that the visible-to-readers count never drops below its starting value.
- A shell/awk/glob check is tested with a positive control (an input that must pass) as well as a negative one; a `case` pattern over a joined string is run on the exact joined value.
- A status word that reports from static configuration (`registered`, `enabled`, `active`) is checked against every setting that overrides it in the consuming tool (a global off switch, a handler `type`/`if` narrowing, scope precedence), one planted settings file each; and its plumbing argument is mutated at every call site, not only the one the live test drives.
- A live spec's description of a validator or guard ('asserts the property sets of §7') is checked by feeding it a record that carries every optional property the writer can emit, not only the fields present in the real corpus; a pass on the real tree is a bound.
- A test double that gains a read-only entry point (`ro_query`) rejects write statements through it; a passthrough to the write-capable method is a check that cannot fail.
- When a plan deletes a test helper, check every caller of that helper, including calls made through other helpers, and check it hardest for the tests the plan keeps as guards.
- When a plan drops a named element, build its close list from an unfiltered grep of the element's name **and** its prose synonyms across the live spec and docstrings. A grep for the field name alone is a bound.
- When a removal drops several independent elements (a clause and the column it feeds, a field and its stamp), mutate each element alone and name the check each one reddens. A mutant that restores them together proves only that some check catches the pair.
- A change that moves prompt rules into on-demand or hook-delivered files is checked rule by rule for added conditions and lost obligations in the text that stays resident; a predicate-gated delivery that a conforming call skips counts as not delivering.
- A before/after gate on a scored set (golden retrieval, benchmark) is compared item by item; an equal total with one item lost and another gained is reported as a regression.
- A pattern that accepts another program's output is tested on text that program emits (run it, or copy it from the emitting line), never on a hand-written stand-in.
- A live spec's description of a command-text or path-pattern guard lists each shape it matches. Check every listed shape by feeding the real script one planted positive per syntactic form (a bare redirect, a wrapper before the verb, the token inside an argument or comment) and one near-miss; a sentence that names the shape but not the regex's conjunction is a finding.
- A live-spec sentence that says a thing has no test, no check or no automation (`have no committed test suite`, `nothing runs it`) is re-verified against the files the feature added, since a unit that ships a test rarely edits the sentence that denies it.
- A staleness or freshness check that clamps a negative or non-finite age to zero is fed a future stamp, NaN, inf and a stamp from the wrong clock (wall versus monotonic), and must report "not fresh" for each; a test that pins the clamp is a check that cannot fail.
- A subject or owner resolved by a heuristic over free text may only keep an item visible, never hide it; run it over the whole real corpus and list every item it closes. A planted test for a known-wrong case is built from the real files' shape (read them), not from the plan's description of them.
- A launcher that scrubs one environment family from an unattended or network-facing process is checked against every other variable that decides what code the interpreter or loader runs (`PYTHONPATH`, `PYTHONSTARTUP`, `LD_PRELOAD`, `LD_AUDIT`, `LD_LIBRARY_PATH`, `BASH_ENV`, `ENV`), one planted value each; the scrub of the named family alone is a bound, not proof.
- A computed-style audit (contrast, colour, size) over a DOM must also read pseudo-elements (`::before`, `::after`) that carry `content`; plant a low-contrast pseudo-element glyph as a mutant. An element walk alone is a bound, not proof.
- A corpus test's 'independent' enumeration of tracked files is checked against `git ls-files` for the whole file class (equality of the two sets), not a regex over the shapes the code under test already knows; a `>= N` bound is a check that cannot fail on a missed shape.
- A claim that a git call (or any tool that reads repo-local configuration) runs nothing from a hostile repository is checked with a plant that reaches each execution path, not only a config key being set: for git, a filter driver with a racily-clean staged file (content comparison), a `clean` and a `process` driver, a driver name containing a dot, alongside fsmonitor, pager, hooks, textconv and gpg; with a positive control that the plant fires on a naive call.
- A function that caps or clips a list a validating model rejects when over (a `[:N]` slice before a constructor that raises) is mutated by removing the slice; the caller pays the whole record when no test plants N+1.
- A change to a header or a row of controls shared by every page is run at 320, 360 and 390 px against the parent commit, for horizontal scroll (`scrollWidth > innerWidth`) and for a taller header; the plan's desktop fit is a bound, not proof.
- A unit that narrows a document-wide scan to a subtree (`details *` instead of the page) plants a control in every region the narrowing drops (the banner outside its `<details>`, the empty-state line) and runs the old and new test against it.
- A unit that loads a module which re-validates input that an earlier layer already validated moves the earlier layer's tests onto a page without the module (or keeps both configurations in the parametrisation); the earlier gate is mutated with the module absent.
- A hand-written lexer behind a security scan is checked for **desync**: plant one common-idiom construct that could confuse its string/regex state (`return /'/…`, a quote inside a template expression) before a known sink, and require the sink to stay red; the lexer must also fail loudly when it ends in an open string.
- A check or collector that reads files it does not control and feeds them to a parser is run once with a planted worst-case input per axis (one very long line, one very large file at the read cap, very many small files) and its wall time compared with its own budget; a cap on bytes is not a cap on work. The planted run is a test, not a one-off.
- A retry counter that is given back when a remote write fails is checked against every error the client can raise after the server has committed (a 5xx, a connection closed before the response, an unreadable body), not only a timeout; a test double commits and then raises each one, and the attempt must stay counted.
- A message, spec line or skill that names a recovery command is checked by running that command once for each kind of subject the message can be about (each file class, each state). A command that exits 0 and changes nothing is a finding, and every other copy of the instruction is swept, skills included.
- A look that decides whether to launch and takes several calls (`docker ps` then `inspect`, a manager probe then a state read) is tested with each call failing alone, using the output the real tool gives on failure; the result must be "unknown", never "absent".
- A command that lists what is in use before a destructive step is tested with something that begins after the list and before the step, with a service that is ending (neither up nor down), and with a list that lacks an entry known to exist (the caller itself). Each must be told before the step.
- Where a command falls back or loops over the result of a lookup (`found or ()`), plant the lookup's failure together with the thing it would have found, and read the final report and the exit code, not only the warning before the question.
- A guard that is asked of one reading of a state, while the action uses a later one, is tested with only the first reading failing. A stub that fails always, or from a moment on, cannot show this: fail exactly the k-th call, for every k.
- A command that manages local containers and can be started from another project is run with DOCKER_HOST and DOCKER_CONTEXT pointing elsewhere (a stub docker records them); it must refuse before its first listing, not only before its first change.
- A filter that masks secrets in quoted output is run on a coloured line, on a line cut at the edge of its window, on the secret-bearing lines this repository's own files write, and on a long line of its own trigger text with a time limit.
- An MCP server or hook that an agent carries into every project is started once with a foreign DOCKER_HOST (stub docker), PYTHONPATH and the server's own override variables set; none may change what it runs or which store it reaches.
- A prompt used outside its repository names a script by a path the project cannot supply (through ~/.claude/agents), never relative to the current repository.
- A spec's sentence on when a command exits 0 or not, or leaves something running, is checked term by term against the expression that decides it: for each term, set it alone and compare what the sentence predicts with what the code returns.
- A guard that tracks shell state (`cd`, variables) is checked with a state change inside each construct that runs in a subshell (`&`, a pipe, `( )`, `$( )`), once where the leak would refuse and once where it would allow.
- A fixture that collects violations is planted with one swallowed violation at import, in a module-scoped setup and in its teardown, not only inside a test function.
- A case table that holds two implementations equal is checked by writing a second implementation that is wrong on purpose and passes it. Each difference found becomes a case. The table also states where shared files are and what a record holds at each stage.
- A text that says what happens when a guard breaks is checked against each way it can break: missing, crashing, empty, and switched off or dropped by its host's settings. It names the silent ones, and its repair command is tried on each.
- A guard that blocks when its own file is missing is checked against every documented or obvious cleanup (key removal, rollback, deleting its folder); none may delete the guard while its registration remains.
- A guard that recognises programs behind wrappers is run with every launcher the repository's own plans and scripts use (`systemd-run`, `setsid`, `screen`). A second layer that relies on an inherited environment variable is checked under each launcher that does not pass the environment on.
- A guard whose silence means "allowed" is run as an empty and a truncated file, not only missing, crashing and hanging.
- A guard that looks through a wrapper program is tested with each wrapper option that changes the folder, the user or the environment, and with the wrapper's own default folder.
- A program that predicts what a shell will do is compared with the real shell on random scripts over planted data; hand-written cases alone are a bound.
- A "for tests only" parameter that changes where a secret goes, or skips a check on it, is called without the test fixtures: it must not reach the real secret by default.
- Code that sends a secret over `http.client` is run once with the class-wide `debuglevel` on, and the output is searched for the secret.
- A prompt that hides a secret is run in a real shell in a pseudo-terminal: typed before the prompt appears, stopped with Ctrl-Z and resumed, killed with text waiting, and after an empty line; screen and history are searched for the secret.
- A long-running service is run once with its error output closed (the reader of the pipe gone): each request must get the same answer and leave the same records as in a control run.
- A check that a running program equals its committed source is tested with a compiled file that is out of date (same size, same second) and with an edit undone between loading and checking.
- A summary that tells the owner what a change does is tested with an entry removed and an entry renamed, not only changed, and with every other key by which the consuming program can reach the same effect (an override, a fallback).
- A guard over a data file is tried with the library that writes that file's format (`sqlite3.connect` for a database), not only with shell verbs and `open()`.
- A `PreToolUse` hook that enforces a prohibition also blocks when it fails to run (`onFailure: "block"` or `|| exit 2`, whichever a probe shows blocks), and is tested with its script missing and crashing.
- A shell hook that decides by printing JSON is run with a planted `BASH_ENV` that prints one line; the decision must still be the only thing on stdout.
- A change that makes one record wait for another is run with each reason the other can never proceed,
  and the waiting side's message names that reason and the action that ends the wait.
- In a spec-update check, a sentence about a record's state during a wait is probed in each phase the record
  can be in (its own write still in progress, its subject removed), not only the settled one.
- A requirements document that says something exists or "keeps working as today" is checked by opening the asset or running the behaviour, not by counting files or reading the component's description. An existing defect inside a "keeps working" requirement is a finding.
- A notice that arises from elapsed time instead of a write names, for each place it appears, the process and moment that emits it. A dismissal stored as a count is tested with a count that falls and rises again.
- A "the reader changes nothing" test on an SQLite file also runs on a record left by a writer killed in mid-write and on a missing path; on a healthy file a writable connection passes it too.
- A measurement that reads a trace, log or counter names the setting that turns it on in the measured path and the line that writes each value; a dry run on a stub reads every value back before the paid run. "Goes to the trace" is not evidence that a trace is written.
- A tool that joins files from several people is given a byte copy of one file in the place of another, a file of the same shape from another run, and each file under another declared kind; each must be refused or named in the report.
- A list whose items have a button that removes the item (dismiss, delete) is double-clicked in a real browser against a fast server: only one item may go. A test that clicks elements by reference does not see the list move under the pointer.
- A tool that turns records into a pass is run once with one planned item missing from its input, once with a mechanical check and the human or agent readers disagreeing, and once with an input stopped early. Each must be named in the output; a pass or a silent smaller count is a finding.
- An override that lets a run go on after a stop (`--cause`, `--force`) is tried with a stop of one kind followed by a fault of another; it may accept only the fault it was given for, and what it accepted is in the report.
- A comparison that proves a recorder is run on real output with each field changed, and with text moved between neighbouring fields; a field that is never set in that output is named as not covered.
- A text that joins two separately polled answers is tried with each of them older than the other, including a change made from another tab, and every text that appears in between is recorded.
- A report of a measured run is checked item by item against what the run's frozen rules say it reports ("reported", "the report says", "the report counts"). A required figure that is absent is a finding, also when the verdict does not depend on it.

## Do not report

- In a spec-update check, a spec that departs from the plan where it matches the shipped code.
  The plan is not the baseline.

## Evidence bar

- State whether each finding was verified (run, traced end to end, checked against docs) or
  inferred. A fix you suggest is a claim: run it, and check its reach (callers, inbound
  citations) before you propose it.
