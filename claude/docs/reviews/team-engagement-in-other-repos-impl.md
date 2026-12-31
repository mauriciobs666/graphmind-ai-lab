# Team engagement in other repos: implementation review

> **Status:** active · **Owner:** `analyst` · **Tracks:** GAL-F0063

## Pass 1 (2026-12-27): U1, `wi key pool`

### Scope and verdict

The uncommitted diff under `skills/work-items/` (`SKILL.md`, `cli.py`, `keys.py`,
`tests/test_keys.py`) against `claude/docs/plans/team-engagement-in-other-repos.md` §3.5, §4 U1, §5
U1 and FR-5b.

**Verdict: approve with suggestions.** No blocker. U1 does what the plan asks. F1 should be settled
before U2 writes the reader of `feeds_pool`.

CPG: considered, not relevant — `cpg_falkorchat` does not cover these files.

### Findings

**F1 (major, for U2; small change in U1) — a non-boolean or missing flag reads as feeding.**
Verified by running `wi key pool AAA` on hand-written lists: `"feeds_pool": "false"` and `"off"`
print `on` (`bool()` of a non-empty string, `skills/work-items/scripts/wilib/keys.py:146`). Plan
§3.5 denies only on `feeds_pool: false`, so a hook written literally also allows `"false"` and an
entry with no flag, while `pool` refuses a missing one. Inferred for the hook, which does not exist
yet. Either case needs a hand edit of `keys.json`, but the failure is an opted-out project writing to
the shared pool.
Also verified: with two entries for one key, `set_pool` changes only the first and reports success,
so a reader that takes another entry still sees the old value.
Suggestion:
- In `pool`, refuse unless `type(entry["feeds_pool"]) is bool`, with a test planting `"false"`.
- In `set_pool`, set every entry with the key, or refuse a duplicate.
- In U2 (`teco` to put it in the brief): allow only when every entry for the key has
  `feeds_pool is True`; deny anything else, with planted `"false"`, missing-flag and duplicate cases.

**F2 (minor) — a reader can see an empty list while `wi` writes, and a failed write leaves it
empty.** `_write` (`keys.py:114`) truncates the live file, then writes. `pool` and `suggest` read
without the lock, and so will the hook. Verified:
- With `set_pool` in a tight loop, 6975 of 27932 `pool` reads of another key answered "not listed".
  `_load` turns an empty file into `[]`. The share reflects the loop, not real use, where writes
  are rare.
- With `os.pwrite` raising `ENOSPC`, `keys.json` was left at 0 bytes: every entry and opt-out gone
  until restored from git.

Under §3.5 both deny ("key not listed"), so nothing leaks. The costs are a feeding project's capture
refused for good if the agent does not retry, and a later `claim` writing a one-entry list over the
loss. The truncate-and-write predates this diff (`claim`); `set_pool` adds a second path to it.
Suggestion: write a temporary file and `os.replace` it, and after taking the `flock` reopen if the
path's inode changed (without that check a waiter writes to the replaced file). Prototype in the
appendix: the loop then gave only correct reads (15698 of 15698). Add a test that fails the write and
requires the old list intact.

**F3 (nit) — a non-object entry gives a traceback.** `["x"]` in `keys.json` raises `AttributeError`
from `_entry` (verified) instead of `wi: ...`. `check_key` already did this for `claim`. `_load`
could refuse non-object entries for all callers.

**F4 (nit) — `wi key pool GAL off` has no effect.** It reports success, but §3.5 passes the team's own
key before reading the flag (read from the plan). Acceptable if intended, since FR-5b concerns other
projects.

### What's solid

- The write is under the same `flock` as `claim`, the unlisted key exits 1 without writing, the
  missing list is not created, and the `SKILL.md` line carries the stakeholder condition.
- `python3 -m pytest -q` from `skills/work-items/`: 524 passed.
- The tests can fail. Each of these mutants in a scratch copy reddened `tests/test_keys.py`: no lock
  in `set_pool`, missing flag allowed through, integer flag written, no truncate.
- `docs/SPEC.md` §3 and §10 do not yet list the command; the plan puts that at feature close.

### Open questions

None. No new `REVIEW.md` line proposed.

## Pass 2 (2026-12-27): U1 revised

**Verdict: approve.** No new blocker, major or minor. CPG: considered, not relevant — as in Pass 1.

- **F1: fixed in U1.** `pool` refuses a non-boolean, missing or disagreeing flag, and `set_pool` sets
  every entry. The command the refusal names (`wi key pool AAA off`) was run on two such lists and
  then `pool` printed `off`. The U2 half stands: the hook allows only when every entry for the key has
  `feeds_pool is True`, and denies an unusable list.
- **F2: fixed.** The tight-writer loop gave 37272 correct reads of 37272. Five rounds of 46
  concurrent `set`, `claim` and `pool` processes, half through a symlink, lost no write, kept the link
  and mode 0664, and left no temporary file.
- **F2, the Pass 1 prototype: superseded.** It raised a `FileNotFoundError` traceback when the list
  was removed while a writer waited (run); the revision answers `wi: key list ... not found` (run).
- **F3: fixed.** Covered for `claim`, `suggest` and `pool` by the new non-object tests.
- **F4: not changed**, as intended.

Checks: `python3 -m pytest -q` from `skills/work-items/` gave 555 passed. Each of these mutants in a
scratch copy reddened `tests/test_keys.py`: no inode check, no removed-file catch, no `fchmod`, no
symlink resolve, no temporary-file cleanup, in-place write, no boolean check, no agreement check, set
first entry only, no non-object check. Eight parallel runs of that file on 4 CPUs gave 81 passed
each.

## Appendix: F2 prototype (Pass 1, superseded by `keys.py`)

Run in a scratch copy of the skill: 523 passed, 1 failed (`test_frontmatter_valid`, which compares
the skill name with the copy's directory name). With the inode check replaced by `if True:`, two
existing tests redden (the concurrent-claim test and the new lock test).

```python
@contextmanager
def _locked(path):
    path = path.resolve()               # os.replace must hit the file, not a symlink to it
    while True:
        try:
            fd = os.open(path, os.O_RDWR)
        except FileNotFoundError:
            raise _missing(path) from None
        fcntl.flock(fd, fcntl.LOCK_EX)
        if os.fstat(fd).st_ino == os.stat(path).st_ino:
            break
        os.close(fd)                    # replaced while we waited
    try:
        yield fd, _load(os.pread(fd, 1 << 24, 0).decode("utf-8"), path)
    finally:
        os.close(fd)


def _write(fd, entries, path):          # callers pass path.resolve()
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as out:
            os.fchmod(out.fileno(), os.fstat(fd).st_mode & 0o777)
            out.write(json.dumps(entries, indent=2) + "\n")
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
```

## U3a part 1: `project-kickoff` skill and template — Pass 1 (2026-12-27)

### Scope and verdict

The untracked `skills/project-kickoff/SKILL.md` and `references/AGENTS.md.template`, and the added
row in `skills/README.md`, against plan §3.1, §3.2, §3.4, §3.6, §3.7 and §4 U3a item 1, the
requirements, and root `AGENTS.md`. The link and the check files (U3a items 2 and 3) were not in
scope.

**Verdict: approve with suggestions.** No blocker. K1 is a small edit worth making before the commit.

CPG: considered, not relevant — Markdown only.

### Findings

**K1 (major) — neither kickoff commit is told to carry no session link.** Verified. The rule reaches
the new project only through the template's "Commits" section. The step 2 commit goes to the team
repository before any `AGENTS.md` exists, and a stopped kickoff (step 4) commits step 6 with no
`AGENTS.md` at all. The team repository's guard for it is a project setting
(`.claude/settings.json:49`), absent from `~/.claude/settings.json`, so it does not apply to a
session opened in the new project. A harness attribution instruction there would add the link.
Suggestion: one line in the skill covering both commits: "Neither commit message carries a session
link."

**K2 (minor) — the `keys.json` check misses staged changes.** Verified in a scratch team repository:
with another edit to `keys.json` already staged, `git diff -- keys.json` showed only the new entry
and the path-limited commit took both. Suggestion: `git diff HEAD -- keys.json`, which shows the
staged edit (run).

**K3 (minor) — `tico` cannot do step 5 as worded.** Traced. "Copy" reads as `cp`, a Bash write that
`claude/tico/tico.md:215` rules out. Suggestion: "Read the template and `Write` it to `AGENTS.md`".
For U3b: plan §4 U3b item 1 widens what `tico` may write and commit but names no `git init`, which
step 2 runs and the same line does not cover.

**K4 (minor) — an interruption between `claim` and `init` has no way forward.** Verified: a second
`claim` exits 1, "already claimed", and the resume bullet covers only the case where `project.json`
exists. Suggestion: if the key is refused as claimed and `wi key pool KEY` and the list entry show
this repository and the agreed key, skip to `wi init`. Inferred: a `.claude/` directory the harness
may create would also fail the "only this kickoff's own files" test.

**K5 (minor) — the template drops root `AGENTS.md`'s context-file and compaction rules.** Read.
Nothing tells an agent that the new `AGENTS.md` is always loaded, is rewritten rather than appended
to, and holds no history, while the first build records commands in it and "Adding later" only
appends. The Archive paragraph also loses that the close list includes status-tracking sections of
living documents, and that an item is checked to be in `HISTORY.md` before deletion. None of these
is cited as "root `AGENTS.md`" in the prompts, so U3a's done-condition does not catch them.
Suggestion: under "Documents", "`AGENTS.md` is loaded into every session: keep it to what is true
now; replace a wrong entry, do not add beside it; history goes to `docs/HISTORY.md`", and two
clauses in the Archive paragraph. In the skill, "never rewrite or replace what kickoff wrote" should
say it binds the additions on request (AC-5), not later updates of the run and test commands.

**K6 (nit) — "Adding later" has no commit step.** Say to commit the added files by path, with no
session link.

### What's solid

- The command sequence runs as written. In a scratch directory outside every repository, with
  `WI_KEYS_FILE` on a copy of the list: `suggest`, `git init`, `claim --no-pool`, `init`, the
  team-repository commit, `wi new F --sync`, `flush`, `check` (no output, exit 0), and both forms of
  the step 6 commit, with and without `AGENTS.md`. The pre-existing README stayed untracked. The real
  `keys.json` was not touched.
- Every hit of the plan's `root `AGENTS.md`` sweep that binds work in a project has a template
  section. The status table, owner table, roles, collision rules, growth-stops check and five close
  steps match the source.
- The inline readiness review is consistent with `claude/analyst/analyst.md`, and the brief carries
  the growth-stops text the new project cannot yet supply.

### Open questions

None. No new `REVIEW.md` line proposed.

## U3a part 1 — Pass 2 (2026-12-27): K1 to K6 revised

**Verdict: approve with suggestions.** No blocker. K7 is worth fixing before the commit. CPG:
considered, not relevant — Markdown only.

- **K1: fixed.** The skill's opening covers every commit in either repository; the template's
  "Commits" section agrees.
- **K2: fixed.** `diff HEAD` shows a staged edit (run in Pass 1).
- **K3: fixed** in the skill (`Read`, then `Write`). The `git init` grant stays with U3b.
- **K4: partly fixed**, see K7. `.claude/` is now allowed in an empty repository. `git -C` on the
  linked skill directory reaches the tracked `keys.json` (run).
- **K5: fixed.** The template states the rule for `AGENTS.md` and both Archive points; the skill's
  "never rewrites" now binds only additions.
- **K6: fixed.**

**K7 (major) — K4's resume path drops the pool answer, and is easy to miss.** Verified on a copy of
the key list:

- It continues "after the `claim`", so `--no-pool` is never applied. With a key already claimed as
  feeding, `claim --no-pool` exits 1 and `wi key pool KEY` still prints `on`. A stakeholder who
  answers "no" on resume has a project that feeds the pool (FR-5b).
- It starts only when `claim` refuses. On resume, step 1's `suggest` skips the claimed key and
  proposes another (`SWS`, then `SCR`), so a second key can be claimed for the same project.
- An entry claimed under an alias does not record "this project's repository name".

Suggestion: put the check before `suggest` in step 1: "If `keys.json` already lists this project's
repository name or agreed alias, ask the stakeholder whether that claim is this project's. If so,
reuse the key and skip `claim`; compare `wi key pool KEY` with their pool answer and, if it differs,
set it with `wi key pool KEY on|off` and commit that change as in step 2." The `suggest`, `claim` and
`pool` behaviour it relies on was run; the wording itself is untested.

## U3a part 1 — Pass 3 (2026-12-27): K7 reworked

**Verdict: approve.** The skill and template can be committed. No new finding, from the fix or from
the original design. CPG: considered, not relevant — Markdown only.

- **K7: fixed.** The claim check now precedes `suggest`, a claim under an unfound name is asked for,
  and a kept claim gets the pool answer. Run on a copy of the key list: claim as feeding, stop, then
  `pool KEY off`, `diff HEAD` (the entry only), the key-list commit and `init`, each succeeding and
  leaving nothing uncommitted in the list.
- **K4: fixed**, through K7.

## U2: pool-capture guard and graph skip — Pass 1 (2026-12-27)

### Scope and verdict

The untracked `claude/scripts/guard-pool-capture.sh`, its test and the two wrappers, and the diff of
`claude/teco/hooks/ensure-environment.sh` and its test, against plan §3.5, §3.7, §4 U2, §5 U2 and
FR-5a, FR-5b, with the stricter rule that every entry for the key must have `feeds_pool` true. The
hooks are not registered yet (U3b). The security review of the same diff is separate.

**Verdict: approve with suggestions.** No blocker or major. Every row of §3.5 is implemented, in
order.

CPG: considered, not relevant — no CPG covers these shell files.

### Findings

**G1 (minor) — a broken flag is reported as the stakeholder's opt-out.** Verified:
`guard-pool-capture.sh`, `judge`. A `"true"`, `1`, `null`, missing or disagreeing flag denies with
"this project does not feed the pool; do not retry". The agent is told a decision was taken when
the list is damaged, and the parenthetical does not say how to repair it (root `REVIEW.md`,
fail-closed line). Suggestion, ahead of the existing `all` test:

```python
if any(type(e.get("feeds_pool")) is not bool for e in entries):
    raise Deny(f"keys.json has no true/false feeds_pool for {key}; "
               f"the stakeholder sets it with `wi key pool {key} on|off`")
```

Run on a scratch copy: 28 cells of the shipped test fail, all on the reason text only (each still
denies), so their expected reason changes with it. A true/false duplicate keeps the opt-out message
under this snippet. `wi key pool` refuses it too, so extending the condition to disagreement is
reasonable.

**G2 (minor) — the worst-case run plants one input axis.** Verified:
`test-guard-pool-capture.sh`, "largest bulk", holds many short lines only. Root `REVIEW.md` asks for
a planted run per axis. Run today on the shipped guard, 20 documents of one 500,000-character line:
spaces then the label, allowed in 0.5 s; the label, spaces, then `x`, denied in 0.6 s. Add both as
cells. What they would catch: the label pattern without its `^` anchor did not finish one such line
in 15 s (run), which under the hook timeout lets the call through.

**G3 (nit) — the two wrappers have no header comment.** Verified: every other
`claude/*/hooks/guard-*.sh` states its agent, matcher and core. Add the same few lines.

**G4 (nit) — "An unreadable team key or key list skips nothing" holds for a missing file, not a
damaged one.** Verified on the `json_keys` function: a truncated list still yields `DEV`, so its
graphs are still skipped. The result is harmless. A key split from `"key":` by a newline or written
with a `\u` escape is not read (graph reported, the safe side); `wi` writes neither. Say "missing or
unmatched" in the comment and the test header.

### What's solid

- `test-guard-pool-capture.sh`: 236 passed, 0 failed. `test-ensure-environment.sh`: pass; with
  `--mutants`, shipped green and every mutant red.
- The tests can fail. In scratch copies of the guard these reddened it: no `-I`, `== True`, `any` for
  `all`, no `^`, no `$`, no `re.MULTILINE`, only the first document checked, empty bulk allowed, the
  team key passed before the list is read, no `cwd` fallback, `OSError` read as "no project",
  `WI_KEYS_FILE` honoured.
- Five mutants survived and are behaviour-equivalent for any list `wi` writes: no `re.escape`,
  `Exception` for `BaseException`, and no type check on the key, the entries or the texts (each
  still denies through the catch-all, or a crash that `|| exit 2` blocks).
- The tool classification is read from `mcp.py`, so a new server tool fails the test.
- Core in `claude/scripts/`, one wrapper per agent, names matching the existing pattern. A missing
  core makes each wrapper exit non-zero (tested).

### Carried to later units

- Nothing runs `test-guard-pool-capture.sh` yet; U3b item 4 adds the audit check.
- The registration, `claude/AGENTS.md` "Hook machinery" (U3b) and the `SPEC.md` sections (feature
  close) are not in this unit.

### Open questions

None. No new `REVIEW.md` line proposed.

## U2 — Pass 2 (2026-12-28): G1 to G4 and security S1 to S3 revised

**Verdict: approve.** No blocker or major; one minor carried to U3b (N1). CPG: considered, not
relevant — as in Pass 1.

- **G1: fixed.** A non-boolean, missing or disagreeing flag has its own message, naming
  `wi key pool DEV on|off`; `false` keeps the opt-out message.
- **G2: fixed.** Both long-line cells are in; the unanchored pattern times one out.
- **G3: fixed.** Both wrappers have the header.
- **G4: fixed.** The comment and the test say "missing".
- **S1: fixed.** `bash -p` and absolute paths; each reversion tried reddens the suite.
- **S2: fixed.** Removing the empty-program check reddens "program not loaded blocks".
- **S3: fixed**, and it agrees with `cypher-mcp/server.py`. Run through the server's MCP tool call
  against a throwaway FalkorDB: 17 statements, 15 `agent` values (absent included), seeded and
  empty, 510 cases. The guard gave no decision exactly when `agent` was absent, `null` or `""`, and
  no such case changed the store. Positive controls: the producer write and the curator clear
  changed it in the matrix, the author write in a separate call. The string `"null"` reaches the
  server as no agent and is denied by the guard, the stricter side.

**N1 (minor) — the widened matcher is carried only by the ledger.** Read: the coordination ledger's
ruling names it; plan §3.5 and §4 U3b still give `mcp__falkor-chat-agent-team__.*` alone. A
registration written from the plan drops the `cypher` rule silently, since this suite drives the
wrappers and never reads a matcher. Suggestion: put the matcher in U3b's brief, and have the audit
check that asserts it (U3b item 4 (c), expected string written out) land in a small round before the
registration, red until U3b registers it. The guard section of `claude/docs/SPEC.md` should state
the rule at close.

Checks: `test-guard-pool-capture.sh` gave 498 passed, 0 failed, and the same in eight parallel runs
on 4 CPUs (load 12); `test-ensure-environment.sh` passed (its mutants not rerun: only comments and
cell names changed since Pass 1). In scratch copies, each of these reddened the suite: the old
shebang in the core or either wrapper; a `PATH` lookup for `readlink` (core, `teco` wrapper), `dirname` (`teco` wrapper) or `python3`; no
empty-program check; a falsy or blank `agent` read as none; every graph call passed; no team-repo
early exit; no read hint; no disagreement, boolean or opt-out check; no `^`. Not run: a live
registration, so how the harness reads the two-part matcher is unprobed.

## U3b and U3a.2: prompts, hook registration, audit checks — Pass 1 (2026-12-28)

### Scope and verdict

The uncommitted diff under `claude/` and `skills/` (without `claude/docs/SPEC.md`,
`claude/cobb/kaizen/plan.md` and the ledger) against plan §3, §4 U3a item 2 and U3b. The hook wiring's
security is a separate review. The manual and the `SPEC.md` sections are later work.

**Verdict: approve with suggestions.** No blocker or major. The changed sentences agree with their
prompts, with each other and with `project-kickoff`.

CPG: considered, not relevant — prompts, shell and one check script.

### Findings

**R1 (minor) — two of the coordgraph lint errors are this feature's.** Verified: `docs/BACKLOG.md:331`,
the `Depends on` line of `GAL-F0082` (commit `b946eb6a`), gives two of the 10 `lint` errors behind the
failing audit, so not all of that failure is older than the feature. In a scratch copy,
`- **Depends on:** C-1001` took the count from 10 to 8 with no `GAL-F0082` error. The trigger ("the P2
plan") then goes into the item body.

**R2 (minor) — the graph name for a new project is stated only in `project-kickoff`.** Read:
`teco.md` (graph-dba handoff, CPG freshness), `cpg-analysis` §1 and the specialists still say
`cpg_<component>`, and `joern-cpg`, which `graph-dba` loads to build, says nothing about another
project. A build asked for outside "Adding later" (`teco` finding "no CPG") can take a team graph's
name on the shared FalkorDB; the loader refuses a non-empty graph, which leads to a guarded `--reset`
question about the team's graph. Suggestion, beside the new artifacts sentence in
`skills/joern-cpg/SKILL.md`: "In another project the graph is `cpg_<key>__<component>` (key in lower
case, two underscores), never `cpg_<component>`."

**R3 (minor) — `coordination-graph` has no other-project limit, and six more agents can now load it.**
Its description fires on writing a backlog item, so a delegate can. Read, not run (`sync` writes the
shared graph): a relative path is taken against the team repository (`commands_store.py:_relative`),
so `sync docs/BACKLOG.md` syncs the team's file and exits 0, and the agent reports the project's file
mirrored; a path the team lacks prints `skipped` (`sync.py:sync_paths`); an absolute path fails.
Mitigating: `coordgraph` is not on `PATH`, and the documented entry is a repository-relative script.
Suggestion, under "Entry point": "The graph mirrors only the repository that `~/.claude/agents` links
into. In another project run no `coordgraph` command; the files there are the only state."

**R4 (minor) — nothing fails when an agent loses `Skill`.** Verified: with `Skill` removed from
`analyst`'s `tools:` in a scratch copy, checks 20 to 23 pass. FR-6 and AC-4 then fail for that agent
with no signal. Suggestion, in check 21 of `claude/scripts/audit-team.sh`: every agent whose
frontmatter has a `tools:` line lists `Skill`. The rule holds for any new agent, so it can be added in
its own small change; the removal above is its red case.

**R5 (nit) — the sentence checks do not see an exception added after the sentence.** Verified: "A file
name may be kept when useful." appended after the label sentence in `coder` or `teco` passes checks
20 to 23, as does an HTML comment opened before it. Every in-sentence weakening is caught. A substring
check cannot do more; review of prompt diffs covers it. No change asked.

**R6 (nit)** — `claude/AGENTS.md`, "Maintenance rules", says the path sentence covers `claude/…` or
`skills/…`; it also covers `cpg/…`.

### Checks run

- `audit-team.sh` on the tree: checks 17 to 23 pass (suite of check 23: 498 cases); it fails on the
  home-path leak and coordgraph lint. None of the modified or untracked files contains the home path.
- Scratch-copy mutants, each red: check 21 (missing link; link to another skill), check 22 (capture
  sentence altered; path sentence altered), check 23 (no `onFailure`; `timeout: 100`; pool-only
  matcher; `|| true`; an `if:`; `async: true`), check 3 (wrong wrapper path). Unmutated copy: green.
- `check-dev-env-agents.py --mutants` (every mutant shown killed), `check-mapping.py`,
  `check-coverage.py`, `check-teco-playbooks.py`: green.
- Plan §3.5, "in another project the pool connection comes only from `teco`/`tico`": true on this
  machine. Server names only were read: no user-scope or project-scope entry in `~/.claude.json`, no
  plugin, no MCP key in the user settings, no `/etc/claude-code`, no `.mcp.json` in `~/`, `~/prg/` or
  `~/.claude/`. It would stop being true if a project defined the server itself (AC-7 forbids).
- N1 of U2 Pass 2: fixed. Check 23 writes the two-part matcher out and reddens without the graph half.

### What's solid

- The label and path sentences are byte-identical in all 13 prompts, `devops` outside its persona
  markers.
- "No lesson into the team repository's files" covers each instruction found that writes one from a
  working session (`graph-dba`, `falkordb-quirks.md`, `cobb`, `agent-maintenance`, `agent-standards`).
- `tico`'s write purposes, commit grant (e) and the kickoff steps match.

### Open questions

None. No new `REVIEW.md` line proposed.

## U3b and U3a.2 — Pass 2 (2026-12-28): R1 to R4, R6 and security H2 revised

**Verdict: approve.** No blocker, major or minor. CPG: considered, not relevant — as in Pass 1.

- **R1: fixed.** `coordgraph lint` gives 8 errors, none on `GAL-F0082`; the trigger is in the item body.
- **R2: fixed.** `skills/joern-cpg/SKILL.md` states `cpg_<key>__<component>`, matching the kickoff skill.
- **R3: fixed.** `skills/coordination-graph/SKILL.md` forbids `coordgraph` in another project, under
  "Entry point".
- **R4: fixed.** Run: check 21 is red with `Skill` removed from each of the six agents, replaced by
  `SkillX`, with an empty `tools:`, and with a `tools:` line newly given to `coder`; green with `Skill`
  last without spaces, a YAML list and a trailing comment.
- **R5: not changed**, as intended.
- **R6: fixed.**
- **Security H2: fixed.** Run: check 23 is red for each of `teco` and `tico` with the pool or graph
  server renamed or declared a second time, and for `coder` declaring either server, by name, by
  reference, or the same target under another name; green with an unrelated server.

**Nit R7** — check 23 passes `mcpServers` written as a mapping instead of a list (run: `coder`
declaring the pool URL that way stays green; only the keys are read). Every prompt uses the list form,
and whether the harness accepts a mapping was not checked. A "must be a list" failure ahead of the
loop reddened that plant in a scratch copy and left the control and the green cases green.

**Nit R8** — the root `REVIEW.md` line committed in `530508ae` ("names a script by a path the project
cannot supply") reaches `cobb.md`, which names `claude/scripts/audit-team.sh` twice relatively (grep of
the 13 prompts; no other has one). Its path sentence says where that resolves, and check 20 enforces the
rule for `teco` and `tico` only. Text older than this diff; `~/.claude/agents/scripts/audit-team.sh`
would satisfy the line.

On the real tree checks 20 to 23 pass; the audit still fails on the home-path leak and coordgraph
lint. The guard suite was skipped in these runs: no file it tests changed since Pass 1.

## Spec check at the close (2026-12-31)

The uncommitted `claude/docs/SPEC.md` and `skills/work-items/docs/SPEC.md` against the code of
`a3200782`, `0ae45cf3`, `91ac4a6a`, `f97ac93a` and `bca296e2` (baseline `8c02f9fa`), changed and
unchanged lines.

**Verdict: needs changes**, for C1 alone (one sentence). No contract the diff changed is missing.

CPG: considered, not relevant — specs, shell hooks and a small CLI change, read directly.

### Findings

**C1 (major, verified for this repository; inferred for another project) — §2.1 says a spawned agent
gets every tool.** "So does every agent that a `teco` or `tico` spawns (§5a)" follows "gets every tool
of these servers". A `tools:` line still limits an inherited server (§2.1, "gets only those tools"):
this check ran as a spawned `analyst` and had the graph tool and three pool tools, no `ccg` tool and
no `delete_document`. What a spawned coordinator passes down is the servers, without its hooks.
Fix: "These servers also reach every agent that a `teco` or `tico` spawns (§5a.2); its `tools:` line
still limits which of their tools it gets."

**C2 (minor, verified) — §5a.3 "It judges the MCP tools only"** contradicts §5a.2, which judges
`Agent`, `Task` and `Skill`. Fix: "To the pool and the graph, it judges the MCP routes only."

**C3 (minor, verified) — §2.2 "nothing is copied into the project"** is false for conventions: kickoff
writes `AGENTS.md` from a template, and §5a.3 says so. Fix: "no agent or skill file is copied".

**C4 (minor, verified, unchanged line) — §6.4 "`teco`'s `PreToolUse` command ends in `|| true`"**:
`teco` now has two `PreToolUse` commands ending in `|| exit 2` (frontmatter read). Fix: "The playbook
hook's `PreToolUse` command".

**C5 (nit, verified, code not spec) — a `keys.json` that is not UTF-8** makes `wi key claim` and
`wi key pool` exit 1 with a `UnicodeDecodeError` traceback, not the `wi:` message §10 promises for
invalid JSON; the other four damaged lists tried give the message. No change needed for the close.

### The four reported differences

All match the code, so the spec is right to state them: the matcher covers `mcp__cypher__query`; a
team-key graph write passes with a corrupt `keys.json` (run, another key denied); the skill row reads
`CLAUDE_CONFIG_DIR` and needs `SKILL.md` (run: linked folder without it denied); a same-named project
server yields the same tool names, so `teco`'s and `tico`'s matcher judges it (read; not run live).
Plan 2 §4's first limit is wrong for `.mcp.json` in those sessions.

### Security limits left to this check

| Row | Spec states it | Checked by |
|---|---|---|
| S4: session opened above an opted-out project | correct (§5a.3) | guard copy: allow; control inside the project: deny |
| S4: `project.json` with the team's key | correct | same: allow |
| S4: `disableAllHooks`; hostile repository | correct, including "not established" for frontmatter hooks | `skills/agent-standards/claude-code.md`; not probed |
| H3: capture before `wi init`, or no `.work-items/` | correct | guard copy: allow |
| H3: server name | correct: another name unguarded, the same name judged | matcher and frontmatter read |
| H3: `redis-cli`, hand-made HTTP | correct | only `teco`/`tico` tool matchers read: `Bash` is not among the guard's |
| H4: team files protected by prompt only | correct (`teco`/`tico` ask, `cobb` writes, `Bash` unguarded) | write guards run on a team file from another root: `ask`, `ask`, `allow` |

D2 is stated as the accepted limit; the five skills listed are the five with `allowed-tools`.

### D3: the template sentence

Run in a scratch repository with a sandbox key list, project-kickoff's order.

| Case | `wi check` |
|---|---|
| After kickoff | 0 |
| Control: five family documents committed, no sync | 1, the five `family-no-item` findings |
| `wi headers sync` before committing them | 0, also on a clone |
| One commit per document, sync before each | 0, also on a clone |
| First document committed without sync, sentence followed for the next | 0 in the working tree, **1 on a clone** |
| Document without a header block | 1; sync exits 0 and says nothing |

The sentence names the right command at the right moment (before each document commit), in the file
every session of the project loads, and `work-items` gives the way to run `wi`. **Minor, not blocking
the close:** one missed sync does not heal. The later sync rewrites the committed document, and "leave
the other files it changed to their owner" keeps it out of every later commit. Fix (run: clone check
0): "include its change to the documents you are committing and to committed documents whose only
change is that header; leave the rest to their owner." Projects already started keep the text they
were given. Whether a live `teco` follows the sentence is not shown: no session was run.

### Checks run

Guard suite 954 of 954; `test_keys.py` 89 passed; `audit-team.sh` (guard suites skipped) checks 20
to 23 pass, and it still fails on the home-path leak and coordgraph lint. `keys.json` unchanged.

Proposed `REVIEW.md` lines: none.

### Pass 2 (2026-12-31): C1 to C4 applied

**Verdict: approve with suggestions.** No blocker or major is open; the close may proceed. Checked by
reading the four places in `claude/docs/SPEC.md` with the text around them.

| Finding | Result | Rechecked by |
|---|---|---|
| C1 | fixed | §2.1 agrees with §1's `tools:` rule and §5a.2's inheritance; no other "every tool" sentence says otherwise |
| C2 | fixed | §5a.3 no longer contradicts §5a.2 |
| C3 | fixed | §2.2 agrees with the `AGENTS.md` copy in §5a.3 |
| C4 | fixed | §6.4 matches `teco`'s frontmatter: only the playbook's `PreToolUse` command ends in `\|\| true` |
| C5; D3 template gap | open, not fixed in this close (requester's decision) | — |

**Nit N1 (read, unchanged line), §5a.3:** "unguarded for every other agent and session" is too wide
for one case: under `claude --agent teco` or `tico`, the hooks also judge delegates' calls to a
same-named project server (§5a.2). "every other session and agent outside theirs" would be exact. It
errs on the safe side and needs no change for the close.
