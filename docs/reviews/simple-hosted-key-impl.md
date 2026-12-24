# Simple hosted key: implementation review

> **Status:** active · **Owner:** `analyst` · **Tracks:** GAL-F0079 · **Reviews:** `docs/plans/simple-hosted-key.md` (one pass per build unit) · **Item:** `GAL-F0079`

## Pass 1 — U1a, the guard — 2026-12-24

### Scope and verdict

**Verdict: approve with suggestions.** No blocker, 3 majors, 7 minors. Fix M1 and M2 before the guard is installed for the account; both are small.

Reviewed as untracked files on top of `3e6732ff`: `llm-gateway/guard/hosted_guard.py`, `guard_settings_entries` in `simplekey_cli.py`, the guard and private-directory tests with their helpers, and `tests/proof/broken_guard_proof.py`. Baseline: plan §2, §3.2, §4 (row U1, proof, suite-wide fixture), §6. Root `REVIEW.md` applied; `llm-gateway/REVIEW.md` does not exist. Not reviewed: the `guard` and `check` commands (being written), and which deliberate attempts get through (`security-expert`).

CPG: considered, not relevant — no graph covers `llm-gateway/`.

Run by me:
- Guard and private-directory tests: 775 passed in 124 s.
- The rest of the `llm-gateway` suite, without the guard and `simplekey` tests: 1281 passed, 1 failed (the known `/usr/bin/env` symlink difference), so the block breaks nothing there.
- 2,012 distinct Bash commands from this project's session transcripts, and 223 I wrote. No `claude` session was started.

### Majors

**M1. A `cd` or assignment in a background list changes the guard's state (verified).** `Parser.script` skips `&` like `;`, but the shell runs that list in a subshell. Results are wrong both ways:

| Working folder | Command | Now | Should be |
|---|---|---|---|
| `prg/lab` | `cd ~ && ./serve & sleep 2; grep -rn x docs .` | refused | allowed |
| `~` | `cd prg/lab && ./serve & sleep 1; cat .config/llmgateway/x` | **allowed** | refused |

No command in the corpus has a `cd` in a background list (34 use `&`), hence not a blocker. *Improve:* wrap an and-or list ended by a single `&` as a `subshell` command. I ran that change: the table comes out right and all 784 shell, tool and syntax inputs keep their verdicts. Add both rows as cases, since today's tests do not notice the difference.

**M2. `..` after an unknown folder becomes `/`, so ordinary recursive commands are refused (verified).** `Paths._parts` lets `..` delete the unknown component; the empty path then counts as a parent of the private folder. Refused today:
- `grep -rn foo "$(dirname "$0")/.."`
- `cd "$(dirname "$0")/.."; find . -name '*.py' | xargs wc -l`
- `cd "$S"; cd ..; grep -rn x .`
- `cp -r "$SRC/.." /tmp/x`

The reason given ("a parent of the hosted key's private folder") is false. The tests allow `grep -rn foo "$NOWHERE"` but have no case with `..`. *Improve:* in `_parts`, do not remove the component when `parts == [UNK]`. I ran it: all four pass, all 784 inputs keep their verdicts, and `cat "$X/../.config/llmgateway/x"` becomes refused. Add the four as allowed cases and the last as a refused one.

**M3. The suite-wide fixture hides a violation made outside a test function (verified).** `conftest.py` clears `violations` when each test starts. An open of the real folder that is swallowed during import, in a module-scoped fixture's setup, or in its teardown is lost: a planted file doing all three gives `2 passed`. The guard tests themselves use module-scoped `home` fixtures. *Improve:* do not clear at setup; assert and clear after each test, and assert once more in `pytest_sessionfinish`. Plant all three places as the test. (Suggested change not run.)

### Minors

**m1. Function bodies: two wrong states (verified).**
- A body is judged where it is defined, so `cd ~; f() { grep -rn x .; }; cd prg; f` is refused. Removing that call in `Walker.command` changes no test verdict. An uncalled function would then not be judged; `export -f`, `trap f` and `xargs bash -c f` still were, in the forms I tried.
- `local` leaks to the caller: `d=docs; f() { local d=~; ls $d; }; f; grep -rn foo $d` is refused, and `K=~/.config; f() { local K=/tmp; }; f; cat $K/llmgateway/x` is allowed. *Improve:* after a call, restore names declared with `local` or `declare` (not run).

**m2. Some behaviour is not pinned by any test (verified by one-element mutants on the 784 inputs; not every line was covered).** These survive:
- `check_key` and `check_change` in `Walker.shell` (`bash ~/.config/llmgateway/x`, `bash edit.sh ~/.claude/settings.json`: both refused today, neither tested).
- "Recursive only" for `rm`, `chmod`, `zip`, `diff`: `chmod 700 ~/.config` is the missing near miss.
- The module check in `check_module`: any module with an option starting `--si`.
- `modelbench` given as a file.
- `tar`'s long options with a value, and `-C` with a folder that is allowed (`tar -C ~ -czf x.tgz prg/lab`).
- Merging functions and the previous folder after a branch.

Add one case for each.

**m3. Parts that can go, or need a test to stay (verified by the same mutants).**
- `Walker.calls` is written and never read.
- `GREP_LONG`: each of its 27 names can be removed without a failure. It does work (`rg --glob '*.md' '<path>' docs` passes), so keep the names that change a verdict, with one case each.
- Wrappers: most option letters of `strace`, `ltrace`, `chrt`, `ionice`, `sudo`, `parallel` and `xargs` are unpinned. §3.2 names none of `strace`, `ltrace`, `chrt`, `taskset`, `ionice`, `doas`, `busybox`, `parallel`. Dropping those eight is the simplest cut, if `security-expert` does not need them.
- `MAX_NESTING` and `MAX_CALLS` repeat what `RecursionError` and the time limit already do: raised to 10^9, every hostile input still finishes. Keep `MAX_VALUE` and `MAX_ALTERNATIVES`; they bound memory.

Otherwise the size is earned: the test inputs execute every line except error, limit and entry lines and two small escape cases (169, 702).

**m4. File tools have no time limit (verified).** `JUDGE_LIMIT_S` covers shell commands only. An `Artifact` input with 1,000 long paths took 9.3 s and one with 200,000 short strings 8.3 s, close to the hook's 10 s. The result would be a false refusal, never a pass. *Improve:* cap the strings looked at, or run `judge_file_tool` under the same timer with a refusal at the end.

**m5. The hostile tests will be flaky on a loaded machine (verified).** With 16 busy processes on 4 cores the slowest took 5.46 s against `LIMIT_S = 6.0`. The comment says the guard stops after 3 s; it is 2.0. `"~/.*/*/*/* " * 0` adds nothing. The guard tests also add about two minutes to a 50 s suite; joining allowed cases into fewer processes would cut most of it.

**m6. The private-directory block misses some calls (verified on a stand-in folder).** `os.symlink`, `os.chown`, `os.utime` and `sqlite3.connect("file:…", uri=True)` are not seen. Add the first three events and strip `file:` from the last. Separately, `test_the_installed_copy_runs_alone_…` starts the guard on the real home without the block, against plan §4's "every launcher"; it only names paths there, but nothing proves that.

**m7. Plan §4 does not match what a missing hook does (verified in the transcripts).** The plan wants the text `blocking because onFailure is "block"` for all three broken hooks. Python exits 2 for a missing script, which Claude Code treats as a plain refusal. The script's rule is right; the plan sentence needs the correction (`architect`). The missing case therefore says nothing about `onFailure`; crash and hang do.

Nits: `coproc NAME { …; }` and extended globs (`!(a|b)`) are not parsed. They fall back to the text check, so nothing ordinary is refused. `cd ~; rg foo <<< "$X"` is refused although `rg` reads its input there.

### Answers to the brief

- **Rows of §3.2.** All ten have refused cases and near misses, each a real process with the refusal reason checked. Gaps are in m2.
- **Parser.** Of 2,012 real commands one could not be parsed, and none lost its place: a key read appended to each accepted one was always refused as a path. 18 were refused, all as the plan prescribes: 10 name the folder (this feature's own work), 8 pipe a `find` over `/` or `~` into another program. Those eight are ordinary disk-space checks, so this is the refusal the owner's agents will meet most.
- **Time.** The slowest real command took 0.05 s to judge. As a process an ordinary call takes about 0.12 s idle, half of it compiling the file, and at most 0.96 s under the load above. Commands stay under 10 s: 5.46 s at worst. Past 2 s only the key's path in the text is checked, as §3.2 row 4 says; the other rows are then not applied.
- **Child processes.** The block holds there: exit status 97, which neither `assert_refused` nor `assert_allowed` accepts.
- **Proof.** The rule holds both ways. The six stored transcripts pass, and 11 planted variants fail: marker present or absent wrongly, hook never ran, no block text, a permission refusal, another path, no Bash call, the main agent instead of the delegated one, a bad exit status.

### What is solid

The guard fails closed on its own errors, takes the home from the password database, and compares globs without reading the disk. Expected values in the settings test are written out independently. The syntax tests check each piece with `bash -n` and demand the path reason, which catches a parser that lost its place.

### Open questions

None.

### Proposed REVIEW.md lines

Target: root `REVIEW.md`, "Always check". Sources: M1 and M3.

- A guard that tracks shell state (`cd`, variables) is checked with a state change inside each construct that runs in a subshell (`&`, a pipe, `( )`, `$( )`), once where the leak would refuse and once where it would allow.
- A fixture that collects violations is planted with one swallowed violation at import, in a module-scoped setup and in its teardown, not only inside a test function.

## Pass 2 — U3, the Anthropic adapter profile — 2026-12-24

### Scope and verdict

**Verdict: approve with suggestions.** No blocker, no major, 2 minors.

Reviewed: the uncommitted diff against `aa323525` of `llm-gateway/src/llmgateway/{config.py,failures.py,providers/anthropic.py}`, `tests/{test_config.py,test_providers_holder_agreement.py,test_providers_anthropic_profile.py}` and `tests/anthropic_no_profile_vectors.json`. Baseline: plan §2, §3.3, §4 (U3), §6 (AC-9), §7, and Anthropic's pages read the same day. No hosted call was made. `HostedChat` and `SimpleKeyClient` do not exist yet, so what they will do is judged from the plan.

CPG: considered, not relevant — no graph covers `llm-gateway/`.

### Minors

**m1. Two values a model can write in tool arguments cannot be replayed, and one ends in a raw exception (verified on made-up replies; not known whether Anthropic ever sends them).**
- A lone surrogate (`"\ud83d"`) in arguments or in reply text is accepted by `parse`. The next request then raises `UnicodeEncodeError` out of `Gateway.call`: not a `CallFailed`, so no failure class and no call record.
- `1e999` is read as infinity, written as `Infinity`, and refused as `rejected` on replay. The same text in a caller's `arguments` string passes the check: `build` returns `"input":{"q":Infinity}`, which is not JSON. `parse_constant` does not see this case and the test has only `NaN`.

Neither can give a wrong score: nothing is sent. *Improve:* in `_tool_use`, also pass a `parse_float` that refuses a non-finite result; in `build`, with the profile only, turn `UnicodeEncodeError` into `_bad_input`. I ran both in a copy: each case became a `rejected` failure and the provider tests stayed green (305 passed). They contain neither case, so add both.

**m2. Two things U5 must handle, or they reach the scores (from reading; belongs to U5, not to this diff).**
- The adapter drops the calls of any reply that did not stop on `tool_use`. Plan §3.4 turns only `max_tokens` into `ReplyCutOff`. A reply stopped by `model_context_window_exceeded` would look like a plain answer without a call and be scored as wrong. The packs are far too small to reach it, but one more value in the same condition closes it. Safest: accept `end_turn`, `tool_use`, `stop_sequence` and `refusal`, and treat any other reason as cut off.
- The tool pack replays only reply texts. After an empty, cut-off or cap-hit turn the assistant message is left out, so Anthropic joins two customer questions into one turn, while a local model sees an empty reply between them. If Haiku answers the earlier question with a call, a "no call needed" turn counts as wrong. The plan chose this form and I know of no better one; the hosted report should count such requests.

### Answers to the brief

- **No key set.** Unchanged. I loaded the old code from `git archive` and gave old and new the same 6,000 random requests, replies and failures each, refused and malformed ones included: identical bytes, messages, usage, classes and error texts. The stored vectors match the old code too (0 mismatches in 34). Existing tests are only added to.
- **Shapes model-bench replays.** I ran the real `convo.drive` with the real tool pack through `build` and `parse`, against a checker written from Anthropic's rules: about 65,000 requests, all four replay modes, parallel calls, invented tool names, empty and whitespace text, refusals, cut-offs and cap hits. Every request was in a documented form, and every call came back with its id, name and arguments intact. Leaving out empty messages and joining neighbouring `user` messages are both safe: the API documents the joining.
- **Refusing bad arguments.** It cannot end a run on an ordinary model mistake. Anthropic returns arguments as an object, so wrong names, types or missing fields replay normally and are scored. Only m1's two values can end a run. Ending it is right for those: it is loud and stores nothing.
- **Only on `tool_use`.** Right: the documentation ties client calls to that reason, and a cut-off call can look complete.
- **"No credit" 400s.** The three openings match the documented texts. An ordinary 400 starts with its own words or a field path, so quoted text does not match. A form that is missed becomes `rejected`: the run still stops, nothing is retried, and the owner sees a less helpful reason. Exhausted credit as a 402, and the spend-cap 429, are covered.
- **Can each test fail.** 37 of 38 one-line mutants were caught, among them every text opening, each sampler, message order, ids and the profile switch. The survivor (`ensure_ascii` in the arguments text) changes spelling, not meaning.
- **Unnecessary parts.** None worth removing. The second `wire_profile` check in `build` is needed, because the simple mode builds its configuration in code.

Run by me: the provider, config and failure tests, 448 passed. The rest of the `llm-gateway` suite, without the guard and `simplekey` tests: 1280 passed, 2 failed, on a machine loaded by other test runs. One is the known `/usr/bin/env` difference. The other, `test_service_ops.py::test_connections_release_their_slot_so_the_service_keeps_answering`, got a connection reset; alone it passed 6 of 6 times, and 6 of 6 on `aa323525`. This diff does not touch the service, so I take it as load-related, not proven. Ruff is clean on the source and the two test files checked.

### Open questions

None.

## Pass 3 — U1b, the `simple-key` commands — 2026-12-24

### Scope and verdict

**Verdict: approve with suggestions.** No blocker, 2 majors, 5 minors. Fix M1 and M2 before the owner first runs `setup`.

Reviewed: a copy, taken at the start, of `llm-gateway/bin/simple-key`, `src/llmgateway/{simplekey.py,simplekey_cli.py}` (without `guard_settings_entries`) and `tests/{test_simplekey.py,test_simplekey_guard_cli.py,test_simplekey_check.py,simplekey_harness.py,simplekey_launcher.py}`, all untracked. Later changes are not covered. Baseline: plan §3.2, §3.3, §4 (U1), §5, §6; FR-14, AC-15; root `REVIEW.md`.

CPG: considered, not relevant — no graph covers `llm-gateway/`.

### Majors

**M1. `check` passes while Claude Code ignores the whole settings file (verified; the effect is from the documentation).** `check` reads the file as JSON only. Claude Code also checks the type of each setting, and one wrong value makes it drop the file, "including hooks, permission rules" (`https://code.claude.com/docs/en/settings`, "Broken settings in a `-p` run"). With `"cleanupPeriodDays": "thirty"` added to a right installation, `check` says "The guard is installed and works" and exits 0, while `claude doctor` 2.1.358 lists the file under "Invalid settings". `check` is what allows the real key to be saved. *Improve:* have `check` run `claude doctor` and report each line under "Invalid settings" that names the user's `settings.json`.
- I ran this with the real program in a private home: right file passes, wrong value fails, valid value passes. It took 0.8 s and wrote nothing. Set `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` for that call; it then skips its connection test.
- A `doctor` that fails, or whose output is not recognised, must be a fault too. My trial did not do that.
- `doctor` also lists single entries that Claude Code merely skips. Treating those as faults is the safe side. A copy of the owner's present file has none, before or after the entries are added.

**M2. At the question, the owner does not see what he is deciding (verified).** On a first install 2,378 lines come before it. What remains on the screen is about 60 lines of JSON and "Install this guard for every project of your account?". Nothing says what the guard does, that a fault in it stops agents everywhere, or how to undo it. The warning about uncommitted changes is printed first, so it has scrolled away. *Improve (smallest change):* keep the full text, and print this just before the question, with only the lines that apply and the warning repeated:

```
In short (the full text is above; you do not have to read it):
- Puts the guard program in <path>. Claude Code asks it before agents use files or
  commands, in every project. It refuses what would reach the hosted key.
- Adds the guard's entries to <path>. Your other settings stay; a copy of the file is
  kept beside it.
If the guard breaks, agents stop working in all projects until you run this command again.
To take it out: `llm-gateway/bin/simple-key guard --remove`.
```

I ran this text in a copy, without the repeated warning; both command test files stayed green. `setup` in U2 needs the same.

### Minors

**m1. A setting saved in the last moment is lost (verified by a planted write).** The files are compared once, before the first write. If Claude Code saves a setting after that and before the settings file is replaced, the change is gone, from the backup too, and the command reports success. The window is a few disk writes long. *Improve:* compare again in `_write`, directly before `os.replace`. I ran it: the change survives, the command stops, nothing is left over. Its message must not say "nothing was written", since the guard file may be.

**m2. `--remove` does not always return to what was there (verified).**
- A deny rule the owner already had that equals one of ours is deleted. The list shown before the question includes it, but does not say that it was his.
- Rules of an earlier set of entries stay for good; only the current five are known.
- Empty lists or objects (`"deny": []`, `"hooks": {}`) disappear.

The owner's present file has no deny rules and no hooks, and on a copy of it adding and removing the entries gives back the same bytes. *Improve:* when the entries change, keep the old rules in a second constant that `--remove` also takes out. For the first point one sentence before the question is enough: these rules go, also if you had added them yourself.

**m3. `check` misses hooks switched off for a git worktree (verified).** Claude Code reads `.claude/settings.local.json` from the main checkout. With `disableAllHooks` there, `check` fails in the main checkout and passes in its worktree. *Improve:* follow the worktree's `.git` file to the main checkout; I ran it in both directions. `check` also looks only at the project it is started in, so its last line should say "in this folder's project".

**m4. Two rough edges in `check` (verified).**
- The real `claude plugin list --json` also lists six or seven built-in plugins (`…@builtin`). The owner is told to "keep only those you trust" about names he never installed. Leave out `@builtin`; the stand-in in the tests has none.
- Started in a folder that was deleted, it ends in a Python traceback.

**m5. Behaviour no test pins (verified: 40 one-element mutants, 14 survived).**
- *Add a case:* the owner's own empty hook group (`"hooks": []`) must survive; a `permissions` object that only held our rules must go; the installed guard's mode 0644; escaping in the error line and in a path; `CLAUDE_CONFIG_DIR` given as a link to `~/.claude`; the given `PATH` and environment, not the process's own, choose `claude`.
- *Can go, or needs a test:* ignoring Ctrl-C while writing. Stopping at any point is safe without it, see below.
- *Fine as they are:* the last folder sync, the normalised home path, git's two fetch switches (each covers for the other; removing both is caught) and git's empty global configuration.

### Answers to the brief

- **Files like the owner's.** Order, nesting, other events and groups, non-ASCII text, indentation, a missing last line break, a link and file modes are all kept. One-line lists and Windows line ends are rewritten in the standard form, with the same values; removal does not restore that layout.
- **Interruption.** No moment has the hook registered with the guard missing, empty or partial. I killed the process before each of its 64 file operations, over a first install, an install over old entries, a new guard version and a removal: 0 violations. With the order reversed, the same probe finds 9 on a first install and 9 on a removal.
- **`check` failing while all is right.** Not found, apart from a value such as `CLAUDE_CODE_SIMPLE=false`, which counts as on, as in the plan. It needs `claude` on `PATH`; an alias is not enough, and the message says so. On this machine it is on `PATH` in an agent's shell. `check` passes in an agent session.
- **Settings imposed by an organisation** (`allowManagedHooksOnly`) are not looked at. This machine has no `/etc/claude-code`, so I would leave that out.
- **Test time.** 231 passed in 320 s, 319 s of it in these tests. About 130 s are cases of plain functions and can run in the test process: the hook fields, matchers, deny rules and groups (`_hook_faults`, `_missing_rules`), the switched-off cases (`_switched_off`), versions and plugins (`_check_claude`), unreadable settings (`_read_settings`). Keep one process case for each. I moved 29 cases as a trial: 0.5 s, and loosening the `disableAllHooks` test still fails them. The hanging guard waits 10 s in each of three groups; a shorter limit through `entries_become` should save most of that (not run). The terminal, interruption, git and test-call cases must stay processes.
- **Unnecessary parts.** Only the Ctrl-C handling in m5.

### What is solid

Guard before entries on install, entries before guard on removal, each file replaced whole. Files it could not write back safely are refused untouched. Expected entries in the tests are written out by hand. `check` compares every field of each entry and runs the installed guard once for a refusal and once for a pass per group.

### Open questions

None.

## Pass 4 — U2a, the gateway core and the spend command — 2026-12-24

### Scope and verdict

**Verdict: approve with suggestions.** No blocker, 1 major, 6 minors. M1 must be closed before U7 is built on the case table; it does not hold up U4.

Reviewed uncommitted on top of `aaa1ce83`: `simplekey.py`, `spend.py`, `bin/spend`, `wait_s` in `engine.py`, `providers/base.py` and `providers/anthropic.py`, and their tests, stand-ins and case table. Baseline: plan §3.1, §3.3 to §3.5, §4 U2, §6 (AC-3, 5, 6, 9, 10, 14). Root `REVIEW.md` applied. Not reviewed: the guard, `simplekey_cli.py` and its tests; secrecy (`security-expert`).

CPG: considered, not relevant — no graph covers `llm-gateway/`.

Run by me:
- The seven test files of this unit: 565 passed. The suite without the guard and command tests of U1: 1683 passed, 2 failed. One failure is the known `test_ownercheck` host difference; the other is in `test_simplekey_key.py`, which someone else is writing.
- 63 mutants in a copy: 38 caught, 25 survived. Those that matter are in M1, m3 and m4.
- Old and new code side by side, 150 kills of a writing process, a lock held during a call, and a second implementation written to be wrong.

### Major

**M1. The case table does not determine the rules (verified).** A deliberately wrong second implementation passes every key, price, usage, model and stop-reason case, with 0 failures. A broker built from the table alone could differ like this:

| Wrong behaviour that passes | Effect |
|---|---|
| only `end_turn` and `max_tokens` are known stop reasons | a `refusal` is recorded as `invalid` |
| the count limit is 2^63 instead of 10^9 | the cost no longer fits SQLite's integer; in Python that is an `OverflowError`, not an `sqlite3.Error` |
| `claude-haiku-5-5-20261007-x` counts as the same model | another model is priced as Haiku |
| a cached count of `false` counts as absent | malformed usage is priced |
| a name of any length, or `<b>`, is recorded as a model | free text gets into the record |
| every linked folder is refused, not only one into a git tree | the gateway accepts a key that the broker refuses |

The table also leaves out where the key and the record are, and what a row holds at each stage. A broker writing to another file passes, and `spend` then shows nothing for ccg.

*Improve:* add these cases, with the gateway's present results:
- counts of 10^9 (known) and 10^9 + 1 (unknown), and a cached `false`;
- models `claude-haiku-5-5-20261007-x`, `<b>` and 201 letters;
- stop reasons `refusal`, `tool_use` and one long word outside the pattern;
- a key in a folder that is a link to a plain folder (accepted);
- the two paths relative to the home folder;
- expected rows for: just begun; a 200; an error status whose body has a `usage` (figures stay unknown); a 3xx; a 200 that is not JSON.

I ran the usage, model and stop-reason values through both implementations: the gateway gives the results named here, the wrong one fails at least one value of each kind. These are examples. U7 should vary each field over type, limit, length and alphabet, not only repeat this list.

### Minors

**m1. After a kill at the wrong moment, `spend` fails until the next hosted call (verified).** In 2 of 150 kills SQLite left an unfinished journal. A read-only connection may not roll it back, so the command ends with "attempt to write a readonly database". Nothing is lost, and the next recorded call repairs it, but the owner cannot know that; the dashboard would show the same. *Improve:* open with `mode=rw`, which still creates nothing. I ran it: the sums come back and `test_spend.py` stays green. Add a test with a killed writer.

**m2. Checking a long error message can take far longer than the time limit (verified).** `_quotes` compares every position of the provider's message with every text of the request, after the timer has stopped. A message of 100,000 characters against 50,000 of conversation took 5.4 s, and a reply may be 32 MB. *Improve:* cut `said` to 600 characters after the key is removed and before the comparison; only 300 are shown. I ran it: 0.08 s, transport tests green.

**m3. Costly behaviour that no test pins (verified, each mutant survived).**
- *A reply more than one byte over the size limit.* The test exceeds it by exactly one byte. Without `len(data) <= max_bytes` a larger one counts as a lost connection, so a paid call is sent four times.
- *Only calls with unknown usage.* The command could say "No hosted calls are recorded" and hide them. Test one timeout row alone.
- *The adapter without the profile.* Text that is not valid UTF-8 could change from today's error to the new refusal. AC-9 asks for a case.
- *The trusted certificates.* Without `load_default_certs` every real call fails, first seen on the owner's first run. Assert that the context holds some.
- *A failed save.* `_write_private` also serves saving the key. If the rename fails, nothing checks that the temporary copy is deleted.

**m4. Smaller gaps (verified, survived).** `spend` waiting for a lock; the time limit when the connection itself is slow (the timer could start over); the way `cut_off` closes the socket, whose reason stands only in a comment.

**m5. Two statements are not exact.**
- `HostedReply` says its cost is "the one recorded". When the row cannot be completed, the reply carries 15000 and the row stays unknown (run with a held lock).
- `spend` says unknown calls "are not in the sums". For another model's reply the tokens are in the sums and only the cost is missing.

**m6. `chat` promises at most 4 × `timeout_s` + 40 s, but it can take longer (from reading; the lock wait was run).** Each attempt can also wait 5 s twice for a locked record, and connecting can use the full time once per address of the host. *Improve:* say "about" and name both.

### Answers to the brief

- **FR-5.** No failure reaches the caller as a reply. Rate limit, 5xx, timeout and lost connection stop as `temporary` after 4 attempts, everything else after 1. model-bench's drivers catch only `LMStudioCallTimeout` and `LMStudioCallFailed` around a chat call, so `HostedStopped` ends the run (read, not run; the hosted run is U4).
- **Time budget.** model-bench allows 120 s per call, 180 s on decision packs: at worst 8 min 40 s or 12 min 40 s before the run stops. That is acceptable, since it happens once and then ends the run. U4 should print a line while it waits.
- **`retry-after` is ignored.** Anthropic asks callers to wait at least that long. If it is over 30 s, the last retry may be too early and the run is lost, never wrongly scored. I would leave it until it happens.
- **Prices** agree with Anthropic's page today, both tiers. The page confirms that cached tokens count toward the 100,000 and that each request is priced alone. Cached input has other prices; this mode never asks for caching.
- **Lock, kills, two processes.** Locked before sending: nothing is sent, `not-recorded` after 5 s. Locked after the reply: it is returned, sent once, row unknown. Every readable record after a kill had correct sums. Two processes creating the record together lose no row.
- **No network.** Each attempt leaves an unknown row although nothing was sent, so four per call. This follows from the plan's order.
- **Key-holder path.** 1,138 results from the old and new code (bodies, error classes, replies, retry sequences) are equal, except the wording of the error for an invalid `retry`.
- **Pass 2 m1** — fixed: both values end as a classified refusal that quotes nothing.
- **For U4.** `model_context_window_exceeded` also means a cut-off reply. Treat it like `max_tokens`.
- **Unnecessary parts.** Little: `key_ref` in the built configuration does nothing, and `finish` need not test `create`. I would not split the module.

### What is solid

The order key, row, connection. One transport per call, so nothing carries over. No default for a new failure class. The time limit covers a slow trickle. Expected costs are written by hand and agree with my own calculation.

### Open questions

None.

### Proposed REVIEW.md lines

Target: root `REVIEW.md`, "Always check". Source: M1.

- A case table that holds two implementations equal is checked by writing a second implementation that is wrong on purpose and passes it. Each difference found becomes a case. The table also states where shared files are and what a record holds at each stage.

## Pass 5 — U2b, `key`, `setup` and the answers to Pass 3 — 2026-12-24

### Scope and verdict

**Verdict: needs changes.** No blocker; 1 major (M1) that must be fixed before the owner runs `setup`, and 4 minors. All are small.

Reviewed: a frozen copy of `llm-gateway/src/llmgateway/simplekey_cli.py`, `bin/simple-key` and `tests/{test_simplekey_key.py,test_simplekey_guard_cli.py,test_simplekey_check.py,simplekey_harness.py}`, with the guard of `aaa1ce83`. Baseline: plan §3.1, §3.3, §5; FR-3, FR-14, AC-15; root `REVIEW.md`. `simplekey.py` was only read where these commands use it.

CPG: considered, not relevant — no graph covers `llm-gateway/`.

### Findings of Pass 3

- **M1** (settings Claude Code ignores): fixed. The original case is now a fault. See m1 below for updates.
- **M2** (the question): fixed. The summary stands directly before the question, warnings included.
- **m1** (setting saved at the last moment): fixed; the planted write survives.
- **m2** (`--remove`): fixed for his own rules, earlier rules and empty parts. The note that does this brings the new M1 and m2.
- **m3** (worktree): fixed, both directions; the last line names the folder's project.
- **m4** (built-in plugins, deleted folder): fixed.
- **m5** (unpinned behaviour): fixed; Ctrl-C handling while writing is gone, and stopping is still safe. I killed the process before each of 92 file operations, the new note included: 0 violations.

### Major

**M1. After a repair of the deny rules, `guard --remove` crashes and removes nothing (verified in a pseudo-terminal).** Reproduction: `guard`; delete one of our deny rules from `settings.json`; `guard` again, as `check` tells the owner to; `guard --remove`. It ends with `ValueError: list.remove(x): x not in list` and a Python traceback. `guard_changes` adds the repaired rule to the note a second time, and `without_guard` removes it twice. This is the way out the summary promises if the guard ever stops his agents. *Improve:* write each rule once: `note["rules"] = list(dict.fromkeys([*note["rules"], *_missing_rules(settings)]))`. I ran it: removal works and gives back the first file byte for byte. Also let `without_guard` accept a note that already holds a rule twice. Add the sequence as a test.

### Minors

**m1. A reworded `claude doctor` blocks saving a key, more easily than it needs to (verified with wrappers around the real program).** The approach is sound, see below. But a changed heading, a colon after it or another bullet already makes `check` fail, and Claude Code updates itself. *Improve:*
- Read the list as now. Only when the planted mistake is not found in it, look for file paths anywhere in the output: the planted file must be named, and any line naming the copy, also written as `~/.claude/settings.json`, is a mistake. I ran this: the three changes above are read correctly, a wrong value is still found, right settings pass. Of the `doctor` tests only the cases "other heading" and "other list" then fail, because they demand today's strictness; turn them into cases that must pass. Looking for paths alone is not enough: it loses a mistake listed for another file, which a test rightly pins.
- Keep "cannot be understood" a fault. The guard may then be off without anyone knowing, an agent can mend it, `key --remove` still works, and a saved key goes on working.
- Change the message. "Run it yourself" gives him nothing to do. Suggested: "It cannot be told whether Claude Code accepts <path>. This is probably not your mistake: Claude Code may have changed. Ask an agent: `simple-key check` no longer understands `claude doctor`, please mend it. Until then no new key can be saved."

**m2. When the note is gone, `--remove` says something untrue (verified).** After the private folder is deleted, which AC-15 allows, or after the hooks were lost and repaired, all five rules stay and he reads "this command did not add them". `setup` does not bring the note back. Leaving the rules is right, since nobody can tell whose they are. *Improve:* say "because there is no record that this command added them".

**m3. After saving the real key, nothing says what comes next (verified).** `key` ends with "It is used from the next call on", and `setup` then says "there is nothing left for you to do". Plan §5 still has step 5: without `model-bench/run.sh confirm-content`, the first hosted run is refused. *Improve:* one line after saving: "Next, once: `model-bench/run.sh confirm-content`." Use it in `setup` too, instead of "nothing left".

**m4. Behaviour no test pins (35 one-element mutants, 5 survived the tests I chose for each).** Add a case for the first two:
- the warning about uncommitted code in the summary of `setup`;
- `note["empty"]` being kept over a repair of the settings;
- throwing away what was typed before the key prompt;
- a git folder shared under another name than `.git`;
- `ECHONL`, which changes nothing here and can go.

### Answers to the brief

- **`doctor` on a copy, with a planted mistake.** Sound, and it covers the case I found. In a home without login, `strace` shows no internet connection. A missing, failing or silent `doctor` is a fault. It also reports entries Claude Code merely skips, such as an unknown event; that is the safe side.
- **The owner's sequence.** Walked in a pseudo-terminal with the real `claude` 2.1.358, a throwaway clone and a copy of his settings. All ten commands ended as they should, and his settings came back byte for byte. No key text appeared on the screen or stayed in a file. What was pasted after the key was thrown away. A command takes 1 to 5 s.
- **What he reads at each question.**
  - `setup`, first time: "Puts the guard program (commit …) in …", "Puts the guard's entries into … Your other settings stay; a copy of the file is kept beside it", "Saves a made-up test key, which can spend nothing. You replace it later", how to undo it, "Do this? [y/N]". Clear and short enough.
  - `setup` again: no question, "Everything is already set up; nothing was changed", and the next steps.
  - `key`: "Paste the key and press Enter (nothing is shown while you do):". Clear. A second key adds that the old one "still works at Anthropic until you revoke it there". Good.
  - `key --remove`: no question; right, since the key can be saved again.
  - `guard --remove`: refused while a real key is saved, with the command to run first. Then "Takes the guard out …", "Agents are then no longer kept away from the hosted key's folder", "Remove the guard? [y/N]". Clear.
  - One leftover: "Installed plugins: none. A plugin can let through …" needs no second sentence when there are none.
  - No step is needless.
- **`guard-note.json`.** The private folder is the right place: agents cannot write there, and the note decides what a removal deletes. Deleting the folder leaves the guard, and so the agents, working. Plan §3.1's file table does not list it yet (`architect`).
- **Fixes together.** Apart from M1 I found no conflict. A note without hooks in the settings is ignored, so an interrupted installation or removal cannot mislead the next one.

Run by me: the four `simplekey` command test files, 322 passed in 616 s on a machine busy with other agents' tests. Two earlier runs were spoiled by the full `/tmp` and by the shared pytest folder being cleared; I count neither.

### Open questions

None.
