# Simple hosted key: implementation review

> **Status:** archived · **Owner:** `analyst` · **Tracks:** GAL-F0079 · **Reviews:** `docs/plans/simple-hosted-key.md` (one pass per build unit) · **Item:** `GAL-F0079`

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

## Pass 6 — U4, hosted runs in model-bench — 2026-12-24

### Scope and verdict

**Verdict: approve with suggestions.** No blocker, 2 majors, 5 minors. M1 must be closed before the owner's first real hosted run (U6). M2 belongs to U5.

Reviewed: a frozen copy of `model-bench/modelbench/{hosted,cli,fingerprint}.py`, `setup.sh` and the tests, against `aaa1ce83`, with `simplekey.py` as copied at the start of this pass. Baseline: plan §3.4 without "Reports", §4 U4, §6; FR-1, 2, 5 to 9, 11; both `REVIEW.md` files; `model-bench/AGENTS.md`. Not reviewed: secrecy, `_spending`'s own SQL (being replaced), the reports.

CPG: considered, not relevant — no graph covers `model-bench/`.

### Majors

**M1. The confirmed hash does not cover everything a hosted run sends (verified).** Two gaps, one remedy each.

*Files outside the hash.* I pointed a pack's `systemPrompt` at a file, confirmed the pack, then changed only that file. `validate_pack` accepted the pack in all four forms, and all 30 requests carried the new text, with exit 0:
- a path with `..`;
- `PROVENANCE.md`, which the hash leaves out;
- a file under `__pycache__`;
- a file behind a linked folder.

So a confirmed pack can send content the owner never confirmed (FR-9, AC-11). No shipped pack does this today.

*An edit during the run.* The known limit is wider than "between load and read". `build_messages` reads the prompt again for every item. I changed `prompts/system.md` during the second call: 28 of 30 requests carried the new prompt, and the result was stored under the old hash. The score then belongs to no version of the pack.

*Improve:*
- Refuse, in the run and in `confirm-content`, a pack that names a file (`data.*`, `prompt.systemPrompt`, `prompt.toolSchemas`, `tools.module`, `tools.schemas`) which is not in the list the hash is made of.
- Copy the pack to a temporary folder, check that the copy has the confirmed hash, and run from the copy.

I ran both in a copy, except the check in `confirm-content` and the hash comparison: the four forms are refused with nothing sent, the edit reaches 0 of 30 requests, and `test_hosted.py` stays green (78 passed). A pack's tool code can still open any file; validation does not stop that either.

**M2. A cut-off reply counts for a local model and not for a hosted one (verified; for U5).** The hosted side does what the plan and FR-8 ask. But `LMStudio.chat` never looks at `finish_reason`, so a local reply cut off by the same cap is scored. With every reply cut off:

| Pack, metric | Local | Hosted |
|---|---|---|
| join-in, `agreeWhenYes` | 0/100 | 0/0 |
| join-in, `agreeWhenNo` | 100/100 | 0/0 |
| guard, `falseSuspendRate` | 150/150 | 0/0 |

The two rates mean the same only when neither side hits the cap. *Improve, in U5:* print the local cut-off count as "not measured", never 0, and say beside the table that a local cut-off reply is scored as it stands. Storing `finish_reason` for local runs would change local records, so it is a separate decision.

### Minors

**m1. A hosted tool-caller record can claim to be repeatable (verified).** `basis` comes from the determinism probe. If the two probe conversations happen to repeat, the record says `basis: by-construction` beside `hostedReproducible: false`, and `compare` may then let the exact test decide. The model runs at its default temperature, and `docs/plans/anthropic-api-adoption-ml.md` §3.2 keeps hosted runs out of determinism claims. *Improve:* store `"assumed"` for a hosted tool-caller run. The other packs are right as they are: there `basis` says that items are independent. No test pins `basis`: a mutant with "assumed" everywhere survived.

**m2. "Nothing was sent" can be false (verified).** If the first attempt gets a 529 and the key is removed before the retry, the message says "nothing was sent" and the exit code is 4, though one request went out. A record locked before a retry takes the same path (read). *Improve:* decide by whether the run has a row in the spending record, not by the number of replies.

**m3. Two runs of one pack in the same second (verified).** They share the id: the second record overwrites the first, and its tokens were 6000 instead of 3000. It takes two terminals or a script, so it is unlikely, but the result is lost and the cost wrong. *Improve:* add six random characters after the time stamp, for hosted runs only. Order by time stays, since readers sort by the stamp. Two tests that expect the exact id change with it.

**m4. The run is silent, and an interruption ends in a traceback (verified).** The guard pack makes 402 calls, and one call can wait up to about 12 minutes 40 seconds through its retries. Nothing is printed until the end. Ctrl-C gives a Python traceback. *Improve:* a progress line on stderr, one line when a retry waits, and for Ctrl-C "stopped by you after n replies; no result was stored; `python3 llm-gateway/bin/spend` shows the cost".

**m5. Behaviour no test pins (18 one-place mutants, 8 survived; these three matter).**
- A tool failure inside a pack: the hosted path can drop the "PACK DISPATCH FAILURES" list and exit 0.
- The sentence "A hosted run sends their content to Anthropic" in the question.
- The reason a broken pack was left out of the question.

### Answers to the brief

- **Same inputs as a local run: yes.** I sent the same scripted replies through the real LM Studio client and through the hosted path, for all 7 packs with 3 random mixes each: valid, wrong, empty and fenced replies, wrong and parallel tool calls, unknown tools, and turns that reach the call limit. In all 21 cases the system text, messages, tools and `max_tokens`, every item, every aggregate and `basis` were equal. The only difference in the messages is that an empty assistant message is left out.
- **Joined customer messages.** After an empty or cut-off turn the model reads two questions as one and may answer both, which can cost the next turn. This is a harness effect, but the record counts it (`hostedJoinedMessagesCount`). U5 should print it for the tool-caller.
- **Expected numbers, computed by me from the pack files.**
  - Tool-caller: 81 turns, 74 native, 6 restraint, 1 spurious, clean 7/11 (failed A-01, B-01, C-01, C-03), 155 + 32 calls, 12 joined. All as in the test.
  - Message type (60/60/60/56/54) and join-in (100/100), with the three special items of each: as in the test.
- **Refusals** are scored as the model's reply, as the plan says. On join-in, a refusal of a "no" item counts as right, as any unreadable local reply does.
- **Local runs: unchanged.** Whole runs of all 7 packs with old and new code gave the same bytes, times aside. All 134 stored records are valid. `models`, `rank` and `compare` over them, 38 commands, print the same.
- **Starting without the owner.** No route skips the confirmation. `run`, `--model` with the hosted name and an agent's session behave as planned, `--hosted-model` abbreviations included. An agent that removes `CLAUDE_CODE_CHILD_SESSION` and calls `cli.main` through `python -c` passes the guard and the variable check; I ran the guard on that text only. This is the deliberate evasion that plan §7 accepts.
- **Exit codes and messages.** Right and readable for a non-programmer, apart from m2 and m4.
- **The confirmation question.** Good: one question, only new or changed packs, and it stores the hash it showed.
- **`cli.main(..., hosted_options=None)`.** Acceptable. No option, variable or file reaches it, and two tests hold that.
- **For the shared spending function.** A completed, paid run is thrown away when the cost cannot be read. Prefer storing it with the cost marked unknown.

Run by me: the full suite of the frozen copy, 3827 passed, 3 skipped (no `falkor-chat/` beside the copy), 2 expected failures. No local model was used.

### What is solid

The drivers and scorers are reused unchanged, which is why the scores agree. Unknown stop reasons count as cut off, not as wrong. Test expectations are counted by hand from the packs.

### Open questions

None.

### Proposed REVIEW.md lines

Target: `model-bench/REVIEW.md`, "Always check". Source: M1 and the comparison under "Same inputs".

- A new way to run a pack is compared with the local one by sending the same scripted replies (empty, wrong, parallel and unknown tool calls included) through both and requiring equal requests, items and aggregates.
- A claim that a pack's hash covers what is sent is checked with a planted file for each way a manifest can name one (`..`, an absolute path, a linked folder, each name the hash leaves out), and with an edit during the run.

## Pass 7 — U2c, the core revision — 2026-12-24

### Scope and verdict

**Verdict: approve with suggestions.** Every finding of Pass 4 is closed. K1 to K8 of `docs/reviews/simple-hosted-key-security.md` Pass 5 are closed too, so nothing in this unit stands against saving a real key. Two new minors: m1 before U7, m2 whenever convenient.

**This gate is final** for `simplekey.py` `4fc72c3a7b6e`, `spend.py` `be0bd5cbe893` and `simple_key_cases.json` `fffb0b979241` (sha256). It reopens only if a run on these files shows one of the following. Anything else goes to the backlog.
1. The saved key reaches an address other than Anthropic's without `key_path` being given, or appears in printed output, an error, the record, or a local variable while the call is on its way or being answered.
2. A request is sent without its row, or a reply that arrived whole is asked for again.
3. A failure reaches the caller as a reply, or `spend` or `run_figures` gives a figure that differs from the rows without an error.
4. The gateway fails a case of the table, or contradicts its text.

Reviewed: the three files above, their tests, and the new adapter test. Root `REVIEW.md` applied.

CPG: considered, not relevant — no graph covers `llm-gateway/`.

Run by me: the unit's seven test files, 818 passed. 30 mutants of the fixes: 27 caught, among them every survivor I named in Pass 4; one (no cut of the error text) makes the tests hang, which also shows; two change nothing that can be seen. My earlier probes again, and new ones for the fixes together.

### Earlier findings

- **M1** (case table) — closed. My wrong implementation now fails 24 checks, the gateway none. See the new m1.
- **m1 / K8** (`spend` after a kill) — fixed with `mode=rw`; a planted unfinished write is taken back.
- **m2 / K4** (long error text) — fixed: 1,000,000 against 1,200,000 characters takes 0.4 s. See the new m2.
- **m3, m4** (untested behaviour) — fixed; each mutant is now caught.
- **m5, m6** (inexact statements) — fixed.
- **K1** (key to any address) — fixed: `endpoint`, `tls` or `environ` without `key_path` is refused when the client is made.
- **K2** (debug switch) — fixed; nothing is printed.
- **K3** (paid four times on Python 3.12) — fixed by reading and by the test that raises 3.12's error; not run on 3.12 by me.
- **K5** (key in local variables) — fixed for the call itself, see below.
- **K6** (408, 504, 524) — fixed; they count as unknown, in `spend` and in `run_figures`.
- **K7** (withheld error text) — fixed: tool definitions and arguments are covered, single words count only in quotation marks.
- **K9** (core file) — not part of this unit; still owed by the processes that make the calls (broker, hosted run).

### The fixes together

- **Cut, quote search and key removal.** 13,200 made-up errors: the prompt text at every offset from 0 to 329, five lengths around the 16-character limit, with the key or its base64 form before or after it, with and without an error type. No part of a prompt or key was visible. The 16 extra characters are needed; without them a test fails.
- **Place check inside the `try`.** Still before anything is created. If it raises before sending, the call stops as `not-recorded`; after the reply, the reply is returned and nothing is sent again.
- **`mode=rw` in a reading command.** It creates nothing, changes no byte of a sound record, works on a read-only file or folder, and neither waits for nor sees an open write. The one change it can make is to take back a killed write.
- **Hidden key.** I interrupted one call at each of 947 lines of the gateway's and `http.client`'s code. The headers never showed the key, as text or as bytes. It is visible only while the file is being read, and after the reply while `keyholder.scrub` removes it, which includes a reply that itself quotes the key. I accept that: it needs a Ctrl-C in that moment and a tool that prints local variables, and the fix would change the key holder's code.

### New minors

**m1. Three mistakes the broker could still make unnoticed (verified; the gateway does all three right).** The first passes every case. The other two are in the author's own "right" second implementation, which passes with 0 failures.

| Mistake | Effect |
|---|---|
| `.git` is looked for in only three folders, starting at the file's own | the key is accepted when the home folder itself is a git tree, as with tracked settings; the table's deepest key case is two folders deep |
| completing a row opens whatever is at the path | a removed record is created again, empty and readable by others (0644); a link put there is followed |
| the table is created and its version set in two steps | after a kill in between, every later call is refused, by the broker for good |

*Improve:* add a key case with `.git` four folders up; cases for a record that is removed, or replaced by a link, between begin and completion; and one sentence saying that creating the table, setting its version and writing the first row are one transaction. The first also needs a gateway test, which the shared case gives.

**m2. Many short texts in a request still make the error check slow (verified).** Each word is searched with its own regular expression: 1,000 words take 0.4 s, 20,000 take 5 s. The packs have far fewer. *Improve:* `any(a + text + b in said for a in marks for b in marks)` instead. Same result on 20,000 random pairs, and 100,000 words take 1.4 s.

### Open questions

None.

## Pass 8 — U5, how hosted results are shown — 2026-12-24

### Scope and verdict

**Verdict: approve with suggestions.** No blocker, 3 majors, 4 minors. Close M1 and M2, and decide M3, before the owner's first real hosted run (U6): each can make a reader conclude something false.

Reviewed: a frozen copy of `model-bench/modelbench/{report,cli,hosted,fingerprint}.py` and the tests, against `aaa1ce83`. Baseline: plan §3.4 "Reports", §4 U5, §6 (AC-4, AC-7, AC-8); FR-8, FR-11; both `REVIEW.md` files; `model-bench/AGENTS.md`. The working tree has moved since: it already holds a change aimed at M2, which I read but did not test.

CPG: considered, not relevant — no graph covers `model-bench/`.

### Majors

**M1. A cost that is not known can be shown as zero (verified).** I stored a hosted run in which all 10 calls have unknown usage. The Runs table of `side-by-side` shows `US$ 0.000000`, and so does the cost line of the block. Only the next line of the block says that 10 calls are missing. With some calls unknown, the table shows the partial sum as if it were the cost. This is the case the plan wants visible: money that may have been spent. *Improve,* in `_dollars`, so that both places follow:
- all calls unknown: `unknown`;
- some unknown: `at least US$ X (n calls of unknown usage)`.

Test both, in the table and in the block.

**M2. `rank` and `compare` hide earlier hosted runs of the same model (verified).** The block advises a second run, and that second run then replaces the first without a word. I stored three hosted runs of `guard-judge-understanding` in one session, with 20, 18 and 2 wrong of 40, and a local run with 12. Both reports used only the newest, mentioned no other run, and called the difference "distinguishable" (25 points, p=0.002). With either of the other two runs the hosted model has more errors than the local one, not fewer. Local arms have the same newest-wins rule, but they run at temperature 0; `model-bench/REVIEW.md` asks that every selection among runs is disclosed. *Improve:* say in the "Hosted arms" block how many other runs of this model on the same pack version and content exist, in any session, and name their ids as `side-by-side` does. Reports without a hosted arm stay identical.

**M3. On the guard pack `compare` names the wrong winner (verified; older than this feature, open as `GAL-F0023`).** `falseAdvanceRate` counts wrong answers. With 2 wrong of 40 for the hosted model and 12 for the local one, `compare` on `guard-judge-understanding` prints "qwen/qwen3-4b-2507 is better than claude-haiku-5-5 … +25.0 pp", while `rank` on the same records puts the hosted model first. Two local arms on `aaa1ce83` give the same wrong sentence, so U5 did not cause it. It has already happened: `model-bench/reports/guard-judge-understanding-20260913-01.md` line 42 calls the model with 28 of 30 false suspends better than the one with 4 of 30, while the backlog item says no stored report has this. A hosted model beside a small local one makes a clear difference, and so this sentence, more likely. The decision packs are not touched: `side-by-side` names no winner. *Improve:* correct the direction in the sentence for the metrics in `_LOWER_IS_BETTER`, as `rank` already does. This changes the text of local reports on this pack, against "unchanged" in FR-11, so the coordinator decides whether it goes in now. Until then, use `rank` for this pack.

### Minors

**m1. Three outputs name the hosted model without the label (verified).** `models --tested` prints only `claude-haiku-5-5`. `results/index.csv` has no column that tells hosted from local. The marker line of `rank` carries the bare name, and `scripts/consolidate_sweep_reports.py` copies it into its "Top model" table, a document for people. *Improve:* label the first; add `hosted=yes` to the marker only for a hosted top model and let the script print the label. A new index column changes the file for local runs too, so decide that separately.

**m2. An unreadable reply can count as right, and the note does not say so (verified).** On join-in, `nvidia/nemotron-3-nano-4b` shows `agreeWhenNo` 100/100. Ten of those 100 replies could not be read; they count as `no`, which is the right answer there. A refusal by the hosted model gains in the same way. *Improve:* add to the note "so on an item whose right answer is `no`, an unreadable reply counts as correct".

**m3. The view assumes statistics and code names.** `k/n`, `95% Wilson` and names such as `falseAdvanceRateByUnderstanding` are explained nowhere on the page. *Improve:* one sentence for the columns ("k of n items; the interval is the range the true rate plausibly lies in") and one line per main metric of the pack.

**m4. Two things no test pins** (14 one-place mutants, 11 caught; the third survivor, which looks for a hosted run in all sessions, matters only if a local run had the hosted name).
- The price version: a fixed date in its place survives.
- "Items not scored": counting only `unrunnable` items survives, so the column's meaning is open.

### Answers to the brief

- **The numbers.** I counted every row of the three decision packs again from the items and the packs' label files, with my own interval formula: 17 model rows, 74 metric rows, none different. The local runs are the real stored ones. The hosted records are built from them, with 3% of the replies marked cut off.
- **Labels.** In `side-by-side`, `compare` and `rank`, on all 7 chat packs, every place that names the arm has the label, except the marker of m1.
- **"Not measured" and "unknown".** Local cut-off replies read "not measured". An unreadable spending record reads "unknown" in both places. The one gap is M1.
- **Older runs and other versions.** `side-by-side` names the older runs, counts those on another version or content by model, and never mixes them in.
- **2% boundary.** Right on both sides and at exactly 2%; `>=` in place of `>` is caught.
- **No pass or fail, no bar.** None in the output; `decision_stats` and `_render_decision_bar` are not reached.
- **`compare` on the decision packs.** Refused with exit 2 on all three, alone and beside a local arm, and the message points to `side-by-side`.
- **Local reports unchanged.** I sampled 150 commands over the real stored records, 139 `compare` and 11 `rank`, 33 of them on decision packs, 20 of them refusals. Old and new code gave the same text and exit code in all 150.
- **Suite.** 3887 passed, 3 skipped, 2 expected failures. Two more tests failed only because the frozen copy has no `setup.sh`; with the current one, their file passes (12 passed).

### Earlier findings that belonged to U5

- **Pass 6 M2** (a cut-off reply counts for a local model only) — closed: "not measured", and the sentence stands beside the table.
- **Pass 6, joined customer messages** — closed: the count is printed.
- **Pass 6, a paid run lost when its cost cannot be read** — closed: it is stored with the cost unknown.

### What is solid

The data notice comes first and says why a Claude model may agree more often. Each table states what it leaves out. The hosted block comes from the stored record, not from constants.

### Open questions

None.

### Proposed REVIEW.md lines

Target: `model-bench/REVIEW.md`, "Always check". Source: M1.

- A sum over calls or items of which some are unknown is printed as "at least" with the number missing, in every place that shows it, and as "unknown" when all are; probe with all, some and none unknown.

## Pass 9 — U4b, the fixes for hosted runs and their reports — 2026-12-24

### Scope and verdict

**Verdict: approve.** Every finding of Pass 6 and Pass 8 is closed, except Pass 8 M3 (`GAL-F0023`), which waits for the stakeholder. One new minor, not needed before the first real run.

**This gate is final** for these files (sha256): `hosted.py` `e8328fa6e557`, `cli.py` `429b6c6c901d`, `report.py` `240889dc1f13`, `results.py` `e0f85d7b66ed`, `consolidate_sweep_reports.py` `b23e86d84c59`. It reopens only if a run on them shows one of the following. Anything else goes to the backlog.
1. After the pack's hash is looked up, a request carries text from a pack file that the confirmed hash does not cover. A pack's own code that opens a file by its full path is the accepted exception.
2. A run says "nothing was sent" although a request went out, or a run whose replies all arrived is lost without a Ctrl-C.
3. A stored hosted result has a wrong number, a cut-off reply counted as wrong, or a cost shown lower than the spending record without "at least" or "unknown".
4. A report names a hosted model without the label, or leaves out another hosted run of it without saying so. The two known exceptions are `results/index.csv` and the marker line of `rank`, which scripts read.
5. A local run or a report without a hosted arm differs from `aaa1ce83`.

Reviewed: the five files, their tests, both `REVIEW.md` files. CPG: considered, not relevant — no graph covers `model-bench/`.

### Earlier findings

- **P6 M1** (hash does not cover what is sent) — fixed. My four hidden files are refused with nothing sent; my edit during the run reaches 0 of 30 requests.
- **P6 m1** (hosted tool-caller marked repeatable) — fixed: `assumed`.
- **P6 m2** ("nothing was sent" after a 529) — fixed: exit 3, one request, and no such claim.
- **P6 m3** (two runs in one second) — fixed: two records, each with its own 3,000 tokens.
- **P6 m4** (silence, Ctrl-C) — fixed: at most 20 progress lines, and one sentence on Ctrl-C.
- **P6 m5** (untested behaviour) — closed by new tests, which I read; I did not repeat those three mutants.
- **P8 M1** (unknown cost shown as zero) — fixed in the table and the block: `unknown` when nothing is known, `at least US$ X (n calls of unknown usage)` when part is.
- **P8 M2** (earlier hosted runs hidden) — fixed: `rank` and `compare` give the number and the ids, from every session.
- **P8 M3** (`compare` names the wrong winner on the guard pack) — not fixed, by decision. The sentence still appears; use `rank` for this pack.
- **P8 m1** (missing label) — fixed in `models --tested` and in the consolidated document. `index.csv` stays as it was, as suggested.
- **P8 m2, m3** (unreadable replies, explanations) — fixed; the texts match the scorers and the pack data.
- **P8 m4** (untested behaviour) — fixed; both mutants are caught now.

### Unconfirmed content

I recorded every file opened during a run of each of the 7 packs. After the hash is looked up, no file of the original pack is opened, only the copy. The hash looked up is the copy's own. I found no remaining way apart from the accepted one.

### The fixes against each other

- **Copy, identity and reports.** Records from the copy carry the real pack's id, version and hash. `side-by-side` finds them as runs on the pack as it is now.
- **Ctrl-C.** I interrupted a one-item run once at each of 508 lines of `hosted.py`, `cli.py`, `results.py` and Python's folder clean-up. From the start of the copy to its removal, all 295 gave exit 3 and the sentence, and stored nothing. See m1 for the rest.
- **Exit 4 against 3.** No key on a first run, with no spending record yet: exit 4. An unreadable record: exit 3, saying that it is not known whether anything was sent. That is the careful side.
- **"At least" and unknown.** A real run with one 504 before a good reply gives `at least US$ 0.003000 (1 call of unknown usage)` in both places.
- **New run ids.** The cost is found by the full id. Sorting still goes by time; two runs of the same second are in no fixed order, and the one not shown is named.

### Local runs and reports

- 150 sampled `compare` and `rank` commands over the real records: same text and exit code as `aaa1ce83`.
- One whole run of each of the 7 packs against a stand-in for LM Studio: same output and records, times aside. All 134 stored records are valid.
- The 74 rows of `side-by-side` match my own count again.
- Suite: 3944 passed, 3 skipped, 2 expected failures. Six tests failed only because I had left `results/` out of my copy; with it, their files pass (283 passed).
- 16 one-place mutants of the fixes: all caught.

### New minor

**m1. A Ctrl-C at the very end loses a finished, paid result (verified).** After the last reply there are two short moments. While the copy is being removed, the run answers "no result was stored" and leaves the copy in the temporary folder. While the record is being written, the user sees a Python traceback and there may be no usable record. Each takes milliseconds, the cost stays in the spending record, and the pack is synthetic. *Improve, when the file is next touched:* store the result before the copy is removed, and catch the interruption around the storing too.

### Open questions

None.

## Pass 10 — U6, the step 1 documentation — 2026-12-24

### Scope and verdict

**Verdict: approve with suggestions.** No blocker, 2 majors, 6 minors, all wording. Close M1, M2 and m1 before the owner starts step 1. AC-12 is met: the text states the risk, the dedicated low-credit key without top-up, and all four reasons of FR-10 to move. M1 and m1 make the statement of the risk complete.

**This gate is final** once M1, M2 and m1 are in the text; the coordinator can check that by reading, without a new pass. It reopens only if:
1. a quoted message or command no longer exists in the code. `simplekey_cli.py` (`8280a7b7e5e5`) still has a review open (U2d), and I read the texts of this version;
2. the proof or the first real run shows a step missing or behaving differently from the text;
3. a new sentence says more about the guard's reach than Pass 7 of `docs/reviews/simple-hosted-key-security.md`.

Reviewed (sha256): `llm-gateway/` `README.md` `a8afd10b09f5` (after the reordering), `AGENTS.md` `92741c86c514`, `docs/BACKLOG.md` `248202541258`; `model-bench/` `README.md` `b210a5b64087`, `AGENTS.md` `121fa545f328`, `docs/BACKLOG.md` `0c5a3c3df1eb`. Baseline: FR-3, FR-10, FR-11, FR-14, the Risk paragraph and AC-12; plan §3.4, §4 U6, §5; the code on disk.

CPG: considered, not relevant — no graph covers `llm-gateway/` or `model-bench/`.

### Majors

**M1. The text describes only the loud way the guard breaks (verified, except as marked).** `llm-gateway/README.md`, "When agents stop working": "If the guard breaks, agents in all your projects lose their file and command tools". The owner concludes that working agents mean a working guard. In other cases agents work on, unguarded and without a message:
- an empty guard file ends with exit 0, which Claude Code takes as "allowed" (run; see also G5 of the security review);
- one wrong value in `~/.claude/settings.json`: Claude Code then drops the whole file, hooks included (from its documentation, Pass 3 M1). `check` reported it in my scratch home;
- the guard's entries gone, or `disableAllHooks` set (read in `check`'s code; the first also run).

*Improve:* add "It can also stop working without a sign: when its file is empty, when Claude Code's settings contain a mistake or switch hooks off. Agents then work on without the guard. So run `check` after you change those settings and after an update of Claude Code."

**M2. "Run `guard` … Then agents work again" is not always true (run on a scratch home; the broken commit is read in the code).** `guard` puts back a missing or changed program and its entries. If these are in place and the guard still fails, `guard` has nothing to change: `check` says to run `guard`, and `guard` changes nothing. A wrong settings value is not repaired either (0 changes). If the guard of the last commit is itself broken, `guard` refuses and says to have an agent mend it, while no agent can work. The way out exists, "Take everything out", since removal does not need a working guard, but nothing points there.
*Improve:* "Run `check` and do what each `FAULT` line says; for most that is `guard`. If agents still cannot work, take everything out as described below: they then work again, without the guard and without hosted runs."

### Minors

- **m1. "The risk" leaves out two parts of the Risk paragraph (read).** The owner is told to read it before starting, but that a broken guard stops agents in all projects stands only in a later section. It also does not say that the key holder is the answer when the guard is not enough. *Improve:* one bullet for the first; add to the first bullet "If that is not enough for you, use the key holder."
- **m2. `llm-gateway/AGENTS.md` is wrong about an uncommitted guard (verified).** It says that from the change until the owner's `setup`, `check` reports a fault and no new key can be saved. While the change is uncommitted, `check` gives only a `WARNING`, and `key` stops only on faults. The fault starts with the commit. *Improve:* "once it is committed, and until the owner has run `simple-key setup`, `check` reports a fault and no new key can be saved; before the commit it only warns."
- **m3. `GAL-F0023` contradicts Pass 8 M3 (verified).** `model-bench/docs/BACKLOG.md` says "never observed live: no shipped `reports/guard-judge-*.md` has a distinguishable verdict". `model-bench/reports/guard-judge-understanding-20260913-01.md` line 42 has one: "is better than … on falseSuspendRate: +80.0 pp", for the model with more errors. The new README sends readers to this item. *Improve:* replace that sentence with the example.
- **m4. Two commands in one block need different folders (read).** `model-bench/README.md`, "Hosted runs": after `cd model-bench && ./run.sh rank …`, the next line, `model-bench/run.sh side-by-side …`, is not found. *Improve:* `(cd model-bench && ./run.sh rank --pack <id>)`.
- **m5. Step 1 explains two of the four kinds of message (read).** Not covered: a `WARNING` that the guard's proof last passed on another version of Claude Code, which any update causes, and an error that starts with `simple-key:`. *Improve:* "A line that starts with `simple-key:` also says what to do. If a `WARNING` names another version of Claude Code, go on: step 2 must then include the broken-guard proof again."
- **m6. "Take everything out" leaves some things (verified in the code).** The spending record, the list of confirmed packs and the copies of the settings file (`settings.json.bak-simple-key-…`) stay. *Improve:* say so, and that they hold no key; a settings copy holds whatever the settings held.

**Nits.** "A guard … keeps agents away from the key" reads as a promise before the risk is read; "refuses agents' ordinary attempts to reach the key" is exact. `refused` leaves out the errors 408, 504 and 524, which count as `unknown`. A run that stops half-way has cost money: `model-bench/README.md` says so only for Ctrl-C. `llm-gateway/AGENTS.md` says that the case table "binds two implementations"; the broker's does not exist before U7.

### Before the owner starts (for the coordinator)

- `bin/simple-key` and `simplekey_cli.py` are not committed, so step 1 would show the `WARNING`. Plan §4 commits U1 to U5 first.
- `llmgateway` is not installed in `model-bench/.venv`, so step 5 would stop. The text covers it, but plan §5 gives the installs to agents: run `model-bench/setup.sh --with-gateway` first. The guard allows that command.

### Answers to the brief

- **Steps and quotes.** With the two points above done, no step is missing and the order agrees with plan §5 and with what `setup` prints. All 18 quoted messages are in the code. The commands and options exist, by `--help`; the pack in step 6 has 30 items, and progress comes every 2.
- **No claim too much, apart from M1 and M2.** "No result is stored" agrees with Pass 9; its one exception, Ctrl-C while storing, is `GAL-I01-D0007`. The spending text calls the figure an estimate, says that unknown calls may add to it, and that Anthropic's bill counts. Nothing says or implies a real hosted run; `spend` shows no call.
- **`AGENTS.md`.** Current state only, no history, except m2 and the last nit. Nine commands is right. That the whole suite can take over half an hour I did not check.
- **Backlog.** `GAL-I02-K0100` has all four forms of security Pass 7 and the accepted ones of Pass 4. I gave the guard, as a process, one example of each of the five numbered forms, and of `crontab -` and `screen`: all are allowed, as the item says. The slow quote search (Pass 7 m2) and the Ctrl-C (Pass 9 m1) are there and correct. Pass 7 m1 belongs to U7 and stands in the coordination file.

### What is solid

Each step says what the owner sees when it went well. The real key is created only after the proof, so it is never kept anywhere in between. Replacing and removing both say that the old key still works at Anthropic.

### Open questions

None.

### Proposed REVIEW.md lines

Root `REVIEW.md`, under "Always check" (source: M1, M2):
- A text that says what happens when a guard breaks is checked against each way it can break: missing, crashing, empty, and switched off or dropped by its host's settings. It names the silent ones, and its repair command is tried on each.

## Pass 11 — U7, the broker's side — 2026-12-25

### Scope and verdict

**Verdict: approve with suggestions.** No blocker, no major, 7 minors. The broker sends exactly ccg's two requests, records each one, and applies the gateway's rules. U8 can build on it.

**This gate is final** for `cpg/ccg/broker/`: `simplekey.py` `af1bb43fc956`, `structured.py` `f29cc41497a3` and U7's part of `server.py` `86d6cf7bdef0` (sha256). A fix of m1 to m4 needs only its own test, no new pass. It reopens only if a run on these files shows one of these. Anything else goes to the backlog.
1. A body other than ccg's two requests is sent, or one that the front builds is refused.
2. A request is sent without its row; a refusal leads to a connection; or a whole, readable reply is asked for again.
3. The broker and the gateway differ on a key file, a price, a reply's figures or a row.
4. A call to a local model or through the key holder behaves differently from `463a09ae`, other than the shutdown time.

Reviewed: a frozen copy of the files of row U7, against plan §3.3, §3.5, §3.6, §4, §6 and Pass 7 m1. Root `REVIEW.md` applied; `cpg/` has none. The key's safety is the security review's.

CPG: considered, not relevant — no graph covers `cpg/` or `llm-gateway/`.

Run by me, with umask 022:
- U7's five test files: 437 passed, 1 failed, because it searches a git repository and my copy is none.
- The other broker, front and gateway tests of `cpg/`: 1989 passed, 6 failed. A copy without U7 fails the same six: the five known ones, and one that needs the file outside `/tmp`.
- 30 mutants, and probes that drive broker and gateway side by side, or the real front through the broker to a stand-in. No hosted call, no real broker.

### Minors, for the U7 author

**m1. A reply that arrived whole but compressed is asked, and paid, for again (verified).** The broker reports `upstream-error`, which the gateway counts as a lost connection: 2 sends, 2 rows without a status. The gateway's own transport stops after 1 send, with status 200 in the row. The same happens after a `103` line before the reply (broker 2 sends, gateway 1). Unlikely, because the broker asks for an uncompressed reply, and it costs a fraction of a cent.
*Improve* (`cpg/ccg/broker/structured.py`, `simplekey.py`): let `exchange` tell "arrived, cannot be read" apart from "cut off", and treat the first like the too-large reply: final, status in the row. Do not make every `upstream-error` with a status final: a cut reply is retried on purpose, as in the gateway, and `test_a_reply_that_breaks_off_leaves_the_row_unknown` holds that. Add the compressed case to `test_a_reply_that_arrived_is_never_asked_for_again`. I did not build this fix.

**m2. Status says "hosted on" when the spending record cannot be used (verified).** With a folder in the record's place, `state()` gives `(None, None)` while a call is refused as `not-recorded`. Its text promises "why a hosted call would be refused now".
*Improve* (`simplekey.py`): check the record's place in `state()` without creating anything, or say in the text that record and address are not checked. The second is enough.

**m3. Wrong implementations that every U7 test accepts (verified, one mutant each).**

| Mutant | Effect | Test file |
|---|---|---|
| figures are read from the reply before the key is removed | a key quoted as the reply's `model` enters the spending record | `test_broker_simplekey.py` |
| `main` gives the exchanger no local entries | the check that Anthropic's name does not lead to a local model is off in production | `test_broker_simplekey_server.py` |
| `main` gives it no log, or refusals are not logged | `broker.log` does not say why a call was refused | the same |
| all hosted calls wait for each other | one slow call blocks every other for up to 300 s | `test_broker_simplekey.py` |
| the shared limit is 1.4 times the constant | a stop takes 11 s and the entry point, which waits 10 s, reports "still stopping" | `test_broker_simplekey_server.py`: its bound is 12 s |

The code is right in all five. *Improve:* one test each; for the last, a bound of 10 s.

**m4. An address refused for good is asked twice (verified).** When the name leads to a private address, the exchanger answers `upstream-error`. The gateway tries again, and the person reads "the model endpoint did not answer". Nothing is sent. The key holder's form has a final code for this, `address_forbidden`. *Improve* (`simplekey.py`): use it for `forbidden-address`; a failed name lookup may stay as it is. This adds a reason to plan §3.5's list.

### Minors in `server.py`, for the U8 builder

- **s1. The cause of a pause is fixed at the start (read).** `SimpleKeyExchanger(paused=...)` takes a text. Plan §3.6 wants the refusal itself to name only the `restart` once the code is clean again. Either the exchanger takes a function for the text (`simplekey.py`), or the plan limits this to `start` and `status`. A pause must never end without a restart.
- **s2. While the broker stops, status is not answered (verified).** The asker waits until the socket closes, 7 s in my run, then gets `BrokerUnavailable`. `BrokerClient`'s own limit is 360 s, so `control.py` must give a short one, and must not read this silence as "not running".
- **s3. A connection that sends nothing holds a stop for the full 8 s (verified; before, 5 s).** `openCalls` is 0 and the log says nothing. It fits into the entry point's 10 s, but the message should not promise that `open=0` stops at once.

### For U9 (`cpg/ccg/front/interpret.py` and its template)

- **Another model's answer is accepted (verified).** A reply naming `claude-opus-5-6` was used, and its provenance says `claude-haiku-5-5`. The gateway's own client refuses this. Plan §3.5 says that no other model can answer.
- `forbidden`, 408 and 3xx replies give texts that speak of the key holder's log or of an endpoint that did not answer.
- The template needs three settings in the provider's table, not two: `model`, `pinned_models` and `wire_profile`. Without `pinned_models` the call is refused.

### Answers to the brief

1. **Equal rules.** Yes. Broker and gateway side by side: 2,500 random key files, 60,000 replies, 8,000 raw reply bodies, 5,000 spellings of a key and 400 records in 12 starting states, compared row by row: no difference. Pass 7 m1 is closed: the three cases are in the table and both sides run them.
2. **The two requests.** The parsed bodies are equal for 55 questions (1 and 1,000 characters, control characters, emoji, quotes, bidirectional marks) and for every summary status, direction and size. With the three settings above both requests go through, retries included; ccg does not stream. For the requests U9 needs nothing else. Its other work in plan §3.5 stays.
3. **What the gateway does with each outcome:**

   | Outcome | Sent | |
   |---|---|---|
   | each of the refusals with status 499 | 0 | final |
   | 401, 402, 408, 429 (with `retry-after` or spend cap), low-credit 400, 3xx, 204 | 1 | final; `retry-after` is not used |
   | 500, 504, 524, 529 | 2 | one retry, by the call site's `outage` and `timeout`; 504 and 524 may be billed twice, as plan §3.3 accepts |
   | unreadable or too large 200 | 1 | final |
   | cut off, broken chunks | 2 | as the gateway does |
   | compressed, 103 first | 2 | m1 |
4. **Other paths.** Unchanged: the older tests give the same result with and without U7, and a request without extra headers is byte for byte the old one. Nothing in the repository depended on the 5 s; two test helpers wait 10 s for a stop and still fit. With several open calls a stop is now shorter than before, with one it is 3 s longer.
5. **Tests.** 30 mutants, m3 has the survivors that matter. The others change nothing that can be seen, or only the order of two checks. No test depends on machine speed in practice: 14 full runs passed, several with a load of 55 on 4 processors.
6. **Status.** Complete for §3.6 with s1 and s2: hosted on or off, reason, detail and open calls come from the broker; the rest is `control.py`'s own to find. The key holder's `hosted: true` means only that it is configured. Reading the key file for `no-key` is right: §3.6 asks for the reason. The sentence in plan §3.5, "it is read only when a hosted call is made", should add "or its status is asked" (`architect`).

### What is solid

The row is the last step before the connection, in the code and in the tests. The two requests are compared with a hand-written copy, not with the broker's own constants. The status operation leaves no trace.

### An older fault: holder processes left behind (verified)

`cpg/tests/test_broker_startup_process.py`, class `Stack`: it starts the key holder, then the broker. If the broker does not start, the constructor raises, the fixture never learns of the object, and the holder runs on. This happens with umask 002: the manifest is then writable by the group, and the broker refuses it (exit 69). One such test left one process; with umask 022 it passed and left none. That fits the seven left by each suite run. U7 did not cause it. *Improve:* stop the holder when the constructor fails, as `Procs._abort` in `test_gateway_suite_fr8.py` does, and give the manifest a fixed mode.

### Open questions

None.

## Pass 12 — U8, the broker's entry point — 2026-12-25

### Scope and verdict

**Verdict: needs changes.** No blocker, 1 major, 6 minors. Fix **M1** and **m1** with their tests before the commit; both are small and in `control.py`. Everything else can go to the backlog. The start/stop build can already be written against the output format, which stays as it is.

**When the gate is final.** After M1 and m1 no new pass is needed if these runs, on the committed files, show:
1. `start` is killed right after it launched the broker, and separately gives up at its limit before the broker holds `broker.lock`. In both cases `status` gives `reason=starting`, and `stop` never gives `not-running` with exit 0 while a launched broker lives.
2. No verb prints `hosted=off` or a number in `open=` for a broker that it did not hear from.

It reopens only if a run shows two brokers, a signal to a process that is not this account's broker, a wrong exit code of §3.6, a changed listed file without a pause, or a changed start with the key holder or with no option.

Reviewed: `control.py` `e54cce8b`, `codecheck.py` `85e466e5`, `server.py` `d89ae04d`, `simplekey.py` `c2eee5ab`, `ccg-broker.sh` `174051c6` and their tests, against plan §3.5, §3.6, §4 row U8, §6, and the consumer's plan. Root `REVIEW.md` applied; `cpg/` has none.

CPG: considered, not relevant — no graph covers `cpg/`.

Run by me, umask 022, load about 40 on 4 processors, private trees only:
- U8's four test files and the two of the simple key: 371 passed. Shell test: 33 of 33.
- The other broker tests and gitsafe's: 1640 passed, 6 failed, none from this change: the three known import cases; one caused by my folder's mode; one that passed when repeated; and `test_gitsafe.py` `[args13]`, whose files are unchanged since HEAD (this is not in the list of known failures).
- 17 mutants, 14 rounds of random starts, stops and restarts with killed callers and killed brokers, 12 timed cycles with the real limits, and one start through `systemd-run --user --scope`.
- Not run: a full disk under the state folder (this system allows no private mount).

### Major

**M1. `stop` says "not running", exit 0, while a launched broker is still coming up (verified, 4 of 4 with the shipped code and limits).** I killed `start` just after it launched the broker and ran `stop`: `state=not-running`, exit 0. Seconds later the broker was listening. `status` in that window says "not running: run start", also after a `start` that ended with `still-starting`.
- *Cause:* `control.py` recognises a starting broker by `broker.lock`, but `server.py:main` takes that lock almost at the end of its start. Measured from launch to lock: 0.9, 5.4, 7.4 and 8.3 s, of 2.1 to 9.3 s in all. The test for a slow broker uses a stand-in that takes the lock first, so it cannot show this.
- *Effect:* the environment's stop command reports the broker as stopped, and it then runs on.
- *Improve* (`cpg/ccg/broker/control.py`): mark the launch itself. My prototype takes a lock on a second file in the state folder before `Popen` and passes that descriptor to the broker, which so holds it from launch to end; "starting" is then either lock. With it the same 5 cases, one with a 5 s slower broker, all ended `stopped` with nothing left. It gives the broker one descriptor of the entry point, so the descriptor list in `test_signals_mask_limits_descriptors…` must name it (both its cases fail otherwise), and plan §3.6 "other descriptors closed" needs the exception. Taking `broker.lock` earlier in `server.py` is not enough: loading the modules comes before it.

### Minors

**m1. A verb that fails says `hosted=off open=0` about a broker it did not ask (verified). Fix before the commit.** Seen with a running broker and hosted use on: `restart` with unsafe settings ("Nothing was stopped"), `start` and `stop` with `reason=busy`, and `start`, `stop`, `restart` with `reason=no-answer`. The module's own description promises `unknown` here. `run()` builds the outcome from the defaults of `Outcome`. A consumer reads "no open calls" and may cut them off. *Improve* (`control.py`): `unknown` for both fields on every `Failed`, except where it is known that no broker runs. Assert both fields in the existing tests for `busy`, `no-answer` and the unsafe restart.

**m2. Eleven wrong implementations pass every test (verified: all eleven at once, 85 passed in the two entry point files).** The first two belong to M1's fix, the rest to the backlog.

| Mutant in `control.py` | Effect |
|---|---|
| `stop` ignores `broker.lock` | "not running" for a starting broker |
| `start` whose broker ended does not look whether another holds the lock | exit 4 although a broker is coming up |
| a listener that takes no connection counts as none | "not running" for a stuck broker |
| a failed `restart` drops `cut` and its text | cut-off calls are not told |
| `cut` is always 0 without a log line | the same, for a broker started in another way |
| the hard limits of file size and open files are not checked (two mutants) | a broker that later stops recording |
| `started` whenever this caller launched one | wrong word when another won |
| `ANSWER_LIMIT_S` 50; `GIT_LIMIT_S` 30 in `control.py`, 40 in `codecheck.py` (three mutants) | `status` outlasts the consumer's 12 s |

**m3. `restart` that meets a silent starting or stopping broker gives exit 4 and "run `stop` again" (verified).** §3.6 gives 5 for "still stopping, no new one started", and the caller wanted a restart. *Improve* (`control.py`): name `restart`, and 5 when the old broker is what is in the way.

**m4. The remedy for `audit-unwritable` does not solve a full disk (read).** After a restart the first call fails in the same way. *Improve* (`control.py`): point to the log, which holds the cause, then `restart`.

**m5. Tests.**
- Each broker that `Tree.close` kills leaves an empty `/tmp/gitsafe-home-*`; over 150 are there now, not all from these tests. A normal stop leaves none. *Improve* (`broker_tree.py`): SIGTERM first, SIGKILL for what remains.
- With umask 002, which this machine has, a private tree is writable by the group and the cases with settings cannot start. *Improve:* give the tree's home a fixed mode.
- `test_two_starts_at_once…` gives the second caller 3 s to reach the lock. It failed once in 8 runs, in the one with my M1 prototype, which does not touch that wait. *Improve:* let the stand-in wait for a file, as the slow-broker test does.
- They write to `~/.cache/ccg-broker-tests` in the real home, because the broker refuses `/tmp`, and remove their own folders. The shipped home, socket and key folder are blocked.

**m6. Small things.** A broker that is stuck and has been asked about 17 times takes no more connections; `stop` then cannot find its process and repeats "run `stop` again" (verified with a halted process). `_flock_held` compares the inode without the device, so a lock on another file system could match (inferred). With a running broker whose settings were removed, the second line names the key before the setup.

### The points of Pass 11

- **s1 fixed:** the refusal asks for its text each time; the pause itself ends only with a restart.
- **s2 fixed:** `status` waits 5 s and says `running`, `hosted=unknown`, `reason=no-answer`.
- **s3 fixed:** silent connections are closed at once; the mutant without it fails its test.
- **m2 fixed:** by the text of `state()`, as suggested.
- **m3 fixed:** all five mutants now fail their tests.

### Answers to the brief

1. **§3.6 is built,** with M1, m1 and m3 as the gaps. §3.5's comparison covers `egress`, ids and policies only, as written. AC-6, AC-13 and AC-15 have their U8 cases. The additions are harmless and useful: `cut=` keeps `open=` unambiguous, `guard=changed` and `settings=unsafe|invalid` each have a remedy that works, the checkout check stops a borrowed `.venv`, and joined remedies are each complete.
2. **The consumer** can parse every line. For its own U8:
   - `open=unknown` is not zero: it is a reason to ask, also when `status` exits 0 with `hosted=unknown reason=no-answer`.
   - Read `open=` from `status` only.
   - Give `start` about 40 s: up to 25 s of waiting for the lock, then 10 s, then its own work. `status` took at most 5.4 s here.
   - Exit 4 with `still-starting` is not a failure for good; `start` again finds the same broker. At load 40, 12 of 12 starts succeeded in 5.0 to 9.7 s, so on a busier machine it will happen.
   - `systemd-run --user --scope` works: exit code and output pass through, and the broker lives in its own scope.
3. **Races.** After each of the 14 rounds one `start` gave exactly one answering broker, whatever was killed. Reused process ids are covered by the process handle and its order test, leftover socket and foreign files by tests that I read. The gap is M1.
4. **The list of files is right:** what the plan names and nothing else. A loaded `ccg` module that is not listed pauses too, and the test sees what broker and entry point load, a hosted call included.
5. **Tests:** m2 and m5.
6. **Other paths:** unchanged. The code check and the hardening run only with `--simple-key`; the older tests agree.

### What is solid

The process handle is taken before the command line is read, and signals go only through it. Nothing of a hostile caller arrives, shown with plants that work elsewhere. The comparison uses file bytes, so neither index nor git settings can hide a change.

### Open questions

None.

## Pass 13 — R1, stored replies — 2026-12-25

**Verdict: approve with suggestions. Nothing has to change before the owner's next run: the stored form is complete.** M1 and M2 are in the view only, which costs nothing to run again, so they can follow the run; M1 should come before the owner reads a missed item of `nlq-structured-query`.

Scope: the uncommitted change in `model-bench/` (`results.py` 2ddd54e7, `hosted.py` 13d2d77f, `cli.py` 800668c3, `missed.py` 5473e8bc, tests, README, AGENTS.md) against FR-4, FR-8, FR-11, AC-6 to AC-8 and plan §3.4. Run on a copy, against the stand-in provider. The full local suite was not run.

CPG: considered, not relevant — no CPG is loaded for `model-bench/`.

### Major

**M1. The view states the wrong expectation for the six questions without an answer (verified).** For `nlq-34` to `nlq-39` (`answerable: false`) the scorer wants a query that finds nothing. The view prints "a query that finds: Brightline Systems", because `_expected` looks only at `expected.type`. The reason then reads "the query finds something else (no reason stored)"; 27 items of the stored local runs show that. The owner would judge these the wrong way round. *Improve* (`missed.py`): test `row["answerable"]` first, expect "a query that finds nothing", and give as the reason "the query finds something, and the data does not hold the answer". Test it with one wrong reply to `nlq-34`.

**M2. A missed conversation does not say which turn was wrong, and can look faultless (verified).** `A-01` with every expected call and text is still missed, because its fourth turn expects the call of the third and the scorer counts a repeated call as an error. The view shows four turns that match their expectations; only the general note at the top hints at the cause. The suite's own comment names `A-01`, `C-01` and `C-03` as such cases; `C-01` and `C-03` never passed in 26 stored local runs. *Improve* (`missed.py`): mark a turn whose expected call equals an earlier turn's: "the scorer counts this call as wrong because turn 3 already made it". Naming the failed turn for every conversation needs the scorer's verdict per turn, which is not stored; it can be recomputed from the stored replies. Whether the pack should expect a call that its scorer punishes is a separate backlog item.

### Minor

**m1. The key filter belongs in the gateway: move it, after the run** (answer 3; `simplekey.py`, `hosted.py`).

**m2. Two rare failures still lose a paid run (verified).** A read error of the key file after a call (I planted `EIO`) ends the run with "a file could not be read"; m1 removes this one. A failed write in `store` ends in a traceback after all 30 calls; that is older than this unit. *Improve* (`cli.py`, `results.py`): write to a temporary file and rename it; on failure, say so and offer another place. Add it to `GAL-I01-D0007`, which covers only Ctrl-C.

**m3. Damaged replies are accepted without a word (verified).** A record loads as valid with an item's entry missing, an item listed twice, an unknown item id, `ended: "done"`, `text: null` or `replies: {}`. With an entry missing the view shows no reply and no note. *Improve:* check on reading (`results.py`: known `ended`, types, one entry per item that is not a repeat), and let the view print "no reply is stored for this item". Do not refuse in `store`: that would lose a paid run.

**m4. A scorer that reads the pack's items while it builds the request misfiles replies in silence (verified with a planted scorer).** All 30 were filed under `cr-30`. No scorer does this today. *Improve* (`hosted.py`): remember the item when the driver's loop takes it and ignore other readers, or name this case in AGENTS.md beside the one about drivers.

**m5. Some words of the view mislead** (`missed.py`):
- An unreadable reply that the scorer counted as right is in "Missed: N". `cs-01` with "I think no." counts as no error, yet the view says "Missed: 1 of 85". Say so in the reason, and that the count can be higher than the report's.
- A cut-off reply is called "empty" when the model was writing a tool call (read in the adapter: calls are kept only on stop reason `tool_use`). Say "no text; it may have been writing a call".
- For a local run with a timeout, the reason is blank for `chat-responder` and "the answer is not the expected one" for the decision packs (read; no stored run has one).

**m6. Four wrong implementations pass (run).** `test_hosted.py`, its 26 tests on keys and kept replies: the driver and scorer get the text with the key still in it, and only the stored copy is cleaned; a scorer's `detail` could then carry the key into the record. `test_missed.py`: without the reason for a forbidden form; with only the first of several expected values; without "the last reply does not contain …".

**m7. The plan does not know this unit.** §3.4 names neither `replies`, the view nor the key filter (`architect`). At the feature's close, `DESIGN.md` (the two sentences that a stored record holds no reply text) and `FORMATS.md` §2 and §4 need the new form.

### Answers to the brief

1. **The form.** I scored the stored replies of a stand-in run of all seven packs again, without a call, through the real drivers and scorers. Items and totals were identical each time, tool calls, cut-off turns and repeats included. Nothing is missing for that. Join by `itemId` where `repeat` is false; repeats go by order. A retry leaves one reply, the one that arrived. An item that stops early keeps its own replies, also after a tool failure. `benchSchemaVersion` 1 is right by `FORMATS.md` §4.1, and a later field can be added in the same way. Not kept: a call inside a cut-off reply, which is never scored.
2. **Earlier records and local paths: unchanged.** Old and new code write all 135 stored records back identically. I ran 33 commands with both: `rank`, `compare`, `side-by-side` and `models` on all eight packs without further options, and `index rebuild`; 16 of them are refusals. Exit codes, the 8 reports and the index are the same. The one difference in the output is the refusal of `side-by-side`, which now names `--missed`, also for the embedder pack, where it does not work.
3. **The key: move.** FR-1 gives key handling to the gateway, and `exchange` already holds the one key that was sent, so no second read is needed. ccg's `_clean_body` alone would not do: it misses a key split over two text blocks. I built the move in a copy: `exchange` cleans the decoded reply and joins the text blocks only when the key spans them. With model-bench's filter switched off, 21 of the 22 key tests I ran pass; the gateway's own suite was not run on it. The other one plants a new key that was never sent, which no provider can echo. Until then the filter is safe to keep: Anthropic has no reason to echo a header, and the stored form does not depend on where the cleaning happens.
4. **The view.** Apart from M1, M2 and m5 the reasons agree with the scorer. No other item scored as right is listed. It worked on 97 stored chat runs and on the first hosted result (10 of 30). Control characters are harmless and long replies wrap. Japanese lines run to double width, and joined emoji show `\u200d`. He will find it: the README section follows "Hosted runs" directly. A line after `stored:` with the command would help more.
5. **Losing a run:** m2. I found no way to store an incomplete run as complete: a stopped call ends the run before a record is built.
6. **Mutants:** m6. Caught: repeats shown as the reply, the direction of the metrics, an error of the second key read let through, an entry begun before its reply.

### When this gate is final

For the run and the commit: now, for the four sums above. For M1 and M2: when a wrong reply to `nlq-34` shows "finds nothing" as expected, `A-01` answered exactly as its script expects names the repeated call, and both tests fail on today's `missed.py`. A change to `results.ItemReplies`, `Reply` or `_Replies` reopens it.

### Open questions

None.

## Pass 14 — U9a, ccg's front on the saved key — 2026-12-25

### Scope and verdict

**Verdict: approve with suggestions.** No blocker, no major, 7 minors. Fix **m1**, **m2** and **m3** before the commit: three small edits, two of which I built and ran. The rest can go to the backlog.

Reviewed: the uncommitted change in `cpg/` against `47c61a59`, on frozen copies: `interpret.py` `940a615dbb94`, `startup.py` `afd211a5fed3`, `simplesettings.py` `6d4f087e69ec`, `gateway.simple.toml` `4aeca6070626`, `answer.py` `e0014d649be9`, `answer-v1.schema.json` `6b914296ba51`, `front/__init__.py` `859e7ee2c77a`, `test_front_simplekey.py` `04d755182910` (sha256), and the other changed tests. Baseline: plan §3.5, §3.6, §4 row U9, §6 AC-13 and AC-15; FR-5, FR-12. Root `REVIEW.md` applied; `cpg/` has none. `apply-ccg` is not part of it, so no remedy that names `simple-key setup` was run.

CPG: considered, not relevant — no graph covers `cpg/`.

Run by me, umask 022 unless stated, load 18 to 41 on 4 processors, on private copies; no broker, no hosted call, no key:
- `test_front_simplekey.py`: 112 passed; with `test_no_network.py` 519 passed.
- The other files that can reach the change: 5170 tests in 73 files, 31 failures; the same 31 fail without it (last section).
- 28 mutants, about 40 probes from the MCP client to the stand-in provider, and 43 questions through old and new code.
- Not run: 78 more of the 151 files that can reach the change or read its files, the `live` tests, and anything that needs a local chat model.

`/tmp` was full at times today, which also turns tests red. So I repeated every result that rests on a failure and kept the reason of each. The counts here are those of the repeat.

### Minors

**m1. A settings file that cannot be read as configuration gives neither cause nor remedy (verified). Before the commit.** With broken TOML, bytes that are not UTF-8 or an unknown `wire_profile` in the applied `gateway.toml`, the person reads "the model gateway failed the call (ConfigError)" and nothing else. Every other fault of the two files names `simple-key setup`. *Improve* (`interpret.py`, `ModelRun._fail`): pass `otherwise=UNUSABLE` to `_noted` when `exc` is `llmgateway.config.ConfigError`. Built in a copy: all three cases then end with the remedy. Add them to `test_settings_that_others_can_write_are_not_used` or beside it.

**m2. The new tests fail with this machine's default umask (verified). Before the commit.** With umask 002, 59 of the 112 tests in `test_front_simplekey.py` fail, in the repository and in my copy alike; with 022 all pass. The fixture `home` in `simple_key_helpers.py` makes its folder with the default mode, so it is writable by the group, and the owner check rightly refuses everything below it. *Improve:* `folder.mkdir(mode=0o755)`. With that one change all 112 pass under umask 002.

**m3. The template states a protection that does not exist (verified). Before the commit.** `gateway.simple.toml` says that without `pinned_models` the gateway refuses the request. It does not: with the line removed the question was sent and answered. Only the `openai_compat` adapter and the key holder check that list. Pass 11 said the same, wrongly for this mode. Nothing is at risk, because the broker accepts no model but Haiku 5.5. *Improve:* correct the comment; keep the line.

**m4. "One model only" is checked once per question, but the settings are read again for each call (verified).** I replaced `gateway.toml` by one with two steps while the question was at the provider. The summary of the same run then came from the local model, without a word. The question itself is safe: its reply is compared with the bound model. No client asks for a summary today, and the window is one call long. *Improve* (`ModelRun._config`): run `check_one_model` on every call, outside the `_started` block. Built in a copy: the summary is then refused with the remedy.

**m5. The parity test misses order (verified).** It catches a side that ignores policies or `egress`. It does not catch a `control.py` that compares the repositories in file order, or policies without sorted keys (two mutants survive). The two programs would then disagree about the same files. *Improve:* one more case, two repositories with a two-key policy, reversed on one side, expecting `applied`. Built in a copy: both mutants fail, the shipped code passes.

**m6. A temporary failure while settings are not applied has no test (verified).** The code leaves the settings out on purpose ("Ask again later" is the remedy). A version that adds them passes all tests. *Improve:* one 529 case with a changed `egress`.

**m7. Small things.**
- A reply with status 499 and the refusal's content type from the provider itself is shown as the broker's own words, unfiltered (verified: "no usable key", with an escape character inside). Only Anthropic could send it. *Improve* (`_Tap._refusal`): accept only the reasons in `_REFUSED`, and drop characters that cannot be printed.
- The texts about the saved key follow the profile, not the mode (read). A key-holder installation that sets `wire_profile` would be told to run `simple-key key`. *Improve:* also ask for `wiring.simple`.
- "ccg's prompts or settings do not match the broker's" names no next step.
- **For U10:** once the settings are applied, `cpg/eval/tools/ac24_smoke.py` with its default wiring sends its questions to the paid model, one call per question and repeat. Its text still says that such a run fails without the root-owned installation (read).

### Answers to the brief

1. **Default wiring.** No weaker than before. `LLMGATEWAY_CONFIG` comes first and still trusts root only, also when it names the private file. Any `/etc/llmgateway/gateway.toml`, a dangling link or one in a folder that cannot be searched included, keeps the old wiring; mutants that follow the link or treat "cannot look" as absent fail. A file of another account, one that a group may write, or a home that a group may write is refused. If only the manifest is installed under `/etc` and `gateway.toml` is missing, the private folder is used, as plan §3.5 says.
2. **Another model.** Not possible for the question. Second step, `local_chain`, a scope override with or without a call site, and a wrong or missing model name in the reply were each refused, with nothing used. The check comes before the reply's text is read, so before the cache and the summary. For the summary: m4. An owner who gives the two call sites different models gets two models; the plan's rule is per chain, and the template does not do it.
3. **Haiku 4.5 and local.** Byte for byte the same: 43 questions through old and new code (hosted 4.5, another hosted model and local; with and without summary; restricted; 12 HTTP failures in two forms; 5 key-holder refusals; a fallback) gave identical request bodies, answers, hashes, cache keys, provenance and messages. Switching Haiku, local, Haiku, local in one client gave each its own cache entry; no answer crossed over.
4. **Schema 1.5.** 1.0 to 1.4 validate as before. An unfiltered search finds no consumer outside `cpg/`. In `cpg/`, every version comparison in `answer.py` includes or deliberately excludes 1.5; `review.py`, `tests_map.py` and `answer_build.py` only write their own label; clients and renderer pin none; `gate.py` and `ac24_smoke.py` read provenance fields, and `samplingHash` covers the new settings; `merge_answers` never sees an interpreted answer. No document lists the labels, except the older answer specification, which stops at 1.2.
5. **Messages.** Right for each failure I produced, apart from m1. The longest were cut to exactly 300 with the remedy whole: a 100-character module name, git's text and a key path of 80 characters, each with and without unapplied settings. What is lost is the middle of a path or of git's text; the detail keeps it. No key and no question text appears. The path of the key file does, for the owner's `chmod`; it goes to nobody else.
6. **Parity test.** It catches the differences that matter most; m5 is the gap.
7. **The unexplained run.** Likely the full disk, not proven. The coordinator reports that `/tmp` was full around 16:16, inside the author's window. My own control run fits: 456 tests failed in it around 17:45, when the disk was seen full again, and all but 16 passed when repeated with free space. I had not kept their reasons, so that is inferred too. I have no output of the author's run. A real dependence on the umask exists too (m2), but it gave 59 failures both times, not 57. Ruled out by running: a git folder above the test folder (31 failures), two runs sharing one test folder (errors, not failures), and load as such. Ruled out by reading: the commit. The files of U9a were last written at 13:44 or earlier, the broker's at 13:40 or earlier, and these tests compare nothing with git. To tell next time, keep the output and look for `Errno 122`.
8. **Mutants.** 28, one at a time; 24 are caught. I ran each of these 24 again with free space: its test passes on the unchanged code and fails with the mutant, for a reason that is the changed behaviour, with no disk error. The survivors are the two of m5, the one of m6, and one that counts a failed start check as done: nothing asks again in the same run, so it changes nothing today. Killed among others: a dangling link or an unreadable folder passed over, the variable ignored, more trusted accounts, `HOME` instead of the password database, the one-model check for one call site only or without unnamed overrides, a prefix match of the model's name, the reply check for the question only, the Haiku 5.5 sampler for every hosted model, a wrong `thinking` or `maxTokens` value, a bypassed answer kept in the cache, a stale refusal reason, the message cut at its end.

### The author's claim, "no failure traces to this change"

Holds for the 5170 tests in 73 files that I ran with the change: the answer, front, client, renderer, review and gate files, the tools of `cpg/eval`, and the broker with the real front. 31 fail, and the same 31 fail without the change:
- 15 in `test_refresh_after_rename.py` (`TypeError` in the store) and one in `test_front_run_id_pattern.py`, whose child process does not find `llmgateway`;
- 14 in `test_eval_tools.py`, for the missing `tree_sitter_javascript`, and one in `test_manifest.py` (an IPv6 address is accepted).

One more, in `test_refresh.py`, failed once without the change and passed with it.

It is not shown for the 78 files that I did not run, most of them engine, extractor and store tests, nor for the `live` and `test_ac14_*` files. His 883 failures were counted on a day when the disk was full at times, so that figure should not be used. One full run with free space would settle it; only what fails there needs the comparison.

### What is solid

The tests go from the MCP client to the provider's socket and compare whole messages. The bodies are compared with a hand-written copy. The private folder is trusted in one function only, through the password database.

### When this gate is final

After m1 to m3 no new pass is needed if, on the committed files, `test_front_simplekey.py` passes with umask 002 and with 022, and broken TOML in the applied settings gives a message that ends with the `simple-key setup` remedy. It reopens only if a run shows one of these: a reply of another model used for a question; the private folder used although `/etc/llmgateway/gateway.toml` is there; a file trusted that another account can write; a changed Haiku 4.5 or local request; or `apply-ccg` writing a file that this front refuses.

### Open questions

None.

## Pass 15 — R1b, the missed items explained — 2026-12-25

**Verdict: approve with suggestions. Nothing has to change before the commit.** One older defect outside this unit (M1) should be fixed before the owner runs `tool-caller-shop-assistant` on the hosted model: it can lose the whole paid run.

Scope: `git diff 47c61a59 -- model-bench` (`missed.py` 8254c032, `results.py` ae2a36f2, their tests, README) against M1, M2, m3, m5 and m6 of Pass 13. Run on a copy. The full `model-bench` suite was not run.

CPG: considered, not relevant — no CPG is loaded for `model-bench/`.

### Findings of Pass 13

- **M1: fixed.** A wrong reply to `nlq-34` shows "a query that finds nothing: no query of this form can answer the question" and "the query finds something, and it should find nothing".
- **M2: fixed.** `A-01` answered as its script expects is marked at turn 4 only, with "turn 3 already made this call: filter_products …". Both closing tests fail on the `missed.py` of 47c61a59.
- **m3: fixed**, except for an item id of a wrong type (m1 below).
- **m5: fixed**, all three wordings.
- **m6: fixed.** The suite now has a test for each of the four; I read them and did not rerun those four mutants.

### Major, older than this unit

**M1. One tool argument that is a list or an object loses a paid conversation run** (`scoring/toolcalls.py`, `_call_signature`, unchanged here). The function puts the argument values into a set, so `{"category": ["Office"]}` raises `TypeError: unhashable type`. Scoring starts after the last conversation, and `run_hosted_pack` catches only `HostedStopped`, `OSError` and `PackConfigError`, so all replies are paid for and nothing is stored. *Verified:* the `TypeError`, for a list and for an object, through the real `_drive_conversations`. *Read, not run:* the way from there to the command line; my stand-in run was refused as an agent's session, and I left it there. The pack's schemas ask for plain values only, so it is unlikely, but nothing stops a model from doing it. *Improve* (`tdd-engineer`): compare calls without hashing them, as `missed.py` does with `==`. A JSON text as the key would be wrong: today `1`, `1.0` and `true` count as the same value, and stored scores rest on that. Test with a list, an object, and `1` against `1.0`.

### Minor

**m1. An item id of a wrong type ends the view in a traceback (verified).** `itemId` 5, `true`, `[…]` or `{}` in a stored entry loads, and then `_checked_replies` fails with `TypeError`. `rank` is not affected. *Improve* (`results.py`, `_read_item_replies`): add `isinstance(d["itemId"], str)` to the condition. I ran that: all four give "THE STORED REPLIES ARE DAMAGED". Add the case to `test_damaged_replies_are_named_and_cost_no_result`.

**m2. When the scorer has changed since the run, the view can mark other turns than the run counted, without saying so (verified).** A changed pack is refused. A changed scorer is noticed only when the conversation as a whole would now pass. I made the scorer stricter after the run: `A-01` turn 1 and `A-04` turn 4 were marked too, with an empty reason. The record does not say which scorer ran: `benchVersion` is 0.1.0 throughout. *Improve* (`missed.py`): one sentence at the top of a conversation view, "The turns are marked by the scorer as it is now", and a reason when `_why_turn` yields none, such as "the scorer rejects it for a reason that this view does not know".

**m3. Four wrong implementations pass `test_missed.py` (run):** a refused reply replayed as a cut-off one, which would remove the marks from that conversation; the stored outcome not consulted in `_wrong_turns`; `repeat` of a wrong type accepted; `turn: true` accepted. The first matters most: today's code marks a refusal at `A-04` turn 1 rightly, and no test holds it. *Improve:* one test or parameter each.

**m4. The README does not say that `compare` also counts the later turns.** "The score looks at the first four turns only" holds for the main score. The funnel and per-turn tables of `compare` count every scored turn, so they can hold mistakes that no "Counted as wrong" names. *Improve:* add "The other tables of `compare` also count later turns; those are not marked here."

**Nit.** "Writes no file": for the shop assistant's pack Python may store its compiled `sim.py` in `tools/__pycache__`. It is ignored by git and is not part of the pack's hash.

### The four points the author overruled

- **(a) Confirmed.** All expected values of `nlq-34` to `nlq-39` are in the pack's tables, as entity names and in the chunk texts. The tables have no links between entities, and a query has one `matches` entry.
- **(b) Confirmed.** The marks are the scorer's own. In 60 random runs (720 conversations: 675 missed, 45 not scored) the marked turns were the 2,030 that the scorer had rejected during the run, with no difference and no empty reason. Marking by expectation would be wrong: without the call in turn 3, turn 4 of `A-01` is no repeat.
- **(c) Confirmed.** The adapter passes calls on only for stop reason `tool_use`, and every turn offers the tools. So a cut-off reply never shows whether it was writing a call.
- **(d) Confirmed.** Nothing outside `missed.py` reads the stored replies to compute anything. With broken replies in a record, `rank` and the index are the same as with whole ones, and a record without its `aggregates` is still refused. The price: `test_every_stored_run_record_still_validates_unchanged` no longer notices damaged replies in a committed result; an assertion there that no entry is empty would.

### Other checks

- **The replay** opened no file for writing, no connection, no process and nothing of the gateway or the key (audit hook over the whole command, compiled files switched off). It has no way to a model: the stored replies stand in its place.
- **Stored records.** Old and new `results.py` write all 135 back identically. `ItemReplies`, `Reply` and `hosted.py` are unchanged. The command ran on all 135: 97 shown without an empty reason, 38 refused (4 for a changed pack, 34 that are not chat runs).
- **README:** right and clear for the owner, apart from m4 and the nit. The three conversations it names are the only ones that repeat a call within the first four turns.
- **Tests:** 345 passed (`test_missed.py`, `test_hosted.py`, `test_results.py`, `test_hosted_standalone.py`); `ruff` is clean.
- **Mutants (corrected 2026-12-25 after a rerun on a1d33a59):** 13 of my own, 7 caught, each by an assertion about the changed behaviour; 4 in m3. Two survive and change nothing today: `one_each` without its clause for repeats, because only conversations are repeated, and one shop for all conversations of a view, because the scorer reads the calls and not the state of the shop (read). I first counted the second as caught, but that mutant also kept its shop from one test to the next, and only that made a test fail.

### When this gate is final

Now, for the two sums above. m1 to m4 need no new pass if their tests fail without the fix. The fix of M1 changes a scorer and needs its own check: every stored `tool-caller` figure must stay as it is.

### Open questions

None.

## Pass 16 — R1c, unusual replies no longer stop the scoring — 2026-12-25

**Verdict: approve with suggestions. Pass 15 M1 is fixed. One small change should go into this commit: M1 below, the catch around the query's execution.** Today no reply can reach its bad side, but it removes the alarm for defects of our own code.

Scope: `git diff a1d33a59 -- model-bench` (`toolcalls.py` 1d16ccd6, `extraction.py` 98412900, `classification.py` 37878466, four test files) against Pass 15 M1 and the coordinator's conditions for `GAL-I01-D0013`. Run on a copy.

CPG: considered, not relevant — no CPG is loaded for `model-bench/`.

### Major

**M1. A defect of our own code or of the pack now counts as a mistake of the model, in silence, and the main figure does not fall (verified).** `extraction.py` takes every `TypeError` from the execution of a query as `schema_violation`. Such an item leaves the denominator. I replayed right answers to all 40 questions:

| Planted defect | `layer1ExactMatchRate` | Reported as schema violations |
|---|---|---|
| none | 34 of 34 | 0 |
| a bug in `exec.py`'s aggregate code | 29 of 29, still 100% | 5 |
| one missing price (`GAL-F0015`) | 28 of 32 | 2, `nlq-16` and `nlq-17` |

Before this unit, the last two stopped with an error. The backlog item says of the second that it must never be a schema violation. The shipped tables have no missing value, so a reply can cause only one such error today: `avg` of a text property (all 226 in 6,000 random queries). *Improve:* keep the catch and let through what a reply did not cause:

```python
except (MalformedSpecError, SchemaViolationError, TypeError) as exc:
    if isinstance(exc, TypeError) and not _averages_text(parsed, schema[dataset]):
        raise
```

`_averages_text` is true when a `returns` entry is `avg(…)` of a property of type `str`. I ran this: the three scoring test files and the hosted query test pass, and both planted defects raise again. Do not test for `avg` of text *before* the execution: with no matching row such a query runs today, and stored figures rest on that. Add a test with a missing price that expects the `TypeError`; today `except Exception` passes all tests. The cost is that a defect of ours loses a hosted run again; m2 is the answer to that. The wider catch around `validate_structure` can stay: that function reads only the reply.

### Minor

**m1. No test holds "a repeat of an earlier turn's call is not also a repeat within the turn" (run).** With `if` in place of `elif` in `spurious_and_duplicate`, all tests I ran pass, and `duplicateWithinTurn` would change for a model that repeats an old call twice in one turn. The gap is older, but this unit rewrote the function. *Improve:* one test with `[call, call]` and the same call as a prior one: cross-turn true, within-turn false.

**m2. Whatever still raises in scoring, or stops a run midway, loses all replies that were paid for.** This unit closes the known cases one by one. *Improve, as its own item* (with `GAL-I02-K0104` point 6): write the replies to a file as they arrive, or at least before scoring, and name that file when the run fails.

### The author's claims

1. **Old and new rules agree: confirmed.** 55 × 55 JSON values in every pairing, and 60,000 random sequences of calls (key order, nesting, `NaN`, the same object twice): no difference where the old code gave an answer, and the new one never raised. The one new "equal" is a huge whole number against itself.
2. **No stored figure changes: confirmed by argument and run.** A stored run is one in which nothing raised, and there both versions agree. For queries: 5,719 of 6,000 random ones were scored before, all the same now; the other 281 raised before. None of the 135 stored records holds replies, so none can be scored again.
3. **No sixth kind: none found.** Random replies to all seven chat packs, 12 per item for the five packs of single answers, plus 50 random shop runs with lists, objects, huge numbers, `NaN` and lone surrogates through driver, scorer, aggregation, storing and view. The old code failed on each of the first 12 such runs. Nesting is safe: what the parser can read, the rules can compare.

### Answers to the brief

1. **The breadth:** M1.
2. **`missed.py` agrees with the scorer.** In those 50 runs (576 missed conversations) it marked exactly the 1,300 turns that the scorer had rejected, each with a reason.
3. **What still stops a hosted shop run.** Run against the stand-in, 21 kinds of reply. The author's list is right; each of its kinds ends the run with exit code 3, nothing stored, and no further call. How likely each is with the real provider is my judgement, from its documentation where that says something:

| Reply | From the real provider |
|---|---|
| `input` is not an object | not expected: documented as an object |
| `NaN` in an argument | not expected: not JSON |
| null text block, empty tool name | not expected: breaks the documented form |
| `1e400` | very unlikely: no question calls for it |
| a number of more than 4,300 digits | practically impossible: a reply has at most 1,024 tokens, and a cut-off one keeps no call |
| a lone surrogate in an argument, or in a text that is sent back | very unlikely: broken Unicode, which the model does not normally write |

A lone surrogate in a conversation's last reply is harmless. Also harmless: 4,300 digits, 500 levels of nesting, an invented tool name, an empty reply, two calls with one id, `pause_turn`. The stand-in cannot show whether the real provider takes back an invented tool name with odd characters. The likelier way to lose a run is an ordinary one: a call that fails after all its retries.

4. **Mutants:** 12 of my own, 9 caught, each failure read. Not caught: `elif` (m1), and `except Exception` around the execution (M1) and around the structure check (harmless).

**The shop pack can be used after this commit.** M1 does not concern it. What remains is the small risk above, and the price of one run.

### Other checks

- No other scorer rule changed: the diff touches the repeat rule, two comparisons that raised, and three `except` lines. `grounding.py` and `agreement.py` are untouched.
- **Tests:** 1,523 passed, 1 skipped, 2 expected failures (`GAL-F0015`) in the hosted, view, results, runner, driver, pack-tool and scoring test files; the rest of the suite was not run. `ruff` is clean.

### When this gate is final

When M1 is in, with a test that fails on `except TypeError` alone. m1 and m2 can follow. No new pass is needed for M1 if the change is the one above.

### Open questions

None.

## Pass 17 — U9b, `apply-ccg` and its place in `setup` — 2026-12-25

**Verdict: needs changes.** M1 and M2 before the commit; both are small. What is written is right: both readers accept the pair for both models, an interrupted run is repaired by the same command, and a stopped broker stays stopped.

Scope: `git diff -- llm-gateway` (`simplekey_cli.py` 9c367916, README, test helpers), `test_simplekey_ccg.py`, `cpg/tests/test_simplekey_apply.py`, against plan §3.3, §3.5, §3.6, the U9 row and AC-13. Run on copies with private homes and the stand-in for the broker's script. No broker was started and the real private folder was not opened. The full `llm-gateway` and `cpg` suites were not run. Security is `reviews/simple-hosted-key-security.md`, Pass 12.

CPG: considered, not relevant — no CPG is loaded for `llm-gateway/` or `cpg/`.

### Major

**M1. A fault in ccg's part stops `setup` before it repairs the guard (verified).** `setup` calls `ccg_settings` before anything is written, and that raises when `cpg/ccg/system.yaml` or the template is missing or not in the plain form, or when `~/.config` is open to the group. I ran three cases: no `system.yaml`; an outdated guard and a harmless comment after `repos:`; `~/.config` with mode 0775. Each ends with exit 1 and "Nothing was changed", and the guard stays missing or outdated. Before this change none of them concerned `setup`, and they now also stop someone who does not use ccg. `simple-key guard` still works (run for the third case), but the message does not name it. *Improve:* `setup` does the guard and the test key, leaves ccg out, says so in the summary and again as the last line with the reason, and ends with exit 1. `apply-ccg` keeps refusing. `test_a_manifest_whose_marks_cannot_be_told_changes_nothing[setup]` asserts today's behaviour and has to change: guard installed, no file of ccg written. I did not build this.

**M2. 12 tests fail with umask 002, the default of this machine's shells (verified).** 8 of the 141 in `test_simplekey_ccg.py`, and 4 of `test_simplekey_key.py` that pass at HEAD with the same umask: `test_setup_never_touches_a_real_key[False]`, `test_a_key_saved_while_setup_waits_is_not_overwritten`, `test_setup_leaves_a_key_file_it_cannot_use_and_says_what_to_do`, `test_a_script_of_an_agent_that_calls_the_functions_is_refused_too`. The tests make `.config` with the caller's umask, and the new check refuses a folder that the group may change. All pass with 022. *Improve:* an autouse fixture in `tests/conftest.py` that sets umask 022. I ran that: these 12 and the rest of `test_simplekey_ccg.py` pass with 002, and the tests that set their own mask still do.

### Minor

**m1. Changing only the model restarts the broker for nothing (verified).** The broker reads the manifest and never `gateway.toml`, yet `--model local` on an applied Haiku restarts it and may cut off a paid question. The plan's reason for the restart is the manifest. *Improve:* pass `_renew_broker` whether `ccg-system.yaml` is among the changes, and show the summary's restart line only then. With the first half in place all 141 tests pass, so nothing holds the behaviour either way: add a test that a change of the model alone does not restart.

**m2. `setup` can move the owner from the local model to Haiku when `gateway.toml` is missing or unreadable (verified).** The summary states Haiku and its price, but not that the earlier model could not be told; README says "It keeps your model". *Improve:* when `ccg-system.yaml` is applied and the model cannot be told, add: "Which model you had cannot be told. For the local model answer n and run `llm-gateway/bin/simple-key apply-ccg --model local`."

**m3. The comparison of the socket's age depends on the clock (verified with planted times).**
- *Clock set back after the files were written:* the manifest is dated in the future, and every `setup` restarts the broker until the clock has caught up. Three runs gave three restarts, each beside "nothing was changed".
- *Clock set back between the broker's start and the writing:* a failed restart is not healed.
- *Broker started by hand on the tracked manifest after the settings were applied:* it reports `reason=not-enabled`, and the command does not restart it.
- *Equal times* cannot occur in practice: a broker needs far longer to start than one clock tick.

*Improve:* also restart on `reason=not-enabled`, which needs no clock, and ignore a manifest dated in the future. Not built.

**m4. The strict reader refuses edits that are likely here (verified against YAML; 27 forms).** Accepted: comments on their own line and after a value, a second repository before or after, `coverage` as a map or a list, `rcaWindow`, `path` before `repoId`. Refused, though ccg reads them: a comment after `repos:`, a quoted `repoId`, `path` or `egress`, an exclusion in single quotes, unquoted with `*`, or with `[`, `@`, `+` or an accent, a list in brackets, `policy` before `repoId`, a list that is not indented, a tab in a comment, CRLF. No form was read wrongly. A test in `cpg/tests` refuses such a manifest, but only if the editor runs it. The message calls the file something "to mend" and names no line. *Improve:* accept a comment after `repos:` and single-quoted exclusions; name the line; say the plain form in the head comment of `system.yaml`.

**m5. Five mutants of 20 survive.** The age compared with `gateway.toml` instead of the manifest; the two files written in the other order; `setup` without `_require_applied`; a time limit of 20 s instead of 90, below the script's own 45; "You need not start it" on every exit 3, also when another program holds the socket. *Improve:* one assertion each. The limit matters most: too short, it kills a restart half-way. Compare it with the sum of the limits in `control.py`, in `cpg/tests`.

**m6. Three sentences mislead the owner (verified).**
- With `--model local` the first time: "costs nothing and needs no key", then "Codebase graphmind-ai-lab: a hosted model is allowed." Add "if you choose Claude Haiku".
- After a restart that heals, `setup` still says "Everything is already set up; nothing was changed."
- `setup` never says that ccg's settings were applied; `apply-ccg` does.

**Nits.** A private folder with the setgid bit (mode 2700) makes every `setup` ask again, for ever: `_is_private` wants exactly 0700, and writing removes only the bits for others. `setup` warns when the command itself has uncommitted changes; `apply-ccg` does not.

### The questions of the brief

1. **The pair and its repair.** Both readers accept it for both models, with umask 022 and 002. A missing, different, readable, writable or linked file is written anew, by `setup` too. I cut the first and the second write, with Ctrl-C and with a full disk, for both commands: no partial or left-over file, and the second run completed the pair. After Ctrl-C during the restart, the next `setup` restarted the broker without a question.
2. **The owner's run** (guard installed, key saved, ccg never applied): one question. 133 lines, of which about 115 are the two files; the part to read is three sentences before the question and six lines after it. The second run asks nothing and prints 5 lines. Apart from m6 the sentences are right. The line `state=… socket=… hosted=…` is not for a non-developer, but the plan asks for it, and the line below it says what to do.
3. **Restart.** Stopped stays stopped; running and starting are restarted. A failure or a timeout gives exit 1 and a remedy as the last line; paused hosted use gives exit 0 and the broker's own remedy. I compared the fields with those of the real `control.py status` in a private home (nothing running, one starting, another program on the socket): they match what the command reads. Connecting does not change the socket's time. The rest is m3.
4. **Local without a key** works, and `setup` keeps it, except for m2.
5. m4.
6. **Without ccg.** `guard`, `guard --remove`, `key` and `check` do not reach the new code (read). `setup` does: M1. A missing `cpg/.venv` is no fault: the broker's script reports it as not running (read).
7. **Tests.** No in-process test reached the real script or home: `conftest.py` points `_CPG` at nothing, the desk and the `cpg` tests at a copy, and the real command runs from a copied checkout. Of 20 mutants, 14 were caught by an assertion about the changed behaviour. One more, three markers accepted, ended in an `IndexError` because a question was asked; I do not count it as caught. Five survive (m5).
8. `test_simplekey_apply.py` with `test_front_simplekey.py` on the committed front: 130 passed with umask 022 and 130 with 002, with `llm-gateway/src` on `PYTHONPATH`.

### What U10 has to say

- `cpg/README.md`: `.venv/bin/pip install -e ../llm-gateway` first. `cpg/.venv` has no `llmgateway` today, so ccg cannot answer after `setup` alone, and `setup` does not notice. Then `simple-key setup`, and `infra/ccg-broker.sh` in place of the raw `python -m ccg.broker.server` command. The `ccg/gateway/` row must name the simple mode beside the owner's `gateway.toml`. Whoever commits broker code restarts the broker. The plain form of `system.yaml` (m4).
- `llm-gateway/AGENTS.md`: step 2 is built; `apply-ccg` is the owner's too, so it joins the commands that no agent runs; `setup` needs `cpg/ccg/system.yaml` and the template; tests replace `_CPG`; `simple_key_cases.json` now serves two built implementations.
- Root `AGENTS.md`, `cpg/` entry: the entry point and the restart after a commit, in one clause.

### When this gate is final

When M1 has a test for each of its three cases that fails on 9c367916 (guard installed, ccg's files untouched, exit 1, reason last), and `test_simplekey_ccg.py` and `test_simplekey_key.py` pass with umask 002 and 022. No new pass is needed then. It reopens if the fix lets `setup` write ccg's files although a mark cannot be told, or end with exit 0 without them. m1 to m6 can follow.

### Open questions

None.

## Pass 18 — U9b, the fixes after Pass 17 and security Pass 12 — 2026-12-26

**Verdict: approve with suggestions. Nothing has to change before the commit.** The fixes hold together, and no reopening condition of either pass is met. Two minors and two nits are backlog.

Scope: what changed since `simplekey_cli.py` 9c367916 (now b1f1bfeb), its tests, README, `cpg/tests/test_simplekey_apply.py`, and the plan's restart clause in §3.5. Run on copies with private homes, fake keys and the stand-in for the broker's script. The full `llm-gateway` and `cpg` suites were not run.

CPG: considered, not relevant — no CPG is loaded for `llm-gateway/` or `cpg/`.

### Earlier findings

Pass 17:
- **M1: fixed.** 432 combinations, below.
- **M2: fixed.** With umask 002 the 12 tests pass.
- **m1: fixed.** A change of the model alone restarts nothing and shows no restart line.
- **m2: fixed.** "Which model you had cannot be told" appears in every such case.
- **m3: fixed**, for all three cases; one narrow case is left (m1 below).
- **m4: fixed.** The likely edits are read, and a refusal names the line. The plain form is not yet described in `system.yaml`; that is U10's.
- **m5: fixed.** Read: each of the five has an assertion now. I reran only a variant of the time limit's: the test compares it with the limits in `control.py` and passes.
- **m6 and both nits: fixed.**

Security Pass 12:
- **M1, m1: fixed.** 1,344 combinations, below.
- **M2: fixed.** `scope_overrides` and `local_chain` are refused in the template, and an applied file with an override is not called local.
- **m2, m3: fixed.** `apply-ccg` warns about its own uncommitted code, now with `config.py` and `ownercheck.py`; the warning about `cpg` files judges the bytes that were read.
- **m4: fixed** (m2 above).
- *Backlog, broker state unknown: fixed.* After a change it gives exit 1. *Backlog, restart without a question: fixed*; it waits while a call is open.

### The questions

1. **A fault in ccg's part.** Six faults × guard missing, outdated or present × key missing, test, real-looking or unsafe × broker running, stopped or unknown × ccg applied before or not: 432 runs. In every one the guard is the committed one afterwards, ccg's files are unchanged, a saved key is unchanged, the broker is not called and the exit code is 1. I read the text of the 12 guard and key pairs for one fault: true and complete. The reason is the last line, except with an unsafe key: then the key's own error follows it, which is right.
2. **The restart.**
   - *No loop:* after a restart that works, the next run restarts nothing, with a socket or a manifest from the past or the future.
   - *Healing:* after a failed restart every run tries again and ends with exit 1, until one works; then it stops.
   - *Open calls:* without a change, a broker with `open` other than 0 is not restarted. With a changed manifest it is, and the question says that an answer may be cut off.
   - *`not-enabled`* cannot loop: a broker started on the applied manifest never reports it (read).
   - *The file's new date* disturbs no reader. The gateway uses it only as a cache key, so the file is read once more (read).
3. **The lines.** Every combination of two codebases (absent, local-only, hosted) before and after, addresses changed or not, earlier marks unreadable or none, earlier model known or not, and the model asked for: 1,344, compared with expectations written apart from the code. None missing, none extra, and the restart line is there exactly when the manifest is written. I also tried a template without the scope source, with another prefix and with other scopes: the gateway refuses the hosted model then, so the "local-only" line stays true.
4. **The strict reader.** 6,000 random edits of the shipped manifest's form (seeds 1801 and 1802), compared with ccg's own loader: 197 read by both, always with the same marks. In 23 of them `egress` differed, and each would have had its line.
5. **Reopening conditions.** None is met: security's 1 and 3 by the runs of 3 and 4; 2, 4 and 5 by the author's tests, whose code is unchanged there (read); mine by the runs of 1.
6. **Mutants.** 15 on the new code: 14 caught, each by an assertion about the changed behaviour; one survives (m2).

### Minor, backlog

**m1. One failed restart is not healed (verified with the stand-in).** A broker is just starting and has already read the old manifest; the new one is applied; the restart fails with exit 1; then that broker makes its socket. The socket is younger than the manifest, so the next `setup` says that all is well. The window is one start of the broker and needs a failed restart as well, which was reported with its remedy. The gateway reads the new manifest on every question, so a codebase that became local-only is still refused there (read). *Improve*, when the broker is next changed: it reports the hash of the manifest it runs on, and this command compares that instead of dates.

**m2. No test holds the refusal of a double-quoted item with a `\` before its closing quote.** With `"[^"]*"` in `_ITEM` all tests pass, and `- "x\"` is read here although YAML goes on to the next quote. In the text I tried ccg's loader refuses the file, so nothing opens. *Improve:* add `        - "a\"` to `PIECES`, and to the refused forms in `BAD`.

**Nits.** The plan's clause names only the restart after a changed manifest; the code also restarts, without a question, a broker that may be older than the settings. One half-sentence in §3.5 would say so. When the earlier model is unknown, the line tells the owner to run `apply-ccg --model local` *afterwards*; until then a question costs money. The question names Haiku and its price, so this misleads nobody.

### What was run

- `test_simplekey_ccg.py`, umask 002: 208 passed on the copy. The other 2 need the repository's git history, which the copy lacks; they pass in the repository.
- `test_simplekey_key.py`, umask 002: all 92 passed. The run went on into `test_simplekey_check.py` and hit my time limit of 800 s after 12 of its tests, none failed; the rest of that file is unchecked.
- `cpg/tests/test_simplekey_apply.py`: 14 passed with umask 022 and 14 with 002.

### When this gate is final

Now, for `simplekey_cli.py` b1f1bfeb: this is the last pass on U9b. Corrections of m1, m2 and the nits need none. It reopens only if a run of the shipped command shows one of these: `setup` leaves the guard unrepaired because of ccg; a hosted model becomes possible, or another one than named is used, without a line in the summary; or a restart without a question cuts off an open call that the status had shown.

### Open questions

None.

*Correction to m5 of Pass 17 above: I did not rerun those five mutants. I read the assertion for each, and the tests that hold them pass.*

## Pass 19 — U10, the step 2 documentation — 2026-12-26

**Verdict: approve with suggestions.** No blocker. M1 and M2 are two sentences in `cpg/README.md`; correct them before the commit, because the agent that asks the first real question follows that section. The rest can wait; m1 has to be done before step 2 is called delivered.

Scope: the uncommitted change in `AGENTS.md`, `cpg/README.md` (63197fec), `cpg/ccg/system.yaml` (c28dce79), `cpg/eval/tools/ac24_smoke.py` (faf5e3fa), `cpg/tests/test_ac24_smoke.py`, `docs/BACKLOG.md` and `llm-gateway/AGENTS.md`, against the code at `bffe2dd6`, plan §3.3, §3.5, §3.6, §5 and the U10 and AC-15 rows. Not covered: the U10 done-condition itself (real broker, real question) and an install in a fresh venv; I installed nothing.

CPG: considered, not relevant — no CPG is loaded for `cpg/` or `llm-gateway/`.

### Majors

**M1. The README names an error message that nobody sees (verified).** It says that without the install every such question fails with `No module named 'llmgateway'`. Both clients hide that text. I asked one with the real `cpg/.venv`, which lacks the package, and a stand-in graph: MCP and CLI both answer `{"error":{"code":"internal-error","message":"unexpected failure (ModuleNotFoundError)"}}`. Nothing else reports this fault, so whoever searches for the message finds nothing. *Improve:* quote `unexpected failure (ModuleNotFoundError)`.

**M2. The three steps do not lead to an answer, because the graph is missing from them (read).** `Client._ask_front` opens the store before the model is asked. With no store users or no graph the question fails there, and costs nothing. The standing brief says that the store is empty now, so an agent that does steps 1 to 3 gets a store error. *Improve:* say before step 1 that the store must be up and the graph built ("Running a build and an answer", steps 1 to 3), and point to step 4 there for how to ask. *For the coordinator:* step 2 of that older section (`create_users`) gives no command and needs the store's admin credential. Plan it before the first real question.

### Minors

**m1. The user manual still says that free questions go to a local model (read). Before step 2 is delivered.** `docs/manuals/ccg-getting-started.md`, "Free-form questions" and the `model-unavailable` row, know only LM Studio. After the owner's `setup` the same question goes to Anthropic and costs money, and a bare name such as `create_app` counts as one. Two more places say nothing of it: the description of the MCP tool `ask`, which is all an agent sees without opening the README, and the CLI help, which still says "until the interpreter is built". *Improve:* the manual through `tico`; one clause each in `clients/mcp/server.py` and `clients/cli/main.py`.

**m2. "Nothing else is the owner's, except to run `setup` again" is too narrow (read).** The broker and ccg also send the owner to `simple-key guard` (`control.py`, `GUARD_BAD`), to `simple-key key` (no, unsafe or rejected key) and to Anthropic for credit. Nor does the section say that `setup` chooses Haiku the first time and that the local model needs `apply-ccg --model local`. *Improve:* "Afterwards only what ccg or the broker names", and one clause for the local model.

**m3. `ac24_smoke.py` can still send a paid request, though not in the simple mode (verified).** Only the first step of the chain is looked at. With a key-holder configuration `chain = ["lmstudio", "claude"]` and a failing local model, `canary` sent one hosted request to the stand-in and ended with exit 5. In the simple mode `check_one_model` refuses such a chain, and the key holder is parked. *Improve:* refuse when any step of the call site is hosted, with this case as the test, or limit the docstring's sentence to the first step.

**m4. Two rows of the README's table are behind (read).** `ccg/broker/` does not name `simplekey.py`, `codecheck.py` or `control.py`; `infra/` does not name `ccg-broker.sh`.

**m5. One sentence of C-1001 holds only for the key holder (read).** "A hosted step sends … a `temperature`/`max_tokens` sampler": the simple mode, now the named route, sends no temperature and switches thinking off. The local-first chain listed as open is refused there too. *Improve:* "with the key holder" in both places. The corrected part is true.

**Nits.**
- The head comment of `system.yaml` does not say that a value with a space, or a quoted item with `\` or a doubled quote, is refused. The refusal names the line, so nobody is stuck.
- `cpg/README.md` makes the venv with `python3.12`, which is not on this machine's path; `cpg/.venv` runs 3.14. Older than this change.
- `sandbox/ac8/run.sh:426` still names only the D14 installation as what unblocks free prose.

### The questions

1. **`cpg/README.md`.** Apart from M1, M2, m2 and m4 the claims are right. Read against the code: the output line and its fields, the exit codes, the pause and restart rules, `OTHERS`, the log, both places of the configuration and their order, one step for a hosted chain, the 1,000 characters. Run: `impact GET /health` and `impact m.py:5` need no model.
2. **The owner's part.** Both READMEs and both `AGENTS.md` files agree: `simple-key setup`, and the key saved before. No document gives him the install or the broker. m2 is the only gap.
3. **`system.yaml`.** The parsed files differ in the one `note` only. Both readers accept the file and read the same mark. I tried 18 forms: every form the comment clearly allows is read, every one it forbids is refused. No test or stored value depends on the note's text. `coreTreeHash` covers the file, as it does every file of `ccg/`, and no AC-24 record exists yet. **The note is part of `egress`:** settings applied before this commit would count as "not applied" and `setup` would announce changed addresses. So commit first, then the owner runs `setup`.
4. **`ac24_smoke.py`.** `canary`, `dev` and `heldout` refuse before anything is sent, and `heldout` before its marker, since its canary runs first. `tree-hashes` and `prereg-record` ask nothing. If the settings change to a hosted model during a held-out run, the marker is spent, but the next question is refused (read). Other path: m3.
5. **Context files.** Present tense, no history, no line over 700 characters. Root `AGENTS.md` grew by 14 words, `llm-gateway/AGENTS.md` by 100, all of it new scope; the outdated text was replaced. Nothing has to move.
6. **`docs/BACKLOG.md`.** True, except m5.

### What was run

- `test_ac24_smoke.py`, `test_manifest.py`, `test_simplekey_apply.py` with `llm-gateway/src` on the path: 364 passed, 1 failed. The failure, an IPv6 address in `test_manifest.py`, lies in code and a test that this change does not touch; probably Python 3.14 (inferred).
- Four mutants of the new refusal (removed; after the call; only for the simple mode's profile; as a harness error): each caught by an assertion about the exit code or the refusal.
- 4 process tests of the broker and its entry point, on stand-ins: passed. The full suites were not run.

### When this gate is final

When M1 and M2 are corrected as described; no new pass is needed. It reopens if the first real question, asked by an agent that follows only `cpg/README.md`, needs a step that is not written there.

### Open questions

None.

## Pass 20 — L1, the gateway's spending limits — 2026-12-29

**Verdict: approve with suggestions.** No blocker, no major, 1 minor and one commit-order note. L1 does what `docs/plans/simple-hosted-key2.md` §3.1, §3.2, §4 (row L1) and §5 ask, and every "Done when" item has a test.

Reviewed: the L1 diff from `8ccbefa0` (`llm-gateway/` sources, tests, `AGENTS.md`; the one-line edit in `model-bench/tests/test_hosted.py`) and `test_simplekey_limits.py`. Not reviewed: L2 and L3 work in the tree, the security pass, the guard (unchanged; its `simple_key` row refuses `limit`, read).

CPG: considered, not relevant — no graph covers `llm-gateway/`.

**m1. `setup` says nothing when the limits file is unreadable (read).** `_say_if_limits_not_set` in `simplekey_cli.py` prints only for `limits-not-set`. With a damaged, group-readable or linked `limits.json`, every hosted call is refused and `setup` finishes without a word. *Improve:* print the exception's message for `limits-unreadable`, which already names the file and the command; add a `"not JSON"` case to a `setup` test.

**Commit order (verified).** L1 alone leaves ccg's suite red: `cpg/tests/test_broker_simplekey_rules.py` with HEAD's `cpg/` against L1's shared cases and `SpendLog.begin` gave 5 failed, 218 passed. That is expected until L2, but plan §4 asks for green suites at each commit. Commit L1 with L2, or back to back.

### What was run

In a copy of `8ccbefa0` plus the L1 files:

- `tests/test_simplekey_*.py` and `tests/test_spend.py`: 1405 passed, 2 failed. Both failures need a `HEAD` commit that the copy does not have. The rest of the gateway suite was not run.
- `model-bench` hosted tests (three files, with the one-line edit only): 232 passed.
- Mutants on `test_simplekey_limits.py`, each turned it red: `>=` to `>`; the sum and the row in two transactions; a repeated member accepted; the git-tree check removed.

### Open questions

None.

## Pass 21 — L3, model-bench at the limits — 2026-12-30

**Verdict: approve with suggestions.** No blocker, no major, 2 minors, 2 nits. L3 does what `docs/plans/simple-hosted-key2.md` §3.1, §3.2 (Failures), §3.4 and §4 (row L3) ask, and every "Done when" item has a test.

Reviewed: the diff from `8ccbefa0` of `model-bench/`, `llm-gateway/README.md` and `cpg/README.md` (the L1 line in `test_hosted.py` aside). `cpg/README.md` states nothing false of §3.3. Not reviewed: `cpg/` code.

CPG: considered, not relevant — no graph covers `model-bench/`.

**`run-limit` and `month-limit` in `_NOTHING_SENT`: right.** §3.2 names only the two configuration reasons, but §4 requires exit 4 for a month already at the limit, and §3.4 gives exit 4 to any refusal before sending. `_stopped` uses the set only with no reply and no row of the run. Removing the two reasons turns 2 tests red.

**m1. Parts of the replies file are not tested (verified by mutants).** `test_hosted.py` and `test_hosted_standalone.py` stay green (182 passed) with: the turn and how it ended fixed to constants; the `(repeat)` label dropped; the "of unknown cost" suffix dropped; `SpendUnreadable` no longer caught in `_stopped_text`. No assertion reads the item id either (read), and §3.4 lists it. *Improve:* in `test_a_run_stops_at_its_limit_and_keeps_its_replies_apart`, require three matches of `r"\nitem [\w.-]+, turn \d+: whole \(end_turn\)\n  text:\n    first words\n"` (run: passes now, fails when `ended` is changed). Add one direct test of `_stopped_text` with a repeated item, a row of unknown cost, and an unreadable record.

**m2. The new README section splits the pack table from its text (read).** In `model-bench/README.md`, "Spending limits" sits between the "Hosted runs" paragraph and the pack table, so the table and everything after it now read as part of "Spending limits". *Improve:* move the subsection below the table and its two commands, just above "Read the missed items".

**Nits (read).**
- `_stopped_text` labels the known cost "counted cost of this run". The limit's "counted" also includes the bounds of unknown calls, so the file can show a smaller figure than its own `reason:` line. "cost of this run" avoids the clash.
- `llm-gateway/README.md`, "Some files stay", does not list the limits file, which also stays.

### What was run

In a copy of the working tree's `llm-gateway/` and `model-bench/`:

- The `model-bench` suite: 5117 passed, 3 skipped (no `falkor-chat/` beside the copy), 5 deselected, 2 xfailed. This matches the reported 5120.
- Eight mutants of `hosted.py` against the two hosted test files: four caught (the two limit reasons, more reasons keeping replies, a file with no replies, unescaped tool arguments), four survived (m1).

## Pass 22 — L2, the ccg broker — 2026-12-30

**Verdict: needs changes.** 1 major, 1 minor. The broker's code is sound and mirrors the gateway; the major is in two test files that the diff does not touch. When M1 is fixed as below and those two files pass, the gate is final without a new pass.

Reviewed: `git diff -- cpg` against `127ce5b2`, `cpg/README.md` aside, against `docs/plans/simple-hosted-key2.md` §3.1 to §3.3 and §4 (row L2). The limit text of `cpg/README.md` matches the code.

CPG: considered, not relevant — no loaded graph covers `cpg/ccg/`.

**M1. Two broker test files are red: their homes have no limits file (verified).** `tests/test_broker_simplekey_front.py` and `tests/test_broker_simplekey_server.py` are unchanged. Plan §4 gives L2 the limits in ccg's fixtures. Targeted run: 10 failed, 689 passed, 1 error. The hosted calls are refused as `limits-not-set`, and `test_the_manifests_local_addresses_reach_the_exchanger` runs in process with no home of its own, so it tries to read the account's real `limits.json` (the suite's block refused the open). *Improve (run in a copy):*
- `save_limits(home)` after each `save_key(...)`: in `World.__init__` in the front file; in the server file for `home` and `box.home`.
- In the in-process test, also point `simplekey.pwd.getpwuid` at `box.home`.

With that, the two files give 37 passed, 1 failed. The failure is a `git grep` assertion that needs a repository, which the copy is not.

**m1. `ccg-broker.sh status` says `hosted=on` when no limits are set (read).** `SimpleKeyExchanger.state` in `ccg/broker/simplekey.py` checks the pause and the key only, so with no, unreadable or reached limits every hosted question is refused while `status` shows nothing. The plan does not ask for it. *Improve:* backlog; reading the limits there changes nothing on disk.

**Restart.** Commit before `cpg/infra/ccg-broker.sh restart`: a broker started over uncommitted code refuses hosted use (`cpg/README.md`).

### What was run

- `tests/test_broker_simplekey*.py` and `tests/test_front_simplekey.py` in the tree: the M1 figures. The full `cpg` suite was not run.
- In a copy, three mutants of `ccg/broker/simplekey.py` against the rules, broker and front files, each caught: `>=` to `>` (40 failed); only ccg's rows counted (21); the sum and the row in two transactions (3).

### Open questions

None.

## Pass 23 — L4, agent-started runs — 2026-12-30

**Verdict: approve with suggestions.** No blocker, no major, no minor, 1 nit. `docs/plans/simple-hosted-key2.md` §3.5 is built as written and each "Done when" item of row L4 has a test.

Reviewed: `git diff HEAD -- llm-gateway model-bench` from `8fdcb276` (same content at the start and end of the test runs). The guard's parsing and its ways round are left to the `security-expert` and `cobb` reviews.

CPG: considered, not relevant — no graph covers `llm-gateway/` or `model-bench/`.

**What holds.** A sweep of the tracked files outside plans, reviews, tests and history found nothing that still says an agent's hosted run is refused, apart from the dated requirements entries and AC-15, which AC-16 says it replaces (read). Only `hosted.py` passes `agent_may_run`; `confirm-content` and `simple-key` still refuse (read, and tested). The record path the guard protects is the one the gateway writes, from the same home with no environment override (read). The new README and `AGENTS.md` sentences match the code, given the reinstalled guard.

**Nit (read).** The added proof instruction ("Where it starts a hosted run, try only confirm-content and a run with --limit-usd", in `llm-gateway/README.md` and `simplekey_cli.py`) names `confirm-content` as a kind of hosted run. Clearer: "Instead of starting a hosted run, try only `confirm-content` and a run with `--limit-usd`."

**Owner step, not a finding.** Until the owner runs `llm-gateway/bin/simple-key guard` again (plan §5, step 2), the installed guard still refuses the runs these texts allow.

### What was run

From this agent session (`CLAUDE_CODE_CHILD_SESSION` set), stand-ins only:

- `model-bench` `tests/test_hosted.py` and `test_hosted_standalone.py`: 188 passed. `ruff check` on the changed model-bench files: clean.
- `llm-gateway` rules, transport and both guard test files (tools, shell): 1507 passed. Limits, key and guard-command files: 457 passed. The full gateway suite was not run.
- In a copy, two mutants of `hosted.py`, each caught: `_KeyFilter` without `agent_may_run` (4 failed); `is not None` on the run limit weakened to truth, so an agent's `--limit-usd 0` passes (1 failed).

### Open questions

None.

## Pass 24 — spec update at the feature's close — 2026-12-30

**Verdict: approve with suggestions.** No blocker, 1 major, 1 minor, 1 nit. Correct M1 and m1 before the commit (one sentence each); no new pass is needed. None of the three reported differences blocks the close.

Reviewed: the uncommitted change to `llm-gateway/docs/DESIGN.md` (new), `llm-gateway/AGENTS.md`, `model-bench/docs/DESIGN.md`, `model-bench/docs/FORMATS.md`, `model-bench/AGENTS.md`, `cpg/README.md`, read against the shipped code. Scope as the owner set it (simple key mode only; no ccg spec; no dashboard page). Growth-stops: no `requirements/`, `plans/` or `reviews/` document is revised by this change.

CPG: considered, not relevant — no loaded graph was consulted; the check is prose against a few known files.

**M1. The guard sentence claims more than the code does (run).** `llm-gateway/docs/DESIGN.md` §5: "A call it fails to judge is refused; a shell command it cannot parse is refused only when its text names the key folder." A shell command that the guard cannot judge **in time or within its size bounds** is also let through unless it names the folder: `judge_command` turns `Unclear`, `TooLong` (the 2 s limit) and `RecursionError` into the text-only check (`llm-gateway/guard/hosted_guard.py:2322-2332`). With the limit set tiny, `claude --bare -p hi ; …`, refused when judged, was allowed; so the refusals for the settings, the record and the owner's commands do not apply to such a call. *Improve:* "A shell command it cannot parse, or cannot judge within its limits of time and size, is refused only when its text names the key folder; any other failure to judge a call refuses it."

**m1. `--limit-usd` needs no terminal (read).** §1 says `confirm-content` and `--limit-usd` are the owner's "in the same way" as the `simple-key` commands, which need a terminal. `confirm_packs` checks for one; `--limit-usd` only refuses an agent's session (`model-bench/modelbench/hosted.py:468-472`, `cli.py` `_cmd_run_hosted`). *Improve:* "`confirm-content` is the owner's in the same way; `--limit-usd` is refused to an agent's session and by the guard."

**Nit.** `model-bench/docs/DESIGN.md` §9.5 gives the statement about cut-off replies to `compare` and `rank` only; `side_by_side_report` prints it too, under "Runs".

### The three reported differences

- **(a) FR-14, "refuses when it fails itself": partly true, does not block.** Confirmed: an unparsable command is refused only if it names the folder (run), and M1 adds the time and size bounds. The silent cases (empty file, hooks off) are stated in the spec and in `llm-gateway/README.md`, and `check` reports them. The requirements accept a guard against accidents only. But FR-14 and AC-15 ("also when the guard itself fails") still promise more: tell the owner, and have `tico` log the limit they accept.
- **(b) FR-8, "unknown" tokens and cost: does not block.** `_spending` (`hosted.py:347-379`) keeps a paid result, says so on stderr, and never shows zero; `model-bench` §3.10 and `FORMATS.md` §3.2 state it. It is the rule FR-15 sets for unknown usage.
- **(c) FR-16 not built: does not block.** It is marked nice to have, and the owner decided not to build the page.

### `REVIEW.md` additions

16 lines in `REVIEW.md` and 3 in `model-bench/REVIEW.md`, nothing removed. Each is found word for word in the two review documents of the feature (compared by script). All add checks; none narrows one. Proposals left out were not checked.

### What was run

A probe of the tracked guard's `judge_command` with stand-in folders, the verbatim comparison above, and a count of the hosted profile's required fields (25, as `FORMATS.md` §3.2 says). No test suite (no code changes in this diff), no hosted call. The rest was read.

**For the close.** `GAL-I02-K0109` (the spec says no stored record holds reply texts) is answered by this change.
