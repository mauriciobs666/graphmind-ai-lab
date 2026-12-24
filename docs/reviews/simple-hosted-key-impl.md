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
