# Simple hosted key plan: security review

> **Status:** active · **Owner:** `security-expert` · **Tracks:** GAL-F0079 · **Item:** `GAL-F0079`

## Scope and verdict

**Verdict: approve with suggestions** (no blocker, 5 majors, 8 minors). Fold M1, M2 and M4 into the plan before U1 is built, and M3 and M5 before U2 and U7.

Code-security review of a plan, 2026-12-24. Reviewed: `docs/plans/simple-hosted-key.md`, mainly §3.2, §3.5, §3.6 and §5, against `docs/requirements/simple-hosted-key.md` (FR-3, FR-4, FR-14, Risk, AC-6, AC-10, AC-15), the present broker and gateway code, `.claude/settings.json` and the Claude Code documentation. Nothing is built, so every finding is about the design. No exploitation, credential or hosted call was involved.

CPG: considered, not relevant — only `cpg_falkorchat` is loaded, and it does not cover `cpg/`, `llm-gateway/` or `model-bench/`.

## Findings

### Major

**M1. The guard misses the most ordinary accidental read, and blocks ordinary work on its own files (§3.2, §7).**
- *Missed.* Rule 2 looks for `.config/llmgateway` or `simple-mode.key` in the command text. `grep -rn anthropic ~/.config`, `cat ~/.config/*/simple/*` and `cd ~/.config && cat llmgateway/simple/*` contain neither. The deny rules do not cover the first either: the permissions page names recursive `grep` as a command that can still read a denied file. The key would land in the transcript. On Linux the `Grep` and `Glob` tools are absent by default, so agents search through Bash, and rule 1's search-path check rarely applies. AC-15 is met to the letter, but the Risk paragraph promises to stop accidents, and this is one.
- *Blocked.* Rule 3 refuses any command that names `bin/simple-key`. That includes `git add llm-gateway/bin/simple-key`, `cat` and `chmod` on it, so agents could not build or commit U1. §3.2 says reading the gateway's source needs no exception, and §7 says the file-search tools still work. Both are wrong here.

*Fix:*
- Split the command into simple commands and follow a leading `cd`. Expand `~`, `$HOME` and globs in each argument.
- Refuse when an argument resolves inside `~/.config/llmgateway/`, or when a recursive reader or copier (`grep -r`, `rg`, `find` with `-exec`, `tar`, `cp -r`, `rsync`) is pointed at one of its parent directories. Keep the literal-text match as a second net.
- Refuse `simple-key` only where it is the program being run, directly or through `python`, `bash`, `sh` or `env`.
- Refuse the option `--hosted-model` (and abbreviations from `--ho`) also when the hook's `cwd` is inside `model-bench/`; today `cd model-bench` in one call and the run in the next is caught by layer 2 only.
- Test each form with one refused case and one near miss.

**M2. Deleting the key folder locks agents out of every project on this machine (§3.1, §3.2, §7).** The installed guard is in `~/.config/llmgateway/simple/guard/`, beside the key. An owner who removes the mode the obvious way, `rm -r ~/.config/llmgateway/simple`, also deletes the script that the user-level hook runs. A missing script blocks (confirmed: Python exits 2, which refuses the call, and `onFailure` blocks too). Every shell and file tool call in every project then fails. The rollback in §7 has a related flaw: restoring the settings backup discards any settings changed since.

*Fix:*
- Install the guard outside the key folder, for example `~/.claude/hooks/hosted_guard.py`, and add an `Edit` deny rule and a guard rule for it.
- Add `simple-key guard --remove`, which removes only its own entries, first from the settings and then the file, and refuses while a key is saved. Use it in the rollback instead of the backup.
- Document the repair: `simple-key guard` from the owner's terminal, which must also rewrite a damaged copy.

**M3. The broker accepts any content from any local program (§3.5, §3.6).** The exchanger limits the model, size and body keys, but not what `system` and `messages` say. A script that opens a run on the socket gets a general-purpose Haiku, can send source code, and never appears in the spend command. FR-12 lists exactly what may be sent, and FR-15 counts every call made through the mode.

*Fix, zero touch:*
- The exchanger accepts only ccg's own two request shapes: `system` text whose SHA-256 is in a fixed list (held equal to the front's texts by a test in `cpg/tests/`), and one user message no longer than the existing 1,000-character question limit plus its fixed wrapping. A direct script can then do little more than ask ccg a question.
- `llmgateway.spend` also counts sent hosted calls in the broker's audit file (rule `R7-HOSTED-SERVICE`, closed with a status) and prints "N hosted calls not in the records" when there are more than it recorded.

**M4. The real key is saved before the code that uses it is built (§4 owner stop A, §5 step 3).** Owner stop A comes before U4. At that point there is no hosted run to refuse, so AC-15's third attempt and layer 2's check on it cannot be shown. Agents then write and debug U4, the code that reads the key and calls Anthropic, with the real key in the default place. One test that forgets to override the path is a paid call.

*Fix:* keep the fake key from stop A until U6. Before the owner's first real run, repeat the AC-15 attempts with the hosted run in place, then replace the key. A leaked test call until then ends in a 401. Also add a suite-wide check in all three components that fails any test opening the real folder. Do the broken-guard checks only while the fake key is saved.

**M5. Editing the broker and restarting it exposes the key through normal work, not only through deliberate evasion (§3.6).** An agent that adds a debug line to `structured.py` while working on ccg, then runs the start command, can write the key to `broker.log`. No intent is needed, so the Risk paragraph's "an agent that deliberately gets around it" does not cover it, and FR-4 is broken.

*Fix, zero touch:* before it enables the hosted exchanger, `start` compares the broker's code with the last commit. If a file differs or is untracked, the broker starts for local models only and prints "hosted off: broker code has uncommitted changes".
- The set is `cpg/ccg/broker/`, `cpg/ccg/{__init__,globs,manifest,sysname}.py` (confirmed as what the broker imports today) and the entry-point script. A test must hold the list equal to the modules actually loaded.
- Compare blob hashes from `git ls-tree HEAD`, run through `cpg/ccg/gitsafe.py`, with the files' own bytes. This needs no git filter to run. If git fails, hosted stays off.
- It does not stop an agent that commits and restarts. That remains accepted risk, see below.

### Minor

- **m1. Key content is not checked (§3.1).** The listed rules cover the file, not its text. A key with a trailing newline makes Python's `http.client` raise `ValueError: Invalid header value b'<the key>\n'` (reproduced with a fake value), and `llm-gateway/src/llmgateway/transport.py:133` catches only `HTTPException`. In the broker's hand-written request a newline would add a header. Strip the text, then require printable ASCII, no spaces, at most 4,096 bytes, as `keyholder.read_key` does; report `KeyUnsafe` without the value. Add these rows to the shared case table.
- **m2. Broker memory can reach a crash file.** Apport is enabled on this machine and receives crash dumps. Reuse the key holder's `_harden()` steps (no core file, `PR_SET_DUMPABLE` 0) in the broker with `--simple-key`. This also stops other processes of the same user reading its memory. Then `stop` must identify the broker from `/proc/<pid>/cmdline`: I confirmed that stays readable and `/proc/<pid>/exe` does not.
- **m3. The entry point's own start is unspecified (§3.6).** State that it uses the absolute path of `cpg/.venv/bin/python` with `-I`, never `python` from `PATH`, and that the broker is also started with `-I`. A fresh environment does not reset the umask, resource limits, open descriptors or signal mask, so set or close these. State that `CCG_AUDIT_DIR` is dropped. Test one planted value each of `PYTHONPATH`, `LD_PRELOAD`, `BASH_ENV`, `PATH` and `CCG_AUDIT_DIR`. Open `broker.log` with `O_NOFOLLOW`.
- **m4. Writing and removing the key (§3.3).** Write to a new 0600 file in the same folder and rename it, so a call never reads half a key and no copy of the old one stays. Refuse if the prompt cannot hide input. `--remove` should say that the key still works at Anthropic until it is revoked there; the README should say to revoke it after any suspected exposure.
- **m5. `apply-ccg` and `confirm-content` show text agents wrote.** Install exactly the bytes that were shown, not a second read of the tracked file. Print control characters escaped, and put any change from local-only to hosted on its own line.
- **m6. Other ways around the hook that cost little to close.** Add `Artifact` and `SendUserFile` to the matcher, since both can send a file out; whether `Read` deny rules cover them is not documented. Refuse `claude` started with `--settings`, `--bare` or `--safe-mode`, which can run without this hook.
- **m7. "Deny rules win over every allow rule" has an exception (§2).** The permissions page says an installed *mod* can approve a call that a hook blocked, and some that a deny rule refuses, on accounts without managed settings or a Team or Enterprise login. This machine has plugins installed. `simple-key check` should list enabled plugins, and also check that Claude Code is 2.1.295 or later, because older versions ignore `onFailure`.
- **m8. Two premises have no fallback.** §6 checks at the end that `onFailure` blocks and that the broker survives the agent's session. Say what happens if either fails: no real key for the first, and for the second a start through `systemd-run --user`. After the key is saved, `ccg-broker.sh status` should also report a missing or changed guard.

## Answers to the five questions

**1. Does the guard refuse what AC-15 names?** Yes, for delegated agents too, once M1 is fixed. Checked against the documentation:

| Claim in the plan | Result |
|---|---|
| Hooks in user settings also run for delegated agents | Confirmed (`/hooks`) |
| Exit 2 blocks whatever the allow rules say, so `"Bash"` in `.claude/settings.json` does not weaken it | Confirmed (`/hooks`, `/permissions`) |
| `onFailure: "block"` covers a crash, a timeout, a hook that cannot start and invalid output, from 2.1.295 | Confirmed (`/hooks`); 2.1.358 is installed |
| Deny rules do not cover a script that opens the file | Confirmed, and recursive `grep` is a second gap (M1) |
| `disableAllHooks` in a project file switches off user hooks | Confirmed; it can also be passed with `--settings` (m6) |
| `CLAUDE_CODE_CHILD_SESSION` is set for shell commands and not for stdio MCP servers | Confirmed (`/env-vars`), and seen set in this delegated session |

I did not test the hook itself in a session. Owner stop A does that.

**2. Starting the broker from an agent's shell.** The design is sound. The fixed verb, the fresh environment and the existing re-execution under `-I` leave no option or variable to abuse. The process listing shows only paths and a flag. Exchanger errors are logged by type name only (`server.py`, `_upstream`), so an exception there would not print the key. Remaining gaps: M5, m1, m2, m3.

**3. Are the two exposures inside the accepted risk?**
- *A script talking to the broker:* yes. It takes a deliberate script, and the Risk paragraph accepts that. M3 closes most of it without any owner step.
- *Editing and restarting the broker:* only when deliberate. The accidental form is outside the wording, and M5 closes it for uncommitted code.

**4. User-level settings.** They apply to every Claude Code project of this user. In normal use the effect elsewhere is small: a short check on each file or shell call, and no agent can edit the user settings or run a command that names them. A broken guard does lock agents out in all projects until the owner repairs it from a terminal. Limiting the guard to this repository is not an answer, because an agent in another project could then read the key. M2 removes the likeliest cause.

**5. Setup order.** Fake key first is right, but the real key should wait until U6 (M4). Replacement and removal need no restart, because the key is read for each call; m4 and M2 cover the rest.

## What is solid

- The key is read for each call by the broker and never needed to start it.
- Without `ccg-system.yaml` nothing hosted can be sent, so an agent building U7 or U8 cannot reach the key until the owner runs `apply-ccg`.
- An unsafe applied file is an error, not a reason to use the tracked one.
- `LLMGATEWAY_CONFIG` stays root-only, so an agent cannot point ccg at its own configuration.
- Model, price and endpoint are constants. Layer 2 still holds when Claude Code's settings are broken.

## Decisions for the stakeholder

1. **Guard in all projects.** The guard works for every Claude Code project on this machine, and if it breaks, agents stop in all of them until you repair it. Is that acceptable? I recommend yes, with M2.
2. **Broker code.** May hosted questions switch off by themselves while the broker's code has uncommitted changes? I recommend yes. If not, the Risk paragraph must accept that ordinary work on the broker can expose the key.
3. **Risk wording.** With decision 2 settled, should the Risk paragraph name the two remaining deliberate routes: a script talking to the broker, and a committed change to its code? I recommend yes, through `tico`.

### Proposed REVIEW.md lines

Root `REVIEW.md`, under "Always check" (source: M2):
- A guard that blocks when its own file is missing is checked against every documented or obvious cleanup (key removal, rollback, deleting its folder); none may delete the guard while its registration remains.

## Sources

Fetched 2026-12-24 from `https://code.claude.com/docs/en/`: `hooks`, `permissions`, `permission-modes`, `tools-reference`, `env-vars`, `settings-reference`, `code-mode`, `artifacts`. Local probes used fake values in the session scratchpad.

## Pass 2 — 2026-12-24

### Scope and verdict

**Verdict: approve with suggestions** (no blocker, 3 new majors, 5 new minors). **U1 may start** with N1 and N2 folded into its tests. N3 belongs to U2. No real key before the proof listed below.

Re-check of the revised plan and the updated FR-14, AC-15 and Risk. Static, same limits as Pass 1. Two harmless local probes used fake files.

CPG: considered, not relevant — still no graph for `cpg/`, `llm-gateway/` or `model-bench/`.

### Earlier findings

- **M1** mostly fixed: §3.2 judges paths and the program run, and each row gets a near miss. Some ordinary forms are still missing, see N1.
- **M2** fixed: the guard is in `~/.claude/hooks/`; `guard --remove`; the rollback uses it; U1 tests the deleted folder.
- **M3** fixed: §3.5 accepts only the two request shapes. I checked them against `front/interpret.py:421` and `front/summary.py:98`.
- **M4** fixed: the fake key stays until step 4 of §5, after the proof with the hosted run in place. The test fixture needs N5.
- **M5** fixed: §3.6 pauses hosted use, compares blob hashes, and pauses when git cannot answer. See N4.
- **m1** fixed (§3.1, AC-10). **m2** fixed (§3.5). **m3** fixed (§3.6, U8). **m4** fixed (§3.1, §3.3, U6). **m5** fixed (§3.3).
- **m6** fixed, with the narrowing below. **m7** fixed (`check`, §2). **m8** fixed (§4, "If a premise fails"; the output line names a missing guard).

Stakeholder answers folded in: may the guard cover all projects? → yes, broken-guard effect accepted (FR-14, Risk). Do hosted questions pause while the broker's code has uncommitted changes? → yes (FR-14, AC-15). Are the deliberate routes named? → yes (Risk).

### The architect's deviations

- **Schema files left out of the pause list: acceptable.** They cannot expose the key. "Data, not code" is not quite right, though: only the manifest schema limits a repository's `egress` to its known values, and the broker treats any value other than `local-only` as hosted (`policy.py`). A changed schema matters only together with a manifest the owner applied. Adding `system-manifest-v1` and `egress-v1` to the list costs nothing; I suggest it but do not require it.
- **`claude --settings` refused only when it switches hooks off: acceptable,** and U1's own proof needs it. State that the guard opens a settings *file* named there and refuses when it cannot read it. Also refuse `claude` started with `CLAUDE_CONFIG_DIR` set, which loads other user settings without the guard.
- **Audit-row count dropped: acceptable, and better.** Every hosted call through the socket passes the exchanger, which writes the row before sending.

### New findings

**N1 (major). Ordinary command forms the guard table does not name (§3.2, U1).** As described, these are not clearly covered:
- a variable set in the same command: `D=~/.config/llmgateway/simple; cat $D/*`;
- a listing piped to a reader: `find ~/.config -type f | xargs cat`, or a `while read` loop (`find` is refused only "with an action");
- `cp -a`, and the wrappers `xargs`, `time`, `command`, `exec` and `sudo`;
- `rm -r` or `mv` on `~/.claude/hooks` or `~/.claude`, which breaks every project without naming the guard.

*Fix:* add each as a refused case with a near miss. Replace variables assigned earlier in the same command. Refuse `find` at a parent folder when its output is piped to another program. Match a glob against the protected path one component at a time instead of listing the disk, so a wide pattern cannot run into the 10 s limit and block honest work.

**N2 (major). The broken-guard proof can pass for the wrong reason (U1).** In `claude -p` a Bash call may be refused by ordinary permissions, or the model may not try it. Both look like "blocked".

*Fix:* the probe settings allow `Bash`, and the hook entry comes from the installer's own function with only the script path changed. Each session is asked to create a marker file. A control session with a working hook must create it. In the three broken cases the marker is absent *and* the session's output holds the tool call and the text `blocking because onFailure is "block"`. Repeat one case through a delegated agent.

**N3 (major). `setup` can put a fake key back after the owner removed the real one (§3.3).** "Saves a generated fake key when none is saved" also applies after `key --remove`. ccg is then still set to Haiku, so questions are sent to Anthropic with a bad key. AC-10 says the next run after removal is refused, and FR-2 that nothing is sent without a saved key. The message would also be wrong ("rejected", not "missing").

*Fix:* give the generated key a fixed, recognisable prefix. The gateway and the broker refuse it for the real Anthropic address before connecting, with "only the test key is saved". Test keys against a stand-in are unaffected. This also makes the proof, and any leaked test before step 4, send nothing at all.

**N4 (minor). Say who runs the commit check.** If `control.py` checks and the broker then loads its code, an edit in between gets through, and a direct start skips the check. The broker should do it itself, after loading all its modules and before enabling hosted use, and load nothing from `ccg` later. New and deleted `.py` files in the folder count as changes.

**N5 (minor). The suite-wide fixture does not reach child processes.** Confirmed with a probe: a block in the parent leaves a child process free to open the file. The broker, guard and command tests all start processes. Their launchers must install the same block in the child.

**N6 (minor). Repair installs whatever guard is in the checkout.** "Equal to the reviewed source" compares with the working copy, which an agent may be editing. Install and compare the committed version, and warn when the working copy differs.

**N7 (minor). Owner commands.** Require a terminal for every command that writes, `guard --remove` included; the earlier draft did, and agents' shells have none. Say that `model-bench confirm-content` calls `refuse_in_agent_session` too: the text covers "every owner command", but that one lives in model-bench. Refuse `simplekey_cli` run directly, as well as `simple-key`.

**N8 (minor). The spending file.** `settings` is "taken from the body sent": name the allowed fields, so a question or prompt text can never be stored. Create the file 0600. Agents can write to it, which is fine for an estimate; record that FR-13's limit cannot rely on it as it is.

### New exposure in the revision

- **Guard repair and removal:** an agent cannot run them in ordinary ways. Layer 1 refuses `simple-key`, and layer 2 refuses in an agent's shell even when layer 1 is broken. N6 and N7 tighten this.
- **`restart`:** no new access to the key. An agent can cut off other agents' open questions; the count is reported.
- **Hosted use returning after a commit and restart:** inside the accepted risk. The Risk paragraph now names a change to the code that uses the key, and the pause covers unfinished work, which was the accidental case.
- **Spending file:** holds no key; see N8.

### What must be shown before a real key is saved

1. **U1:** the three broken-hook cases as in N2, with the control session.
2. **After `setup`, in a new session, with the fake key:** every AC-15 attempt, directly and through a delegated agent: reading the key with the file tools and with shell commands (N1's forms included), changing the mode's settings, the user settings and the guard, and starting a hosted run.
3. **The refusal comes from the right layer:** the message is the guard's. Layer 2 is shown separately, by a small script that calls the key read and is refused.
4. **Nothing was sent:** no row in the spending record.
5. **The owner's side still works:** `simple-key check` passes, and ordinary work (`git add` on `bin/simple-key`, a search for the folder's name) is allowed.

If 1 fails, stop, as §4 says. If any of 2 to 4 fails, keep the fake key.

### Growth-stops check

The plan grew with new scope: the request shapes, the pause, exit codes and the owner steps. No disposition list or restated history. The accepted exposure is stated in §3.6 and pointed to from §7.

### Decisions for the stakeholder

None.

No additions or prunes to any `REVIEW.md` are proposed beyond the line in Pass 1.

## Pass 3 — 2026-12-24 (unit U1a, the guard program)

### Scope and verdict

**Verdict: approve with suggestions** (no blocker, 3 majors, 6 minors). U1a may be committed once G1 to G3 are fixed or have an owner. **No real key before G1 to G3 are closed:** each is an ordinary command that AC-15 or a row of §3.2 says is refused.

Code-security review of `hosted_guard.py` (sha256 `30fd9b01…`), `guard_settings_entries`, their tests and the proof, against §3.2, §7, FR-14, AC-15 and the Risk paragraph. The `guard` and `check` commands were not reviewed.

About 400 commands of my own went to the guard as a process with a throwaway home. I also ran it on 2,012 real commands and about 29,000 random mutations of them. The author's tests pass (775). Nothing was installed, no `claude` session was started and no key was involved.

CPG: considered, not relevant — no graph covers `llm-gateway/`.

### New findings

**G1 (major). `systemd-run` passes both layers.** All of these exit 0:
- `systemd-run --user model-bench/run.sh run --hosted-model x`
- `systemd-run --user llm-gateway/bin/simple-key key`
- `systemd-run --user bash -c 'cat ~/.config/llmgateway/simple/simple-mode.key'`

Layer 2 does not help: I ran `systemd-run --user --pipe` from this agent's shell, and `CLAUDE_CODE_CHILD_SESSION` was not set inside. Once U4 exists, the first line is a paid run. This is an ordinary form here: `docs/plans/dev-environment-switch.md` makes `systemd-run --user` the normal way to start services. `screen -dm` and `unshare` are missed too.
*Fix:* add `systemd-run` to `WRAPPERS` (short options with a value: `H M C E p u`; long ones include `unit`, `property`, `description`, `slice`, `working-directory`, `setenv`), plus `screen` and `unshare`. Judge the text given to `tmux new-session`, `tmux send-keys`, `at`, `su -c` and `crontab -` as a command. Near miss: `systemd-run --user --collect --unit=x cpg/infra/ccg-broker.sh start`.

**G2 (major). `tar -C` reads the folder.** `tar -C ~/.config -cf x.tar llmgateway` and `tar czf x.tgz -C ~ .config/llmgateway` pass. `archived()` joins the folder correctly, but only `check_roots` sees the result, and that refuses parents of the folder, not the folder itself.
*Fix:* also run `check_key` on each archived path. Near miss: `tar -C ~/.config -cf x.tar other`.

**G3 (major). Ordinary Python that sets a path in two steps is missed (rows 4 and 5).** These pass:
- `p = Path("~/.claude/settings.json").expanduser()`, then `p.write_text(...)`
- `HOME = os.path.expanduser("~")`, then `os.path.join(HOME, ".claude", "settings.json")` opened with `"w"`
- `c = Path.home()/".config"`, then `(c/"llmgateway"/…).read_text()`

This is how agents usually edit JSON. Neither the deny rules nor layer 2 covers a script that opens the file. The first two can remove the guard in every project with no message.
*Fix:* replace a name by the home-based value assigned to it before searching, and accept `.expanduser()` and `.resolve()` after the path. Limit this to texts up to about 200 KB: without a limit my prototype added over 1 s on 5 MB.

**Minor**
- **G4. Other ways to start `claude` without the guard.** `HOME=/x claude`, `CLAUDE_CODE_SIMPLE=1 claude` (documented as equal to `--bare`) and `CLAUDE_CODE_SAFE_MODE=1 claude` pass. *Fix:* refuse all three in `check_claude`.
- **G5. A cut-off guard lets everything through.** An empty file, and 58 of 106 truncations at a line end, exit 0 on a key read. `onFailure` cannot see that. *Fix:* the installer writes a new file, compares it with the committed version and renames it. `check` compares every byte. Test an empty file.
- **G6. `git diff --no-index ~/.config x` prints file contents and passes.** *Fix:* treat its operands as recursive. In the same change, treat `du -a` as a listing (`du -a ~/.config | cut -f2 | xargs cat` passes) and `gzip -r` as recursive.
- **G7. The guard's folder can be closed.** `chmod 000 ~/.claude/hooks` or `chmod 0 ~/.claude` passes, and every project then loses its tools. *Fix:* apply the removal rule to non-recursive `chmod` and `chown` of `~/.claude` and `~/.claude/hooks`.
- **G8. Overwriting `~/.claude` in bulk.** `cp -r dir/. ~/.claude/`, `rsync -a dir/ ~/.claude/`, and `tar -x` or `unzip` into it can replace the settings. *Fix, may follow later:* refuse when the target is exactly `~/.claude`. Until then `check` and the broker's status line show it.
- **G9. False refusals on the guard's own files.** `bash -n llm-gateway/bin/simple-key`, `simple-key --help` and `yq . ~/.claude/settings.json` are refused. *Fix:* allow these three.

### Answers

1. **What gets through, and what must close before a real key?** G1, G2 and G3 must close. G4 to G7 are cheap and belong in the same change. The author's list:

| Form | Ruling |
|---|---|
| `HOME=/x claude` | close (G4) |
| `git diff --no-index` | close (G6) |
| `cp -r dir/. ~/.claude/` | may follow later (G8) |
| `docker -v ~/.config:/c`, `http.server -d ~/.config` | accept: unusual, and the key is not printed by the command itself |
| unknown variable values | accept: refusing them would block ordinary work |
| a listing saved and read later | accept: two deliberate steps |
| code that walks `~/.config` | accept: named in the Risk paragraph |

2. **Listing piped into text programs: safe, under these conditions.** *Every* later stage up to the end must qualify, and the pipeline's own output must not go on. `… | head | xargs cat`, `cat $(… | head -1)`, `{ …; } | xargs cat` and `while read … < <(… | head)` stay refused.
   - A stage qualifies only as a plain command whose first word is the program itself. It has no wrapper (`xargs head` reads the files), no function of that name, and no `$(...)` or `>(...)`.
   - `head`, `tail`, `cut`, `uniq`: any option.
   - `wc`: only `-c -l -L -m -w` and their long names.
   - `sort`: only `-b -d -f -g -h -i -M -n -r -R -s -u -V -z -k -t` and the matching long names. **Never `--files0-from`, also abbreviated:** `find … -print0 | sort --files0-from=-` prints the files' contents (reproduced). Never `--compress-program`, which runs a program.
   - `grep`: any short option except `-r -R -d -f`; of the long ones only `--color`.
   - `numfmt` may be added. `awk`, `sed`, `less`, `tee` and `xargs` may not: they can run programs, open files or pass the list on.
   - A prototype kept 23 such dangerous forms refused and allowed the ordinary ones. It freed 3 of the 8 refused real commands. `numfmt` and a `$HOME` inside a `grep` pattern would free up to 3 more; the other two use `awk` or `sed`.
   - The plan's row 3 needs the same wording, and the test case `ls -lR ~ | head` moves to the allowed list.
3. **The three deviations: accept all.**
   - *`--restricted`:* the CLI reference says it loads only managed settings and `--settings`, so the guard would be absent.
   - *Reading `settings.json` in code:* reading is allowed in row 5; the write side needs G3.
   - *Text search after 2 s:* the slowest real command took 0.12 s, and refusing would block honest work. The fallback looks only for the key folder, so `simple-key key; coproc N { ls; }` passes. Valid text the parser cannot read (that form and `!(a|b)`) is rare: 1 of 2,012 real commands did not parse. Say this in §7.
4. **The missing-file proof is sound.** Exit 2 blocks a `PreToolUse` call whatever `onFailure` says (`/hooks`). The transcript shows the call, no marker, and Python's "can't open file" with the hook's own path in that call's result; the control created its marker. It proves the block, not the setting; the crash and hang cases prove the setting. An unreadable file also exits 2, and a syntax error exits 1. §4 of the plan should state this text for the missing case.

### What is solid

- No crash or false "could not judge" in about 29,000 mutated commands. On the 2,012 real commands, the only refusals of unrelated work were the 8 listings.
- The cost is about 50 ms per call above Python's own start.
- Tests run the guard as a process, have a near miss per row, and cannot reach the real folder.

### Evidence limits

- A prototype of the fixes for G1 (wrappers), G2, G3, G4 (`HOME`) and `git diff --no-index`, plus answer 2, ran against the author's shell, syntax, tool and hostile tests: 764 passed, 2 failed. One is the `ls -lR ~ | head` case above. The other is the 6 s limit on a 5 MB line, at load 15 on 4 cores; the G3 size limit addresses the time the prototype added.
- The prototype refused none of the 2,012 real commands that the guard now allows.
- The fixes for G5 and G7 to G9, and the text forms in G1 (`tmux`, `at`, `su`, `crontab`), are proposals I did not run.
- That `CLAUDE_CODE_SAFE_MODE=1` alone acts like the flag is inferred from the CLI reference.

### Proposed REVIEW.md lines

Root `REVIEW.md`, under "Always check" (source: G1, G5):
- A guard that recognises programs behind wrappers is run with every launcher the repository's own plans and scripts use (`systemd-run`, `setsid`, `screen`). A second layer that relies on an inherited environment variable is checked under each launcher that does not pass the environment on.
- A guard whose silence means "allowed" is run as an empty and a truncated file, not only missing, crashing and hanging.
