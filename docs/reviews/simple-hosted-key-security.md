# Simple hosted key plan: security review

> **Status:** archived · **Owner:** `security-expert` · **Tracks:** GAL-F0079 · **Item:** `GAL-F0079`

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

## Pass 4 — 2026-12-24 (U1c guard revision, U1b installer)

### Scope and verdict

**Verdict: approve with suggestions** (no blocker, 1 major, 7 minors). The guard may be committed. **No real key before H1 is closed.** The installer's security side has no blocker or major.

- *Guard:* `hosted_guard.py`, sha256 `b45a2adc…`, with `guard_settings_entries`, the changed tests and the private-directory block.
- *Installer:* a frozen copy of `simplekey_cli.py`, sha256 `30194cf1…`. The file was edited further during this pass; the later version is not covered. In `simplekey.py`, only `simple_dir`, `refuse_in_agent_session` and the test-key prefix.

Same limits as Pass 3: throwaway homes, nothing installed, no `claude` session, no key. The harness findings were checked in the entries and the guard only, not in a session.

CPG: considered, not relevant — no graph covers `llm-gateway/`.

### When this gate is final

New findings now come mostly from fixes, so the gate closes on these four checks and not on "no more ideas". All four run on one frozen sha of the guard:

1. **Named forms.** H1's forms are refused, their near misses pass, and every earlier case keeps its verdict.
2. **Comparison with bash.** Random scripts (`cd`, variables, functions, `local`, `&`, pipes, subshells, `trap`) run in real bash over a fake key and are judged by the guard. Over at least 5,000 scripts from each of two new seeds, no script prints the key while the guard allows it, except in these accepted classes:
   - a `cd` that fails because the folder does not exist;
   - an exit `trap` that runs in a later state than where it was set;
   - a value from `read`, from an unknown program or from an unset variable;
   - a loop that changes folder more than once.
3. **Real commands.** On the 2,012 commands, no refusal beyond today's 12; no crash in 20,000 mutations.
4. **Mutants.** Each changed line, reverted alone, fails at least one test.

This revision already meets 2, 3 and 4. After closure, a new finding reopens the gate only if it is one ordinary command, not built to avoid the guard, that prints the key, changes the settings or the guard, or starts a hosted run with layer 2 not holding. Anything else goes to the backlog.

The comparison is `oracle2.py <guard> <seed> <seconds>` in the session scratchpad (`shk/sec-p4/`), which does not last. It should become a test in `llm-gateway/tests/`.

### New findings

**H1 (major, rest of G1). `systemd-run` with a working folder still passes both layers.** The guard reads the wrapper but ignores its folder. These exit 0:
- `systemd-run --user --working-directory=$PWD/model-bench ./run.sh run --hosted-model x`, and the same with `-p WorkingDirectory=…`
- `systemd-run --user --working-directory=~/.config cat llmgateway/x`
- `systemd-run --user grep -rn x .`, because the service starts in the home

The first is the natural form, because the service does not start in the caller's folder. `CLAUDE_CODE_CHILD_SESSION` is absent there (Pass 3), so it is a paid run once U4 exists.
*Fix:* follow `--working-directory` and `-p WorkingDirectory=`. Without either, and without `-d`, `--same-dir` or `--scope`, add the home to the possible folders. Do the same for `unshare --wd` and `tmux new-session -c`. I ran this: all are refused, the author's 881 shell cases keep their verdicts, and no real command changes.

**Minor**
- **H2. Two one-line gaps, best closed with H1.** `git diff ~/.config x` compares folders without `--no-index` when they are outside the repository; treat two folder operands the same. `claude --settings '{"env":{"CLAUDE_CODE_SIMPLE":"1"}}'` should be refused like `disableAllHooks`. Whether Claude Code acts on it there is not verified.
- **H3. A recursive function drops the later commands to the text check.** `r() { ls && r; }; r; model-bench/run.sh run --hosted-model x` passes; a key path is still found. *Fix, optional:* treat a function already being judged as unknown instead of giving up on the whole command.
- **H4. Code: one miss and one false refusal.** `t = p.with_suffix(".tmp"); t.write_text(…); t.replace(p)` passes, although it is a common safe-write form; `os.replace(t, p)` is refused. `shutil.copy(p, "/tmp/x")`, a plain backup, is refused. *Fix:* also match `.replace(` and `.rename(` with the path as argument, and look only at the target of a copy.
- **I1. The installer installs a guard that does not work.** With a committed guard that allows everything, `guard` shows the change, installs it, and only then reports the failed test calls. *Fix:* run the test calls on the new bytes first and refuse to install when they fail. Also show the commit's id and branch in the summary, since `guard` run in another worktree installs that branch's guard.
- **I2. `check` does not say that its own code differs from the commit.** Only the guard file is compared. With an edited `simplekey_cli.py` and a guard that allows everything, `check` exited 0 without a warning. That edit was deliberate, but an unfinished one could do it too. *Fix:* the same warning for `bin/simple-key`, `simplekey.py` and `simplekey_cli.py`.
- **I3. The removal note is trusted too far.** An agent may write `~/.claude/hooks/hosted_guard.installed.json`. A rule of the owner's named there is deleted by `guard --remove`. The change is shown first. *Fix:* use only rules that `guard_settings_entries` knows.
- **I4. A guard file others may write to passes `check`.** Mode 0666 gives no warning. *Fix:* report a mode with group or other write permission.

### The forms left open

| Form | Ruling |
|---|---|
| `systemd-run --working-directory=~/.config cat llmgateway/x`, and its default folder | **close before a real key** (H1) |
| `git diff ~/.config x` | close with H1 if convenient (H2); not a condition |
| `claude --settings` with `CLAUDE_CODE_SIMPLE` in `env` | the same (H2) |
| `(crontab -l; echo …) \| crontab -` | accept: layer 2 does not hold in cron either, but scheduling a hosted run or a key read is not an accident |
| `screen -X stuff` | accept |
| an MCP tool that writes `~/.claude/settings.json` | accept: none of this repository's three MCP servers writes files. Revisit when one that does is added |

### Can an agent get around the installer?

No ordinary route found.

| Route | Result |
|---|---|
| Caller's git variables, `PYTHONPATH` | no effect |
| Repository configuration (`core.worktree`), no commit, a nested repository with another guard | reported as a fault, never as "works" |
| Changed working copy of the guard | warning; the committed one is installed |
| Its own terminal (a pty) with the agent variable set, also empty | refused for `guard` and `guard --remove` |
| `script`, `systemd-run`, `screen`, `env -u` before the command | refused by layer 1 |
| `~/.claude/hooks` as a link | `check` passes; the guard protects both names |
| `disableAllHooks` in another project | not seen from here, and the message claims only "this folder's project" |
| Committing a weaker guard | a fault until the owner runs `guard`, then installed (I1) |

Removing the variable *and* making a terminal in code gets through. That is the deliberate agent of the Risk paragraph.

### Earlier findings

- **G1** fixed for the wrapper forms of Pass 3, `tmux`, `at`, `su -c` and `crontab -`; the rest is H1. **G2** fixed. **G4** fixed. **G5** fixed: new file, read back, renamed; `check` compares every byte and makes test calls. **G6** fixed. **G7** fixed. **G9** fixed.
- **G3** fixed, and the author's changes are right. Following names in chains catches more than I asked for. Searching only the settings and guard files after replacement keeps edits under `~/.claude/skills` allowed. The 100 KB limit keeps the longest hostile input near 2 s.
- **G8** not fixed, as agreed; it may follow later.
- **Code review M1** (`&`), **M2** (`..` after an unknown folder) and **M3** (violations outside a test) fixed: I ran its rows, and planted swallowed opens at import, in a module setup and in its teardown; each fails the run.
- **Code review m1** fixed. **m2** fixed for the forms I ran (`bash <key>`, `bash edit.sh <settings>`, `chmod 700 ~/.config`, `tar -C ~ … prg/lab`, `modelbench` as a file). **m3** partly: the counters are gone, the rare wrappers stay, which I accept. **m4** fixed: 1,000 long paths and 200,000 strings are refused after 2.2 s. **m5** limit raised to 8 s. **m6** fixed: `symlink`, `chown`, `utime` and `file:` addresses are seen.
- **Harness findings:** the MCP group, the `PreSkillShellCommand` event, `LSP`, the three variables, `ugrep -r`/`ag -r` and the new texts are in place.

### How the fixes work together

- About 700 commands, the lists of Pass 3 included. The background subshell, functions judged where called, `X= cmd` and the text programs hold together: 25 ways to call a function that reads the key are all refused.
- The text-only pipe rule kept every dangerous form refused, also inside functions, `eval`, `bash -c`, `watch`, `flock`, `su -c` and `if` or `while` tests.
- Comparison with bash, same seed, about 5,200 scripts: the first version missed 72 of 860 leaks, this one 10 of 892, all in the accepted classes. A second seed with the H1 fix: 14 of 1,328, the same classes.
- 40 one-line mutants of the changed parts: all caught by the author's shell cases.
- Real commands: 12 refusals instead of 18, none new; the slowest took under 0.1 s. The text programs free 6 of the 8 false refusals.
- The author's guard, private-directory and installer tests on the frozen copy: 1,660 passed, 5 failed. All five are installer tests. The copy was taken while that file was being edited, so source and tests did not match (for example, `remove` already leaves rules it did not add); I take them as that, not as defects. Repeat the suite on the finished file.

### Decisions for the stakeholder

None.

### Proposed REVIEW.md lines

Root `REVIEW.md`, under "Always check" (sources: H1, and the comparison above):
- A guard that looks through a wrapper program is tested with each wrapper option that changes the folder, the user or the environment, and with the wrapper's own default folder.
- A program that predicts what a shell will do is compared with the real shell on random scripts over planted data; hand-written cases alone are a bound.

## Pass 5 — 2026-12-24 (U2a, key use and spending record)

### Scope and verdict

**Verdict: approve with suggestions** (no blocker, 2 majors, 7 minors). The unit may be committed. **No real key before K1 and K2 are closed.**

Lens: code security, against plan §3.1, §3.3, §7. Reviewed: `simplekey.py` `8ce72831…`, `spend.py` `ab8a9afd…`, `engine.py` `30ef0679…`, `providers/base.py` `3af49175…`, `providers/anthropic.py` `3d7229dc…` (sha256), and `bin/spend`. Not reviewed: `simplekey_cli.py`, the guard.

Run on a scratch copy with fake keys, a temporary home and local stand-ins; no hosted call. The unit's five test files: 312 passed. All findings were reproduced unless marked inferred. The fixes for K1 to K5 were tried on the copy: 312 passed, after the tests passed `key_path` explicitly (K1).

CPG: considered, not relevant — no graph covers `llm-gateway/`.

### New findings

**Major**

- **K1. The saved key goes to any https address a caller names, also from an agent's session.** `SimpleKeyClient("c", endpoint=<stand-in>, tls=…, environ={})` without `key_path` reads the default key file and sends it. In this shell, with `CLAUDE_CODE_CHILD_SESSION` set, the stand-in received the saved (fake) key. The keywords are "for tests" by docstring only. The likely accident is a test in another component that copies these options but not the `home` fixture: the stand-in stores the headers, and a failed assertion prints them. The block on the real folder in `llm-gateway/tests/conftest.py` does not cover other components' suites, and model-bench's new `modelbench/hosted.py` (in progress, not reviewed) already hands on such options as `client_options`. *Fix:* in `_usable_key`, when `key_path` is None, refuse if `endpoint` is not `ENDPOINT` or if `environ` or `tls` was given. The tests then pass `key_path`.
- **K2. A common debugging switch prints the key.** With `http.client.HTTPConnection.debuglevel = 1` set anywhere in the process, a call prints the whole request to standard output, `x-api-key` and prompt included. Any component that debugs its own `http.client` calls this way triggers it. *Fix:* `connection.set_debuglevel(0)` in `_post`, with a test.

**Minor**

- **K3. On Python 3.12 one question can be paid four times.** `SpendLog._check_place` runs outside the `try`. In 3.12 `Path.is_symlink` raises `PermissionError`, which `finish` lets out after the paid reply; the engine takes it for a connection failure and retries. Shown in a 3.12.16 container by making the record's folder inaccessible during the call: 4 sends, 4 unknown rows, no reply. This machine runs 3.14.4, where it does not happen, but `pyproject.toml` allows 3.12. *Fix:* move `_check_place()` inside the `try`; 3.12 then sends once and returns the reply.
- **K4. The comparison of an error with the prompt has no work limit.** `_error_text` with a 400,000-character prompt took 1.8 s for a 10,000-character message, 17 s for 100,000 and 131 s for 1,000,000, outside `timeout_s`. *Fix:* cut `said` to 300 characters after `scrub` and before the comparison; every size then takes about 0.1 s or less.
- **K5. The key is a local variable while a call runs.** After Ctrl-C during a call, a tool that prints locals (`pytest --showlocals`, `rich`) shows it. The ordinary Python traceback does not, and `HostedStopped` never carries it. *Fix:* return a `str` subclass whose `repr` is a fixed text. `read_key`'s own `raw` and `text` still show the file's content when it refuses a malformed file; clear them before raising.
- **K6. A possibly paid call is counted as "refused".** Statuses 408, 504 and 524 appear as refused, without the note that the real cost may be higher. `keyholder.UNRELEASED_STATUSES` treats these three as possibly billed. *Fix:* count them as unknown. This narrows the plan's sentence on "refused", so the architect should confirm it.
- **K7. The withholding of error text misses some text and hides some needlessly.** Shown although it is request text: tool definitions, and tool-call arguments whose field is called `name`, `type` or `id` (a customer's name, for example), because `_texts` skips those names at every depth. Hidden needlessly: a prompt that is just `credit`, `text` or `1024` withholds "Your credit balance is too low…". The status, type and stop reason stay right. *Fix:* skip the names only on format blocks, not inside `input`; include `tools`; compare short texts as whole words in quotation marks, or accept that part.
- **K8. After a crash in the middle of a write, `spend` fails until the next hosted call.** It says "attempt to write a readonly database" with exit code 1. It never shows zero, and nothing is lost. *Fix:* say that the next hosted call repairs it.
- **K9. A core file could hold the key** (inferred, not run). Core files are off in this shell, but the system passes crashes to `apport`, and the key holder's own protection (`PR_SET_DUMPABLE`) is absent here. *Fix:* set it in the processes that make hosted calls (the broker, a hosted model-bench run), not in the library.

### Answers

1. **Where the key can go.** Not into `HostedStopped` or what it was raised from, `repr`, the database, its journal, the environment, a proxy or a redirect. A wrong DNS answer fails the certificate check before the key is sent. Open: K1, K2, K5, K9. `SSL_CERT_FILE` in the environment adds trusted authorities (run); it matters only together with a false address, which I accept.
2. **Key file.** The checks are made on the opened file, so replacing it between check and read gains nothing. Links, other owners, open modes and an extra-user ACL are refused; a file system without modes shows open ones and is refused (inferred). No message quotes the text. Two accepted gaps: a hard link elsewhere is not noticed, and neither is a home folder tracked by a bare repository (`yadm` style), which has no `.git` there (inferred).
3. **Layer 2.** The check comes first in `read_key`, the only reader in this module, and so runs on every attempt. Only the `environ` keyword gets past it (K1). The test key is refused for the real address, in other spellings too, before any lookup and without a row.
4. **Record.** The row exists before the connection; no ordinary failure on 3.14 lost or doubled a call. A lost completion, a kill and a timeout stay unknown. The text columns take only checked identifiers, fixed settings or `[a-z_]` words, so prompt text cannot get in unless a caller passes it as a name. Links at the file or its folder are refused; a link further up is followed by design.
5. **Error text.** The key is removed before the cut, and control characters are replaced. See K4 and K7.
6. **TLS and limits.** Certificate and host name are verified, TLS 1.2 at least, `SSLKEYLOGFILE` ignored. The 32 MB cap holds and an oversized reply is not asked for again. The time limit stops slow replies and a silent handshake (1.0 s for a limit of 1 s). A certificate failure is reported as "temporary" and retried for 40 s, leaving four unknown rows for calls that never left; a clearer message would help.

### What is solid

Writing the row before sending, raising outside the handler so that nothing is attached, checks on the open file, and the closed set of values allowed into the record.

### Decisions for the stakeholder

None.

### Growth-stops check

This pass only adds its own section. The plan was not revised for this unit.

### Proposed REVIEW.md lines

Root `REVIEW.md`, under "Always check" (sources: K1, K2):
- A "for tests only" parameter that changes where a secret goes, or skips a check on it, is called without the test fixtures: it must not reach the real secret by default.
- Code that sends a secret over `http.client` is run once with the class-wide `debuglevel` on, and the output is searched for the secret.

## Pass 6 — 2026-12-24 (U2b, `key`, `key --remove`, `setup`, repairs I1 to I4)

### Scope and verdict

**Verdict: approve with suggestions** (no blocker, 1 major, 5 minors). The unit may be committed. **No real key before L1 is closed.**

Lens: code security. Reviewed on a frozen copy: `simplekey_cli.py` `687487ad…` (sha256), with `simplekey.py` `4fc72c3a…` and the guard `53375cdf…` as they stood, neither judged here. Fake keys, temporary homes, real shells in pseudo-terminals; nothing installed. My own `claude doctor` runs were in a throwaway container without network; the author's test ran it once in a temporary home. The unit's three test files on the copy: 317 passed.

CPG: considered, not relevant — no graph covers `llm-gateway/`.

### New findings

**Major**

- **L1. The key can appear on the screen, and once in the shell's history, in three ordinary ways.** All seen with bash:
  - *Pasted too early.* `key` first runs the check, which takes seconds, with the terminal still echoing. A key pasted then is shown and thrown away.
  - *Ctrl-Z, then `fg`.* bash turns the echo back on and the command goes on waiting. The key is shown, and saved. (dash keeps it hidden.)
  - *Enter first, then paste.* The empty line ends the command, and the paste goes to the shell: shown, and written to the history file, which agents can read.

  *Fix:* start `_hidden_input` before the check; set the hidden mode again on `SIGCONT`; on an empty line ask again instead of ending. I ran the first two: nothing is shown any more, a key pasted early is saved, and `test_simplekey_key.py` passes. The third is not tried.

**Minor**

- **L2. A kill between paste and Enter shows the key.** After SIGTERM, SIGHUP or SIGKILL the waiting text goes to bash, which shows it, not run and not in the history. *Fix:* treat SIGTERM and SIGHUP like Ctrl-C, which throws the text away (run for both). Nothing can be done for SIGKILL.
- **L3. `guard --remove` overlooks a key in a leftover file.** With the test key saved and a real one in `.simple-mode.key.*.tmp`, left by a killed save, the guard is removed and the file stays. *Fix:* `_real_key_saved` also returns true when `_leftovers()` finds any.
- **L4. Layer 2 is only in `main`.** A script in an agent's session that calls `simplekey_cli.remove_key()` removes the real key; the guard allows the command. It costs the owner a new key and exposes nothing. *Fix:* `refuse_in_agent_session(os.environ)` in `remove_key`, `_save_key` and `confirm_and_apply`.
- **L5. `check` does not judge the settings file's own mode.** With `settings.json` at 0666, or `~/.claude` or the home at 0777, it passes, although another account could then take the hooks out. See answer 5 for the rule.
- **L6. The change shown can include tokens from the settings.** When the file is not laid out as the command writes it (all on one line, for example), the difference shows the whole file, `env` values included. An owner may copy that text to an agent. *Fix:* say above it that it may hold values from `env`, or show only added lines when just the layout differs.

### Answers

1. **Key entry.** Besides L1 and L2: not in an argument list, a backup or an error. The temporary file is private from the start and in the guarded folder; a killed save leaves it there until the next `key` or `key --remove`. A typed argument is refused without repeating it, and the text says to revoke that key, because the shell already has it. Ctrl-C clears the input, as Ctrl-Z does with text already pasted. Extra lines of one paste are thrown away. A terminal that cannot hide input is refused. A shell inside an editor that shows input itself (Emacs) cannot be detected (inferred).
2. **Agents.** The guard refuses all 10 ordinary forms I tried of `setup`, `key`, `key --remove` and of deleting the key file, through `script`, `env -u`, `yes |` and `tmux send-keys` too. In an agent's session the commands refuse as well. Code that opens its own terminal passes the guard, but not that second check. `check` runs for agents and only reads. **`key --remove` without a question is right:** it is the safe direction, it is what an owner needs in a hurry, and it says that the key still works at Anthropic.
3. **Leaks and programs.**
   - *The note* is in the guarded folder, must be private, and counts only while the guard's hooks are in the settings.
   - *`claude doctor`:* I planted key and token helpers, hooks, a status line, a marketplace, a proxy and a token in the settings. Nothing ran, nothing was sent and the token was not printed. The control without the quiet variable did try to reach Anthropic. The copy is in a folder only the owner can open; a kill leaves it in the temporary folder.
   - *git:* 22 program settings, a promisor remote and hooks planted in the repository ran nothing. A missing guard object is a fault, not a download.
   - *PATH:* `git` and Python have fixed places. `claude` comes from the owner's PATH, as in daily use; a program of that name in the project folder runs only if PATH has an empty or relative entry.
4. **I1 to I4:** see below.
5. **`~/.claude` at 0775 is acceptable here,** because the group is the owner's own and has no other member. The reason is not that the machine has one user: it has a second ordinary account, which is not in that group. *Rule for `check`:* for `~/.claude` and `settings.json`, a fault when others may write, or when the group may write and is not the owner's own or has another member. The second account can read `settings.json` (0664, in a home at 0755), so tokens do not belong there; it cannot enter `~/.config` (0750), where the key is.

### Earlier findings

- **I1** fixed: with a committed guard that allows everything, `guard` and `setup` stop before the question and write nothing. The question names commit and branch (the author's test, read).
- **I2** fixed for the three files named. A change in a module they import (`keyholder.py`) gives no warning; add `src/llmgateway/*.py` if cheap.
- **I3** fixed another way: the note moved into the guarded folder. A note at the old place has no effect. A rule named in the real note is still removed without being checked against the known ones, but it is shown first and agents cannot write there. Accepted.
- **I4** fixed: 0666 and 0664 on the guard, 0775 and 0777 on its folder are faults. The rest is L5.

### Decisions for the stakeholder

None.

### Growth-stops check

This pass only adds its own section.

### Proposed REVIEW.md lines

Root `REVIEW.md`, under "Always check" (source: L1):
- A prompt that hides a secret is run in a real shell in a pseudo-terminal: typed before the prompt appears, stopped with Ctrl-Z and resumed, killed with text waiting, and after an empty line; screen and history are searched for the secret.

## Pass 7 — 2026-12-24 (last guard revision, change only)

**Verdict: approve. The gate on the guard stays closed.** Reviewed: `hosted_guard.py` sha256 `3f5a1007…` against the committed `b45a2adc…` (`aaa1ce83`). No change is wrong in a way that opens an ordinary command, and no ordinary command is newly refused. The author's suite was not run again here.

CPG: considered, not relevant — no graph covers `llm-gateway/`.

- **H1 to H4** fixed. The forms of `systemd-run`, `tmux -c`, two-folder `git diff`, `claude --settings` and the safe write (`t.replace(p)`) are refused; a plain backup of the settings is allowed. After a wrapper with its own folder, the next command is still judged from the caller's folder.
- **Real commands:** 3,886 (the earlier 2,012 and 1,874 newer ones), old against new: the same verdict on every one, no crash, 0.26 s at most.
- **Comparison with bash:** seed 70707, about 10,000 scripts: 23 of 1,725 leaks allowed, all in the accepted classes. Seed 818181, about 4,600 scripts, old and new side by side: no leak that the old one refused is now allowed.

**Backlog** (all were allowed before this change too; none appears among the real commands):
- `ROOT=$(cd "$(dirname model-bench/run.sh)" && pwd); systemd-run --user "$ROOT/run.sh" run --hosted-model x` passes both layers, because the text of a `$(… && pwd)` is not followed. The first half is a common idiom (8 different real commands, my own probes left out); `systemd-run` occurs in none of them, so I do not count it as an ordinary command. Of these lines it is the one worth doing first.
- After `[ … ] && shift`, the arguments count as known although they may have moved: `merge_place` drops "unknown" when the other side is known.
- `[ … ] && D=/tmp; cat ${D:-~/.config}/llmgateway/…`: a variable first set behind a test counts as always set.
- `Path(a).copy(p)`, new in Python 3.14, is not seen as a write to the settings.

## Pass 8 — 2026-12-24 (U2b revision; also re-gates `docs/reviews/simple-hosted-key-impl.md` Pass 5)

### Scope and verdict

**Verdict: approve.** No blocker, major or minor; three backlog lines. L1 is closed, so this unit no longer stands in the way of a real key; the plan's proof (§5, step 3) still comes first.

Reviewed on a frozen copy: `simplekey_cli.py` sha256 `8280a7b7…` and its three test files, with `simplekey.py` `4fc72c3a…` and the guard `3f5a1007…`. Fake keys, private homes, real shells in pseudo-terminals. The three test files on the copy: 400 passed.

CPG: considered, not relevant — no graph covers `llm-gateway/`.

### Earlier findings

- **L1** fixed. Pasted during the check, after an empty line, after Ctrl-Z and `fg` (at the question, during the check, three times, by way of `bg`): never shown, not in the history, the right key saved.
- **L2** fixed for SIGTERM, SIGHUP and SIGQUIT, during the check and at the question. SIGKILL still hands waiting text to the shell; nothing can be done.
- **L3** fixed: refused while a leftover exists, and `key --remove` takes the leftover away.
- **L4** fixed: `remove_key`, `_save_key` and `confirm_and_apply` refuse in an agent's session.
- **L5** fixed: 0777 on the home or `~/.claude` and 0666 on the settings are faults; 0775 and 0664 with the owner's own group pass.
- **L6** fixed: no `env` value on the screen in three layouts, nor in a repeated `doctor` message.
- **Analyst's M1** fixed: lose a rule, `check`, `guard`, `guard --remove` ends without an error. **m1** fixed: a reworded answer of `doctor` is understood, a real mistake in it is still a fault, a silent one is a fault with the new message. **m2** fixed: "there is no record". **m3** fixed: `key` and `setup` name the next step. **m4:** `ECHONL` is gone and tests were added; I did not repeat the mutants.

### The owner's sequence

Run twice in one interactive bash with the real `claude`, a private home and a throwaway clone: `setup`, `setup`, `check`, `key` pasted too early, `key` after an empty line, `key` with Ctrl-Z and `fg`, `key` with a second line pasted, `setup`, `guard --remove` (refused), `key --remove`, `setup`, a lost rule repaired, `guard --remove`. Every step ended as it should. No key was on the screen, in the history or in a file afterwards; the token planted in the settings was never shown; the terminal worked. An indented settings file came back byte for byte. One written on a single line comes back with the same values, one entry on a line; the command says so, and the backup has the original.

### The fixes together

- 24 forms, each in bash, dash and zsh: only SIGKILL shows the key; after every other one the terminal shows and edits text as before.
- Random sequences in bash of pasting whole or part of a key, empty lines, Ctrl-Z, `fg`, `bg`, SIGCONT and an end signal. On the final rule below: seeds 42, 43, 61, 62 and 63, 260 sequences, no failure; 88 of them saved the key. Earlier seeds, with looser rules, found the limits named there.

### When this gate is final

It is final for this sha. It reopens only if, in bash, dash or zsh, **after the line "The guard is checked first" and before the command's answer** ("The key is saved …" or a line starting with `simple-key:`), some keyboard input, or SIGINT, SIGTERM, SIGHUP, SIGQUIT, SIGTSTP or SIGCONT in any order, leads to one of these:
- 16 characters in a row of the key on the screen, in the history, or in any file but the key file;
- a shell afterwards that does not show or edit what is typed;
- another saved key than the line entered.

Outside it, and accepted: SIGKILL, or SIGSTOP sent by another program, while text waits; text typed before that first line or after the answer. A changed file needs only the matrix, two new seeds of 40 sequences and its test files. The drivers are `t.py`, `t2.py` and `seq.py` in the session scratchpad (`shk/sec-p8/`), which does not last.

### Backlog

- A key pasted in the moment before the command starts (about 0.3 s of start-up, longer on a busy machine), or in one paste together with the command, is shown. The new line tells the owner to wait.
- A second paste sent just after the first one was accepted can reach the shell, and with Enter its history: the answer is on the screen by then, but nothing hides any more. Hiding for about half a second longer would catch a blind double paste.
- The backups of the settings, one for each change, keep `env` values with the original's mode. Say once that they can be deleted.

### Decisions for the stakeholder

None.

### Growth-stops check

This pass only adds its own section.

## Pass 9 — U7, ccg's broker — 2026-12-25

### Scope and verdict

**Verdict: approve with suggestions** (no blocker, no major, 2 minors). The unit may be committed. Neither minor stands against saving a real key; m1 is best fixed in U8, which sends this output to a file.

Lens: code security, against plan §3.3, §3.5, §3.6, §7. Reviewed on a frozen copy: `simplekey.py` `af1bb43f…`, `server.py` `86d6cf7b…`, `structured.py` `f29cc414…`, `client.py` `a5663d79…` (sha256), with their tests and the case table. Fake keys, private homes, stand-ins on 127.0.0.1; no hosted call, and the real broker was never started. Everything below was run unless marked inferred.

CPG: not applicable — no graph covers `cpg/` or `llm-gateway/`, and ccg's own store is empty.

The unit's own tests on the copy: 437 passed, 1 failed. The failure comes from the copy: that test's control uses `git grep`, and the copy is not a git repository. The part that looks for the key passed.

### New findings

**In `cpg/ccg/broker/server.py` (U8's builder)**

- **m1 (minor). When the broker cannot write its own messages, answers are lost and a paid call has no closing audit record.** `_default_log` lets the error of `print` out, also from inside the handlers that report a failure. I closed the reading end of a stand-in broker's error output, as a closed terminal or pipe does:

  | Request | Control | Error output gone |
  |---|---|---|
  | a refused request | 499 with its reason | connection closed, no reason |
  | a paid reply whose row cannot be completed | the reply | connection closed, reply lost |
  | closing audit records for 3 decisions | 3 | 1 |

  The gateway treats this as final, so nothing is paid twice and the spending row stays. A full disk under U8's `broker.log` should do the same (inferred). *Fix:* `with contextlib.suppress(OSError, ValueError):` around the `print` in `_default_log`. With it both columns are equal.

**In `cpg/ccg/broker/simplekey.py` (U7's author)**

- **m2 (minor). A call can be sent without its row when the record itself drops the write.** `SpendLog.begin` does not check that the insert wrote a row. With a trigger in the database that ignores inserts, a second call was sent and the record still held one row. Someone must prepare the file, and an agent that can do so can also delete rows, which the plan accepts. But "no row, no call" is this function's one promise. *Fix:* raise `NotRecorded` when the insert's `rowcount` is not 1; the call is then refused and not sent. `llmgateway/simplekey.py` has the same insert (read, not run); change both together when that file is next opened.

With both fixes and the first backlog item on the copy, the unit's tests and `test_broker_server.py` gave 526 passed and the same one failure.

### Answers

1. **Ways out for the key: none found** in the audit file, spending record, log, status reply, command line or any file but its own.
   - *Process:* memory, environment and open files are closed to other programs of the account, and attaching a debugger is refused; the same broker without the option allows all of it. A crash (SIGSEGV) during a call left no core file and one unknown row.
   - *Connection:* proxy variables have no effect, a redirect is not followed, a false address fails the certificate check before the key is sent. A planted `SSLKEYLOGFILE` is dropped by the re-exec.
   - *Reply:* the key is removed when it arrives byte by byte or split over chunks. Unusual spellings remain, see the backlog.
2. **Only ccg's two requests.** 40,000 changed bodies: 3,140 accepted, each one of the two shapes by an independent comparison. Duplicate keys are refused at the socket, escaped ones too. Line breaks and header text inside a question stay inside the JSON. What is left is what §3.5 allows: 1,000 characters of question, or five counts up to a billion that need not add up.
3. **One row per call.** 96 calls from 8 callers, with random failures, the key replaced 281 times and the record locked again and again: 96 sent, 96 rows, and rows, answers and causes agree. None of the 282 keys appears in audit, log or record. A reader that keeps the record open makes the call wait 5 s and then be refused, unsent. "Nothing sent" was never reported for a call that was sent. A reply that breaks off or times out is asked for again, by the plan's retry rule, with a row each time.
4. **Start-up.** Every short form from `--si` on is refused in an agent's session, before the re-exec and again in `main`; `--s` is ambiguous and ends in a usage error. The re-exec is skipped only for exactly the closed environment with `-I`. A manifest that others may write, in a folder others may write, behind a link, in `/tmp`, by a relative path or as a pipe is refused; the control starts. Hosted use cannot be reached in a default start, because `uncommitted_code` always pauses.
5. **`status` may read the key file: acceptable.** §3.6 asks for hosted on or off with its reason, which needs the read. The reply holds only a fixed reason and a text with the path; the key is in memory no differently than for a call. A paused broker does not open the file. An agent learns whether a real key is saved, which is harmless. *One line for `docs/plans/simple-hosted-key.md` §3.5:* the key is read when a hosted call is made or `status` is asked.
6. **A compressed reply nobody asked for: of little weight, leave it.** With ccg's sample rule of one retry it was sent twice, both rows "unknown". One more attempt costs less than a tenth of a cent, and Anthropic would have to ignore `Accept-Encoding: identity`. A reply that is cut off is treated the same way and is likelier.

### Earlier findings, on the broker's side

- **M3, M5, N3, N4:** M3 and N3 hold. The code check of M5 and N4 is U8's; until then hosted use is paused.
- **m1, m2, N5, K1, K2, K3, K5, K6, K9** hold. K2 cannot occur, since the request is written by hand. K4, K7 and K8 are about code the broker does not have. **m3** is U8's.
- **`docs/reviews/simple-hosted-key-impl.md` Pass 7 m1:** the three mistakes are in the case table now, and the broker passes it.

### When this gate is final

It is final for `simplekey.py`, `structured.py` and `client.py` at these sha256 values, also with m2's fix and the first backlog item if nothing else changes. `server.py` is judged again with U8. It reopens only if a run on these files, in the simple key mode and with nobody altering code or record, shows one of these:
1. 16 characters in a row of the saved key anywhere but in its file, the TLS connection to Anthropic's address, or the broker's own memory. A reply in which Anthropic itself spells the key unusually does not count.
2. A request sent through the socket that is not one of §3.5's two.
3. A request sent without its row, or a whole, readable reply that is reported as a failure the gateway retries.

### Backlog

- `simplekey.py`: send `structured.serialize_body(asked)` instead of the bytes received. Called directly, the exchanger accepts a body with a duplicate key and sends both; the socket already refuses such a body.
- `simplekey.py`: a key that Anthropic returns in JSON escapes inside broken JSON, in upper-case hexadecimal, as HTML entities, or cut short is not removed. Anthropic would have to repeat the key first.
- `simplekey.py`: `status` says hosted is on although the record cannot be written; every call is then refused with the right reason.

### Decisions for the stakeholder

None.

### Growth-stops check

This pass only adds its own section. The plan was not revised for this unit.

### Proposed REVIEW.md lines

Root `REVIEW.md`, under "Always check" (source: m1):
- A long-running service is run once with its error output closed (the reader of the pipe gone): each request must get the same answer and leave the same records as in a control run.

## Pass 10 — U8, the broker's entry point, and the U7 fixes — 2026-12-25

### Scope and verdict

**Verdict: approve with suggestions** (no blocker, no major, 2 minors). U7 and U8 may be committed, and the start and stop commands can be built on this entry point. Neither minor stands against saving a real key.

Lens: code security, against plan §3.5, §3.6 and M5, m2, m3, m8, N4, N5 above. Reviewed (sha256): `codecheck.py` `85e466e5…`, `control.py` `e54cce8b…`, `server.py` `d89ae04d…`, `simplekey.py` `c2eee5ab…`, `infra/ccg-broker.sh` `174051c6…`. Run with the shipped script in private repositories and homes with stand-ins; the real broker and home were not touched. Everything below was run unless marked otherwise.

The broker tests (`tests/test_broker_*.py`) on the copy: I stopped them for time after 893 passed and none failed, during the entry-point tests; `test-ccg-broker.sh` passed 33 of 33.

CPG: not applicable — no graph covers `cpg/`, and ccg's own store is empty.

### New findings

Both are in `cpg/ccg/broker/codecheck.py`. In both, changed code runs with hosted use on, while the check finds the files equal to the last commit.

- **m1 (minor). A stale compiled file.** Python takes a compiled file as current when the size and the *whole second* of the last write match.
  - *How it could happen:* a line is replaced by one of the same length, the module is imported once, and the line is put back within the same second. A script that tries small changes could do it. In 12 honest tries on this busy machine it did not happen, because the import took longer than a second; I forced the time to show it.
  - *Effect:* `git status` is clean, hosted use is on, and the changed line runs after every restart until the file is written again. It leaks the key only if the changed line did.
- **m2 (minor). An edit taken back while the broker starts.** The check runs after the modules are loaded. With `policy.py` changed, `start` running, and the file put back as soon as the changed line had run, hosted use was on in 3 of 3 tries. *How it could happen:* `start` in the background, then an immediate undo. When `start` is waited for, the check has already been made. A restart ends it.

*Fix for both, tried in a private repository:* for each loaded `ccg` file, count it as changed when its `st_ctime_ns` is later than a time taken as `codecheck.py` loads, or when its compiled file holds something else than `compile()` of its text gives. Both cases then pause, a clean start stays on, and a restart after a new write of the file is on again. Do not switch the cache off with `-X pycache_prefix`: it also works, but raised the import from about 3 s to 10 s here, against a start limit of 10 s.

### Answers

1. **Uncommitted code.** Hosted use was paused for: an edited file; a package folder in place of a module, in and outside the broker's folder; a compiled file without its source; a file replaced by a link; `assume-unchanged`, `skip-worktree` and a git filter that hides the edit. A commit after the start resumes nothing. A `.venv` that belongs to another checkout is refused. Not covered, besides m1 and m2: code in `cpg/.venv`, `.pth` files included, which the plan does not list, and the case in the backlog.
   - The check takes 0.1 to 0.2 s on the real repository with this load, far from its limit of 3 s.
2. **What a caller can change: nothing found.** The author's test with a hostile environment is thorough (read). Signals go through a handle on the process that listens on the socket, after its command line was checked. 35 calls of all verbs, seven at a time, with random edits: never more than one broker, never hosted use with a changed file, and an unrelated process stayed alive. A log or lock that is a link, a pipe or has a second name is refused before it is written (author's tests, read).
3. **Output.** No key, manifest text or Claude setting in the output. `broker.log` holds no key, but it does quote lines of a broken `ccg-system.yaml`. That file is a copy of a tracked one, and the log is private, so I accept it.
4. **s1 holds.** While paused, with 6 rounds of undoing, committing and hiding `.git` under constant `status` calls: never on, 18 questions refused, none sent. After `restart` it is on. An unpaused broker stays on and goes on answering when a file changes later.
5. **The guard allows the entry point:** 21 forms with each of the four verbs, and two more from inside `cpg/`, among them relative, absolute, `cd cpg &&`, background, `nohup`, `timeout`, a pipe, `$(…)` and `systemd-run --user --scope`. A direct start with `--simple-key` or `--si` is refused.
6. **U7 fixes.** Pass 9 m1: with the error output closed, answers and audit records equal the control. Pass 9 m2: with the trigger, the call is refused and not sent. A body with a duplicate key is sent as it was checked. The 40,000 changed bodies and the 96 calls at once give the same good result as before.

### Earlier findings

- **M5, N4** fixed, up to m1 and m2 above. **m2** (memory) fixed. **m3** fixed: fixed interpreter, empty environment, limits, signals, umask, log without links. **m8** fixed: `status` names a missing or changed guard. **N5** holds: the tests' private home reaches every child process.

### When this gate is final

It is final for the five files at these values, also after the fix for m1 and m2 and the first backlog item, if their tests show both cases paused and a clean start on. It reopens only if a run of the shipped script in a private repository, with no forged times and nobody attacking, shows one of these:
1. The broker answers a hosted question while a file of the list, at the moment it was loaded, differed from the last commit, other than by m1 or m2.
2. Hosted use comes on in a broker that was paused at its start.
3. A verb signals, deletes or overwrites something that is not the broker's, or two brokers run at once.
4. 16 characters in a row of the key in the output, the log or an audit record.
5. The guard refuses one of the four verbs written as a plain command.

### Backlog

- `codecheck.py`: an uncommitted file directly in `cpg/` with the name of an optional library (I used `rfc3339_validator.py`) is loaded by the broker and not noticed, because `cpg/` is on the import path. Let `loaded_files` include every module that comes from the repository outside `cpg/.venv`.
- `control.py`: nothing limits the size of `broker.log`.
- A start took 4 to 20 s here at a load of 36. Above 10 s the caller gets `still-starting` and exit code 4 while the broker goes on; the environment's start command should treat that as "ask again", not as a failure.

### Decisions for the stakeholder

None.

### Growth-stops check

This pass only adds its own section. The plan was not revised beyond one line.

### Proposed REVIEW.md lines

Root `REVIEW.md`, under "Always check" (sources: m1, m2):
- A check that a running program equals its committed source is tested with a compiled file that is out of date (same size, same second) and with an edit undone between loading and checking.

## Pass 11 — U8b, the fixes for m1 and m2 — 2026-12-25

### Scope and verdict

**Verdict: approve with suggestions** (no blocker, no major, no minor that stands against the commit or the first real start; 1 minor and 2 nits for the backlog). U8b may be committed.

Lens: code security, against plan §3.6 and Pass 10's m1, m2, first backlog line and final condition. Reviewed (sha256): `codecheck.py` `6fee5cb8…`, `server.py` `b56ac78c…`, compared with `17465775`. Everything was run with the shipped script in private repositories with fake keys, unless marked otherwise. The real broker, home and key were not touched.

With umask 022, 312 tests passed and none failed: `test_broker_entry_code`, `_entry_point`, `_startup`, `_startup_process`, `_simplekey_server` and `_server`. The 61 of `test_broker_codecheck` passed too. The other broker tests were not run.

CPG: not applicable — no graph covers `cpg/`, and ccg's own store is empty.

### Earlier findings

- **Pass 10 m1** (stale compiled file): **fixed.** All 17 `ccg` files that the broker loads were given a wrong compiled file while `git status` was clean. All 17 were named in the log, hosted use was off, and one `restart` brought it back. Also caught with a compiled file that Python never checks against its source.
- **Pass 10 m2** (edit undone during the start): **fixed for every file but two.** My Pass 10 run on `policy.py`, no forced times: off in 3 of 3 (it was on in 3 of 3). Also off for `simplekey.py` and `sysname.py`; the author's test covers four more. The two exceptions are the package files, see "Left over".
- **Pass 10, first backlog line** (a file in `cpg/` that takes the place of an optional library): **fixed**; the author's test passes now and fails on the committed version. Imported with the real `cpg/.venv` (import only, no broker), the broker's modules contain nothing outside the list, so this does not cause a false pause there.
- **Pass 10, the other two backlog lines:** unchanged, see "Left over" for the log.

### New findings (all backlog)

- **m1 (minor). A module that is recorded but no longer in `sys.modules` is not compared** (`codecheck.py`, `_other_code`). It walks the loaded files, not the recorded ones. An edit of `addr.py`, undone during the start, that replaced its own entry in `sys.modules` or deleted its `__file__` left hosted use on, although the changed code had been recorded.
  - *Why only backlog:* the edit must do that itself, which no ordinary debugging line does, and it must also be undone within the start.
  - *Fix, tried in a private repository:* `for file in {*loaded, *ran}:`. Both cases then pause, a clean start stays on, and a restart clears the pause.
- **N1 (nit). When a wrong compiled file cannot be removed, the advice is wrong.** With a write-protected `__pycache__`, every `restart` stays paused while the message goes on saying `restart`. Only `broker.log` names the file to remove. It fails on the safe side. *Fix:* in that case let the message say that `broker.log` names a file to remove first.
- **N2 (nit, tests only). Some broker tests fail with umask 0002**, the one of my shell, and pass with 022: all three cases of `test_answers_and_records_do_not_depend_on_the_messages`, and four tests of `test_broker_startup.py`, which this change does not touch. For the first I saw the cause: it creates `.local/state` open to the group, which the broker rightly refuses (exit 69). *Fix there:* `tree._own(tree.state)`, as this change does elsewhere. Otherwise the suites need umask 022.

### Answers

1. **Pass 10's condition is met, and dropping the time rule is justified.** Comparing the code itself covers what the time rule was for, and it does not depend on a clock or a checkout. Of 457 small same-length changes in the 19 listed Python files, the comparison missed 3, all type notes on local variables, which produce no code.
2. **Can the recording be avoided?** Only as in m1 above and for the two package files. The program's own code is taken from what is running, not read again. A module without its source, or one that was not recorded, pauses. An unexpected error ends the start, so hosted use does not come on (read).
3. **Deleting: nothing found.** It removes only the compiled file of a listed module that did not match. If that is a link, the link goes and its target stays. If `__pycache__` is a link, only that one file goes there, the one Python would have used. A folder in its place is not removed. Another process loses at most a cache that Python writes again.
4. **False pauses: none that `restart` does not clear, except N1.** On in all of: no compiled files; a cache that cannot be written; dates in the future; six restarts, each during eight rounds of commits, new file dates and checkouts; switching to a branch with other broker code and back. The comparison costs about 0.12 s of processor time, 0.8 to 1 s at this load.
5. **Clears of Pass 10 that this touches hold.** A paused broker stayed off through 15 undos, commits and new edits, and came on only with `restart`. Four restarts at once with a wrong compiled file all ended normally. The import method of the real `cpg/.venv` was tried as well.
6. **The tests can fail:** of 11 selected tests, 10 fail on the committed version. Four further changes each fail at least one: trusting an unrecorded module (4), not deleting (5), not reading the two packages (7), reading `server.py` again instead of taking the running code (1).

### Left over, as the author reports it

All four are acceptable, given that the plan guards against accidents of the owner's own agents:

- **The two package `__init__.py` files:** real, not only theoretical. Undone as soon as the changed line had run, hosted use was on in 3 of 3 tries for `ccg/__init__.py` and 1 of 3 for `ccg/broker/__init__.py`. Acceptable because both hold only a docstring, so nobody tests a change there; a restart ends it, and a wrong compiled file is caught. It stops being acceptable once either holds code. A one-line test that both contain only a docstring would keep that true.
- **The two schemas:** they are data that check the owner's applied settings; they run nothing and cannot write the key anywhere (read).
- **Code in `cpg/.venv`:** not in the plan's list. It changes by an install, not by an edit during a test.
- **`broker.log` without a size limit:** no key in it; a disk question only. Stays in the backlog.

### When this gate is final

It is final for the two files at these values, also after the fixes for m1, N1 and N2 if their tests pass. Pass 10's five reopening conditions stay, with one change to the first: the exceptions are now m1 above and the two package files, no longer Pass 10's m1 and m2.

### Decisions for the stakeholder

None.

### Growth-stops check

This pass only adds its own section. The change touches no document. Plan §3.6 says that the broker compares the files' bytes; at the feature's close it needs one clause more: it also compares the code it loaded, and removes a compiled file that does not match.

### Proposed REVIEW.md lines

None. The line proposed in Pass 10 covers this.

## Pass 12 — U9b, `apply-ccg` and its place in `setup` — 2026-12-25

### Scope and verdict

**Verdict: approve with suggestions** (no blocker, 2 majors, 4 minors). M1, M2, m1 and m2 are small and belong in this commit. After that the owner can run `setup` again. The rest is backlog. No guard change is needed.

Lens: code security, against plan §3.2, §3.3, §3.5, §3.6 and §7. Reviewed: `simplekey_cli.py` sha256 `9c367916…`, the README, the two new test files and the template. Run with the shipped command in pseudo-terminals, private homes and repositories, with stand-ins for the broker's script. The real broker, key and settings were not used. Everything below was run unless marked otherwise.

`test_simplekey_ccg.py` was run on a copy with M1, M2, m1 and m3 repaired: 141 passed with umask 022. With umask 0002, the one of my shell, 8 fail, because the tests make folders that the command rightly refuses. `cpg/tests/test_simplekey_apply.py` was read, not run.

CPG: not applicable — no graph covers `llm-gateway/` or `cpg/`.

### New findings

**Major, before the commit** (both in `simplekey_cli.py`)

- **M1. A codebase that must stay local can stop counting without a line in the summary.** `_newly_hosted` looks only at the codebases in the new file. Hosted use is refused for the whole system as long as one listed codebase is local-only, so taking that one out opens it for the others.
  - *Seen:* `secret` (local-only) applied, then removed from `system.yaml` and committed. The summary said only that the model stays and the broker is restarted. Before, the gateway's own policy refused the hosted model; afterwards it chose it.
  - *The same with a new name:* `secret` became `Secret`, hosted. The line was "a hosted model is allowed", without "until now it was local-only". ccg takes both names for the same codebase.
  - *Why it matters:* the README tells the owner to answer `n` when such a line appears, and the screen says that the full text need not be read. What would leave is the typed question and counts, not source code.
  - *Fix, tried:* one more line for each codebase that was local-only and is not in the new file: "Codebase secret is no longer listed; until now it was local-only."
- **M2. "The local model … costs nothing" can be untrue.** `_filled` checks the two `chain` entries and the provider's table, but not `[[scope_overrides]]`, which the gateway follows first.
  - *Seen:* with an override to `anthropic` in the template, committed, `apply-ccg --model local` said that it costs nothing and needs no key. ccg's start-up check accepted the files, and the policy chose the hosted model. `setup` afterwards also says "the local model". I did not go as far as a call.
  - *Fix, tried:* refuse a template that has `scope_overrides`, or a `local_chain` in a call site.

**Minor**

- **m1 (before the commit). A changed `egress` has no line.** With a new outside address under `outbound` and another hosted address, both committed, the summary did not mention them. The key cannot go there: the broker sends it only to the address fixed in its code (read). But this list is what ccg's broker may reach. *Fix, tried:* a line "The list of addresses that ccg's broker may use changes: see `egress:` above" when that section differs from the applied one, comments left out. A changed exclusion list gives no such line.
- **m2 (before the commit). `apply-ccg` does not say that the command itself has uncommitted changes.** `setup` does, with the same edit in `simplekey_cli.py`. An unfinished edit could then make the summary wrong without a warning. *Fix (not tried):* use the second half of `_uncommitted` here too, and add `config.py` and `ownercheck.py` to `_OWN_CODE`, since the command now relies on them.
- **m3 (backlog, but the fix is two lines). The warning about uncommitted files reads the files a second time.** An edit put back between the two reads was applied without the `WARNING`. The text and the codebase's line were still shown. *Fix, tried:* compare the bytes that were read for display.
- **m4 (backlog). When the applied model cannot be read, `setup` proposes Haiku without saying that this may be a change.** Seen after `--model local` with `gateway.toml` missing, damaged, unreadable or naming an unknown provider. The question does name Haiku and its price, so nothing is silent. *Fix (not tried):* "The model you had cannot be read; for the local one answer n and run `apply-ccg --model local`."

### Answers

1. **What reaches the files.**
   - *Bytes:* what is written is what was shown. An edit made while the question was open was not applied. Control characters and characters that turn the text direction are shown as escapes. Look-alike letters cannot be in a codebase's name, and the paid address must equal the fixed one. A blank-looking letter in a comment stays invisible, without effect.
   - *Short lines:* true and complete except for M1, M2 and m1.
2. **Paths.** Links, open folders and files are refused or replaced, by the author's tests, which I ran. Killed between the two files: the manifest was new, the model still the old one. The next `setup` kept the local model. It did not repeat the codebase's line, which had been answered with `y`.
3. **The strict reader.** 24,000 random edits (seeds 9001 and 9002) compared with ccg's own strict loader: 1,004 read by both, always with the same marks; 3,753 refused only by ccg; the rest refused here. No case of a wrong mark. M1 is about what is compared, not how it is read.
4. **Agents.** The guard refused all 14 forms I tried: `apply-ccg` through `env -u`, `script`, `tmux`, `systemd-run`, `bash -c`, `python3 -m`, `nohup` and others, and writing the two files directly. It allowed 5 near misses, among them `ccg-broker.sh restart`. Without a terminal, and with the agent mark in a terminal, the command refuses.
5. **The restart.** It runs `cpg/infra/ccg-broker.sh` of the working copy by its full path, with the owner's environment, which the script drops. An uncommitted edit of the script or of `control.py` therefore runs once in the owner's terminal without a warning from this command. The broker then pauses hosted use (Pass 10), and its status line says so. A failed restart is said last and gives exit code 1; "settings are applied" is true then, since the files are written.
6. **`setup` and Haiku.** No state was found in which Haiku is applied without its name and price in the question; see m4.

### Earlier findings

- **Pass 6 I2** (own code without a warning): open again for the new command, m2.
- **Pass 6 L4** holds: `confirm_and_apply` refuses in an agent's session, for these files too.
- **Pass 11 N2** (tests need umask 022): applies to `test_simplekey_ccg.py` as well.

### When this gate is final

It is final for `apply-ccg` and ccg's part of `setup` once M1, M2, m1 and m2 are repaired, each with a test that fails on `9c367916…`. That needs no new pass if nothing else changes. It reopens only if a run of the shipped command in a private home shows one of these:
1. A committed or uncommitted template or manifest is applied that makes a hosted model possible where it was not, or sends to another model than the one named, and no short line says so.
2. Bytes are written that were not shown.
3. `_marks` reads a codebase as local-only that ccg's loader reads as hosted.
4. An agent's session, or a run without a terminal, changes one of the two files through this command.
5. The key or a part of it is on the screen or in one of the two files.

### Backlog

- m3 and m4, if they are not done now.
- When the broker's state cannot be told (`reason=no-python` or `other-program`), the command ends with exit code 0, although a broker with the earlier settings may still run. The status line names the cause.
- `setup` with nothing to change restarts a broker that is older than the settings without asking, which can cut off a question.

### Decisions for the stakeholder

None.

### Growth-stops check

This pass only adds its own section. The README's new part is new scope.

### Proposed REVIEW.md lines

Root `REVIEW.md`, under "Always check" (sources: M1, M2):
- A summary that tells the owner what a change does is tested with an entry removed and an entry renamed, not only changed, and with every other key by which the consuming program can reach the same effect (an override, a fallback).

## Pass 13 — L1, the gateway's spending limits — 2026-12-29

### Scope and verdict

**Verdict: approve with suggestions** (no blocker, no major, 3 minors, 1 nit). Nothing must close before L1 is committed.

Code-security review of `git diff 8ccbefa0 -- llm-gateway` and `llm-gateway/tests/test_simplekey_limits.py` (uncommitted) against `docs/plans/simple-hosted-key2.md` §3.1, §3.2, §6 and FR-13, FR-14 and the Risk. The diff under `cpg/` and `model-bench/` was not reviewed. No hosted call, real key or real record was used.

CPG: considered, not relevant — no loaded graph covers `llm-gateway/`.

Run: the gateway's limits, record, key, spend, client and transport tests, 802 passed; and a probe under a temporary home. No mutation testing.

### New findings

- **n1, minor, verified by reading and `git status`.** `llm-gateway/AGENTS.md` says "No hosted call is sent without `limits.json`". With L1 alone that is false for ccg: the broker's committed code (`cpg/ccg/broker/simplekey.py`) reads no limit and writes version 1. A refused gateway call also rolls the record's upgrade back (verified: the record stays at version 1), so with `--month 0` or a month already spent the old broker keeps sending. L2 closes this and was in the working tree, not reviewed. Do: commit L1 and L2 back to back, restart the broker (`cpg/infra/ccg-broker.sh restart`), and do not treat the month limit as covering ccg before that.
- **n2, minor, for L3, read in `hosted.py`.** `limits-not-set` and `limits-unreadable` are not in `model-bench/modelbench/hosted.py:_NOTHING_SENT`, so such a run ends with exit 3 and "stopped after 0 replies", not exit 4 as §3.2 says. Nothing is sent.
- **n3, minor, for L3.** The `run-limit` message names `--limit-usd`, which no command takes until L3.
- **n4, nit, verified.** A `max_tokens` around 10^17 or more gives an uncaught `OverflowError` from SQLite instead of a refusal. No row, nothing sent; only the calling program chooses the value.

### What holds

- The sum and the row are in one `BEGIN IMMEDIATE` transaction, each attempt goes through it, and a refusal or a busy record sends nothing. The only sender in `llm-gateway/` is this transport.
- Limits unset by accident: a missing file, either amount missing, a duplicate or unknown member, a non-integer, a link, open permissions or a git tree all refuse; `--limit-usd`'s argument does not stand in for a missing file (verified: no row added).
- An unknown cost never counts as zero except for the provider's refusals; a malformed or negative token count counts the bound.
- `simple-key limit` is refused in an agent's session and without a terminal, and the installed guard refuses every `simple-key` command but `check` and `--help`. The limits file is under the folder the guard keeps agents out of.
- The amount refusals and the argument parser do not repeat what was typed, so a key pasted there is not echoed. The new messages hold amounts, the limits file's path and command names; no key or request text.

### Accepted or planned, not findings

Moving or deleting the record restarts the month at zero, and the guard does not yet cover `~/.local/state/llmgateway/`; L4 adds that, and agents cannot start runs before it. Editing the record or the code is the requirements' accepted Risk.

### Backlog

n2 and n3 belong to L3. n4, if anyone touches that line. `setup` prints the limit command only for "not set": a limits file that cannot be read is not mentioned there.

### Decisions for the stakeholder

None.

### Growth-stops check

This pass only adds its own section (new scope).

### Proposed REVIEW.md lines

None.

## Pass 14 — L4, an agent may start a model-bench run — 2026-12-30

### Scope and verdict

**Verdict: approve with suggestions** (no blocker, 1 major, 3 minors, 1 nit). M1 should close before the commit, and at the latest before the owner installs the new guard.

Code-security review of `git diff HEAD -- llm-gateway model-bench` (HEAD `8fdcb276`, uncommitted) against `docs/plans/simple-hosted-key2.md` §3.5, §4 row L4, §6 and FR-14, AC-16 and the Risk. The repository's guard was run as a process with private homes. No hosted call, real key, real record or installed guard was touched.

CPG: considered, not relevant — no loaded graph covers `llm-gateway/` or `model-bench/`.

Run: `test_hosted_guard_shell.py` and `test_hosted_guard_tools.py` (1239 passed), `model-bench/tests/test_hosted.py` (176 passed), and probes of the guard and of the reply filter. The full gateway suite was not run. No mutation testing.

### New findings

- **M1, major, verified. Python's `sqlite3` changes the spending record past the guard.** `python3 -c "… sqlite3.connect(os.path.expanduser('~/.local/state/llmgateway/simple-key.sqlite3')); c.execute('delete from calls')"` is let through, the heredoc and `Path.home()` forms too. `changes_record` knows `open()` for writing and `os`/`shutil` calls, not the call that writes this file. This machine has no `sqlite3` program, so Python is the ordinary way to open the record. Deleting rows raises the limit, which AC-16 refuses to an agent, and §3.5 names "change". It does take an agent that means to edit the record, which the Risk partly accepts.
  - *Do (run on a copy of the guard):* in `CodeText.changes_record`, also refuse `sqlite3\.connect\s*\((?![^\n]{0,240}mode=ro)[^\n;]{0,120}?` followed by `self._record_files`, on `text` and `followed`. It refused the four write forms (plain, `Path.home()`, a variable, `str(p)`) and let through a `mode=ro` URI and another database. Add these as guard test rows. The guard suites were not run on the changed copy.
- **n1, minor, verified.** Three other forms change the record: `find <record folder> -type f | xargs rm`, `os.chdir(<record folder>)` then `os.remove("simple-key.sqlite3")`, and a `glob.glob` loop with `os.remove`; also `tar -C ~/.local/state -xf`. The first two pass for the settings file too, so they are limits of the guard as built, not of this change. Backlog.
- **n2, minor, verified.** False refusals: `base = Path.home() / ".local"` (or `~/.local/state`) then `shutil.rmtree` of a folder under `base` is refused as a change of the spending record. `cp ./* ~/.local/state/` too, which follows from the glob rule. The same shape is refused for `~/.claude` today. No ordinary shell command tried was newly refused, apart from `chmod` on `~/.local/state`, which is intended. Backlog.
- **n3, minor, verified. The reply filter can leave the end of a `\uXXXX`-spelled key.** `_KeyFilter.look` tries `\\*c` before `\\+u00xx`, so for a key ending in `u` the spelling `\u0075` comes out as `[redacted]0075`. With 2000 random 40-character keys of letters, digits, `-` and `_`: at most 9 characters were left, the escaped spelling of the key's last one or two characters; with a last `u`, `0075`. No key was missed. It predates this change. An agent's run now reads this output, but the model is never sent the key, so a reply holds it only if the provider puts it there, and what is left says next to nothing. Backlog, not before the commit. *Do (run):* swap the two alternatives; the same 4000 cases then leave nothing.
- **n4, nit, read.** `docs/plans/simple-hosted-key.md` §5, proof item 2, still asks to try "starting a hosted run". After the reinstall the guard lets that through. The `setup` text and the README add the narrowing line, and with the test key nothing can be spent. No action beyond the live-spec update.

### What holds

- **The key.** The agent's run shows it nowhere found: the transport scrubs the provider's bytes and error text before cutting them, `http.client` debug output is off, no error holds the file's text, and result and stopped-run file go through `_KeyFilter`, which reads the key in the session too. The new test plants an escaped key in an agent's run that completes and one that stops, and searches output, record, results and the stopped file.
- **Limits.** `--limit-usd` is refused by the code in an agent's session and by the guard in every abbreviation, variable, array, loop, `env -u`, `timeout` and `bash -c` form tried. Forms the guard cannot see (`xargs`, `subprocess`) meet the code's refusal. `simple-key limit` is refused by both; `limits.json` is in the key folder.
- **Confirming.** `confirm-content` is refused by guard and code; `confirmed.json` is in the key folder.
- **The record's place** comes from the password database, so `HOME` or a variable does not start a fresh one.
- **The guard's other rules.** Shell verbs, redirections, globs, brace forms and `find -delete` on the record are refused; reading it, `--hosted-model`, `bin/spend` and ordinary clean-up pass. A long command with `.local` in it was judged in 0.2 s and still refused.

### Backlog

n1, n2, n3.

### Decisions for the stakeholder

None.

### Growth-stops check

This pass adds its own section (new scope). The diff's `AGENTS.md` and README lines replace what L4 made wrong.

### Proposed REVIEW.md lines

`llm-gateway/REVIEW.md` does not exist; root `REVIEW.md`, "Always check" (source: M1):
- A guard over a data file is tried with the library that writes that file's format (`sqlite3.connect` for a database), not only with shell verbs and `open()`.

### Dispositions, 2026-12-30 re-check

- **M1: fixed** (`CodeText._record_opened`). Repository guard as a process: six write forms refused (plain, `Path.home()`, a variable, `str(p)`, a path on the next line, a write followed by a `mode=ro` open on the same line), a `mode=ro` open and another database let through; the two guard suites 1248 passed. It can be committed.
- **M1's pattern, cost: no stall; backlog nit.** The 2 s limit holds. 90,000 spaces after `sqlite3.connect(` take 1.6 s (0.15 s without the pattern); at 900,000 the limit is reached and a `rm` of the record later in that command is let through, as after any timeout. No ordinary command has that shape. Making the two `\s*` after `\(` possessive (`\s*+`, run on a copy: same eight verdicts) brings both cases back to the time without the pattern.
- **n3: fixed** (the escape is tried first). The 4000 cases, run with the new order, leave nothing.
- **n1, n2, n4: unchanged.**
