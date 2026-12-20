# Connected code graph P3 D4a — patch recipe review

> **Status:** archived · **Owner:** `analyst` · **Tracks:** C-1001 (P3 D4a)

**Scope.** `cpg/clients/ccg-patch.sh` and `cpg/tests/test_patch_recipe.py` (untracked), against `docs/plans/connected-code-graph-p3.md` row D4a (§4.4) and §3.4, and the own-work-only threat model `docs/reviews/connected-code-graph-p3-preview-security.md`. Static read plus runs: the suite (`cd cpg && .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_patch_recipe.py`: 23 passed), the script against throwaway repos under the scratchpad, the real `ccg.change.parse_diff`, and 7 script mutants run against a copy of the suite. This repo's working tree was only read.

**Verdict: needs changes.** One blocker-class defect (F1) is cheap to fix: any user whose git config says `color.ui=always` / `color.diff=always` gets a patch full of ANSI escapes that `parse_diff` refuses, from a script whose stated purpose is to be immune to user diff config. F2 and F3 are majors of the same family.

CPG: considered, not relevant — a 50-line shell script plus its subprocess tests; the questions are git-behavior questions answered by running it (no `cpg_ccg` graph is loaded).

## Findings

### F1 — blocker: user color config corrupts the patch (verified)
`ccg-patch.sh:45` pins prefixes and `--no-ext-diff --no-textconv` but not `--no-color`. Run: global config `[color] ui=always` + `[diff] color=always`, a renamed tracked file. Exit 0, BASE printed, and the file begins `^[[1mdiff --git a/a.txt b/a.txt^[[m`. `parse_diff` then raises `ChangeError: the text holds no file of a unified diff`; `git apply` would refuse it as well. The script says "exit 0 patch written", so the failure surfaces in `preview create`, far from its cause. `color.ui=always` is a common setting. The suite pins `GIT_CONFIG_GLOBAL=/dev/null` for every test except the prefix test, so it cannot see this.
Fix: add `--no-color`. Better, give the diff step a closed command line: `git -c color.ui=never -c diff.submodule=short -c diff.renames=true …` (or `--submodule=short`). Add a test per config axis (below, F3).

### F2 — major: `diff.submodule=log` and other output-shape config also corrupt it (verified)
With `[diff] submodule=log` and a submodule whose head moved, the patch is the text `Submodule sm 7864df1..4f0fc50:\n  > n`; exit 0, `parse_diff` raises the same error. Same fix as F1 (`--submodule=short`). Related axes to close in the same change: `diff.ignoreSubmodules`, `diff.relative` (cwd is `$top` through `-C`, so likely safe, unprobed), `diff.orderFile`, `diff.context` (harmless). Coverage probe for the test: one parametrized test over the config keys that change *which format* `git diff` prints (`color.*`, `diff.submodule`, `diff.renames`, `diff.noprefix`, `diff.mnemonicPrefix`, `diff.external`, a textconv driver), each asserting `parse_diff` accepts and the scratch commit reproduces the tree. Do not hand over a list of known shapes as the guard.

### F3 — major: the UTF-8 gate is looser than the CLI's, so "exit 0" can still end in a refusal (verified)
`iconv -f UTF-8 -t UTF-8` (line 49) accepts a code point above U+10FFFF (bytes `f4 90 80 80`): the script exited 0 on such a file, while Python's strict `decode("utf-8")` (what `clients/cli/main.py:_read_patch` does with `open(..., encoding="utf-8")`) rejects it. Result: the exit-5 "named reason" the plan promises is skipped and the operator gets the CLI's generic `BadRequest`. Fix: do the check with the same decoder, e.g. `python3 -c 'import sys; open(sys.argv[1],"rb").read().decode("utf-8")' "$tmp/patch"` (the script already needs the venv's neighbour anyway; or `LC_ALL=C.UTF-8 iconv` plus an explicit range check, if python3 is unwanted). Add a test with `\xf4\x90\x80\x80`; the existing non-UTF-8 test uses Latin-1 only, which any decoder refuses. The size side is fine: `wc -c` counts bytes, `parse_diff` counts characters (`change.py:150`), so the script is the stricter one; `gitscratch.MAX_PATCH_BYTES` is 32 MiB (looser). No mismatch that lets an oversize patch through.

### F4 — major: the cleanup trap has no test (verified by mutant)
Removing `trap 'rm -rf "$tmp"' EXIT` (line 37) leaves all 23 tests green: nothing asserts the temp directory is gone after exit 0, 4, 5 or a signal. That is the "failure exits and signals" half of the unit's own acceptance, and the real-index snapshot is only taken on the success path (`test_leaves_index_worktree_refs_and_head_untouched`). Fix: run with `TMPDIR=<tmp_path/td>` and assert `td` is empty after each exit code (0, 3, 4, 5), and take the `snapshot` on the exit-4 and exit-5 paths too. Runtime check done by me: SIGTERM mid-`git add` exits 143 and the trap removes the directory, but the in-flight child (here a shimmed `git add`, a stand-in for a real one) keeps running and then fails on the missing index (an orphaned git against the repo; it holds no real-index lock). SIGKILL leaves the directory (unavoidable). Acceptable; say so in the header comment, do not chase it.

Other mutants (all killed, so the suite does constrain them): dropping `--binary`, `--src/dst-prefix`, the size limit, the exit-4 branch, and pointing `GIT_INDEX_FILE` at the real index (2 tests red). Not tested: `unset GIT_*` is covered only for `GIT_DIR`/`GIT_WORK_TREE`/`GIT_INDEX_FILE`; `GIT_OBJECT_DIRECTORY`/`GIT_ALTERNATE_OBJECT_DIRECTORIES` in the same `unset` are not.

### F5 — minor: the script runs repository-configured code, and says nothing (verified)
`git add -A` ran the repo's clean filter (`filter.ev.clean`, canary file created), `core.fsmonitor` (canary) and the `post-index-change` hook (canary) against the temporary index; `pre-commit`, `reference-transaction`, `post-checkout`, `pre-auto-gc` did not fire. Given own-work-only this is acceptable: it is the operator's own config and attributes, and a clean filter is needed for the patch to match what a commit would hold. But the header promises "only read-tree / add / diff run", which hides this. State it in the header and in the D4 seam text (the `teco` brief must never call the script on a repository whose `.git/config` or `.gitattributes` it did not write), and note that a `post-index-change` hook sees a `GIT_INDEX_FILE` outside `.git/`. An alternative that avoids all of it, `git -c core.fsmonitor=false -c core.hooksPath=/dev/null add` plus `--no-filters`-like handling, would change the bytes for filtered files and is a design call for the implementer, not a fix I verified.

### F6 — minor: it writes objects into the user's real object database (verified)
`git add -A` stores every untracked, non-ignored file as a loose blob in the real repo (`count-objects` 4 → 5 objects, 2.9 MB, `fsck` reports a dangling blob). Refs, index and worktree stay byte-identical, but "untouched" is not literally true, and an unignored 200 MB untracked build dir is compressed into `.git/objects` before the size gate refuses it (I ran a 200 MB file: 9.6 s, exit 5 after a 258 MB patch was already written to `$TMPDIR`). Suggested: `export GIT_OBJECT_DIRECTORY="$tmp/objects" GIT_ALTERNATE_OBJECT_DIRECTORIES="$top/.git/objects"` (the `git rev-parse --git-path objects` path, not a literal) so new blobs land in the temp dir, and say so in the header. Not run by me; the implementer must verify with the same `count-objects` probe and with a linked worktree.

### F7 — minor: edges around the output file and exits (verified)
- On exit 3/4/5 a pre-existing `--out` file is left as it was (probe: `STALE` stayed after exit 4). A caller that ignores the exit code reads a stale patch. `rm -f "$out"` early (after argument parsing) or document it.
- `cp "$tmp/patch" "$out"` with `--out -x.diff` fails (`cp: invalid option`, exit 1). Use `cp --`. Non-atomic write: a failed copy leaves a partial file; write to `"$out.tmp.$$"` and `mv`.
- Exits outside the documented table: unwritable `$TMPDIR` → 1, unreadable file during `add` → 128. Map them (`|| die 6`) or add them to the header.
- Detached HEAD refusal (exit 3): reasonable and tested, though not required by the plan; the operator can still preview with `--head`. Fine; one line in the header on why (a patch against a detached HEAD has no branch to describe it) would help.

## Checked and fine (all run)
- Paths with spaces, leading dash, newline, a double quote and non-ASCII (default `core.quotepath`): header forms `a/-dash.txt`, `"a/caf\303\251.txt"`, `"a/nl\nname.txt"`; `parse_diff` parses all five. No shell quoting defect found in the script (every expansion is quoted; `--repo`/`--out` values are only ever arguments).
- Mode change (`old/new mode`), symlink (`120000`), CRLF file, deletion, rename-with-edit (reported as delete + add under defaults): all parsed. Sparse checkout (cone and non-cone): files outside the cone are not reported as deleted (`status` unchanged).
- Real index checksum, `status --porcelain`, HEAD, refs, stash, worktree bytes unchanged on the success path; BASE is read once (line 33), printed last on stdout only, with git's own chatter on stderr; the HEAD-moves-mid-run test is sound (the shim moves HEAD after the `rev-parse`).
- Working-tree subdirectory, relative `--repo`/`--out`, caller `GIT_DIR` redirect: ok.
- Tests that could pass for the wrong reason: the snapshot includes the index bytes (sha256), so the status comparison does not carry the claim alone; a mutant pointing the index at the real one is killed. `test_script_never_runs_a_destructive_git_verb` is a text grep and is bypassable, but is only a tripwire next to the behavioral snapshot test.

## What's solid
Closed structure (`set -euo pipefail`, one `die`, BASE once, temp index, the trap), clear exit table with tests for each of 2/3/4/5, real `parse_diff` and `scratch_commit` round trips including binary content, and a mutation-aware suite for the textconv / external-diff / prefix axes (the builder's `--no-textconv` fix is real: the test fails without it).

## Open questions
1. Is a user's `color.ui=always` in scope as "user config that can change the patch"? I assumed yes (F1), since the suite already tests prefix and textconv config.
2. Should the script keep refusing non-UTF-8 files at all, or leave that to the CLI? Plan says the script refuses with a named reason; I kept that.

## Pass 2

**Scope.** Re-gate of the builder's revision (`cpg/clients/ccg-patch.sh`, 68 tests, reran: 68 passed). Every Pass 1 finding re-run against the new script; the fixes probed against each other, a linked worktree, `--object-format=sha256`, a caller `GIT_COMMON_DIR`/`GIT_OBJECT_DIRECTORY`, a bare repository, and the real `parse_diff` / `scratch_commit`; 20 script mutants run against a copy of the suite.

**Verdict: approve with suggestions.** The script is correct on everything I could construct; what remains is two test gaps (N1, N2) and two minors. Not blocking.

CPG: considered, not relevant — a shell script; behavior verified by running it.

### Dispositions of Pass 1
- **F1 (color):** fixed. `color.ui=always` + `diff.color=always` in the global config and via `GIT_CONFIG_COUNT` env: 0 escape bytes, `parse_diff` accepts. Mutant dropping `--no-color`: 6 tests red.
- **F2 (submodule/format config):** fixed. `diff.submodule=log`, `renames=copies`, `noprefix`, `context=9`, `relative`, `orderFile=/nonexistent` together: patch is the plain `Subproject commit` form and parses. Mutants dropping `--submodule=short`, `--no-renames`, `--ignore-submodules=none`, `--unified=3`, `-O/dev/null`, `--full-index`, `-c core.quotePath`, `-c diff.suppressBlankEmpty` are each killed. Only `--no-relative` survives; it is equivalent (`-C "$top"` makes the cwd the top level), harmless belt-and-braces.
- **F3 (UTF-8 gate):** fixed. `f4 90 80 80` now exits 5 with the named reason and no out file.
- **F4 (trap untested):** fixed. Dropping `trap cleanup EXIT`: 7 tests red; dropping the TERM trap or the child kill: 1 red each. Re-probed with a `git add -A` shim that sleeps: SIGTERM exits 143, SIGINT 130, temp dir gone, the sleeping child gone, also under `setsid` + `pkill -INT`.
- **F5 (runs repo config):** fixed by documentation; the header now says clean filter, fsmonitor and post-index-change hook run and never to use it on a repository you did not write. Accepted for own work.
- **F6 (object DB):** fixed. A 3 MB untracked binary: real repo `count-objects` 4 → 4, `fsck` clean, patch parses; sha256 repo, linked worktree (`rev-parse --path-format=absolute --git-path objects` gives the shared directory; main repo object count unchanged) both produce correct patches; the sha256 patch round-trips through `scratch_commit`.
- **F7 (edges):** fixed. Stale `--out` removed on exit 4; `--out -x.diff` works; unwritable `TMPDIR` and unreadable file both exit 6 with a named reason; no python3 exits 6.

### The builder's two survivors
- **Object variables in `unset`: not equivalent; it is load-bearing and untested (N1, minor).** With the mutant, a caller `GIT_OBJECT_DIRECTORY=<empty dir>` makes `rev-parse --git-path objects` return that directory and the script exits 3 "the repository has no commits" (misleading) where the real script exits 0. A caller `GIT_ALTERNATE_OBJECT_DIRECTORIES` is overwritten by the later `export`, so that half is equivalent. Add the one test: run with `GIT_OBJECT_DIRECTORY` set to an empty directory, expect exit 0 and BASE equal to HEAD (red on the mutant, which I ran).
- **Non-atomic write: testable, not "untestable without a full disk" (N2, minor).** A `cp` shim earlier on `PATH` that writes 100 bytes of the source and exits 1 leaves exit 6 and no file with the real script; the mutant (`cp` straight to `$out`) leaves a 100-byte partial `--out` (verified). A test needs only that shim (the suite already shims `git` the same way) and `assert not out.exists()`.
- Also surviving: `python3 -I` → `python3` (of 20 mutants, 5 survived: N1 twice, N2, `--no-relative`, and this one). No attack I could build distinguishes them (the stdlib imports happen before the cwd entry matters); leave it.

### New findings
- **N3 — minor: a repository path containing `:` fails (verified).** `GIT_ALTERNATE_OBJECT_DIRECTORIES` splits on `:`; `c:lon/r` yields "object directory …/c does not exist", then exit 6 "git read-tree failed". Loud, no damage, but the operator sees an unrelated git error. Either refuse early with a named exit 6 reason when `$real_objects` contains `:`, or pass the alternate in a quoted form (git accepts C-style quoted entries; I did not run that, so verify before adopting). One test with a `:` directory pins whichever is chosen.
- **N4 — minor, environment (verified/stated):** a hard `python3` is acceptable: the ccg CLI and `gitscratch` are Python 3.12 and the check uses only the stdlib (`python3 -I`), so any python3 on `PATH` works; the failure is a named exit 6 (probed with a PATH lacking it). If the seam may run where only the venv's python exists, allow `CCG_PYTHON` to override. Likewise `--path-format=absolute` (git ≥ 2.31) and `--no-relative` (≥ 2.28) are new requirements; git here is 2.43.0, an older git fails loud with exit 6. State both versions in the header.
- **Observations, no action for D4a:** (1) `scratch_commit` refuses a linked worktree as `--repo` (`gitsafe.git_dir`: ".git is not a directory"), so the patch of a worktree can be built but not previewed with that path; `teco`'s D4 seam must pass the main repository (verify at D4). (2) `parse_diff` reports a new binary file as `old_path == new_path` (no `---` lines); pre-existing, and `scratch_commit` reproduces the tree. (3) Caller `GIT_COMMON_DIR` is not in `unset`; with it set and no `GIT_DIR` git ignored it (patch correct), so no action. (4) A bare repository or `--repo` inside `.git` exits 3 "not a git repository": reasonable.

### Stopping condition
Approvable now. To close the suggestions: N1 and N2 tests added and red on the mutants named above (`GIT_OBJECT_DIRECTORY` removed from `unset`; the atomic `cp`+`mv` replaced by `cp` to `$out`), N3 either refused with a named reason or passing a `:` path test. The suite stays green and those two mutants are killed; the only survivors left are the equivalent `--no-relative` and the `-I` flag.
