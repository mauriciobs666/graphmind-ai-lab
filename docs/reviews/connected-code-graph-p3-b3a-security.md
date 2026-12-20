# Connected code graph P3 B3a (scratch commit) — security review

> **Status:** archived · **Owner:** `security-expert` · **Tracks:** C-1001 (P3 B3a)

Lens: code/app security (advisory). Subject: `cpg/ccg/gitscratch.py` and `cpg/tests/test_gitscratch.py` (commit `b76aa604`), against `docs/plans/connected-code-graph-p3.md` §3.2, `cpg/ccg/gitsafe.py` and `docs/reviews/connected-code-graph-git-hardening-security.md`. Threat: the source repository is hostile; the build host must run nothing from it and write nothing outside the scratch directory.

**Verdict: approve with suggestions.** No blocker. One major (the `gitsafe._git_dir` ordering the brief flagged, confirmed), three minors, nits.

CPG: considered, not relevant — a filesystem-copy and git-argv wrapper; every claim was proved by running the module against temporary repositories, which a graph cannot show.

Method: suite run (77 passed); probes in `/tmp/b3*-*` temporary repositories (refs/packed-refs/shallow of the wrong file type, nested bare source, scratch under a `.git` file and a `.git` directory, patches that write through a symlink, gitlink, `.gitattributes`, forged base commits with `.git`/`..` tree entries, huge/odd dates, two `committer` lines, a forged binary-patch size, a hard-linked object). Nothing run against this repository's git or any port.

## Findings

### M1 (major, confirmed) — `gitsafe._git_dir` tests parents for `.git` before testing for a bare repository, and `gitscratch` depends on it twice

Git's own discovery, per directory, is: `.git` (file or directory), then "this directory is a git directory", then the parent. `_git_dir` (`gitsafe.py:112-121`) instead walks all ancestors for a `.git` and only then tests `here` for bare. Consequences, each reproduced:

1. **Source side, wrong repository copied.** A bare source `wt/nested.git` where `wt` has a `.git` directory: `_git_dir` returned `wt/.git`. `scratch_commit` then copies the objects and refs of `wt`, not of the source, and `check_repository` checks the wrong repository for `commondir`/alternates/grafts. Fail-closed in the probe only because the base was absent (`UnknownBase`); if the base commit exists in both repositories the preview is silently built from the wrong one.
2. **Scratch side, preview refused.** The scratch (bare) repository created under a directory whose `.git` is a file (a git worktree or submodule checkout, the usual place for a work root) is created fine, then every `gitsafe.git(scratch, ...)` read raises `UnsafeRepository(".git is not a directory (a gitdir redirect)")` (reproduced: `under-gitfile`). Under a directory with a real `.git`, the same read passes but `check_repository` validates the parent's `.git`, not the scratch.
3. `gitscratch.py:79` calls the private `gitsafe._git_dir`.

Fix, in `gitsafe._git_dir` (owner of the rule): per directory `d`, in git's order: if `d/.git` is a symlink or file, refuse; if it is a directory, return it; else if `d` has `HEAD` (file), `objects` (dir) and `refs` (dir), return `d`; then go to the parent. Make it public (`gitsafe.git_dir`) and have `gitscratch` call that; keep `_git_dir` as an alias if other callers need it. Tests in `test_gitsafe.py`: bare repo under a `.git`-file directory resolves to itself; bare source under a worktree resolves to itself; a worktree's own `.git` still wins over a `HEAD`/`objects`/`refs` in the same directory. Risk of the reorder: a hostile worktree that also contains `HEAD`, `objects`, `refs` is still resolved to `.git` first, as git does, so nothing weakens. Interim: the caller of B3/B4 keeps the work root outside any worktree (state it in the plan).

### m1 (minor, confirmed) — `refs` (and `packed-refs`, `shallow`) of the wrong file type is not refused cleanly

A source whose `refs` is a regular file makes `_Copy.file` collide with the `refs` directory `_init` already made: a raw `FileExistsError` escapes (`d-refs-file/refs`, reproduced), contradicting the module's "errors are value-free and typed" and leaking a path in the message. `dest` is still removed (the `BaseException` handler), so the effect is cosmetic. `packed-refs` or `shallow` as a directory are copied as directories and make git fail later with an unrelated `UnknownBase`/`PatchDoesNotApply`. Fix, in `_Copy.walk`/`_copy_store`: for the four top-level names require the expected type (`refs`, `objects` directories; `packed-refs`, `shallow` regular files) and raise `UnsafeRepository` otherwise; wrap `_Copy.file`'s `OSError` into `ScratchError`.

### m2 (minor, by inspection) — resource caps cover bytes, entries, depth and per-file writes, not time or memory

- The copy phase has no deadline (`TIMEOUT` is per git call); 8 GiB read from a slow or stalling filesystem blocks the caller unboundedly. Add a monotonic deadline checked per chunk/entry.
- Git children get `RLIMIT_FSIZE` only: no `RLIMIT_CPU`/`RLIMIT_AS`. A forged binary-patch `literal 3000000000` was rejected by git before allocating (child RSS 14 MB), so no confirmed memory blow-up; the gap is theoretical.
- `_run` returns stdout whole (`out.read()`, `gitscratch.py:208`); `cat-file commit` of a hostile multi-hundred-MB commit object is read into the Python process (bounded by `MAX_WRITE_BYTES`, 1 GiB). Use `git log -1 --format=%cd --date=raw <full>` or cap the read at 64 KiB.
- Total scratch size can reach copy cap plus 1 GiB per git write; document it or make `MAX_COPY_BYTES` relative to free space.

### m3 (minor, by design) — what lands in the scratch tree is the preview reader's problem

The patch is accepted into the commit with: a symlink entry pointing outside the tree (`s -> ..`, probe `symlink` OK; write-through in the same patch is refused as `PatchOutsideTree`), a gitlink (mode 160000, OK) and a `.gitattributes` with `filter=x` (OK; harmless because no config defining `filter.x` exists and nothing is checked out). `gitscratch` is correct to accept them; B3/B4 must read blobs only with `cat-file`/`ls-tree` through `gitsafe` and treat modes 120000 and 160000 as non-files, never materialise the tree with `checkout`/`archive`-to-disk without `filter=`/symlink handling. Record this as an acceptance line on B3 and B4, not a change here.

### n1 (nit) — intermediate directory modes

`out.parent.mkdir(mode=0o700, parents=True)` gives only the leaf mode 0700; intermediates (`refs/heads` before `refs/heads/feat`) take the umask default. `dest` itself is 0700 so nothing is exposed. Create directories one level at a time or `os.chmod` them.

### n2 (nit) — the typed-error split rests on English stderr

`_OUTSIDE`/`_ABSENT` read git's messages (`LC_ALL=C` is pinned, so locale is safe). A git version that rewords them turns `PatchOutsideTree` into `PatchDoesNotApply`: the refusal itself is git's, so safety does not depend on it. Pin it with the existing parametrised test (already 13 shapes), and run it on each git upgrade.

## Answers to the brief

- **Path escape / `.git` / rename / copy / symlink in the patch.** Refused by `git apply --cached` (no filesystem write exists on this path; `--unsafe-paths` absent): `../`, `.git`, `.GIT`, NTFS `git~1`, absolute, rename/copy from and to outside, delete/modify of `../f`, write through a base symlink and through a symlink the same patch adds. All 13 test shapes pass, plus the same-patch case I added in a probe. Forged base trees with `.git` or `..` entries fail in `read-tree` (typed `ScratchError`).
- **Symlinks in object store and refs.** `lstat`, then `O_NOFOLLOW` on every open from directory descriptors, including the git directory itself; a FIFO swapped in does not block (`O_NONBLOCK` then `fstat`). Source `info/`, `hooks/`, `config`, `objects/info/*` are never read: alternates and grafts cannot take effect even if added after `check_repository` (that check is redundant defence, not load-bearing). Unwanted names are skipped but their directories are still walked, so a symlink anywhere under `objects/` refuses (fail-closed, tested).
- **TOCTOU.** Check-to-open races are closed by `O_NOFOLLOW` on the same descriptors; a swap to a different regular file only changes bytes copied, which git re-validates by object id. A file growing during copy is bound by `MAX_COPY_BYTES`. Destination: `os.mkdir` (fails if it exists, so no symlink is followed), the inside-the-source-git-directory check uses `realpath` on both.
- **Config and attribute injection.** The scratch `config` is written here (`bare`, `protectHFS/NTFS`, object format only); the source's config, includes, `extensions.*` and `info/attributes` are not copied; `-c` hardening and `gitsafe.environment()` apply to every call; `apply --cached` never runs `convert_to_git`. Tests plant 20 settings and 12 hooks, with a non-vacuity test showing they fire under plain git. Remaining content parsed by git: packs, loose objects, refs, `shallow`: parser-bug exposure of git itself, as with any read of the source; theoretical.
- **Hard links.** Copied by content (new inode, `O_EXCL`), never re-linked, so no write goes back to the source; a hard-linked non-object file under an object name was copied and is later just a corrupt object (probe: copy OK, no content echoed). Information disclosure would need the attacker to hard-link a file readable by the build user, and `fs.protected_hardlinks` blocks it for files the linker does not own; theoretical.
- **Identity and date determinism.** Author and committer fixed to `ccg-preview <ccg-preview@invalid>`; date taken from the base's first `committer` line within the header block (a message cannot spoof it; probes with two `committer` lines, a 20-digit date, and `+9999` zone all end typed or deterministic). Same inputs give the same commit id (message, parent, tree fixed). No date from the clock.
- **Executes content from the source.** Nothing found: no checkout, no hook path, no filter, no external diff; `commit-tree` and `write-tree` run no hooks. `PATH` and `LD_PRELOAD` are the caller's, as in `gitsafe`.
- **Mutants (26, 24 killed).** I could not rerun the mutation tool and do not know which two survived. By inspection the behaviours with no direct test are: the `refs`-is-a-file case (m1), `RLIMIT_FSIZE` (`limit`), the nested-bare discovery (M1), directory (not file) swapped for a link between `stat` and `open` (same `_open`, so equivalent), the `>` vs `>=` boundary of the patch cap (equivalent in effect), and the permission of intermediate directories (n1). Of these only M1 and m1 matter; the others are equivalent or cosmetic, so the two survivors are probably in that set. Add tests for M1, m1 and one for the FSIZE limit (a fake git writing past it).

## What is solid

Copying as files instead of running git in the source; allow-listed object names (`_LOOSE`, `_PACK`) so stray files, `.promisor`, commit-graph, `info/` never cross; descriptor-relative `O_NOFOLLOW` opens; value-free typed errors with `dest` cleanup on any exception; `git apply --cached` with a private index; no `shell`; per-call timeout; hand-written bare config instead of `git init` template; fixtures that prove the hostile repository is not vacuous. The suite is green and the byte-identical snapshot of the source after a hostile run is the right oracle.

## Open questions

1. Where will the work root (the scratch parent) live relative to checkouts? M1 decides whether B3/B4 fail in a worktree layout today.
2. Is a total scratch size/time budget wanted beyond the per-call timeout (m2), given previews are client-created on demand?
3. Do B3/B4 readers materialise any tree to disk (m3)? The plan says no; confirm in their acceptance lines.
