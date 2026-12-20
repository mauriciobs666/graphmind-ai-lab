# ccg P3 D4 — `teco` seam text (review and test map of an unmerged change)

> **Status:** archived · **Owner:** `analyst` · **Tracks:** C-1001 (P3, D4)

**Scope.** Uncommitted diff of `claude/teco/teco.md` (two new sub-bullets, lines 119-122), `claude/teco/playbooks/ccg-impact-brief.md` (new pointer section), `skills/cpg-analysis/SKILL.md` (new `###` under section 5), `claude/teco/kaizen/history.md`, against `docs/plans/connected-code-graph-p3.md` row D4 (4.4) and 3.4. Author `cobb`; this is the non-`cobb` gate. Root `REVIEW.md` read and applied.

**Verdict: needs changes** (one major that makes the central recipe step non-executable from the text; everything else is minor).

CPG: considered, not relevant — the artifact is prompt/skill prose; every claim was checked against the CLI, scripts and code by running them.

## Findings

### M1 (major, verified by running) — the `ask` step has `"anchor":{"kind":"change",...}`; the elided part is the part a delegate cannot guess, and the natural guess fails
`teco.md:120`, `SKILL.md:315`. The change anchor accepts exactly `{repo, base, head[, mergeBase]}` or exactly `{repo, patch}` (`cpg/clients/common.py:706-713`). The recipe just built a preview with `--repo --base --patch FILE`, so the obvious anchor is `{kind,repo,base,patch}`. I ran it: `ccg ask --overlay abc --request '{"useCase":"review","anchor":{"kind":"change","repo":"r","base":"b","patch":"p"}}'` returns `bad-request: a change anchor holds repo and base and head (...), or repo and patch`. Two further traps are not stated: the `patch` value is the full diff **text** (a JSON string, so the file must be JSON-encoded into `--request`, or `--request -` fed from stdin), and it must be byte-identical to the patch the preview was built from (`common.py:~636`: sha256 match, else `BaseNotBuiltError`, "a patch is held against the preview it was created from"). A delegate reading `SKILL.md` alone is told neither; `bad-request` then gets one retry in `teco.md`'s own rule and a guessed anchor is exactly what `SKILL.md` forbids.
Fix: replace `...` with the real shape in both files, e.g. `"anchor":{"kind":"change","repo":"<repoId>","patch":<the FILE text as a JSON string>}` (no `base`; the same bytes as `--patch FILE`), and name a runnable way to build it (a `python3 -c 'import json,sys;print(json.dumps({...}))'` one-liner piped to `--request -`). Also say what a committed (not working-state) change uses: `preview create --head` plus a `{repo,base,head}` anchor, or say the recipe covers the working state only. Verify by running the sentence against a planted preview, not by reading.

### m2 (minor, verified) — `preview create` prints a JSON object, not "the id"
`SKILL.md:314` ("prints the id"). `Client.preview_create` returns `{"overlay", "changedUnits", "built", "reused", "ttlS", "retired", "seconds"}` and the CLI dumps it (`clients/cli/main.py:171`). The recipe's `ID` is the `overlay` field. Say so (`... | jq -r .overlay` or equivalent), and that `retired` lists previews the cap just dropped (relevant to a second concurrent gate).

### m3 (minor, verified) — failure handling is split and thinner in `SKILL.md` than in `teco.md`
`SKILL.md:316` gives "Exit 5: no review ... exists" only. Exits 3, 4, 6 of the script and every `preview create`/`ask` error (`preview-failed`, `preview-expired`, `bad-request`, 75) are not covered for a delegate that has no `teco.md`; `teco.md:122` says "Exit 5 or any failure", which is the safe reading. Make `SKILL.md` say "any failure of a step: stop and report that no review or preview test map is available; do not substitute prose". Also name `preview-expired` (24 h TTL / cap retirement) as "rebuild, do not guess".

### m4 (minor, verified) — "never a linked worktree" is unsupported and, as far as I ran it, false for the script
`teco.md:120`. I ran `ccg-patch.sh --repo <linked worktree>` on a scratch repo: exit 0, correct base and patch. No source (script header, plan 3.4, code) states the restriction. If the real constraint is that the manifest's clone, which `preview create` reads `--base` from, must be the repository the patch applies to, say that; otherwise drop the clause.

### m5 (minor) — duplication, and the playbook section is delivered to the wrong dispatches
The own-work sentence is in three files and the 1,984 s figure in two (`teco.md:119` and the playbook); the playbook section restates the `Exit 5` line a third time. `selectors.tsv` delivers this playbook only on dispatch to `architect|coder|tdd-engineer|frontend-engineer` (and only when the predicate matches), so the section is injected into dispatches that never run a review, and the playbook itself says "no hook selects these". It costs budget: recomputed `ccg-impact-brief` 5,084 chars + `mutation-testing` 3,257 = 8,341 (the checker prints 8,339) against the 9,000 cap, **661 left**. Suggest dropping the playbook section (the 1,984 s figure already lives in `teco.md`, which the analyst/QA dispatches actually read), or, if kept, keeping only the cited source of the figure. The history entry's "Open" note on a selector row is correct and should stay the owner's decision.

### n6 (nit) — `SKILL.md` step 1 omits what `teco.md` has
The `:`-in-path refusal (exit 6), git >= 2.31 and python3 are in `teco.md` only; `SKILL.md` step 1 has git/python3 but not `:`. Harmless; align if M1 is edited anyway.

## Verified (by running or reading the source)

- (1) CLI surface: `ccg --help`, `preview create --help` (`--repo --base (--head|--patch)`), `preview drop --help`, `ask --help` (`--overlay`, `--request`, `--format`) match the text. Global `--manifest/--work-root/--repo-root` and env `CCG_MANIFEST/CCG_WORK_ROOT/CCG_REPO_ROOT` exist and go before the subcommand. Set-but-empty is `bad-request`: ran `CCG_MANIFEST= ccg ask --request '{}'` -> `CCG_MANIFEST is set but empty` (`common.py:181-185`). Script exit codes 2/3/4/5/6, git >= 2.31, python3, `:` refusal match the header of `cpg/clients/ccg-patch.sh`. Cap 2 (`previews.py:27`, LRU retirement) and 24 h TTL (`overlay.py:49`) hold. MCP: `ask` has no top-level `overlay` parameter, only the request field (`clients/mcp/server.py:104`), so the heading is right. A plain-language review is `not-built` per the server docstring (`common.py:575-580` path); I did not drive it live (no store needed was available; read, not run).
- (2) Own-work sentence present in `teco.md:119` and `SKILL.md:311` (grep); the "no memory/CPU/disk quota" reason matches F1 of `docs/reviews/connected-code-graph-p3-preview-security.md` (no `--memory/--cpus/size=`).
- (3) Reading rules: `existing` rides exactly `showExisting` and `existingCount` counts it (`answer.py` V22, 1268-1276); `stillWired` renders "entry still present in the head" / "no longer in the head" (`render/common.py:450`), matching the text; "not measured" is the renderer's text for a stale/unmeasured run (`render/common.py:443-446,491`, `engine/review.py:129`); `securityNotAnalysed` is true by schema (`answer.py:1244`). Not run against a live review answer.
- (4) Playbook delivery: `python3 claude/scripts/check-teco-playbooks.py` rc 0 ("delivered together: ccg-impact-brief + mutation-testing 8339"); `bash claude/teco/hooks/test-inject-playbook.sh` 26 cells, 0 failed. `audit-team.sh` shows 2 FAILs (home path leaked in 10 files; coordgraph lint); the diff adds no `/home/` line, so they are not from this change, but I did not run a baseline.
- (5) No contradiction with the untouched text: the REVIEW.md precedence line and the CPG freshness bullet are unchanged; "pass verbatim with its stamp" is consistent with the Impact bullet's never-write-"safe" rule. New lines are 397/520/246/210 chars (<700). Entries are additions, not history prose; `teco.md` as a whole (7,388 words) is already far past the ~2,500-word smell, so this adds ~220 words to an existing overrun, not a new one.
- (6) Build time: `docs/test-reports/connected-code-graph-p3-c2-report.md` line 55: "exit 0 after 1,984 s (33 min 4 s wall)". Caveat the text omits: that run was a one-line change with `reused` 1395/1394 units; a bigger change builds more head units, so 33 min is a floor-ish figure, not a bound.

## What's solid
Own-work-only scoping and its reason; exit-code and flag inventory; cap/TTL numbers taken from code not the plan; the "reading a review answer" bullet is accurate and keeps `analyst`/`security-expert` in the loop; the playbook was correctly pared back after the audit hit the 9,000 cap.

## Open questions
None blocking. Decide whether D4's recipe should also cover a committed change (`--head`); the plan row only names `--patch`.

## Pass 2 (re-gate after `cobb`'s fixes)

**Verdict: needs changes** — one new major (N1): the documented request builder is wrong for any patch containing a CR; everything else holds.

**Dispositions.** M1 fixed in shape (anchor is `{kind,repo,patch}`; I built it from a real `ccg-patch.sh` patch on a tmp repo, untracked CRLF file included, and `common.parse_request` accepts it as `review`; the `{repo,base,head}` form also passes; `--request -` on stdin reaches the preview check; but see N1). m2 fixed (`overlay` field; matches `preview_create` return). m3 fixed (any-failure sentence in both files, `preview-expired`/`base-not-built` named). m4 fixed and now true: `gitsafe.git_dir` raises `UnsafeRepository` for a `.git` that is a file (`ccg/gitsafe.py:109-117`). m5 fixed: playbook file is back to HEAD (git status clean); `check-teco-playbooks.py` rc 0, delivered together `ccg-impact-brief + mutation-testing` 7,630 (cap 9,000). n6 fixed (`:` refusal in both).

### N1 (major, verified by computing the hashes) — `newline=""` makes the ask patch differ from the preview's patch
Both files say `open(FILE, encoding="utf-8", newline="")` "keeps CRLF". But the CLI reads the patch for `preview create` with `open(path, encoding="utf-8")` (`clients/cli/main.py:72-80`, universal newlines: CRLF becomes LF; `--patch -` likewise via `sys.stdin.read()`), and the preview records the sha256 of that translated text (`common.py:851`). The ask compares the sha of the anchor's patch (`common.py:635`). On my CRLF-bearing patch FILE: translated text sha `a39bec3f1d08...`, `newline=""` text sha `ffa84fe9b97f...`, so the documented request fails with `base-not-built` for any patch that contains a CR, exactly the case the clause was added for. (I could not run the full ask: no store here, so the sha mismatch is shown by computation against the two code lines, not through a live preview.) Fix: build the request with the same read the CLI uses (plain `open(..., encoding="utf-8")`, drop `newline=""` and the "keeps CRLF" parenthetical), and say that a CR in the patch reaches the preview as LF (a CLI limitation; whether such a preview applies cleanly to a CRLF file is untested), so a patch of CRLF files may fail: report no review rather than retry. Verify by building the request from a CRLF patch and comparing `hashlib.sha256(patch.encode())` with what `Previews` stored for a `preview create --patch` of the same file (needs a store, or a stubbed `_preview_builder`).

### Delegate-only completeness (SKILL.md alone), minor
- `<repoId>` is never sourced: say "the `repoId` of the repository in `cpg/ccg/system.yaml` (`repos[].repoId`)", and that `R` (script `--repo`) is a directory while the anchor's `repo` is that repoId (`teco.md`'s `"repo":R` in the head form reads as the directory).
- Where FILE lives is unstated: a path outside the repository (`$TMPDIR`), removed after `preview drop`, so the next `ccg-patch.sh` run does not include it as an untracked file.
- `preview drop ID` should be said to run on failure paths too (a built preview holds one of the 2 cap slots until its 24 h TTL).
- `teco.md` lists `bad-request` for the Impact answer as "one corrected retry" while the new bullet's failure list omits it and `SKILL.md` includes it; align to the stricter SKILL wording.

Stopping condition not met on N1 alone; with N1 fixed and the repoId/FILE/drop lines added the seam is approvable.

## Pass 3

**Verdict: approve with suggestions.** N1 is closed; no false claim found.

**Dispositions.** N1 fixed: with the committed `_read_patch` (`d2be2f8e`: `newline=""` for a file, `sys.stdin.buffer.read().decode("utf-8")` for `-`), I ran the CRLF-bearing patch (3 CRs) through the documented builder and both CLI read paths: file, stdin and request text all hash to `ffa84fe9b97f` and compare equal; the preview stores `sha256(patch.encode("utf-8"))` (`common.py:851`) and the ask compares the same expression (`common.py:635`). Not run through a live store (none here). Pass 2 minors fixed: repoId source (`cpg/ccg/system.yaml`), FILE outside the repo, head-anchor `repo` is the repoId, `preview drop` on failure paths, bad-request ("no corrected retry here", scoped to this seam, so it does not contradict the unchanged Impact bullet's retry rule).

**Rechecked.** `check-teco-playbooks.py` rc 0, 7,630 chars delivered together (cap 9,000); playbook file has no diff. `ask --help` shows `--overlay`, `preview create --help` shows `--patch`; flags, env vars, exit codes, cap 2, 24 h TTL unchanged from Pass 1. Own-work sentence present once in each of `teco.md` and `SKILL.md`. No `SKILL.md` line over 700; the new `teco.md` lines are 520/700/626/405/275/323/491/649 chars (the second sits exactly at the 700 bound).

**Suggestions (minor, take or leave).** The second new `teco.md` line is at the 700-char smell limit; splitting the gate-flags or script-exit parenthetical into its own sub-bullet keeps it under. The `newline=""` text depends on the CLI fix being present in the checkout the delegate runs; the SKILL wording names that dependency, which is enough.
