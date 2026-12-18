# claude guard and persona defects: implementation review

> **Status:** active · **Owner:** `analyst` · **Tracks:** —

CPG: considered, not relevant — prompt/markdown and a shell sync script, no code graph for `claude/`.

## U-A devops persona drift

Scope: uncommitted diff of `claude/devops/devops.md` and `claude/devops/kaizen/history.md` against HEAD; ruling in `claude/docs/plans/claude-guard-defects-coordination.md`, defect in `claude/docs/reviews/claude-spec-impl.md` F3. Root `REVIEW.md` read.

**Verdict: approve.** No blockers, no majors.

Checks run, all on a scratch copy under the session scratchpad (the real tree untouched):
- **Sync is now a no-op.** Copied the new `devops.md`, `devops-persona.md` and `scripts/` and ran `sync-persona.sh`: `diff` before/after exit 0. Negative control: the same run on `git show HEAD:claude/devops/devops.md` deleted lines 43-46 (diff exit 1), so the check can fail and does reproduce the defect.
- **Moved paragraph byte-equal.** The three text lines of the paragraph (original lines 44-46, `> Beyond this file ...` to `... before calling it.`) compare equal as bytes (python split-and-compare) to the lines now under `## Claude Code specifics`.
- **Nothing else changed.** `git diff -U0` shows exactly two hunks: the 4-line removal and the 4-line insertion (paragraph plus a trailing blank line); `git diff --check` clean.
- **Agent still reads it.** The paragraph sits outside the markers, in the same single prompt body (after `SHARED-PERSONA:END`, under `## Claude Code specifics`), so the Claude `devops` agent loads it; `devops-persona.md` does not contain it, so `tank` does not.
- **`claude/README.md:77` "byte-identical" claim** is now true for the span (sync diff 0 above).
- **Kaizen entry** is accurate: the before/after sync results match what I reproduced; the cited F3 exists.

Nit: the kaizen entry says "4 lines moved"; the paragraph is 3 text lines, the fourth removed line being the `>` spacer, which was dropped rather than moved. Harmless; no action needed.

What's solid: minimal diff, reversible, the fix puts the Claude-only text where the sync cannot delete it.
