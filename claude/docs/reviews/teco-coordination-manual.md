# Review: "How teco works" manual

> **Status:** active · **Owner:** `analyst` · **Tracks:** GAL-F0053

## Scope and verdict

Reviewed `claude/docs/manuals/teco-coordination.md` (untracked) for factual accuracy, clarity and
consistency with `claude/docs/manuals/agent-team.md`, against the shipped `claude/teco/teco.md`,
the playbooks and `selectors.tsv`, the three hook cores, `ensure-environment.sh` and the split's
coordination ledger. Not covered: walking the manual's steps in a live `teco` session (that is
`qa-engineer`'s half).

**Pass 1 verdict: needs changes** (1 blocker, 4 majors). Latest verdict: see Pass 2.

CPG: considered, not relevant — the subject is prompt text and two small hook scripts, read and run directly.

Most of the manual matches the sources. The problems are one set of commands that does not run, and
places where it promises more than the code does.

## Findings

### Blocker

**B1. The "See what's in flight" commands fail as written** (manual, Common tasks). Verified by running.

- `coordgraph` is not on `PATH`: `command not found`. The CLI is
  `coordination-graph/coordgraph.sh` (`coordination-graph/README.md`, Setup).
- Even through the script, `inflight` without the confirmation exits 1 with
  `refusing shared FalkorDB port 6379`.
- `agent-team.md` already has the working form, so the two manuals disagree.

Fix: use `coordination-graph/coordgraph.sh inflight --confirm coordination` and
`... inflight --waiting --confirm coordination` (the latter ran and printed its view), say to run
from the repo root, and mention the one-time `coordination-graph/setup.sh`.

### Major

**M1. The three-block limit is per session, not per brief** ("Two kinds of delivery", flowchart,
"It helps", FAQ). Verified by running the hook with a throwaway state directory: three
non-conforming `architect` briefs were denied, then the fourth and two *unrelated* later briefs all
passed. The counter is a marker per playbook per session (`inject-playbook.sh`, `verdict`), and the
plan says the same ("a predicate class stops holding after its counted bound within a session",
section 1.4). The manual's loop and "if the revised brief still lacks what's needed" read as
per-brief. A reader would believe every brief is checked. In fact, after three blocks the check is
off until compaction, clear or (delegated) re-arm.
Fix: say so in words, and label the diamond "3 blocks already in this session?".

**M2. A verbatim `ccg` answer does not pass the check** (table row `ccg-impact-brief`). Verified.
The text renderer prints `Snapshot <id>, verdict log offset N.`
(`cpg/ccg/render/text.py:27`), but the predicate looks for the literal `snapshotId`
(`selectors.tsv`). A brief containing only that line was denied. The playbook prescribes
`--format text` and pasting the answer verbatim, so the normal, correct brief is blocked.
`test-inject-playbook.sh` feeds a hand-written `snapshotId: 4f2a` (line 250), so it cannot see this.

- Code defect, not the manual's: route to `cobb`. First add a test whose brief is real
  `render_text` output (red today), then widen the predicate.
  `Snapshot \S+, verdict log offset \d+` as an extra alternative matches the printed line and not
  "snapshot the database first" (checked in Python; not run through the hook suite).
- Manual: until that lands, do not say that including the answer lets the brief through.

**M3. "Built, reviewed and in use" is not supported** ("How proven is this?"). No delivery has been
recorded on this machine: every delivery creates a directory under
`~/.local/state/graphmind-ai-lab/teco-playbooks/`, and that directory does not exist
(`XDG_STATE_HOME` unset). This does not cover other machines. The ledger also has more open than
the box says: U5 `in-flight`, U6, U7 and U8 `queued`.
Fix: "built, reviewed and switched on; not yet verified in a live session; some follow-up work is
still open".

**M4. "Writes inside the repository don't prompt you" is false, and the "never" list reads as
enforced.** The project's `.claude/settings.json` has an `ask` rule for
`Edit(**/docs/BACKLOG.md)`, and an `ask` rule still prompts when a hook returns `allow`
(`skills/agent-standards/claude-code.md:459-464`; read, not triggered live). The same file has
`ask` rules for destructive commands. Separately, of the five "will never do" items only the
missing-specialist one has a hook. The rest are instructions to the model (`teco.md`, "No hook
backstops this"). The manual says this about code edits only.
Fix: "Most writes inside the repository don't prompt; a few protected files and destructive
commands still do", and head the list with "These are teco's rules; only the third is enforced by
a script".

### Minor

All read against the sources.

- **m1. "What else the change may touch"** (brief section, playbook table). The impact answer exists
  only for systems `ccg` covers. Otherwise the brief carries just a code-graph freshness line, which
  says nothing about impact (`ccg-impact-brief.md`, first section). Even the answer is never proof
  that nothing else is affected. Also, this check holds *every* brief to `architect` or an
  implementer, including ones for new code.
- **m2. Unit size.** The three-steps/five-files split applies to dependent work only. Independent
  items are deliberately batched as large as the specialist can hold (`teco.md:113`).
- **m3. "The one thing it does itself is a trivial fix."** It also writes the ledger, verifies,
  commits and flips documents to `archived`. Say "the only specialist work it does itself".
- **m4. Start-up.** The environment script is run by hand once per goal in *both* modes, not only
  when delegated (`teco.md:84`). The automatic check does nothing outside this repository, although
  `teco` can be launched in other projects.
- **m5. Playbook delivery.** `delegate-recovery` arrives only if teco sends a message. For a silent
  specialist, a crash notice or a missing file, teco has to open it itself. The integration-time
  half of `mutation-testing` is likewise not pushed.
- **m6. "Just answer. teco resumes the same specialist."** Only within the same session, which the
  paragraph above contradicts for a new one. When teco is delegated, the answer goes to whoever
  called it, who resumes teco.
- **m7. `agent-team.md`** neither mentions playbooks nor links here. `claude/AGENTS.md` asks for that
  manual to change when team behaviour changes. A one-line link is enough.

## What's solid

The playbook table's triggers match `selectors.tsv`; "implementer" is defined correctly. The sample
denial text matches the core's real format. Delivered-once, sibling denials, re-arm on
compact/clear, the delegated default of 40, "only teco gets it" and fail-open all match the code.
The ledger threshold, status values, commit granularity, reviewer table and pause behaviour match
`teco.md`. The history claim that the old techniques file was almost never read is backed by the
plan (1 read in 2,919 calls). The tone suits the audience.

## Pass 2 (2026-12-17)

**Verdict: approve with suggestions.** The blocker and all four majors are resolved in the manual.
Rechecked against the revised text, the `agent-team.md` diff and the ledger.

CPG: considered, not relevant — documentation re-check, no code change under review.

- B1: fixed. Script path, confirmation flag, repo root and setup step are stated; the command form ran in pass 1.
- M1: fixed. Text, flowchart and FAQ say the limit is per session.
- M2: fixed in the manual as a stated known gap. The hook defect stays open for `cobb` (`selectors.tsv` still matches `snapshotId` only).
- M3: fixed. "Not yet verified in a live session"; no delivery state directory exists. See N1.
- M4: fixed. Prompted writes and the one script-enforced rule are stated.
- m1: fixed. Impact answer and freshness line are told apart.
- m2: fixed.
- m3: fixed.
- m4: fixed.
- m5: fixed. See N2.
- m6: fixed.
- m7: fixed. `agent-team.md` links the manual and names playbooks; the target exists.
- Open question (fix the hook first, or publish with the gap stated?): publish with the gap; the hook fix is left for `cobb`.

New, both minor:

- **N1. The status box lists finished work as open.** "Moving the playbooks into the team knowledge
  base" is done: `aae628dd` registers the seven playbooks in `coordination-graph/kb-files.txt`, and
  the ledger has U5 `accepted`. What the ledger still shows queued is U6 (audit check, catalogs),
  U7 (live verification) and U8 (delete the old file). It also notes a manual document deletion and
  one golden rerun left over from U5. Fix: drop the knowledge-base phrase.
- **N2. "The last two" now points at the wrong playbooks** (below the playbook table). The new
  paragraph sits between the table and that sentence and ends on `delegate-recovery` and
  `mutation-testing`. Fix: name them, "`integration-verification` and `review-gates` have no single
  action...".
