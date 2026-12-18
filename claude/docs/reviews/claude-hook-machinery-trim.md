# Review: audit check 19 (devops persona drift) and the `claude/AGENTS.md` "Hook machinery" trim

> **Status:** active · **Owner:** `analyst` · **Tracks:** —

## Scope and verdict

Reviewed the uncommitted `cobb` diff of `claude/scripts/audit-team.sh` (new check 19), `claude/docs/SPEC.md` (§2.4, §12.1) and `claude/AGENTS.md` ("Hook machinery", 3,574 → 2,109 words, whole file), baseline `HEAD`. Root `REVIEW.md` applied; there is no `claude/REVIEW.md`. Out of scope: `claude/docs/reviews/coordination-graph-guard.md`, `cpg/` and other `docs/` changes.

**Verdict: approve with suggestions.** No blocker. One minor defect in check 19 (empty-span false drift), one minor lost-obligation (the rationale/history pointer), and a history-language nit in the carried-over text.

CPG: considered, not relevant — the change is shell, Markdown and spec text; no loaded CPG covers it.

## Item 1: audit check 19

Method: extracted `persona_check` verbatim from the script, drove it against synthetic target/source pairs, and ran the real `sync-persona.sh` (copied into a temp tree) on the same pair to see whether it would change the file. All verified by running.

| Case (target span vs source) | check 19 | `sync-persona.sh` | agree |
|---|---|---|---|
| identical | pass | no-op | yes |
| span has an extra trailing blank line | differs | rewrites | yes |
| trailing whitespace on a line | differs | rewrites | yes |
| span CRLF, source LF | differs | rewrites | yes |
| source CRLF, span LF | differs | rewrites | yes |
| source lacks final newline | differs | rewrites (and glues the last source line onto the END marker line) | yes |
| both span and source carry the extra blank line | pass | no-op | yes |
| duplicated BEGIN | fail, count 2 | exit 1 | yes |
| markers reversed | fail | exit 1 | yes |
| source missing / target missing | fail with a message | exit 1 | yes |
| **adjacent markers (empty span) and an empty source** | **differs (false)** | no-op | **no** |

The compare is byte-exact (`cmp -s` over `sed -n` of the lines strictly between markers), so it matches what the script would write: the script emits `cat persona`, and `sed` re-adds a newline to each span line, so the only normalisation is a missing final newline in the *target* span, which cannot occur because the END marker follows it.

Positive and negative controls, run through the real audit with the seams: unmodified file passes; a mutation on a span line (`AUDIT_PERSONA_TARGET`, line 20) fails; a mutation outside the span (line 12, the header) still passes, as intended; `AUDIT_PERSONA_SOURCE=/nonexistent` and `AUDIT_PERSONA_TARGET=/nonexistent` both fail with a named message. A wrongly set seam therefore cannot pass vacuously. An empty-string seam falls back to the default (`:-`), which is the safe direction.

**Finding 1 (minor, verified): empty span reports drift when it is the correct state.**
`sed -n "$((bl+1)),$((el-1))p"` with `el = bl+1` becomes `N,N-1p`; sed treats an end line below the start as "print line N", so it prints the END marker. With an empty `devops-persona.md` and adjacent markers the check fails while the sync script is a no-op. Unrealistic today (the persona is 80 lines), but the claim "same condition as sync-persona.sh" is false at this one point. Fix: guard `[ "$el" -eq "$((bl+1))" ]` and compare against an empty stream, or build the span with `head -n "$((el-1))" | tail -n "+$((bl+1))"` as the script's own idiom does. Low value; take or leave.

**Finding 2 (nit): no committed test for check 19.** The seams (`AUDIT_PERSONA_TARGET`/`SOURCE`) exist so it can be tested, but no test uses them and SPEC §12.2 lists none; the other new checks (17, 18) have scripts. Acceptable for a ten-line comparison. If wanted, a small script that plants the table's cases would also pin the empty-span case.

**Spec sentences (verified true):** §2.4 now says the sync script "refuses... when a file is missing or a marker is absent, duplicated or out of order" (matches the script's four exits), "nothing runs it automatically" (nothing in `claude/` or hooks calls it; the audit only compares), and check 19 "compares the span with the source without writing, and fails on a differing span or a marker that is absent, duplicated or out of order" (true; it also fails on a missing file, which §12.1's row omits: add "or a file is missing"). §12.1 row 19 reads as stated. The two override variables are documented only in the script header, in the same way as `CLAUDE_AGENTS_DIR`; not a defect. The audit header comment (lines 113-118) matches the code.

## Item 2: `claude/AGENTS.md` "Hook machinery" trim

**Mechanical checks (run).**
- Every wrapper, core and agent path in the new list exists (27 `ls` checks including `selectors.tsv`, `hook-settings.md`, `test-inject-playbook.sh`, the four `*-broad-*` wrappers). The wrapper-to-agent assignments match each agent's frontmatter `hooks:` (architect, analyst, data-scientist, cobb and qa-engineer on the doc-write core under their own wrapper names; the list names the shared core's wrappers only for the ones with a distinct name, which is accurate).
- Pointed-to SPEC sections exist and say what the pointer claims: §3.1 allow list, §3.2 deny list, §3.3 repo-bounded, §4.1, §4.2, §4.3, §5, §6, §7, §8, §10, §12 (`SPEC.md` headings read).
- No line over 700 characters (`awk` bar: no output). The whole file is 2,109 words (bar ~2,500).
- Citations from other documents to AGENTS.md headings: "Git-commit authority" (`audit-team.sh` lines 60 and 324, `tico.md`, `teco.md`, several plans), "docs-only batching", "No attribution footer", "Hook machinery" and "Maintenance rules" all still resolve (heading and bold-lead paragraph intact). `claude/teco/checks/check-coverage.py` and `check-mapping.py` run green (7 playbooks, 591 baseline sentences). No document or check cites a removed phrase (grepped the repo for `AGENTS.md` plus each old bold lead, `Six shared guard cores`, `One project-settings hook class`).
- Intact: the two commit-policy layers, the explicit-path and never-push/reset/rebase/amend rule, the no-footer rule with all three deny entries spelled out, the index-race rule (path-limited commit, "ignores the index for every path it names", stale-`git status` warning), the `wi flush` rule, and the docs-only terminal-state rule.
- The tico consult roster is gone from `claude/AGENTS.md`. Confirmed it survives in `claude/tico/tico.md` (line 44 "Roster", and the grant text at line 181). SPEC §8 states the grant ("the report of a consult it called and accepted") but not the roster; that is fine, the roster is tico's remit.

**Lost-obligation pass (old minus new, rule by rule).** Each dropped item is either a SPEC statement or history/rationale:

| Dropped from old text | Where it stands now |
|---|---|
| Allow-list core: `*/`-doubled globs, explicit allow on match, `on_mismatch` default ask / `pass` only for qa-engineer | SPEC §3 intro (the `*/` rule), §3.1 table and "none where the wrapper passes `pass`" |
| cobb topic-bounded allowlist | SPEC §3.1 `cobb`'s list |
| repo-bounded guard: allow in repo and `/tmp`, ask outside and in `.git/`; prompt-held authoring | SPEC §3.3 (kept, one sentence, in AGENTS too) |
| deny-list contents, `docs/BACKLOG.md` kept escalating | SPEC §3.2 list; the "deliberately" rationale is not stated (nit) |
| Bash guard catalogue (`GRAPH.DELETE`, `FLUSHALL`, volume wipes, `pipeline.sh --reset`) | SPEC §4.1 |
| `guard-broad-bash`: relays ask else allow; `acceptEdits` does not cover Bash; delegated Bash classifier-reviewed independently | §4.2 and §2.3 (the harness-limit sentence); the `acceptEdits` reason is kept in AGENTS |
| dispatch guard: ask-only, missing `subagent_type`, wrong identity on resume | SPEC §5 |
| playbook hook matchers, `SessionStart` `compact|clear`, "held until token" | SPEC §6.1, §6.3 |
| playbook test path and check 16 | SPEC §12.2 rows (`test-inject-playbook.sh`, `check-teco-playbooks.py`) |
| `ensure-environment.sh` contract | SPEC §7 |
| exploitation guard: FR-10, tool names, why not layered on destructive-ops | SPEC §4.3 (tools, `/dev/tcp`); the "different hazard class" rationale is kept in AGENTS |
| settings hook matcher `Write|Edit|Bash` | not in SPEC; it is in `coordination-graph/docs/hook-settings.md` line 48 and README |
| tico's four grants with dates; second layer "does not touch the first" | SPEC §8 table (a)-(d); the "never another agent's in-flight work" sentence is kept |
| ledger `Status` vocabulary behind "terminal state" | SPEC §10 (the full list) |
| "teco's playbook hook holds its first commit only to deliver text" | SPEC §6.1 ("not a permission block") plus §8 |
| "History and rationale: `claude/cobb/kaizen/history.md`, 2026-09-13" | **dropped, no replacement** |

**Finding 3 (minor, verified): the pointer to the footer-rule rationale is gone.** The old text ended the footer paragraph with "History and rationale: `claude/cobb/kaizen/history.md`, 2026-09-13". The new text does not cite where the settled decision lives, and the context-file convention says to cite the home in a clause. SPEC §2.3 states the rule but not why. Re-add a clause citing that file, or cite SPEC §2.3 and `skills/agent-standards/claude-code.md`.

**Finding 4 (minor, verified): history language survives in the new text.** Root `AGENTS.md`'s convention says context files hold no "fixed on `<date>`" / "observed" history. The rewritten index-race paragraph still carries "observed 2026-08-21: an `analyst` review doc swept into a concurrent `qa-engineer` commit" and "(observed: it showed one appended section, the commit shipped three)". Both are carried-over incident anecdotes. The rule they support (path-limited commit, never stage a path you name) stays; the anecdotes belong in `claude/cobb/kaizen/history.md` or the `HISTORY` record. Trim to the rule; this saves about 60 words.

**Finding 5 (nit): the settings-hook matcher is no longer visible from `claude/`.** SPEC §10 does not state `Write|Edit|Bash`; `claude/AGENTS.md` used to. Cite `coordination-graph/docs/hook-settings.md` (already cited) as where it lives; the new text already points there, so this is a take-or-leave note.

**Live-spec and context-file rules.** The new SPEC text (§2.4, §12.1 row 19) states current behaviour only, with no history words, and keeps section numbering. The §12.1 table is not duplicated in AGENTS (AGENTS cites "checks 15 to 19"). "Checks 15 to 19" is a range that is accurate (15 hook registration, 16 playbooks, 17-18 guard tests, 19 persona); but 19 is not hook machinery and 16 is only partly, so "tests and drift checks for all of the above" slightly overstates for 19; nit.

**Audit run.** `bash claude/scripts/audit-team.sh` (full, guard tests included): the only FAILs are `repo: home path leaked` (10 files) and `coordgraph lint`; checks 17 (145) and 18 (323) pass; check 19 passes. Neither FAIL is in the files under review (the diff adds no home path).

## What's solid

- Check 19 matches the sync script byte for byte on every trailing-newline, whitespace, CRLF and marker case tried, fails closed on a missing file, and is read-only.
- The trim removed per-guard behaviour prose whose every behavioural claim has a SPEC home; the retained policy (commit layers, footer rule and entries, index race, `wi flush`) is complete and in the same words as before.
- All inbound citations still resolve and the teco mapping/coverage checks stay green.

## Open questions

None blocking. Should check 19 get a committed test (Finding 2)? Left to `cobb`.
