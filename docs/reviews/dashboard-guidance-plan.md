# Dashboard problem guidance (plan `docs/plans/dashboard3.md`): plan review

> **Status:** archived · **Owner:** `analyst` · **Tracks:** GAL-F0056 · **Item:** `GAL-F0056`

## Scope and verdict

Reviewed `docs/plans/dashboard3.md` (untracked, so git counts are bounds) against `docs/requirements/dashboard.md` (FR-3, FR-15, AC-13, log of 2026-12-20), the constraints in `docs/reviews/dashboard.md` Pass 4 to 7, `docs/plans/dashboard.md`, `docs/plans/dashboard2.md`, `dashboard/docs/DESIGN.md` (§2, §5.3, §12) and the code it touches (`model.py`, `compose.py`, `registry.py`, `checks/drift.py`, `probe_resp.py`, `probe_mcp.py`, `probe_http.py`, `coordination.py`, `web/app.js`, `style.css`, `tests/test_web_page.py`). Root `REVIEW.md` applied. No dashboard, no shared service, and no write command was run. Attacks ran on scratch copies (`/tmp/claude-1000/s/633203830962/scratchpad/q/t.py`). Not reviewed: the table's wording beyond fact and safety (the product owner reads it), and ratchet code (not written yet).

**Verdict: needs changes.** One blocker, five majors. The design direction is sound: the `paths` field is the right fix, the quoting scheme survived every attack I ran, and the product owner's `--confirm coordination` correction is confirmed. The blocker is a producer/validator mismatch that turns an odd file name into a coordination outage. The majors are test-strategy and advice-safety gaps that are cheap to close in the plan.

CPG: considered, not relevant — no CPG exists for `dashboard/`; this is a plan review with execution probes.

## Findings

### Blocker

**B1. The producer's "whole path" test is weaker than the model validator, so one odd file name raises inside `collect_drift` and takes down the whole `coordination` source (§1, G1). Verified by running it.**
`drift.py` would qualify a path when `plain(path, 200) == path` (§1). The `Finding` validator then demands `isprintable()` and raises `ValueError` otherwise. `plain()` strips only ANSI sequences, C0/C1 and the `_INVISIBLE` set, so other format characters pass it unchanged. Run in `dashboard/.venv`: `'a\u00adb.md'` (soft hyphen, common in pasted text) gives `plain(p,200)==p` and `p.isprintable()==False`. The same holds for any Cf, Co or Cn character and for a lone surrogate from a non-UTF-8 file name. `Finding.__post_init__` raises, `CoordinationCheck.run` catches it, and both Waiting and Execution show `coordination ... unexpected` for as long as that file stays drifted. The plan's test (6) lists "bidi", which `plain` already strips, so it never reaches the validator. The plan has no case that catches this.
Second half: for the Waiting variant `_state(d)` is never called (`drift.py:81` uses `d.state`), so "`_state(d)` has no `parse-error`" cannot be implemented as written there. A parse-error file would get a command. `_state` also logs a warning on every call.
Fix: one `_whole(d)` predicate in `drift.py` shared by both findings, which does everything the validator does (non-empty, at most 200 characters, `isprintable()`, `d.note` not starting with `does not parse`, `plain(...) == path`). Better still, have the validator and the producer import the same function from `model.py`. Add `Finding.create(..., paths=...)`, which the plan omits. Add G1 cases for U+00AD, a private-use character and a lone surrogate, and for a Waiting parse-error file. Each must be absent from `paths` and must not raise.

### Major

**M1. The AST ratchet is a bound with no planted-axis test, and the plan's source mapping fails for two of its producers (§2, G2 test 1). Verified by reading every producer.**
REVIEW.md requires one planted X per composition axis for an AST-enumerating guard. The plan names mutants for the page, none for the scan. The call shapes it lists miss real producers:
- `probe_mcp.py` `run()` calls `unhealthy_result(SOURCE, "unexpected", ...)`, and `unhealthy_result` is not in the plan's list.
- `SourceUnreadable("graph-unreadable")` and `("registry-unreadable")` are raised in `checks/drift.py:55` and `checks/blocked.py:197`. The plan maps a reason to a source through `type(check).__module__`, which gives `dashboard.checks.coordination` for `CoordinationCheck`, so these two never map.
- `RespProbe` serves both `falkordb-dev` and `ccg-falkordb`, so one module maps to two sources.
- Variable reasons (`ProbeFailure(self._exit_reason(), ...)`) are fine only because the classifier functions are scanned.
Fix: state a static module-to-source table (`probe_resp` to {falkordb-dev, ccg-falkordb}, `probe_http` to falkor-chat, `probe_mcp` to cypher-mcp, `coordination`, `blocked`, `drift` to coordination, `scheduler` to every source for `timeout` and `unexpected`) and check it against `registry.build_checks`. Add the shapes `unhealthy_result`, `CheckResult(..., unreadable=...)` and `return "<reason>"` in the classifiers. Require planted mutants: add `self._fail("loading", ...)` to a copy of `probe_http` (red); add a reason through each of the other shapes (red); a producer in an unscanned shape is named as a known bound. The wildcard keys (`finding:*|unexpected`) need an explicit case in "each table key must belong to the enumeration", or that clause fails on them.

**M2. Nothing pins the content of the entries that AC-13 names, and the derived oracle reads the table from the page it checks (§2, §6).**
- "Shows three sentences iff the pair resolves to a table entry": the test can only learn which pairs have entries from `Guidance` itself. The deleted-entry mutant is fine (it plants its own expectation). On the unmutated tree the oracle cannot fail on a wrong or missing sentence, only on a missing producible key (via the ratchet).
- Nothing in §6 asserts AC-13's two named examples. `ccg-falkordb|refused` must name `cpg/infra/ccg-falkordb.sh up` and a rebuild. `graph-drift` must give `coordination-graph/coordgraph.sh sync --confirm coordination '<path>'` for each of the four states.
- No test checks that every repo path and flag that the table's commands name actually exists. A rename of `ccg-falkordb.sh` would pass.
Fix, three small tests: (a) in Python, assert the two named rows contain the independent literal strings above; (b) extract every `*.sh` path from the table text and assert the file exists and is executable; (c) for the sync round trip, also pass the shlex-split arguments through the real parser, `coordgraph.cli.build_parser().parse_args(...)`, which I ran: every hostile name returned `paths == [name]`, `confirm == "coordination"`, and `-x.md` and `--confirm` exit 2. That makes the leading-`-` rule empirical, not asserted.

**M3. Two table rows give advice that can destroy data, and one claim is false for the case it covers (§4). Verified against the README and the live config.**
- `finding:ccg-falkordb|timeout` offers `down --force` then `up`, which wipes the store. A 3 s PING timeout on a busy single-threaded server is the normal symptom of a build or a heavy `raw_query` (`cpg/infra/README.md`: `raw_query` can still stall or kill the instance; `down` refuses a non-empty keyspace exactly because it may belong to another step). Offer only `status` and "wait" for `timeout`. Keep the wipe path, in words with the precondition, for `bad-reply` when `status` reports drift (README: `status` exits non-zero when drifted).
- `finding:falkordb-dev|timeout` says "restart the container; its data is kept", and `refused` says "its data is kept between restarts". Read-only `CONFIG GET` on the live instance returned `save 3600 1 300 100 60 10000` and `appendonly no`: RDB snapshots only. A graceful stop saves, but the case this row covers is a hung process, which Docker kills after its grace period. Writes since the last snapshot (up to an hour) are lost, and chat and the coordination graph live there. Say "data is kept up to its last save; a hung container may lose recent writes".
- `⚑` on those rows is right, but the sentence the page shows is the product's voice, not a flag. Do not ship either sentence until reworded.

**M4. The plan's own guidance text trips the static guard it adds `guidance.js` to (§3, §4). Verified by running the real `GUARDS` regexes over all 36 table rows.**
Row `finding:falkor-chat|bad-reply` contains `http://127.0.0.1:8200`, which matches the `external url` guard (`https?://`). With `guidance.js` in `ASSETS`, G2's done-condition is unreachable as written, and the cheap way out is weakening the guard. Reword the row to "default `127.0.0.1` port 8200", or state that the URL is assembled in code. The same sweep found no other hit.

**M5. Existing tests that break are understated, and a missing `guidance.js` takes the whole page down (§3, G2). Verified in `tests/test_web_page.py`.**
- §3 names only banner-text tests. The following also change: `test_unreadable_areas_show_a_problem_notice_never_nothing` (line 582) compares the exact notice `textContent`, which includes collapsed `<details>` content; the `li.textContent` read at line 1023; the "first `details`" selectors at lines 547, 566, 576, 814, 831, 837 and 1420 (notices precede findings in an area, so the first `details` becomes a notice); the exact static-request allowlist at lines 654-660, which lacks `/static/guidance.js`.
- `app.js` would call the global `Guidance`. If the asset is missing (404, stale deploy, a bad file in `DASHBOARD_TEST_WEB_DIR`), `render()` throws a ReferenceError, and `refresh()` catches it and replaces the data with `unexpected reply`: all problems vanish for a guidance-only fault. §2 covers a malformed entry but not an absent or throwing module. Require `typeof Guidance` and a `try/catch` inside the render call that returns the fallback node, and test it with a web dir lacking `guidance.js` (rows still render, fallback shown).
- Also say that the existing typography test (line 1350) must expand the new `<details>` before measuring `.cmd`, and keep its `len(fam) == 1` as `== 2`, not drop it.

### Minor

**m1. Command rendering hardening (§1, §3). All shell attacks passed; these close the remaining gaps.** I generated `'<name>'` with the plan's rule and ran it through `bash`, `dash` and `sh` plus `shlex` for 35 names: `;`, `'`, `\'`, `''`, `$(touch X)`, backtick, `$HOME`, `*`, `?*[a]`, `~`, `a=b`, ` (`, `!`, `{a,b}`, `#`, `&|<>`, trailing space, a name that is only a quote, newline, tab, NUL-free C0, U+2028, bidi, a 5000-character name. Every one produced exactly `sync --confirm coordination <name>` as separate arguments and no file was created (Appendix). What remains:
- JS `String.replace("'", ...)` with a string pattern replaces only the first quote, and a `$'` in a replacement string is special. Add two mutants to G2 test 3: a first-quote-only builder and a builder with a different replacement; both must go red on `a'b'c`.
- `<code class="cmd">` uses the default `white-space: normal`, so Chrome's copy of selected text can collapse repeated spaces. The server drops such names today, but the command element should carry `white-space: pre-wrap` so copy equals the DOM text. Check in the real browser whether `user-select: all` on a block adds a trailing newline (it would execute on paste); the plan's test 3 reads the DOM, not the clipboard.
- The denylist cannot be proved complete; the allowlist is simpler. Repo paths are letters, digits and `._-/ ()+@,=`. Reject everything else with `Unicode \p{C}`, `\p{Z}` except U+0020, and `\` (fish treats `\\` and `\'` inside single quotes as escapes). The plan's "set in §7 `strip_controls`" is a regex of 4 ranges and misses Cf characters such as U+00AD that `isprintable()` rejects server-side. Say the JS check uses `\p{Cc}\p{Cf}\p{Cs}\p{Co}\p{Cn}\p{Zl}\p{Zp}` and non-space `\p{Zs}`. Its length rule should count code points, not UTF-16 units.
- ESC-based paste attacks (bracketed-paste terminator `\x1b[201~`) are already stopped twice: `plain()` removes the whole sequence, the page rejects C0/C1. Put that case in the corpus.

**m2. Remainder guidance has a verified better command (§4 `graph-drift`).** `sync_changed` (`coordgraph/sync.py:148`) syncs every covered file whose hash or parser version differs and does not prune, so `coordination-graph/coordgraph.sh sync --changed --confirm coordination` heals `changed`, `unsynced` and `stale-parser` in one step; only `gone` needs `--all` or the single-path form. "Run `drift`, then sync each" is tedious after a parser bump, which marks every file `stale-parser`. This is inferred from reading, not run (it writes). Offer the fixed `--changed` line in the words for the over-20 remainder, or say why not. `coordination-graph/README.md` line 64 ("hash moved") understates it.

**m3. Banner and notice UI details (§3).**
- `render()` restores focus by searching `root.querySelectorAll('details')`, and the banner is outside `#areas`. While the data is stale `signature()` changes every poll (rounded `ageS`), so the banner is rebuilt every 10 s and a keyboard user who opened it loses focus. Search `document`.
- CSS: `.finding summary, .notice` share the grid and the marker rule only for `.finding`; a `<details>` notice needs the same rules or the row layout breaks. Name them.
- New disclosure glyphs are `::before` content: REVIEW.md's computed-style rule applies. G2 test 7 must read pseudo-elements, with a planted low-contrast glyph mutant, for the notice and banner markers and any `.cmd::before`.
- The plan keeps `role="alert"` on the banner; check by test that guidance in a closed `<details>` is not announced and that opening it does not re-announce the bar.

**m4. Table sentences to correct (§4, facts verified against code and scripts).**
- `cypher-mcp|refused` says "cannot reach FalkorDB, run `start_falkordb.sh -d`". `refused` is also "GRAPHS listed no graph" (`probe_mcp._pick_graph`) and any wrong host or port in `.mcp.json` (`FALKORDB_HOST=host.docker.internal`). When `falkordb-dev` is healthy the advice fails with a container-name conflict. Add "if `falkordb-dev` is healthy, check `FALKORDB_HOST` and `FALKORDB_PORT` in `.mcp.json`".
- `banner:stale` says "the dashboard restarts itself after about two minutes". The process exits after 120 s (`server.EXIT_AFTER_S`); only a systemd unit restarts it, and `deploy/dashboard.service` is never installed by code. Say "if it runs as a service". Same condition for `systemctl --user status dashboard` and `journalctl` in four rows.
- `falkor-chat|refused`: `start_server.sh` also starts FalkorDB if needed, creates or updates `server/.venv`, and seeds the demo agent and workflow (idempotent), then runs `uvicorn --reload` in the foreground. "Leave that terminal open" is right; name the seeding so the owner is not surprised.
- `falkor-chat|timeout`: the 4 s limit also covers a connect that never completes, so "accepted the connection but" is wrong.
- Rows that name an agent (`ask the architect`, `answer it to teco`, `ask graph-dba`) re-state "who is responsible", which the stakeholder dropped (log, 2026-12-20, "Should 'who is responsible' be shown?"). They read as fix steps, so keep or drop is a product-owner call; flag it. For `graph-unreadable`, `coordgraph.sh rebuild --confirm coordination` is the documented flag-only command (README "The shared instance"); words are still the right choice for a wipe-class write, but the row can name it.
- Not read-back by the stakeholder (log: "your call"); the ⚑ rows must carry the product owner's sign-off, so G6 should record who approved them.

**m5. Plan hygiene.**
- Header: `Extends: dashboard.md` only. §3 and §7 depend on the restyle invariants of `docs/plans/dashboard2.md` (one font family, six sizes, 4 px), so cite it. `dashboard.md` needs an `Extended by:` pointer for this plan.
- The AC-13 `--confirm` correction appears in §1 and again in §7, and the tiered "verified" paragraph reads as review text; keep the fact once, in §1, and let §7 cite it (growth-stops: no growth yet, this is a first draft).
- G1 sets the validator limit (20) in `model.py` and the producer limit in `drift.MAX_LISTED`; one constant.

### Nit

- Table keys come from server strings; a plain object lookup is safe only because every key starts `finding:`/`notice:`/`banner:`. Use a `Map` or `Object.hasOwn` so that stays true.
- The G1 fixture `state_drift.json` needs a name with a soft hyphen (see B1).

## Answers to the brief's specific questions

1. **Page-only parse cannot tell whole from altered: confirmed, with counterexamples.** I ran `plain()`. `a  b.md` comes back as `a b.md`, and a 210-character name is cut at 200; both then carry a valid-looking ` (state)` suffix. `a; b.md` is whole, but a split on `"; "` yields `b.md (changed)`, a file that does not exist. A name of exactly 200 characters is indistinguishable from a cut one. The Execution list never cuts mid-entry (`drift.py:61` stops before an entry that does not fit); the 600-character mid-entry cut is Waiting-only, as the plan says. In the other direction a path containing ` (` can be parsed correctly with a suffix regex, so that case alone does not force a server field. **`Finding.paths` is minimal and safe** apart from B1: read-only data, no redaction change (paths are never redacted, `plain` is not `redact`), and it leaks nothing the clipped text did not carry. It can list a qualifying path beyond the 20th entry or the 600-character clip that `files` hid, but each is a repo-relative name from the same source and at most 4,000 characters in total. Conditional emission keeps `state_golden.json` byte-identical (zero `graph-drift` rows in it; `state_kinds.json` and `state_problems.json` hold drift rows and are regenerated or hand-held as the plan says). `schemaVersion` stays 1 honestly if DESIGN §2's `Finding` line says `paths` is optional and graph-drift only.
2. **Commands.** `coordgraph.sh sync '<path>'` without `--confirm` refuses: I ran it with a nonexistent path and got `sync: refusing shared FalkorDB port 6379` (it refuses before connecting; `drift` does the same). `coordgraph.sh sync --help` lists `--confirm GRAPHKEY`; `store.require_ephemeral` and README "The shared instance" agree. **The plan is right and AC-13's text is wrong.** Verified: `cpg/infra/ccg-falkordb.sh up|status|down [--force]|reset-p0 --yes` (usage printed, `status` run: container `exited`); `create_users` has no CLI (`cpg/README.md` step 2) and `refresh` runs from `cpg/` with `CCG_SYSTEM`, so "words" is right; `start_falkordb.sh -d` exists (uses `--rm`, named volume); `start_server.sh` has no flags; `cypher-mcp/build.sh` is idempotent; `down --force` exists and is a wipe, and "words only" is correct for it (but see M3 for the two rows that still lead to it).
3. **Quoting scheme: no injection found.** See m1 and the Appendix. The rejection list is complete for what reaches a shell, because the quoted form is safe for every byte except NUL and the characters that break a terminal (C0, C1, DEL, line separators), which are rejected. What is not complete is the JS definition (m1: use `\p{C}` classes).
4. **Keying and coverage.** Producible pairs, by reading every producer, match the table: `falkordb-dev` and `ccg-falkordb` {timeout, refused, bad-reply, loading, unexpected}; `falkor-chat` {invalid-config, timeout, bad-reply, refused, http-5xx, unexpected}; `cypher-mcp` {timeout, refused, bad-reply, image-not-built, docker-unreachable, command-changed, invalid-config, unexpected}; `coordination` notices {graph-unreadable, registry-unreadable, timeout, unexpected}; every source `no-fresh-result`. I found no producible pair without a row, so the ratchet can pass. See M1 and M2 for why the proof is weaker than stated. "No entry gives the fallback, never empty" is enforceable (the test and the try/catch of M5).
5. **UI.** `<details>/<summary>` passes the AC-13 selector check (no button, form, onclick, role, href). The monospace stack on `.cmd` conflicts with no requirement: "one font-family" is a design invariant of `docs/plans/dashboard2.md` and DESIGN §12, not a line of AC-11/12 or FR-13. So AC-13 needs no typography amendment; only DESIGN §12 and the typography test change. No request on expand is by construction; the CDP test (test 6) must also extend line 656's allowlist. See m3 for focus, CSS and pseudo-element points.
6. **Table sentences.** See M3, M4, m4. The remainder were accurate against the code and scripts. Rows that name a repo script that exists and behaves as stated: `ccg-falkordb.sh up` and `status`, `start_falkordb.sh -d`, `build.sh`, `coordgraph.sh drift`.
7. **Plan quality.** Steps, owners and done-conditions are concrete, and G1 before G2 is right. Missing: `Finding.create(paths=)`, the content tests (M2), the ratchet mutants (M1), the absent-module test (M5). Deltas needed in AC-13 (for `tico`, requirements not edited here):
   - The sync command is `coordination-graph/coordgraph.sh sync --confirm coordination '<path>'`.
   - "Received whole" is no longer "carries its `(state)` suffix and is not the clipped last entry"; it is "the server states the path was carried unaltered (printable, at most 200 characters, not a parse-error file)". The 600-character clip applies to the Waiting variant only; the Execution list never cuts an entry. A path containing ` (` that is whole gets a command, which the current text does not say.
   - Drop the proposed typography amendment: nothing in the requirements fixes a font family. If the stakeholder wants a monospace command, say so in FR-15; otherwise it is a design choice recorded in DESIGN §12.
   - The `ccg-falkordb` example should say `refused`, which it does; keep it.

## What is solid

- The `paths` field, validator, and "page builds commands only from `paths`" rule.
- The decision to use a second quoting layer on the page and reject leading `-` and `/`: argparse really does read `-x.md` as an option (exit 2).
- Fixed commands as literals with no interpolation, no `--all`, and no wipe command as selectable text.
- The distinct notice/banner/finding keys and the fallback line, verbatim from the log.
- Tests listed for no-control, no-extra-request, contrast and round trip, each with a positive control.

## Open questions

1. Is the owner content with the agent-naming rows (`architect`, `teco`, `graph-dba`) given the dropped "who is responsible"? Recommend: keep, they are the next action, not an owner field.
2. Should the over-20 remainder name `sync --changed` (m2)? Recommend yes, as words.
3. Does `tico` want to amend AC-13 once (the three deltas in Answer 7) before G4?

## Appendix: shell attack results

Builder: `"'" + name.replace("'", "'\\''") + "'"`. Harness: `prog() { for a in "$@"; do printf '%s\0' "$a"; done; }`, then `prog sync --confirm coordination <quoted name>`, run with `bash -c`, `dash -c`, `sh -c` in an empty temp directory; assert the NUL-separated arguments equal `sync, --confirm, coordination, <name>` and the directory stays empty. 35 names (listed in m1), including a 5000-character name, a bare `'`, `''`, `'\''`, `a'b'c;touch X;'`, `$'\n'`, tab, newline, C1 `\x85`, `\x1b[31m`, U+2028, U+202E. Result: 0 failures in `bash`, `dash`, `sh`, and `shlex.split` returned the name for all. Not covered: an interactive terminal's paste handling (no tty here; the C0/C1 and ESC rejections are what protect it), `zsh` and `fish` (not installed; `fish` differs for `\` inside single quotes, see m1).

## Pass 2 (`docs/plans/dashboard3.md` revised in place; 139 lines)

Re-read the whole revised plan. Re-executed: the predicate logic on U+00AD, a private-use character, a lone surrogate, two spaces, `a; b.md`, `x (y).md`, `-x.md`, a backslash, 200 and 201 code points; the real `GUARDS` regexes over the 36 table rows; `coordgraph.sh rebuild --help`; an existence and executable check of every `*.sh` path in the plan; the README on `rebuild`. No write command, no shared service touched.

**Verdict: approve with suggestions.** No blocker. Two minors and three suggestions below should be folded in at the same pass; none needs a re-review except N1 and N2 if the architect restructures the table.

### Dispositions of Pass 1

- **B1 fixed.** `is_whole_path` (non-empty, at most 200 code points, `isprintable()`) lives in `model.py` and `_whole(d)` calls it plus `plain(...) == path` plus `d.note` parse-error, for both findings. Re-run: U+00AD, U+E000 and `\udcff` all give False; `x (y).md`, `a; b.md`, `-x.md`, a backslash and a 200-code-point name give True; two spaces and 201 code points give False. G1 test 7, 8, 9, 10 cover them, and `Finding.create(paths=)` is in. Consistent with the JS set: Python `isprintable()` rejects exactly Cc, Cf, Cs, Co, Cn, Zl, Zp and non-space Zs, which is the JS reject class, so JS is a superset only for `\`, leading `-` and `/` (deliberate). A Unicode-version skew errs on the safe side (the older table rejects more).
- **M1 fixed in substance.** The module-to-source table (checked against the registry), the added shapes (`unhealthy_result`, `unreadable=`, classifier returns, `SourceUnreadable` in `blocked`) and one planted mutant per shape are in; wildcard keys are checked against "some enumerated source × that reason". Residual points in N3.
- **M2 fixed, one defect in the pin.** Literal pins, the `*.sh` existence check and the real `build_parser().parse_args` round trip are in. See N1.
- **M3 fixed.** `ccg-falkordb|timeout` now offers wait and `status` and "do not restart while a build may be running"; `down --force` appears only in the `bad-reply` row, in words, behind "only if it reports drift and nobody is building". Both `falkordb-dev` rows now say data is kept only up to the last save.
- **M4 fixed.** The `falkor-chat|bad-reply` row now reads "default: this machine, port 8200". The real `GUARDS` over all 36 rows report no hit, and test 9 pins it.
- **M5 fixed.** §3 lists the affected tests (582, 1023, the first-`details` selectors, the allowlist, banner text, typography `== 2`), and §1 adds the `typeof Guidance` guard, try/catch and a missing-module mutant.
- **m1 fixed** (global replace with a function replacer, `pre-wrap`, `\p{C}` classes, code-point length, `\x1b[201~` in the corpus, two quote mutants); **m2** fixed (`sync --changed` named in words, with the `gone` caveat; same fact stated in §1 and in the row, see N5); **m3** fixed (focus restore on `document`, `.notice summary` CSS, pseudo-element contrast with a planted glyph, announcement test 8); **m4** fixed except the agent names (N4); **m5** fixed (`Extends` both plans, one `MAX_PATHS`; the `--confirm` fact is stated once in §1 and cited in §7; the `Extended by:` pointer on `dashboard.md` is a header edit that G6 or `architect` must make, not checked here).

### Answer on the agent-naming ruling

The plan does **not** yet reflect it. Four rows still name an agent: `notice:coordination|graph-unreadable` ("ask `graph-dba`", ⚑A), `finding:coordination|question` ("answer it to the coordinator (`teco`)", ⚑A), `finding:coordination|unplanned-requirement` ("Ask the architect to plan it", ⚑A), and the `⚑A` legend itself (§4 preamble) which still frames keep-or-drop as open. I see no reason against the ruling. Suggested rewording, each checked against the code and README:
- `graph-unreadable`: drop "ask `graph-dba`"; the verified command already carries the fix: `coordination-graph/coordgraph.sh rebuild --confirm coordination` (README line 118: `rebuild` bootstraps, force-replaces every covered source and prunes; `--dry-run` is an offline validation, verified by `--help`). Because it writes the shared graph, keep it as words, not selectable text.
- `question`: "Read the question in the details and answer it on the ledger shown"; `unplanned-requirement`: "A plan is needed for the requirement shown in the details". Delete the `⚑A` marker and legend.

### New findings

- **N1 (minor). The `*.sh`-exists pin as written fails on a real row.** The `command-changed` row contains `$CLAUDE_PROJECT_DIR/cypher-mcp/docker-run.sh`; my existence sweep over the plan reported it as non-existent because the token is `CLAUDE_PROJECT_DIR/cypher-mcp/docker-run.sh`. The extractor must resolve or skip `$CLAUDE_PROJECT_DIR/` (resolve to the repo root; `cypher-mcp/docker-run.sh` exists and is executable). Plant a renamed script as the mutant.
- **N2 (minor). The plan never says which table text becomes a `<code class="cmd">`.** §3 says "zero or more" `.cmd`, §4 says commands "appear as the page shows them", but a cell is prose with embedded commands. The rule "`down --force` is never selectable text" and the stakeholder's "selectable text only" for commands cannot be tested until the entry shape separates words from commands (for example `{means, fix: [text | {cmd}], why}`). Add that shape and one test: no `.cmd` text contains `--force`, `reset-p0`, `rebuild` or `down`, with a planted violating entry as the mutant.
- **N3 (suggestion). Ratchet residuals.** The planted new reason must not be one a wildcard already resolves (`unexpected`, `timeout`, `no-fresh-result`), or the mutant cannot go red: say so (use `loading` on `probe_http`, as written). `scheduler.py` stores its reasons through `self._store(source, "timeout")` and `self.outcome = "unexpected"`, shapes not in the scanned list; the plan hard-codes "timeout and unexpected" for it, which is fine, but add it to the named bounds in the test docstring.
- **N4 (above): agent names remain.**
- **N5 (suggestion). Plan hygiene.** §4's closing line "Rows `drift` and `question` etc. show their details above the guidance as today" is garbled; reword or drop. §1's "Verified against the repo" paragraph reads as review evidence and repeats the `sync --changed` claim that the `graph-drift` row also carries; keep the claim once (the row) and cite the file. Neither is growth beyond new scope.

### Growth-stops check (plan not yet archived)

The plan grew from 135 to 139 lines but replaced text throughout: the added words are new scope the findings required (shared predicate, content pins, ratchet shapes and mutants, the `typeof` guard, the broken-test list). It states the current design only; there is no finding-to-resolution table or disposition list (the one pointer to this review in the preamble is a citation). Restated facts: the `--confirm` correction was condensed to one place; the `sync --changed` fact is in two (N5). No restated history.

### Cross-checks between the fixes

- Shared predicate vs JS set vs round trip: consistent as above; the round trip's accepted names (leading `-` excluded, `/` excluded, backslash excluded) match what the real argparse accepts (Pass 1: every non-dash hostile name parsed to `paths == [name]`).
- Table vs external-URL guard vs no-`down --force`-as-command: the guard sweep is clean; `down --force` survives only as words in the `bad-reply` row, which is why N2 matters.
- Ratchet mutants vs wildcard keys: addressed by N3.

### Proposed REVIEW.md lines

None.
