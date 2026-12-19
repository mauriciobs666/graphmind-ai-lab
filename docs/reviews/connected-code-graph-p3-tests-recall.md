# Review: connected code graph P3, closing the AC-14 recall debt (D-9), plan gate

> **Status:** active · **Owner:** `analyst` · **Tracks:** C-1001 (P3 C, AC-14, D-9)

## Scope and verdict

Reviewed `docs/plans/connected-code-graph-p3-tests-recall.md` (untracked at review time) against `docs/test-reports/connected-code-graph-p3-c2-report.md` §6 and §11, `docs/plans/connected-code-graph-p3-test-map-rework.md` §2, `docs/plans/connected-code-graph-p3.md` §3.3, the decision log of `docs/requirements/connected-code-graph.md` (AC-14 text at line 421; the 2026-12-19 AC-14 entry at line 842), `cpg/ccg/engine/tests_map.py`, `cpg/ccg/answer.py` (V20, V21, constants), `cpg/ccg/render/common.py`, `cpg/ccg/engine/review.py`, `cpg/ccg/schemas/answer-v1.schema.json`, `cpg/importers/coveragepy/` (`__init__.py`, `run_coverage.sh`), and the launchers in `llm-gateway/tests` and `model-bench/tests`. Root `REVIEW.md` applied (no component `REVIEW.md` exists under `cpg/`). First draft of a plan, so the growth-stops check has nothing to compare; the plan states current design and cites findings by ID only, and I found no restated spec content.

**Verdict: needs changes.** Three blockers (B1 to B3), five majors. The structure (window first, measure, disclose by typed notice, fresh sample as closing evidence) is sound; the defects are in the child-measurement mechanism as specified, the gate's classification, and a requirement re-scoping that is not the architect's to make.

CPG: considered, not relevant — the ccg store was unreachable (store-error) per the brief; every claim below was read from source with grep, or probed on a scratch venv.

## Findings

### B1 (blocker, verified by probe): the child hook as specified does not measure the launchers that motivate it

`llm-gateway/tests/service_launcher.py:31,38` and `holder_launcher.py` end the same way: `signal.signal(signal.SIGTERM, lambda *_: service.stop())` (replacing the handler coverage's `sigterm = True` installs at `process_startup`), then `service.serve_forever(); service.close(); os._exit(0)`. `os._exit` skips `atexit`, where coverage saves. The plan's rcfile (§2.3 step 1: `parallel = True`, `sigterm = True`) therefore writes **no data** for these children. Probe (coverage 7.18.0 in `/tmp/claude-1000/s/545725601446/scratchpad/rv`, `.pth` hook, `env={"PATH": ...}`, a launcher with its own SIGTERM handler and `os._exit(0)`, stopped by `terminate()`): the plan's rcfile left only the parent's (empty) data file; adding `patch = _exit` to the rcfile gave a child data file with `launcher.py` and `mod.py` lines. The plan's U2a toy child is a plain script with no handler and no `os._exit`, so it would pass while the real `test_service.py` children (about 43 of the 59 llm-gateway misses) stay unmeasured and fall into "disclosed" through class P.
Fix: add `patch = _exit` to the child rcfile; make the U2a toy child have the launcher's shape (own SIGTERM handler, `os._exit`); add a U2b/Q-side smoke that a real `test_service.py` run produces a data file for a `service_launcher.py` pid. Name the mutant: drop `patch = _exit` and the smoke goes red.

### B2 (blocker for recording "met", verified): the plan reverses a stakeholder decision and pre-commits the re-scoped reading

The 2026-12-19 decision (line 842) closed AC-14 "met in part", stated "P3 does not design out-of-process coverage measurement" and carried the cap lister and the measurement design to P5. This plan pulls both into P3, and §2.5 / Q1 records the row "**met**" on "M1 = 0 plus M3 <= 3 %". AC-14's text is "lists every test that exercises the changed functions, with none missing". The plan itself calls the literal reading unachievable (§2.6 item 4) and lists the question as "Open question for the stakeholder (not blocking)" (§5). It is blocking: it decides whether U2a to U3 are worth building and whether the word "met" may be written. The 3 % and 1 % ceilings are architect judgment, as the plan says.
Fix: put both questions to the stakeholder before U2 starts: (1) reverse the carry-to-P5 for the measurement design; (2) accept "none undisclosed plus a disclosed share <= N %" as AC-14's recall reading, and N. The U4 decision-log entry must be written as a **reversing entry that names the 2026-12-19 entry it overturns** (root `AGENTS.md`, decision-log rule), by `tico`/`teco` after the answer, not as "this plan answers the P5 carry". Until then Q1 records numbers and "met in part", never "met".

### B3 (blocker, verified in the plan text): M1 is satisfiable by the classification, so it can pass while real misses exist

M1 counts only classes F, X, P-without-notice, W-without-sentence. The first-match order is W, P, F, X (§2.2), and:
- Class P's rule is "the test, or a fixture of its closure, started a process" (any `Popen`; the `git`/`docker`/`tar` exclusion appears only in §2.3 step 5's count, not in the class rule). A test that shells out to `git` and also misses a function for an in-process reason is classed P.
- P's disclosure is "the notice is present and the test is in the run's unmeasured set"; but the notice is run-level (V20 rule (e), rides whenever any merged run has `unmeasuredProcessTests > 0`, which `test_install_sh.py` guarantees). The unmeasured set is the plugin's own spawn record, not anything in the answer. A P test whose child **was** measured but whose attribution failed (pid reuse, `unattributedChildren`) is still a P miss under a present notice: counted disclosed.
- W precedes F, so a cause-3 test that is both in the cut and under a module fixture is W (disclosed) and never exercises M1's F row.
So the gate's pass condition depends on the order of a classification written by the instrument's author. The check that cannot fail is the finding.
Fix: (a) classes are multi-label sets, and M1 counts a miss as disclosed only if **every** class it belongs to is disclosed by a mechanism visible in the answer for that test; (b) P is restricted to a child that is a Python-capable or shell process (the §2.3 step 5 definition) and to a test with `testsUnmeasured`-type descendants (no data file written, from the facts record), so "measured but unattributed" is its own class counted in M1; (c) U0 ships the classifier with planted truths, one per class and one per mixed case, and a positive control: a planted in-process miss in a test that also spawns `git` must give M1 > 0. Name each mutant (order swap, P widened to any `Popen`, notice ignored) and the check it reddens.

### M1 (major, verified): the window design contradicts itself and the existing V21 rules

- U1's done-condition says window `{0,200}` "equals the default bytes". §2.1 makes the request echo (`interpretation.request.possibleTestsWindow`) and `possibleTestsTotal` present exactly when the request carried a window, so an explicit `{0,200}` answer differs from the default. Pick one: the done-condition holds only for an **absent** window.
- `possibleTestsNotListed` is "the total minus the listed `possible` count" and `nearestUnlistedDistance` "the smallest distance among the unlisted". On a page with `offset > 0` the unlisted set includes the earlier pages, so `nearestUnlistedDistance` is below the listed tests' distances. `ccg/answer.py:1170` (V21) requires `nearestUnlistedDistance >= max listed distance`, and `answer.py:1168` requires a cut answer to list exactly `TESTS_POSSIBLE_MAX` possible tests. Neither rule is in the plan's V21 change list, and both reject legitimate pages. The U1 case "`{900,500}` lists 100 and no `possibleTestsNotListed`" contradicts the stated formula (900 earlier tests are unlisted). Define the fields as "after this page" (`total - offset - listed`, nearest among those after) and list the V21 rules that change.
- §2.1's Markdown sentence "gains '; ask with possibleTestsWindow ...' when a window is not the whole remainder": a **default** cut answer satisfies that, so `render/common.py:422` output changes for default requests and the pinned Markdown tests (`tests/test_render.py`, `test_possible_cap.py`) move, against the done-condition "all default pins unchanged". State the condition (hint only when a window was requested, or accept and re-pin the default Markdown).
- Byte-compatibility when the window is absent holds for the JSON on the paths I read (`_cap_possible` ordering and `possibleTestsCap` unchanged, the confirmed list order unchanged, the echo built only from the request); the Markdown hint is the one path I found that changes default bytes.

### M2 (major, inferred from the fixtures, not run): fixture attribution makes `confirmed` unbounded and imprecise, with no gate

Replacing a shared fixture's `|setup` context by every dependent gives each dependent `RAN` edges to everything the fixture executed. `falkor-chat/server/tests/conftest.py:67` is a session fixture that rebuilds the whole `ws:test` schema; `llm-gateway/tests/deploy/conftest.py:41` is `autouse=True, scope="session"`. Every test depending on them becomes `confirmed` for every function they touch, and confirmed tests are **uncapped** (rework plan §2.2): the D-3 defect (a 3 MB answer) returns through `confirmed`. None of M1 to M4 measures this, and the plan rejects "attribute a long-lived child to every test" (§2.6 item 2) for exactly this precision reason while accepting it for fixtures.
Fix: either restrict attribution to scopes `class` and `module` (the model-bench case) and disclose `package`/`session`, or add a measured gate: answer bytes and confirmed count for the five C6 anchors before/after (must stay under the 0.6 MB bound of rework §2.2), plus the `RAN` edge count delta, reported in Q0/Q1.

### M3 (major, verified): Q0 is sequenced after the spend it is meant to inform, and the 25 % stop rule collides with the plan's own prediction

Q0 needs only U0 and U1 (§3 order), yet U2a, U2b, U2c and U3 run "in parallel with U1" and may be built before Q0 reports. If Q0 then finds W > 25 %, the stop fires after the measurement work is done. Also model-bench's 28 misses alone are 32 % of the 87; §1 says those tests are "reached statically ... probably `possible`, so they may be among the cut". With W-first precedence (B3) the stop rule is likely to fire on tests that U2's fixture attribution would fix. Fix: gate U2a to U3 on Q0 (the classification stays multi-label per B3 so a W-and-F test counts toward F too), and state what the stop does when W is large but also F.

### M4 (major, verified): units hand each other records the plan never specifies; the gate's instrument has no test

- `score.py` (U0) consumes the plugin's `--ccg-facts` output (U2a) for classes P and F, and the "lister" that reads windows until `possibleTestsNotListed` is absent and aborts on a changed `stamp` (§4) is in no unit's done-condition. U0 precedes U2a, so the facts record shape is undefined at the point its consumer is written. Per root `REVIEW.md` (record consumed by another unit): the plan's U0/U2a rows must state the facts record shape, and U2a's done-condition must feed its real output through U0's reader.
- U0's done-condition is "files exist, `--dry` prints 20 functions and 1,024 truth tests"; nothing tests the classifier or M1 to M4 arithmetic (see B3 (c)). The measurer (`qa-engineer`) writes the instrument, runs Q0, and a "fresh instance" runs Q1 with the same instrument; the analyst review (§3 closing paragraph) is outside the step table.
- U2a/U2b are called parallel (no shared file), but U2b installs the hook that U2a writes and calls `ccg_childcov.attribute`; §2.3 says the script "writes `ccg_child_hook.py`" while U2a lists it as a repo file. One source of truth, and U2b depends on U2a's interfaces.

### M5 (major, verified): the notice widens a pinned enum under an unchanged label

U3 adds a third `Notice.code` value and the notice rides every test answer with a merged run (the 1.3/1.4 labels unchanged). A consumer validating against the shipped 1.3 schema rejects the new code. The plan treats it as "the one deliberate step" with re-pins, which is right for the repo's own tests, but names no external consumer check (MCP clients, the plain-language front, `render/common.py:219` falls through to the unreadable-query text for any code that is not `flow-not-enumerated`). Say whether a label bump (`1.3` to a new label for test answers) or a consumer audit is required, and have U3's done-condition include the render-table fallthrough (a planted third-code answer must not render the unreadable-query text). Also: schema `Notice` has `langs` optional only by an `allOf` on the flow code; the new code needs the "no `langs`" branch.

### Minor

- m1 (verified): "The snapshot id moves at U1 (`ASSEMBLY_CODE`)" (§5 Cost) is wrong for U1: none of U1's files is in `ccg/assemble/snapshot.py:30-52`. Only U2c (`rows.py`, `ccg/assemble`) moves it.
- m2 (verified): the frozen-sample validity check (§2.2 (a)) lists the 20 functions' files and the tests directories; the plan's own V-claim in §1 uses the whole of `llm-gateway model-bench falkor-chat/server`. A change in any source file the truth tests execute invalidates a truth set; use the whole-component paths. At review time the diff from `8d1767cc` to HEAD is empty for them (I ran it).
- m3 (verified from the report): the report's §6 table row for model-bench ("listed 694, missing 8") is wrong; recomputing: 87 - 59 - 0 = 28 missing, so listed is 674 (702 - 28), and the table's "937 listed" total only reconciles with 674 (227 + 674 + 36). The plan's 28 is right; U0 should copy the corrected row, not the table, and Q0 should say so.
- m4 (verified by sampling): the three-cause diagnosis is consistent with the stored misses (three `missing_ex` per function: `test_service.py` for `detail`, `_supports_residency`, `exchange`, `valid_scope_id`, `_response_dict`; `test_install_sh.py` for `check_deployment`; `test_decision_bar.py`, which requests the module fixture `stored` at `test_decision_bar.py:167`, for `_encode` and `_decision_scorer_problem`). Three examples per function are not the full 87; Q0 supplies the full split.
- m5 (inferred, not run): pytest-cov already measures children that inherit `COV_CORE_*` (unscrubbed env, e.g. falkor-chat); the new hook would then start a second `Coverage` in the same child. U2a should name a case (a child with the env intact) and assert no double data or "trace function changed" warning.
- m6 (inferred): the fresh sample (7/7/6 functions with a failing test) may draw none whose tests spawn launchers or shell (falkor-chat has 0 misses today), so "M1 = 0" would not exercise the new path. Q1 should report how many truth tests of the fresh sample come from process-launching or shared-fixture files; with none, the fresh result is silent on the mechanism and the frozen sample carries the evidence.
- m7: U4 removes "the BACKLOG carry for D-9 once `HISTORY.md` records it", but no unit writes the `HISTORY.md` entry (documents owned by `teco`'s close, root `AGENTS.md`). Name the owner and put `docs/HISTORY.md` in U4's file list.
- m8: M3's text "at most 3 % overall and each of W alone at most 1 %" reads as "W at most 1 %" only; say so. The 3 % ceiling leaves 1.4 points after the 16 `check_deployment` misses (1.6 % of 1,024 is already above half of it); with `valid_scope_id`-type misses outside `test_service.py` unmeasured, M3 may fail on the frozen sample; the plan's honest-outcome wording covers it.

## What's solid

- The three-way split of the 87 (cap, process, shared fixture) is a real improvement over the report's two causes, and the `os.system`/`fork`/shell/system-Python residual is correctly named as unmeasurable and disclosed instead of designed around (§2.3, §2.6 items 2 and 4).
- Using a fresh seeded sample as the closing evidence and the frozen one only as regression, with "no threshold moves after the first fresh run" (§2.5, §2.6 items 5 and 6), is the right shape; the draw rule is pinned by seed and recomputable.
- Rejecting a boolean "lift the cap" and a second lister path in favour of a bounded, ordered window with `TESTS_WINDOW_MAX` read from a constant (V21 pattern from the rework plan) fits the existing `_cap_possible` design.
- The probe claims I could cheaply check hold: `bash -c 'CCG_COV_MAIN=$$ exec python ...'` gives the interpreter the pid in `CCG_COV_MAIN` (run); a `.pth` hook runs in a `env={"PATH": ...}` child and the pid is in the data file name (run, coverage 7.18.0); `service_harness.py:187` and `holder_harness.py:321` really do scrub the env; `install.sh:71-73` really calls `/usr/bin/python3 -I`.

## Open questions

1. Stakeholder: reverse the 2026-12-19 carry-to-P5 and accept "none undisclosed plus disclosed share <= N %" as AC-14's recall reading (B2)? Which N, and 20 or 30 functions in the fresh sample?
2. Should fixture-derived `RAN` edges be `confirmed` at all for `package`/`session` scope, or a lesser evidence class (M2)?
3. Is a new answer label for test answers wanted when the notice enum widens (M5)?

### Proposed REVIEW.md lines

None proposed; B3 is the existing "a check that cannot fail" rule and B1 the existing live-probe rule.

## Pass 2 (the plan revised in place; 2026-12-19)

**Verdict: needs changes, narrowly.** B1, B2 and B3 are fixed; M1 to M5 are fixed or reduced to minors. One new blocker (N1) sits in the label definition U0 is about to build, and it is a few-line plan edit. Growth-stops: the plan states the current design, cites findings by ID or not at all, has no finding-to-resolution table; its growth is rework (labels, V21 list, facts record, Q-A/Q-B) plus the new Q0/U0 detail; no restated spec content found. Pass 1 text above is left as the record.

### Earlier findings, one line each

- **B1 fixed (re-run).** Child rcfile now has `patch = _exit`; U2a's toy child has the launcher's shape (own SIGTERM handler, `os._exit(0)`), U2b has a real-launcher smoke and the dropped-`patch` mutant. Re-probed with the plan's exact rcfile and a `.pth` calling a one-line hook module (scratch `/tmp/claude-1000/s/545725601446/scratchpad/pr`): the launcher-shaped child wrote `launcher.py` and `mod.py` lines; the new "skip if `COVERAGE_PROCESS_START`/`COV_CORE_SOURCE` already set" rule did not stop a nested grandchild (inherited env) from being measured. Note a `.pth` runs only lines beginning `import`, so the hook must stay a one-line import of the module, as the plan has it.
- **B2 fixed for "met"; see N3 for the start.** The Stakeholder gate paragraph, Q-A, Q-B, and U4's reversing entry naming the 2026-12-19 entry are present; Q1 records "met in part" until Q-B.
- **B3 fixed in rule, not yet in definition.** Label sets replace precedence. Checked by reading the rule against the cases: PM, X, and F at `class`/`module` are never disclosed; W+F is undisclosed; a `git`-spawning test is X; PU needs the notice and membership in the unmeasured set. Positive control and five named mutants are in U0. Residuals are N1 and N2.
- **M1 (window) fixed.** `{0,200}` is "default plus echo and total"; "after this page" semantics; V21 lines 1161-1171 are listed one by one and line 1170 genuinely holds for "after this page" (the later tests are never nearer than the listed ones, ordering is by distance first); Markdown hint only for a window request (renderer can key on `possibleTestsTotal`). Absent-window bytes: unchanged on every path read. Minor m9: V21 should also require `possibleTestsTotal == offset + listed + possibleTestsNotListed(or 0)`, the one consistency the document can check on itself.
- **M2 fixed in design, weakly gated.** Attribution limited to `class`/`module`; five-anchor bytes/confirmed/`RAN` figures reported at Q0 and Q1 (M5). The 0.6 MB bound is stated as a Q1 must in prose while the M5 table row says "reported": make it one (a gate at Q1, reported at Q0).
- **M3 fixed in order, stop rule see N1.** U0, U1, Q0 now; U2a onward waits. W-only drives the stop and W+F counts toward F.
- **M4 fixed.** Facts record shape is stated (2.2) and U2a feeds it through U0's reader; U0 has classifier planted truths, a positive control, mutants, and a lister test; U2b depends on U2a with one hook source; analyst reviews U0 before Q0.
- **M5 (enum) fixed.** Code-keyed render table, "no `langs`" schema branch, grep audit and planted third-code test in U3; the no-bump call is the architect's and is argued.
- **m1, m2, m3, m4, m5, m6, m7, m8 fixed** (snapshot moves at U2c only; whole-component validity check; the report row correction is a U0 task; the `COV_CORE_*` double-start case and fresh-sample stratum report are in; U4 names the HISTORY writer; M3 wording). m5's skip rule rests on a pytest-cov version that may no longer set `COV_CORE_*`: harmless either way.

### New findings

**N1 (blocker for U0, verified by run): label F is defined over the fixture closure, which always contains a session fixture.** F is "the test requests a fixture of scope `class`, `module`, `package` or `session` (the facts record lists name and scope)". Probe (pytest, `i._fixtureinfo` over a test using only `tmp_path`): the closure is `tmp_path_factory` (**session**), `tmp_path`, `request`. Every test that uses `tmp_path` therefore carries F-session, undisclosed (N2), so M1 fails for a reason unrelated to recall, and every W test that uses `tmp_path` or `pytestconfig` becomes W+F, which the Q0 stop rule counts toward F: W-only is near empty and the stop can never fire. (`stored` itself, `test_decision_bar.py:167`, is built on `tmp_path_factory`.) Fix: define F over **user-defined** fixtures (a fixture whose definition lies in the repository, not pytest's or a plugin's), and for Q0 keep the scope; add to U0's classifier tests a missing `tmp_path`-only test (must be W or X, never F) and name the mutant "builtin session fixtures count".

**N2 (major): F at `package`/`session` can never be disclosed.** 2.2 says it is disclosed "only if the notice's run entry says so", but the run entry carries only `processTests`/`unmeasuredProcessTests`; no field or sentence tells a reader that session fixtures are unattributed. As written, any missing test with a repository session fixture (`falkor-chat/server/tests/conftest.py:67`, `llm-gateway/tests/deploy/conftest.py:41`) makes M1 > 0 by construction. Either add the disclosure (a run entry field naming the attributed scopes, rendered in the notice line) or state that such misses are expected undisclosed and report them as their own M1 row. Do not leave a disclosure whose channel does not exist.

**N3 (major, decision-log fidelity): the "carried lister half" is also carried by the 2026-12-19 decision.** Line 842 carried "a request flag to lift the 200-test cap and a way to list the cut `possible` tests" to P5 alongside the measurement design. The plan lets U0, U1, Q0 "proceed now" and puts only U2a onward behind Q-A. No code dependency blocks U0, U1 or Q0 on the answers (U0 and U1 touch disjoint files; Q0 needs only U0, U1 and the current coverage run), so they can start. But Q-A should be widened to say U0/U1/Q0 are the earlier part of the same reversal, or `teco` should record the stakeholder's go for them; building them under the plan's present wording is acting against a recorded decision.

**N4 (minor): Q0's throwaway `--collect-only` plugin: acceptable for F and for the stop rule; not for the cause claim.** A collect-only plugin gives fixture closure and scope, enough for F (after N1) and for the W-only stop. But "P labels not measured at Q0" turns every `test_service.py` and `test_install_sh.py` miss into X at Q0, so Q0's required statement "which of section 1's causes the data supports" cannot be made for causes 1 and 2 and the table would show 59 llm-gateway misses as the undisclosed class. Either mark them "X-or-P, unresolved at Q0" and exclude them from any M1 reading in the Q0 report, or add a 20-line spawn-recording plugin (wrap `subprocess.Popen.__init__`, no coverage, one plain 1 to 2 minute run per suite): cheap, and it settles P-launch vs not at Q0 (PM/PU stay unknown until U2a).

**N5 (minor): U0 versus U1 order.** U0's lister reads "until nothing is after the page", a U1 semantic, and its test must use U1's planted-hub output; keep the order U0 then U1 only for files, and have U0's lister test (or the analyst U0 review) run after U1 lands. No file collision between U0 (`cpg/eval/`, `cpg/tests/data/`, the report row) and U1 (code files); U2a/U2b/U2c/U3 sequencing and shared-file rule (`answer.py`, schema, `render/common.py`: U1, U2c, U3) are consistent.

### Cross-checks of the fixes against each other

Window byte-compat, V21 rewrite and enum widening do not conflict: the new V21 rules key on the request echo (absent window gives the old cap path), V20 rule (e) is independent of the window, and U3's re-pins touch the test-answer pins that U1 leaves unchanged, so U1's "default pins unchanged" and U3's "re-pinned" do not overlap in order. The Q0 stop rule against the 28 model-bench misses behaves as the plan says only after N1.

### Open for the stakeholder (not mine)

Q-A (widen per N3), Q-B (N, sample size).

## Pass 3 (the plan revised again; 2026-12-19)

**Verdict: approve with suggestions for U0, U1 and Q0 once the Q-A answer is in; needs four small plan edits (P1 to P4) before U2c and U3 are written, and P2 before U0's classifier is.** No blocker. Growth-stops: the additions are rework of the same rules (F definition, one notice, Q0 plugin, Q-A wording), no restated spec content, no resolution table.

### Dispositions

- **N1 fixed.** F is now over repository-defined fixtures of scope `class`/`module`/`package`/`session`, "the test's whole closure is read, so a `tmp_path`-only test carries no F"; U0 has the planted `tmp_path`-only test (X, undisclosed) and the mutant "F taken over builtin fixtures". Rechecked against my Pass 2 probe (closure is `tmp_path_factory` session, `tmp_path`, `request`): the rule excludes it by `repoDefined`.
- **N2 fixed in rule, incompletely threaded (P1, P2).** Session/package F is now disclosed by the same notice when `unattributedFixtureTests > 0` and the test is in the unattributed set; U0 has the three planted cases (with the field, without it, module scope).
- **N3 fixed.** Q-A now covers both halves; "nothing is built before Q-A except the preservation copy"; the order line starts at "after Q-A is answered yes". Q-A's "yes to (1) only" branch (P3 ends after Q0) is coherent.
- **N4 fixed.** Q0 gets a no-coverage throwaway plugin recording `Popen`/`fork`/`system` per test, and launching misses are labelled P? and reported apart from X. Checked against the stop rule: P? tests have no static edge, so they are not in the cut list; the 59 llm-gateway misses leave the X count and do not enter "W-only". Consistent.
- **N5 (U0 vs U1) accepted as written:** the lister test needs U1's planted-hub output; U0 then U1 is the stated order and `analyst` reviews U0 before Q0, which follows U1.
- **m9 (V21 `possibleTestsTotal == offset + listed + notListed`) not folded.** Still optional; I count it in P4 below.

### New findings (produced by the N2 fix and the N1/N4 definitions, not in the original plan)

- **P1 (major, verified by reading the rows): the `unattributedFixtureTests` field is added in 2.4 but not in the steps.** 2.4 says reader width +3 and "U2c adds the `fixtures` sidecar key and the facts record's unattributed set". The U2c row still says width +2, two `CoverageRun` properties, sidecar `processes` only; U2b's row writes no `fixtures.unattributedTests`; the facts record (2.2) has no unattributed set (it is derivable from `fixtures[]` with `repoDefined` and scope, which should be said, and the sidecar count must equal that derivation: a test pins it). U3's done-condition tests only `unmeasuredProcessTests`: no case where `unmeasuredProcessTests` is 0 and `unattributedFixtureTests` above 0 (notice must ride, only the fixture line printed), the reverse (only the process line), and one field absent while the other is 0 (notice rides, "absent or above 0"). The renderer text says "with the fields" and "without them" for the process line only; say which line prints under which combination. Mutants to name: V20 rule (e) reading only one field; fixture line printed at 0.
- **P2 (major, verified): M3's numerator is "W and PU", so a disclosed session-fixture miss is counted nowhere.** M1 passes it (disclosed), M3's ceiling does not see it, so an unbounded share of misses can sit in F-session under the notice and never reach the 3 % ceiling; M2's denominator ("labels contain no PU") also still treats them as measurable. Make M3's numerator every miss disclosed by the notice or the cap (W, PU, F at `package`/`session`) and M2's denominator exclude both PU and F-session; add the planted case to U0 (a run of F-session misses over the ceiling gives M3 over, M1 still 0).
- **P3 (minor, residual of the original N1): the Q0 stop rule is still absorbable.** "W-only" excludes a cap-cut miss that also requests any repository-defined module fixture (F) or launches a shell/Python child (P?), which is common (`cert`/`stored`-style fixtures, launcher tests). Report W-any with its split (W only, W+F, W+P?, W+both) and let the stop read "W-any above 25 % with W-only below it" as a question to the architect, not a pass. Cheap, same data.
- **P4 (minor):** add the one V21 self-consistency (`possibleTestsTotal == offset + listed + after-page count`), and say in the plan's M5 row that the 0.6 MB bound is a Q1 gate (reported at Q0): the table says "reported" while 2.3 says "must stay under".

### Cross-checks

- **repoDefined F vs W+F:** consistent; W+F stays undisclosed at `class`/`module` scope and disclosed only through the F-session rule, so a W+F-session test needs both W's sentence and the notice. The U0 mutant list covers "W disclosing a W+F test". The rule has no gap I found, apart from P3.
- **One code `test-evidence-not-measured` vs V20 (e), renderer, schema enum:** the single code works with (e) over both fields and the code-keyed table; the schema enum, `answer.UNMEASURED_TESTS_NOTICE` and the table are pinned to one set in U3. The weak point is only the combination coverage (P1). The earlier name `out-of-process-tests-not-measured` is gone from 2.4; grep shows no stale reference in the steps.
- **Disclosed-session rule vs M1:** M1 now cannot fail on session fixtures that the notice discloses and can fail on one the run does not disclose; the only hole is M3/M2 (P2).
- **Popen plugin vs stop rule:** see N4 and P3.
- **Sequencing and files:** unchanged and consistent (U0, U1 disjoint files; U2b after U2a; U2c, U3 after U1 in the one-writer files); Q-A gates all, Q-B only "met".

### Stopping condition (what returns "approve")

I return **approve** when all of the following can be read in the plan, nothing else being new: (1) M3's numerator and M2's denominator treat F at `package`/`session` as disclosed-unmeasured, with a U0 planted case that turns M3 red while M1 stays 0 (P2); (2) U2b/U2c/U3 rows carry the `fixtures` sidecar key, `unattributedFixtureTests`, reader width +3, the derivation of the unattributed set from the facts record, and the three field-combination cases with their mutants (P1); (3) Q0's stop rule reports W-any with the W+F/W+P? split (P3); (4) the V21 total identity is listed (P4). Of these, only (1) touches U0's code; (2) to (4) can be edited while U0 to Q0 run. The P findings were produced by the N2 fix (P1, P2) or are the unremoved residue of N1/N4 (P3); none was in the original plan, and none changes the design's direction. If a fourth pass finds a new finding in rules that this pass did not change, it is a miss of mine and I will say so.

## Pass 4 (gate of U0, commit `c9c5c8dd`; 2026-12-19)

**Verdict: approve (with two minors).** Scope: `cpg/eval/ac14_recall/` (`classify.py`, `facts.py`, `lister.py`, `validity.py`, `score.py`), `cpg/tests/test_ac14_recall_classifier.py`, `cpg/tests/data/ac14_recall/`, the corrected report row, against plan 2.2/2.5 and the decision-log entries of 2026-12-19 (reversal, Q-B). Growth-stops: nothing in the plan or earlier passes is re-argued.

### Checks run

- Suite: 65 passed. `score.py --dry`: 20 functions, 1,024 truth tests (286/702/36), 0 removed as baseline failures; `score.py --validity`: `valid: true` (whole components, `8d1767cc` to HEAD).
- Recomputed from the frozen `inj_scored.json` and `load_sample`: listed 227 + 674 + 36 = 937, missing 59 + 28 + 0 = 87, truth 1,024. The report row reads 674/28 with the reconciliation note; nothing else in the report changed.
- Own mutations on a copy of `classify.py` (restored, `cmp` clean), each reddening the suite: F disclosed by any unattributed scope instead of all; `repoDefined` dropped; PM/P?/X disclosed; PU disclosed on the notice alone; M3 `>` to `>=`; W ceiling read on W-only; opaque launches not counted; absent-`dataFile` (P?) branch removed; M2 denominator without the unmeasurable. One survivor (W only `if not labels`) is equivalent. Float edge: no `n < 3,000` has `ceiling * n` an exact integer misread.

### Against the plan

- **Label sets, repoDefined F, disclosure:** as 2.2 and Pass 2/3 require. A `tmp_path`-only test is X; W is disclosed by `possibleTestsNotListed`; PU by the notice and the process line; F only when every F scope is `package`/`session` and `unattributedFixtureTests > 0`; PM, P?, X never. Module plus session F is undisclosed (stricter than the plan, right).
- **M1 to M5:** M2's denominator excludes PU and F-session; M3's numerator is every disclosed miss (P2 fix); M5's 0.6 MB bound is an output flag.
- **W-any for the 1 % gate:** correct against the decision log ("the cap alone at most 1 %"): what the cap alone hides is every miss in the lifted listing whatever else it carries; W-only would let a cut test that also requests a fixture leave the gate (Pass 3 P3). W-only is reported beside it.
- **Facts contract:** `facts.py` matches the plan's 2.2 shape; plain mode is P?, post-processed is PM/PU; U2a and the Q0 plugin can emit it (every counted launch needs `dataFile` and `attributed`; opaque `os.system`/`fork` `dataFile: false`).
- **Builder decisions 1 to 9:** key `(file, function)` with `[params]` stripped is the T8 scoring and has 0 same-name-in-two-classes collisions in the 1,024; opaque launches counted; P? separate and never disclosed (Q0's M1 fails on the 59, reported as `ofWhichOnlyPUnresolved`); unknown node ids X with a count. The lister aborts on a changed stamp and on a no-progress page.

### Minors

- **m10:** the key can merge two same-name tests in different classes. Have `score.py` report keys with more than one class-qualified name for the fresh sample.
- **m11:** `facts.py` accepts a record mixing launches with and without `dataFile` (some P?, some PU for one test). Require "all counted launches carry `dataFile`, or none", pinned in U2a's round trip.

## Pass 5 (gate of U1, commit `f5609007`; 2026-12-19)

**Verdict: approve.** No blocker, no major; one nit. Scope: `ccg/answer.py` (`TESTS_WINDOW_MAX`, `_check_possible_cap`, `_check_test_map_section`), `ccg/engine/tests_map.py` (`_cap_possible`, `build_test_answer`), `ccg/render/common.py`, the schema, `clients/common.py` (`check_window`, `parse_request`, the three call sites), `clients/mcp/server.py`, `tests/test_possible_window.py`, `window_default_helpers.py`, the golden digests. Growth-stops: nothing in the plan or earlier passes is re-argued.

### Byte-compat by execution (what the golden does not cover)

- The golden's 90 digests cover the planted test answers (JSON and Markdown) and impact/depends-on. I added a probe (`/tmp/claude-1000/s/545725601446/scratchpad/probe_default.py`) that asks through `Client.ask` for `tests-for-change` and `test-map`, symbol anchor and a **file (location) anchor**, JSON and Markdown, and ran it on a `git archive` of the pre-U1 commit `c9c5c8dd` (no `TESTS_WINDOW_MAX` there, checked) and on HEAD: the eight digests are identical.
- Review: `engine/review.py` is untouched by U1, calls the builder without a window, and `_check_test_map_section(.., "review.testImpact")` gets the default `window=None`, which requires no `possibleTestsTotal` and a cap equal to the constant, so a review's default bytes follow from the test-map default bytes just shown. The existing review pins (`test_answer_review.py`, `test_clients_review.py`, `test_front_review.py`) pass at HEAD together with `test_possible_window.py`, `test_possible_cap.py`, `test_ac14_planted.py`, `test_render.py`, `test_clients_testmap.py`, `test_answer.py`: 1,215 passed. I did not build a live preview review (no store); the argument above is by reading plus those pins.

### V21 and plan 2.1 (my Pass 1 to 3 points)

- Echo vs cap: `possibleTestsCap` must equal the echoed `limit`; the limit and offset are re-validated against the constant (`1..TESTS_WINDOW_MAX`, `offset >= 0`), not read from the document. Identity: `possibleTestsTotal == offset + listed + possibleTestsNotListed` when `offset <= total` (past the end: listed must be 0, after-page absent, checked by `max(0, min(cap, total - offset))`). `offset > 0` forbids any non-`possible` entry. `possibleTestsTotal` present iff the request carried a window. The line "a cut answer lists exactly the cap" now compares to the echoed cap; the `nearestUnlistedDistance` rule is kept and holds for "after this page". The Markdown hint appears only when `possibleTestsTotal` is present, and names the next offset `offset + limit`. All as planned.
- Own mutants, each caught by `test_possible_window.py` (run with `-x`, files restored and `cmp`-clean): after-page cut `offset+limit+1`; confirmed listed on every page; identity without `after`; limit bound `<` (a fixture error: the world cannot build); hint offset `+1`; total counting listed; `check_window` accepting a `name` anchor; bool accepted as int; the `offset>0` rule disabled; the total-iff-window rule disabled.
- `check_window`: refuses `impact`, `depends-on`, `review` (use-case set), any anchor kind other than `symbol`/`location` (name, contract, config), the `change` anchor (a separate call on that path), a missing key, an extra key, a bool, a float, a string, a negative offset, a limit of 0 or above 2,000, and an explicit `null`; `parse_request` lets the key through and refuses unknown keys otherwise. Covered by parametrized tests; the MCP server maps it to a `bad-request` error.

### The lister against the real window semantics

I ran `eval/ac14_recall/lister.py` (U0) against the real engine through `Client.ask` on the planted 1,000-possible hub (probe `probe_lister.py`, no store): limits 2000, 200, 150 and 1 give 1, 5, 7 and 1,000 pages; in every case 1,000 distinct possible tests, `possibleTotal` 1,000, the 2 confirmed tests once (page 0 only), and for limit 200 the default's 200 possible tests are exactly the first page. The U0 fake matched the real semantics ("after this page", `offset += listed`, stop when nothing remains, confirmed on page 0 only). The tests list inside one answer is canonically sorted, not in window order, so a prefix comparison of lists is the wrong check (set equality is the right one); nothing in the lister depends on it.

### Nit

- n1: a test-map window repeats the whole `code` section on every page (tested as intended); say so in the `cpg/README.md` row at U4 so a caller expects the repetition.
