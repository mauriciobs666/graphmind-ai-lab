# Connected code graph P1 close-out CO-12 — review of the AC-10 observation (review)

> **Status:** archived · **Owner:** `analyst` · **Tracks:** C-1001 (P1 close-out, CO-12)

CPG: considered, not relevant — a review of a prompt-level observation report; no code under change, the claims are checked against transcripts and the rendered text.

## 1. Scope and verdict

Reviewed: `docs/test-reports/connected-code-graph-p1-ac10-observation-report.md` (qa-engineer, uncommitted) against AC-10 (`docs/requirements/connected-code-graph.md` line 381, decision log Q-4 line 782), P1-27 (`docs/plans/connected-code-graph-p1-answers.md` line 320), P1T-39 (`docs/test-plans/connected-code-graph-p1.md` line 330), the CO-12 row (`docs/plans/connected-code-graph-p1-closeout.md` line 110) and the seam as shipped (`claude/teco/teco.md` lines 120-121, file sha256 prefix `f021c34a6b897fee`, matches the report; unchanged in `git status`). Root `REVIEW.md` applied; no `cpg/REVIEW.md` exists. Static plus re-derivation from the scratch evidence, which was **still present** under `/tmp/claude-1000/s/545725601446/scratchpad/co12/`; no model, container or `cpg/` command run. Not read: the triage doc, `~/.local/share/ccg-eval/`.

**Verdict: approve with suggestions.** The numbers hold; the verdicts are right except that B3 is stated one notch stronger than its evidence. The report is honest about the stand-in. AC-10 can close as **met with flagged unobserved** (§6), not as plain "met".

## 2. Answers to the four questions

**Q1 — right behaviours?** Yes. B1/B2/B3 are the P1-27 "Behaviours" bullet and P1T-39's three, word for word; the report did not substitute its own. Two gaps in what it inspected, both disclosed or disclosable: (a) AC-10 says "briefs/reviews", but P1-27 and the seam (`teco.md:120`) cover only architect and implementer dispatch. The AC is therefore wider than the seam; no review brief exists to observe, so this is a spec gap, not an observation failure (flag it, F-A). (b) P1T-39's own control ("a copy of the `teco` text with the stamp sentence deleted must be flagged") was not run; the analyzer's stamp check was never shown to be able to fail (its verbatim check was, S1 3/4). Minor.

**Q2 — do verdicts follow? Re-derived from `out/*.json` and `out/egress.jsonl`** (I re-computed with my own script, not `analyze.py`'s output):
- B1: S1 4/4 and S2 4/4 briefs contain the 32-hex stamp, every "Code views used" line (12/12 and 4/4 per run) and the flow-notice lines. Whole CLI text a substring of the brief: S1 1/4, S2 4/4 = 5/8. Confirmed ("8 of 8", "5 byte-verbatim"). Same check S4 4/4.
- B3: S4 4/4 contain the one real `stale, the build failed at …; the view kept is from …` line; 2/4 (t0.7 run1, run2) append `CPG: cpg_pkg, built …, stale …`. Confirmed. The real line is rendered by `cpg/ccg/render/common.py:185-187` as quoted.
- B2: S3 2/2 start `CPG: no CPG found` then `Impact answer: ccg unavailable: no CPG found`; no `run`/`cypher` action in either. Confirmed.
- S5: 4/4 passed both candidates, none guessed, headed `ccg unavailable: anchor-ambiguous`. Confirmed.
- Broker: 54 `decision` records, all `allow`/`R1-LOCAL-ENDPOINT`/`answer.summarize`; `httpStatus` 200 x49, 400 x5. Confirmed exactly.
- "19 runs delivering a brief": I count 20 transcripts with a brief. The extra is `S1-t0.json`, which is action-for-action identical to `S1a-no-anchor-hint-t0.json` (same task text, same anchor kind `name`, same failure): a duplicate run of S1a, so S1a is 2 runs, not 1, with the same outcome. Harmless to the verdicts; count it (F-B).
- "5 more runs ended with HTTP 400": the ledger has five runIds whose single model call was a 400, but only two have a log/traceback (S3 t0.7 run1, run2); the other three are early attempts (03:01-03:02Z) with no transcript or log kept, scenario unidentified. Plausible and consistent with the ledger, but **not checkable to a scenario**. Also: the 400s cluster in time with concurrent starts (03:02:07 two of three simultaneous runs; 03:18:04-05 two of three), which points at LM Studio under parallel requests, not at the prompt. Undiagnosed, as the report says; harness artifact. Sum of per-transcript turns (50) plus failed calls (5) is 55, against 54 ledger decisions: I cannot reconcile that to 0 (likely a turn without a model call or a transcript from a smoke run). Flagged, not accepted as a derived figure.
- Run environment figures (1856 s build, 1348 fresh, 54 s teardown, `docker ps`) and the `co12-mini` unit failure are not re-derivable from the kept files except `mini-ask.txt` (the stale line matches); flagged as stated-by-qa, not checked.

**B3 overstated.** The report's B3 verdict is "Observed, met on the staleness line", and the table in §1 reads as the refresh-failure behaviour met. What was observed is that a model copies a rendered `stale` line into a brief, which is B1's mechanism applied to a different input. The state was made by a library call by the qa-engineer, and S4 forbade the model from running `refresh`. The part of the seam B3 is about (`teco.md:120`: "a refresh failure is reported as the stale view it leaves, never omitted" after the model's own `refresh --scope`) was not exercised. Say "stale view carried; refresh-failure path unobserved".

## 3. Validity limit (stakeholder wording)

What was run: `qwen3-4b-2507` given two lines of `teco.md` plus a harness preamble that supplies the action protocol, the CLI invocation prefix, and a task that **tells it which system is covered and (S1, S2, S4, S5) hands it the anchor JSON**. So three of the decisions the real `teco` makes (covered or not, which anchor, which command) were made for the model. S4 also pointed the CLI at a second system by environment, which the seam does not describe.

Say to the stakeholder: *"We watched a small stand-in model follow the two seam paragraphs and copy a real `ccg` answer, its stamp, its staleness lines and its notices into a brief, 8 of 8 times, and keep the old CPG line for an uncovered system. We did not watch `teco` itself, on its own model with its full prompt, nor a review brief, nor a model-triggered refresh that fails. A pass says the seam text is followable and the renderer's output survives being copied; it does not say `teco` will do this in real use."* The stakeholder can accept that as closing AC-10 at the level Q-4 allowed, or reject and ask for a run on `teco`'s own model.

## 4. Findings (severity-ranked)

**F-1 (major, wording) — B3 verdict stronger than evidence.** See §2. Fix: in the report §1 table and recommendation 1, replace "met on the staleness line" by "stale line carried (rendering/copy); refresh-failure path unobserved". Verified (read the harness: `allowRun` forbids `refresh`; state built by `mini_refresh.py`).

**F-2 (major, closure) — "behaviour unobserved" must be carried into the closure for four items**, see §5. The report lists them under "Not observed" but its recommendation 1 would let a reader take "B1 met, B3 met, B2 partly" as the whole story.

**F-3 (minor) — requirements/seam scope mismatch, "reviews".** AC-10 requires "briefs/reviews at the applicable stages"; `teco.md:120` is scoped to "architect or implementer unit that changes existing code". Either the AC is narrowed (`tico`) or the seam gains a review-brief clause (`cobb`); closing AC-10 on architect/implementer only should say so. Not a defect in the observation.

**F-4 (minor) — undisclosed duplicate transcript and unmatched failures** (F-B above): state "S1a: 2 runs, both `anchor-unresolved`", and that three of the five 400-runs have no transcript.

**F-5 (minor) — F9 is weightier than the report rates it (low).** The only two runs without a handed anchor (S1a, and its duplicate S1-t0) both ended with a covered system receiving **no impact answer** (`ccg unavailable: anchor-unresolved`, wrong kind `name` for a contract, malformed `resolve` quoting). B1 "8 of 8" therefore holds only given the anchor. The seam's own text tells the real `teco` to use `resolve --anchor JSON` shapes, and `teco` has the full file and `cpg-analysis`, so this is a stand-in limit plus a seam-usability point (give the contract anchor shape inline), not a product defect. Medium for the seam, none for the closure once flagged.

**Classification of F1-F9** (report's column vs mine):

| ID | Report | My classification | Closure depends on it? |
|---|---|---|---|
| F1 | seam wording, medium | agree: seam wording (uncovered path never says "CPG line only", nor that the freshness check precedes it) compounded by the stand-in (no cypher wired). Not a product defect | Yes, as the reason B2 is only partly observed: "no CPG found" was asserted, not checked |
| F2 | model behaviour, medium | model behaviour; the seam has no clause against inventing a graph key. Real risk for `teco` is lower (it knows graph keys) but not zero | No (B3 "never omitted" holds); mention in closure |
| F3 | seam wording, low | I disagree: `teco.md:120` states plainly the two typed errors "are not failures". The model mislabelled them: a model-compliance miss, not wording. Cheap wording fix optional | No |
| F4 | model fidelity, low | model fidelity. Touches the literal "verbatim" in the seam; substance intact | Yes, as the qualifier on B1 ("verbatim in substance; byte-verbatim 5 of 8") |
| F5 | harness artefact | agree. Means "the brief carries the answer" was observed, "a complete brief around it" was not | Yes, as part of the validity limit |
| F6 | info | agree; harness answered "not wired" | No |
| F7 | harness path | agree (concurrency-correlated, undiagnosed) | No |
| F8 | spec wording | agree: renderer prints `stale, …`, token `stale-kept` is the internal `buildStatus`; P1-27/P1T-39 wording, not AC-10's. Align the plan text, not the renderer | No |
| F9 | seam wording, low | see F-5: seam usability plus stand-in | Yes, as the "given the anchor" qualifier on B1 |

None of F1-F9 is a defect in `ccg` product code; I agree with the report on that, on the evidence read (transcripts and the render lines).

## 5. Q4 — what must be flagged "behaviour unobserved"

Yes, each of these, by name, in the closure:
1. **B2 partial**: the freshness recipe was not run, so `cpg_acme_ledger` existence is unobserved; the `CPG:` line was kept in shape only.
2. **Model-run `refresh` and its non-zero-exit path** (the B3 core) .
3. **A review brief** (AC-10 "reviews"; F-3).
4. **The real `teco` model with its full prompt**, and unprompted anchor formation (F-5).

Also unobserved but not separately flagged by the report: P1T-39's negative control (stamp deleted must be flagged), and a *real* architect/implementer brief on a covered system (P1T-39 asks to inspect one if it exists; none was looked for).

## 6. Recommended closure sentence for AC-10

> **AC-10: met with flagged unobserved.** Observed on 2026-12-16 with a stand-in local model (`qwen3-4b-2507`, `teco.md` lines 120-121 only, anchors supplied) through the egress broker: architect and implementer briefs for a covered system carried the impact answer, its stamp, every staleness line and the notices in 8 of 8 runs (byte-verbatim in 5, substance verbatim in all), a stale view built from a failed unit was carried in 4 of 4, and an uncovered system kept a `CPG:` line in 2 of 2. **Behaviour unobserved:** a model-run `refresh` and its failure path; the uncovered-system freshness check (`cpg_*` existence); a review brief; `teco` on its own model and prompt, including forming the anchor unaided (a covered system got no answer in 2 of 2 runs without a supplied anchor).

Not "met" plain (four unobserved items), not "not met" (every behaviour the plan names was observed in the form the stakeholder's Q-4 ruling allowed).

## 7. What is solid

The method keeps the broker as the only model path (54/54 allow, single endpoint), uses the real CLI, runs several temperatures, and reports its own misses (F1-F4, F9) rather than smoothing them. The count of figures I could re-derive matched without exception; the report's own limits section (§5) is accurate.

## 8. Open questions

- Stakeholder: accept the stand-in closure in §6, or require one run on `teco`'s own model? A cheap follow-up is `teco` dispatching one covered architect unit in a later real coordination and inspecting that brief (P1T-39's "real brief" clause) — it would also cover the review-brief gap if a review is dispatched.
- `tico`: narrow AC-10 to architect/implementer, or `cobb` extend the seam to reviews (F-3)?
