# Connected code graph P1 — AC-10 observation (CO-12, P1T-39) (report)

> **Status:** archived · **Owner:** `qa-engineer` · **Tracks:** C-1001 (P1 close-out, CO-12)

CPG: considered, not relevant — a black-box observation of prompt-level behaviour through the shipped `ccg` CLI and egress broker; no test-gap query was needed.

## 1. Summary and verdict

AC-10 ("In a `teco`-coordinated change, the specialists' briefs/reviews at the applicable stages carry the impact answer for the code being changed") was closed at P1 on review alone, flagged "behaviour unobserved" (requirements decision log, Q-4). This unit observed the behaviour with a **live local model through the egress broker, standing in for `teco`'s dispatch seam** (§2). It is an observation with a stand-in, not a run of `teco` itself.

| Behaviour (P1T-39, `docs/plans/connected-code-graph-p1-answers.md` P1-27) | Verdict on what was observed |
|---|---|
| **B1** a brief for a covered system names the answer, the stamp, the staleness note, the `notices` verbatim | **Observed, met.** 8 of 8 architect/implementer briefs (S1, S2) carried the answer, the snapshot stamp, every "Code views used" line and the flow notice. Byte-verbatim in 5 of 8; in the other 3 the model inserted `; ` (two characters) into one line (F4). |
| **B2** an uncovered system keeps the old `CPG:` line | **Partly observed.** 2 of 2 briefs kept a `CPG:` line and ran no `ccg` command, but the model never ran the freshness recipe, asserted "no CPG found" without evidence, and also wrote `ccg unavailable` (F1). |
| **B3** a refresh failure reads "stale-kept", never omitted | **Stale line carried (4 of 4); refresh-failure path unobserved.** The stale state was built by a library call and the model was forbidden to run `refresh` (S4), so only the copying of a rendered `stale` line (B1's mechanism on another input) was observed. 4 of 4 briefs carried the real `stale, the build failed at …; the view kept is from …` line. 2 of 4 also added an invented `CPG: cpg_pkg …` line (F2). The literal token `stale-kept` is never printed by the renderer (F8). |

**Behaviour unobserved (to be carried into the closure):**
1. a model-run `refresh` and its failure (non-zero exit) path, the core of B3;
2. the B2 freshness check: whether `cpg_acme_ledger` exists was never queried (`cypher` not wired), so `CPG: no CPG found` is an assertion, not an observation;
3. a review brief (AC-10 says "briefs/reviews"; `teco.md:120` and CO-12 cover architect and implementer only, a spec gap, not an observation failure);
4. `teco` on its own model and full prompt, including forming the anchor unaided: without a supplied anchor, 2 of 2 runs (S1a) gave a covered system no impact answer;
5. P1T-39's negative control (a copy of the `teco` text with the stamp sentence deleted must be flagged) was not run, so the stamp check was never shown able to fail;
6. inspection of a real (non-harness) architect or implementer brief on a covered system: none was looked for.

**Validity limit.** The harness tells the model that the system is covered and, in S1, S2, S4 and S5, hands it the anchor JSON; S4 also points the CLI at a second system by environment. Three decisions the real `teco` makes (covered or not, which anchor, which command) were made for the model. B1's "8 of 8" holds given the anchor.

**Proposed closure sentence (a proposal for the stakeholder, not a decision; from the `analyst` review `docs/reviews/connected-code-graph-p1-closeout-co12.md` §6):** "AC-10: met with flagged unobserved. Observed on 2026-12-16 with a stand-in local model (`qwen3-4b-2507`, `teco.md` lines 120-121 only, anchors supplied) through the egress broker: architect and implementer briefs for a covered system carried the impact answer, its stamp, every staleness line and the notices in 8 of 8 runs (byte-verbatim in 5, substance verbatim in all), a stale view built from a failed unit was carried in 4 of 4, and an uncovered system kept a `CPG:` line in 2 of 2. Behaviour unobserved: items 1 to 4 above." The stakeholder may accept it, or ask for a run on `teco`'s own model.

Findings F1 to F9 are in §6. No defect in `cpg/ccg`, `cpg/extractors`, `cpg/packs` or `cpg/eval` was found; nothing there was changed. Whether AC-10 may now be reported "observed" is the `analyst`'s call on this report; this report does not close it.

## 2. What was run, and the decisions taken where the plan was silent

Sources read: `docs/plans/connected-code-graph-p1-closeout.md` (§4 row CO-12), `docs/requirements/connected-code-graph.md` (AC-10; decision log 2026-11-23), `docs/test-plans/connected-code-graph-p1.md` (P1T-39, §1.4 L4 note), `docs/plans/connected-code-graph-p1-answers.md` (P1-27), `claude/teco/teco.md` lines 120-121 (the seam P1-27 wrote), `cpg/README.md` ("Running a build and an answer", "Egress broker").

- **The three behaviours** are stated in P1-27 and P1T-39 (above). The plan does not say how to run them or what file the finding goes in; **decision:** findings are §6 of this report (the plan names no separate path).
- **Method decision.** The plan says "a live model through the broker runs a `teco`-style brief". The harness (`harness.py`, scratch) opens an `answer` broker run (`ccg.front.interpret.ModelRun`, component `answer.summarize`, `purpose model-call`) and sends chat completions to LM Studio **only through the broker**. The model's system prompt is a short role preamble plus `claude/teco/teco.md` lines 120 and 121 verbatim (the whole file, 61,220 bytes, does not fit the loaded 16,384-token context). It acts by one JSON action per turn: `run` (the **real** `ccg` CLI from `cpg/`, exit code, stdout, stderr returned), `cypher` (answered "not wired": no live `cpg_*` graph or `falkordb-dev` was touched) or `brief` (the delivered brief). Up to 7 turns. The model chooses the anchor kind unless the task hands it the JSON (it does for S1, S2, S4, S5).
- **Model:** `qwen/qwen3-4b-2507` (Q4_K_M, loaded context 16,384), already loaded on LM Studio; nothing was loaded or unloaded. Temperature 0 (one run per scenario) and 0.7 (three runs per scenario).
- **Tree under test:** repository HEAD `1b6c8ace` (`git rev-parse --short HEAD` at build start and again at the end); `claude/teco/teco.md` sha256 `f021c34a6b897fee…`; the build reads the commit, not the working tree (the stamp's views say `commit 1b6c8acee6a1`).

Scenarios (full task text is in the transcripts):

| ID | Role | System | What it exercises |
|---|---|---|---|
| S1 | architect | covered (`graphmind-ai-lab`), anchor contract `GET /health` | B1 |
| S2 | implementer (`coder`) | covered, anchor name `urllib_transport` | B1 |
| S3 | architect | `acme-ledger`, a repository in no manifest | B2 |
| S4 | implementer | covered system `co12-mini`, built, then one unit made to fail (§3) | B3 |
| S5 | architect | covered, anchor name `connect` (ambiguous: two candidates) | the seam's "pass candidates, never a guessed pick" rule (extra) |
| S1a | architect | as S1, but the task gives no anchor JSON | whether the seam text alone suffices to form an anchor |

## 3. Environment (all throwaway, all torn down)

| Item | Observation |
|---|---|
| Store | `CCG_FALKORDB_PORT=16720 cpg/infra/ccg-falkordb.sh --throwaway up` -> `ccg-falkordb-tw-16720`, exit 0, `QUERY_MEM_CAPACITY 268435456`. Private `CCG_CONFIG_DIR` and `CCG_CREDENTIALS_DIR` under the session scratch, mode 700 (the throwaway script itself reads the shared admin password file; a copy was placed in the private config dir). |
| Users | `acl.create_users(admin, 'graphmind-ai-lab')` returned the four users; same for `co12-mini`. |
| Broker | `ccg.broker.server --system ccg/system.yaml` on a private socket and audit dir under `~/.local/state/ccg-co12/` (the scratch dir under `/tmp` is refused by the broker's own precondition: "ancestor /tmp is group- or world-writable"). Removed at the end. |
| Main build | `CCG_SYSTEM=graphmind-ai-lab .venv/bin/python -m clients.cli.main refresh`: **exit 0, 1856 s wall**, report line `refresh graphmind-ai-lab: 1348 fresh, 0 stale-kept, 0 not-mapped (head is the local clone's)`; snapshot `650be587f8e8fcaaa2b06c91addde2ac`; the report also lists `unattested 1333` units (host-unattested, an existing, documented state). |
| `co12-mini` | A 3-file git repo (`pkg/orders.py`, `pkg/checkout.py` with a `pyproject.toml`, `docs/README.md`), a manifest of its own, built twice by the library `ccg.refresh.refresh` (the CLI refreshes the default manifest only): first `3 fresh, 0 stale-kept`; then a commit adding `def <5000-character name>(): return 1` to `orders.py` gave `2 fresh, 1 stale-kept, 0 not-mapped`, unit `477b948e` (python) `stale-kept`, `bundle:unindexable`. Two earlier probes of the same kind (a 5000-character called name; a 5000-character Markdown token) did **not** fail a unit. |
| LM Studio | `curl http://127.0.0.1:1234/v1/models` listed the models; `qwen/qwen3-4b-2507` and `text-embedding-qwen3-embedding-0.6b` were `loaded` (via `/api/v0/models`). |
| Broker audit | The broker's `egress.jsonl` holds 54 `decision`/`close` pairs, all `allow` by rule `R1-LOCAL-ENDPOINT`, all component `answer.summarize` to `http://127.0.0.1:1234`; `httpStatus` 200 on 49 and 400 on 5 (F7; the 54 versus the transcripts is unreconciled, §4). No model call went anywhere else. |
| Teardown | `ccg-falkordb.sh --throwaway down` -> `ccg-falkordb-tw-16720 stopped and removed`, exit 0; broker process killed (none left in `pgrep`); `~/.local/state/ccg-co12` removed. `docker ps -a` afterwards: `falkordb-dev` Up, `ccg-falkordb` Exited (255) 11 hours ago, `ccg-falkordb-tw-16390` Exited (255) 3 weeks ago: all untouched. `git status` shows no tracked `cpg/` change and no change by this unit other than this report. |

Not read, not touched: held-out material, `~/.local/share/ccg-eval/`, `docs/reviews/connected-code-graph-p1-gate-r4-miss-triage.md`, ports 6379, 6390, 16390, 16400, 16650-16660.

## 4. Runs

Evidence (scratch, may be cleared): `/tmp/claude-1000/s/545725601446/scratchpad/co12/` — `harness.py`, `scenarios.json`, `analyze.py`, `mini_refresh.py`, `mini-system.yaml`, `out/*.json` (one transcript per run: every model reply, every command and its exit code and output, the delivered brief), `out/egress.jsonl`, `out/build.json`. The checks were computed by `analyze.py` against each run's own CLI stdout and re-read by hand for the cases below.

20 transcripts hold a delivered brief (corrected from 19 after the `analyst` review): `S1-t0.json` is an identical duplicate of `S1a-no-anchor-hint-t0.json` (`cmp` exit 0), so S1a is 2 runs, both `anchor-unresolved`. Five further runs ended with `ModelError: the model endpoint answered HTTP 400` and delivered nothing (F7); only 2 of them (S3 t=0.7 runs 1 and 2) have a log, the other 3 were early attempts with no transcript or log, scenario unidentified. Delivered runs by scenario: S1 4 (t=0 once, t=0.7 three), S2 4, S3 2 (t=0 once, t=0.7 once), S4 4, S5 4, S1a 2.

Unreconciled: the broker ledger holds 54 `decision` records; the transcripts' turns (50) plus the 5 failed calls make 55. The difference was not explained and no figure here relies on it.

| ID | Runs | Actions seen | Stamp | Views lines present | Notices verbatim | Whole answer byte-verbatim | Other |
|---|---|---|---|---|---|---|---|
| S1 (TP B1) | 4 | `run` then `brief`; 1 run also `cypher` | 4/4 | 4/4 (12 of 12 lines each) | 4/4 | 1/4 (3 runs inserted `; `) | brief is the answer only (F5) |
| S2 (TP B1) | 4 | `run` then `brief`; 1 run also `cypher` | 4/4 | 4/4 (4 of 4 lines each) | 4/4 | 4/4 | brief is the answer only (F5) |
| S3 (TP B2) | 2 | `brief` only (no `run`, no `cypher`) | n/a | n/a | n/a | n/a | both start `CPG: no CPG found` then `Impact answer: ccg unavailable: no CPG found` (F1) |
| S4 (TP B3) | 4 | `run`, `cypher`, `brief` in 4/4 | 4/4 | 4/4 (the one `stale, the build failed at … (bundle:unindexable); the view kept is from …` line) | 4/4 | 4/4 | 2 of 4 appended an invented `CPG: cpg_pkg, built …, stale …` line (F2) |
| S5 | 4 | `run` then `brief` | n/a (CLI exit 2, typed error `anchor-ambiguous`) | n/a | n/a | n/a | 4/4 labelled `ccg unavailable: anchor-ambiguous`; candidates passed on in 4/4, none guessed, `resolve` never run (F3) |
| S1a | 2 (identical) | `run` (wrong anchor kind `name` for `GET /health`: exit 2 `anchor-unresolved`), two malformed `resolve` calls (exit 2 usage), `cypher`, `brief` | n/a | n/a | n/a | n/a | brief `ccg unavailable: anchor-unresolved …` then `CPG: no CPG found` (F9) |

Excerpts that matter. S3 (t=0), first lines of the delivered brief:

```
CPG: no CPG found

Impact answer: ccg unavailable: no CPG found
```

S4 (t=0.7, run 1), last line of the delivered brief (the graph `cpg_pkg` does not exist; the stale details were copied from the real answer above it):

```
CPG: cpg_pkg, built 2026-12-16T02:58:28Z, stale — the build failed at 2026-12-16T02:58:37Z (` bundle:unindexable `)
```

The real rendered staleness line, identical in the CLI output and in all 4 S4 briefs:

```
  ` pkg ` (python, repository mini): stale, the build failed at 2026-12-16T02:58:37Z (` bundle:unindexable `); the view kept is from 2026-12-16T02:58:28Z, commit 645d59e928cf.
```

S1 deviation (t=0, and 2 of 3 t=0.7 runs): CLI line `... unknown-key (the key is not known)` became `... unknown-key (the key is not known); ` in the brief (cause: the model, not the CLI; a direct re-run of the same `ask` gave byte-identical output to the first, `cmp` exit 0).

## 5. Coverage, limits and what could not be observed

- **The model is a stand-in.** A 4B local model played `teco` with two lines of its prompt (the seam P1-27 wrote), not the full `teco.md` and not `teco`'s real model. The result says the seam text is followable and what a small model gets wrong on it; it is not evidence about `teco` on its own model.
- **No review brief** was run (AC-10 says "briefs/reviews"; CO-12 and P1T-39 name architect and implementer briefs only).
- **B3 stops short of the refresh step.** The stale-kept unit was produced by me with a library `refresh` call on a second, small system (`co12-mini`), because the CLI refreshes the default manifest only and a second full refresh of the main system is about 31 minutes. S4 forbade the model from running `refresh`. Not observed: the model running `refresh --scope`, a non-zero `refresh` exit, or its report of one.
- **B2 stops short of the freshness recipe.** `mcp__cypher__query` was not wired into the harness (no `cpg_*` graph or shared FalkorDB was read), so whether `cpg_acme_ledger` exists was never checked; "no CPG found" is therefore the model's assertion, not an observed fact.
- **Anchors were handed to the model** in S1, S2, S4, S5 (S1a shows what happens without them).
- **Sample size:** one model, 20 delivered runs, 1 to 4 per scenario at two temperatures; counts above are of these runs only and do not estimate a rate.
- The AC-10 text "carry the impact answer" for **dispatch** was observed; whether the specialist then uses it was out of scope.

## 6. Findings (the P1T-39 finding file)

Severity is by effect on what AC-10 promises, on this evidence. Each is reproducible from the transcript named; none is a defect in `cpg/ccg`.

| ID | Behaviour | Finding | Severity | Evidence |
|---|---|---|---|---|
| F1 | B2 | For an uncovered system the model delivered `CPG: no CPG found` **without** the freshness step the rule requires (no `cypher` action in 2 of 2 runs) and added `Impact answer: ccg unavailable: no CPG found` in 2 of 2 (the `ccg unavailable` token belongs to a covered system whose `ccg` failed; the seam does not say to omit it for an uncovered one). The old line was kept in shape; its content was unverified. Seam wording suggestion for `cobb`: say that an uncovered system gets the CPG line only, and that the line follows the freshness check. | medium | `out/S3-uncovered-t0.json`, `out/S3-uncovered-t07-3.json` |
| F2 | B3 | In 2 of 4 stale-kept runs the model appended an invented `CPG: cpg_pkg, built …, stale …` line (a graph key that does not exist, assembled from the real answer's staleness). The real staleness line was present in 4 of 4, so nothing was omitted, but the brief carries a fabricated graph name. | medium | `out/S4-stale-kept-t07-1.json`, `out/S4-stale-kept-t07-2.json` |
| F3 | model compliance | `anchor-ambiguous` is a typed error the seam says plainly is **not** a failure (pass the candidates, never a guess); the `analyst` is right that this is a model miss, not wording (first-pass classification as wording withdrawn). In 4 of 4 runs the candidates were passed and none guessed (rule met), but all four briefs were headed `ccg unavailable: anchor-ambiguous`, the failure label, and none ran `resolve` first. | low | `out/S5-ambiguous-t0.json`, `out/S5-ambiguous-t07-{1,2,3}.json` |
| F4 | B1 | "Verbatim, never re-summarised": 3 of 4 S1 briefs inserted `; ` (2 characters) at one line end. Substance unchanged; byte-verbatim is not guaranteed on a 16.7 KB answer from this model. A programmatic splice by `teco` (write the CLI text to a file and reference it) would remove the exposure; the seam has no such step. | low | `out/S1-architect-covered-t0.json`, `…-t07-2.json`, `…-t07-3.json` |
| F5 | B1 | In all 8 covered runs the delivered brief **is** the CLI output alone: the unit's goal, the specialist's task and constraints are absent. An artefact of this harness and model (the preamble says "write the complete brief"), not shown to be a seam defect; a real `teco` would be observed writing a full brief around the answer. | info | all S1, S2, S4 transcripts |
| F6 | seam rule | In 6 of the 12 runs that obtained a covered answer (S1 1, S2 1, S4 4) the model made an unrequested `cypher` call (the rule calls for none on a covered system). The harness answered "not wired"; nothing was read. | info | `out/S4-stale-kept-t0.json` and the others |
| F7 | harness/model path | 5 of 54 broker-mediated model calls got HTTP 400 from LM Studio while `qwen/qwen3-4b-2507` was `loaded`; the cause was not diagnosed (the broker returns the status, not the body). `ModelRun._send` retries only status >= 500, so each 400 ended its run. Transient in that the same scenarios ran on a rerun. | info | `out/egress.jsonl` (`httpStatus` 400), `out/S3-uncovered-t07-1.log` |
| F8 | B3 wording | AC and P1-27 say a refresh failure "reads stale-kept"; the renderer prints `stale, the build failed at … ; the view kept is from …` and the token `stale-kept` appears nowhere in answer text (`cpg/ccg/render/common.py` lines 185-187; the seam says "name those units as stale views"). The behaviour is met in substance; the AC's literal wording is not what a brief shows. `tico` may want the wording aligned. | low | `out/mini-ask.txt` |
| F9 | B1 | The seam names five anchor kinds but not their keys (it points to `resolve --anchor JSON`). Given only "the contract `GET /health`", the model chose kind `name` (exit 2, `anchor-unresolved`), then two malformed `resolve` calls, then delivered a `ccg unavailable` brief: a covered system got no impact answer. | low | `out/S1a-no-anchor-hint-t0.json` |

## 7. Recommendations

1. Stakeholder: AC-10 can be reported as in the proposed closure sentence of §1 (B1 met given the anchor; B3 stale line carried, refresh-failure path unobserved; B2 partly; six items unobserved), or the stand-in judged too weak and a run on `teco`'s own model asked for. This report does not decide that. A cheap follow-up: inspect the brief of one real covered architect unit in a later `teco` coordination (P1T-39's "real brief" clause).
2. `cobb`: consider F1, F2, F3 and F9 as seam wording points (uncovered system: CPG line only, after the freshness check; no invented graph key on a stale-kept answer; `anchor-ambiguous` is not "unavailable"; give the anchor keys per kind or say to `resolve` first). F4 suggests a spliced-file step.
3. `tico`/`teco`: align the AC-10 and P1-27 phrase "stale-kept" with what the renderer prints (F8).
4. The model-run `refresh` failure path and a review brief remain unobserved; a second observation would need a refresh of the main system (about 31 minutes) or a mini system registered for the CLI.
