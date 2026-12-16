# Review: connected code graph, TD-1 red-test fixes

> **Status:** active · **Owner:** `analyst` · **Tracks:** C-1001

## Scope and verdict

Uncommitted diff of `cpg/README.md` and `cpg/tests/{test_ac8_lib,test_broker_audit,test_ddl_live,test_eval_tools,test_flow_p1,test_indexed_live,test_scip_parse}.py`, plus `docs/test-reports/connected-code-graph-td-red-tests-report.md`, against HEAD. Not reviewed: `cpg/ccg/`, other tests, the full suite.

**Verdict: approve with suggestions.** No fix weakens a check in a way that matters, no expectation was updated to match a defect, and every attribution I checked holds. No blocker or major.

CPG: considered, not relevant — a test-only diff, read and mutated directly.

## Answers to the gate questions

All mutations and old-commit runs were made on copies in the session scratchpad.

| Question | Result | How verified |
|---|---|---|
| `test_indexed_live` against `81ef5647` | True. On the same 4100-byte input, `81ef5647~1` yields the consumer point `* /{?}`; `81ef5647` yields no point and `consumer-key-none`. P1-55 makes this deliberate. The long segment is opaque because `mask_http_segments` screens it, not because of the 4096 limit. | Ran both commits. With the keyless rule disabled, the live test fails. |
| `test_flow_p1` against `f4ef2239` | True. Its appended line (11th) is the first with no `id`. `.get` only stops the helpers crashing on such lines; the membership and `load_record` assertions are unchanged. | Read the file and the commit; raw `KeyError: 'id'`; a v1 fallback planted in `load_record` turns 3 tests red. |
| scip RSS measurement | Still catches an unbounded read. Keeping all range elements: 1361 MB against the 300 MB bound. Materialising sub-messages: 616 to 625 MB, three tests red. Restoring `ru_maxrss` under the 600 MB parent: 611 MB, the new test red. | Ran the three mutants. |
| `test_ddl_live` and 6390 | It can no longer reach the shared store. `loader_helpers.throwaway_port` refuses 6379 and 6390 and any port without a `ccg-falkordb.throwaway=1` container; `admin_password` refuses `~/.config/ccg`. Only the connection changed. | Read the code (not probed against 6390); ran the live test on my own throwaway on 16670. |
| `test_broker_audit` | True, and still discriminating. The HEAD version fails when run from a second tree with this venv; the new one fails on a working-directory-relative `DEFAULT_AUDIT_DIR`. | Ran both. |
| `test_eval_tools` | No weakening. The literal is the path the committed fixtures embed, so the leak assertion still checks the planted value. Fixtures test passes from a second tree. | Read and ran. |
| `test_ac8_lib` | True, and the new test is stronger. It goes red without the signal ignore (130 or 129, not 143), and passed 150 of 150 under 24 busy loops on 8 CPUs. | Ran the mutants and the stress loop. |

**Counts.** The five rows of the report's "Runs" table match `default-1.txt`, `clone-1.txt`, `live-1.txt`, `live-2.txt` and `default-2.txt` in the scratchpad.

**Targeted runs on the real tree:** scip and ac8 110 passed; broker audit and flow 226 passed, 1 skipped (opt-in); three `eval_tools` tests passed. Live `test_ddl_live` and `test_indexed_live` (copy, throwaway 16670): 19 passed, 15 deselected. The throwaway was removed.

## Findings

### Minor

1. **The ac8 reproduction is intermittent, and the report states it as deterministic** ("`SIGSTOP` bash, send TERM, TERM, INT, `SIGCONT`: exit 130"). The script `ac8repro.py` gave exit 130 in 5 of 40 runs, and a TERM, INT variant in 6 of 30; the rest gave 143. The cause stands, but someone re-running it once would likely reject it. No raw file I searched shows the original ac8 red, and the broker-audit red is in none either (I reproduced that one). Suggestion: say "intermittently (about 1 in 6)" and say where each red was observed. Verified by running.
2. **The new ac8 test narrows one case, and the report does not say so.** TERM and INT pending together *before* cleanup starts is no longer exercised. `cpg/sandbox/ac8/lib.sh` then exits 130 or 143 depending on which trap bash runs first; both are nonzero and cleanup runs once, so this is not a product defect. Suggestion: one clause in the report's row. Verified by the reproduction above.

### Nit

3. `cpg/tests/test_ac8_lib.py`: if an assertion fails before `release.touch()`, the script's `while [ ! -e release ]` loop spins forever as an orphan. A bounded loop works: `for _ in {1..1500}; do [ -e "$release" ] && break; sleep 0.02; done` (inside the f-string, braces doubled). Run on a copy: green, and still red without the signal ignore.
4. `test_indexed_live` no longer has a surviving contract point in that test, so it would not notice a loader that writes none. `cpg/tests/test_loader_live.py:171` counts every label, `ContractPoint` included, so the coverage exists elsewhere. No change needed (read, not mutated).

## What is solid

- Each red got a mechanism, not a relaxed bound: the RSS fix keeps the 300 and 750 MB limits and adds a test for the probe itself.
- The README command no longer points the live tier at a port the store tests refuse, and `CCG_REQUIRE_LIVE=1` turns a silent skip into a failure.

## Not verified

The report's "Priors that did not fail" (I only saw that `b52059c6` and `e7fdde48` touch the named files), its full-suite and full-live results beyond the raw files, its port 16660, and its `eval_tools` fixture-byte mutant.
