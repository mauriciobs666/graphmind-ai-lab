# Connected code graph: attribution of the red tests (TD-1)

> **Status:** active · **Owner:** `tdd-engineer` · **Tracks:** C-1001

Every red observed is attributed. Only the 3 `test_no_network.py` failures stay red (llm-gateway feature). No product defect was found.

## Runs

| Run | Tree | Result |
|---|---|---|
| Default, before fixes | live tree, `6a11725f` | 10 failed, 18560 passed, 10 skipped, 531 deselected, 1 xfailed |
| Default, fresh clone | `9f88472a` plus the `test_flow_p1.py` and `test_scip_parse.py` fixes, own venv shim | 4 failed, 18468 passed, 110 skipped, 531 deselected |
| Live, before fixes, `test_ddl_live.py` deselected (it targeted 6390) | live tree with the fixes above | 1 failed, 511 passed, 11 skipped, 18590 deselected |
| Live, final | live tree, all fixes | 520 passed, 11 skipped, 18582 deselected, exit 0 |
| Default, final | live tree, all fixes | 3 failed (all `test_no_network.py`), 18568 passed, 10 skipped, 531 deselected, 1 xfailed |

Live runs used a throwaway store on 16660 with `CCG_REQUIRE_LIVE=1`; the gate tests also start and remove their own throwaways from 16420 up.

## Reds

| Test | Cause | Class | Reproduction | Action |
|---|---|---|---|---|
| `test_scip_parse.py`, 4 memory tests | The child reported `ru_maxrss`, which Linux keeps across `execve`, so it showed the pytest process's size (591 MB against a 300 MB bound) | harness defect, order-dependent (passes alone) | a child of a parent holding 600 MB reports `ru_maxrss` 583 MB, `VmHWM` 9 MB | reads `VmHWM`; new test with a 600 MB parent |
| `test_flow_p1.py`, 3 record tests | `f4ef2239` appended the first `preregistration.jsonl` line with no `id` key; the helpers did `["id"]` | test defect | `KeyError: 'id'`, alone and in the suite | `.get("id")`; the record file is untouched |
| `test_eval_tools.py::test_derived_fixtures_match_builders` | The builder put this checkout's `AGENTS.md` path into fixtures committed with the original path | path-dependent | fresh clone | `REPO_AGENTS` is the recorded literal; fixtures unchanged |
| `test_broker_audit.py`, default audit dir | The child imported whichever `ccg` the venv's editable install points at | path-dependent (venv from another checkout) | clone tree run with the original checkout's venv | child gets `PYTHONPATH` of this checkout |
| `test_ac8_lib.py`, second-signal test | Signals were sent on a timer; a bash not yet scheduled held TERM and INT pending together and ran the INT trap first: exit 130, not 143 (cleanup still ran once) | flaky test | `SIGSTOP` bash, send TERM, TERM, INT, `SIGCONT`: exit 130, intermittently (the review saw 5 of 40, and 6 of 30 for a TERM, INT variant; the rest 143). 30 idle repeats all passed | cleanup now waits for a release file, so the extra signals arrive during it. TERM and INT pending together *before* cleanup starts is no longer exercised (either exit code is nonzero and cleanup runs once) |
| `test_indexed_live.py`, 4096-byte key (live) | `81ef5647` (P1-55) makes a consumer URL with no literal segment keyless, so the expected "consumer's own point" no longer exists | stale expectation | same input: `81ef5647~1` yields point `* /{?}`, `81ef5647` yields none and `consumer-key-none` | expects no point; asserts the provider symbol and call site loaded |
| `test_ddl_live.py` (live) | Targeted the shared `ccg-falkordb` on 6390 and fell back to `~/.config/ccg`, against the live tier's throwaway rule | harness defect, environment | read from the code; not run against 6390 | takes the throwaway like the other live tests |
| `test_no_network.py`, 3 tests | `ccg/gateway/brokertransport.py:27` imports `BrokerClient` | llm-gateway feature, out of scope | still red in both default runs | none |

### Priors that did not fail

- **Leaf-harness survivor-tell:** its unmutated control runs the gate suite, `test_rule_pack_schema.py` included, so any red there fails it. Removing one `package-data` glob (the red P1 had then, fixed by `e7fdde48`) reproduces it. It was a knock-on red, not a harness fault.
- **`test_units` golden:** `b52059c6` regenerated it (3 new units). It passes in every default run here; nothing was re-baselined.

## Mutation checks

Each changed test was seen to fail against a broken copy, which was then put back.

| Test | Break |
|---|---|
| `test_scip_parse.py` memory | materialised sub-messages; kept range elements; restored the `ru_maxrss` probe |
| `test_flow_p1.py` records | `load_record` falls back to the v1 record |
| `test_ac8_lib.py` | `lib.sh` no longer ignores signals during cleanup |
| `test_broker_audit.py` | `DEFAULT_AUDIT_DIR` relative to the working directory |
| `test_eval_tools.py` | one committed fixture byte changed |
| `test_indexed_live.py` | a keyless consumer still gets a contract point |

`test_ddl_live.py` changed only its connection; its five broken-DDL tests pass on the throwaway.

## Also changed

`cpg/README.md`: the documented live command used port 6390, which the store tests refuse, so they skipped; it now uses a throwaway.

## Not run

- Opt-in gates skipped by design: `CCG_LEAF_MUTATION`, `CCG_S28_RECOMPUTE`, `CCG_FSTRING_LIVE`, `CCG_SELFRULE_LIVE`, `CCG_PROJ_LIVE`.
- One `test_engine_superset_dev.py` live test skips itself (run-at-the-pinned-engine history).
- The shell and mutant scripts under `sandbox/tests/` and `infra/tests/` are not part of pytest.
- A fresh clone skips the slice tests whose `.ccg-work/` artifacts are gitignored; they are unrun there, not green.
