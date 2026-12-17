# TD-2 gate: `refresh` failures after the swap rename

> **Status:** active · **Owner:** `analyst` · **Tracks:** C-1001

## Scope and verdict

Reviewed: the uncommitted diff of `cpg/ccg/refresh.py`, `cpg/ccg/store/swap.py`, `cpg/clients/common.py`, `cpg/tests/test_refresh_live.py`
and the new `cpg/tests/test_refresh_after_rename.py`, against `HEAD` (`36f554c8`), for P5-1 of `docs/reviews/connected-code-graph-p1-32b-impl.md`
and the C-1001 `refresh` bullet in `docs/BACKLOG.md`.

**Verdict: approve with suggestions.** No blocker or major. The contract holds in every case I ran.

CPG: considered, not relevant — one short call chain with two product callers (CLI, MCP), found by grep and checked by execution.

Run, in a copy of `cpg/` outside the repo:

- Offline baseline over the test files that touch swap, client, loader or gate: 1005 passed, 312 live deselected.
- `test_refresh_live.py` with `CCG_REQUIRE_LIVE=1` on my own throwaway (16670, since removed): 5 passed.
- A real-socket probe (A1) and 19 mutants (A2).

Not run: the full default suite (the coordinator runs it), other live files. `SIGTERM` and `SIGKILL` are uncatchable by default and outside the contract.

## The implementer's three claims

1. **"The product misreported; it did not strand": correct.** On `HEAD` code, all three lost-reply shapes replaced the live graph and the next
   refresh succeeded. What was wrong was the report: `store-error` with no mention of the replacement, or a raw `KeyboardInterrupt`.
2. **Rejecting the "is live present?" probe for the product: correct.** A product refresh normally starts with an old live graph, so the probe
   answers yes before and after the rename. `renamed` (False / None / True) does tell them apart. The finding's probe was written for the gate,
   which builds into an empty store, and it is already there (`cpg/eval/tools/gate_run.py:651`; Pass 6 records "P5-1 fixed").
3. **No new error code or answer-contract change: correct.** `refresh-failed` and `store-auth` already exist and the success payload is unchanged.
   Behaviour does change: a post-rename failure that was `store-error` is now `refresh-failed`, and a post-rename interrupt is now a typed payload
   (CLI exit 2) instead of propagating. Both follow from the contract. A grep of `docs/plans/` and `cpg/README.md` found no statement of refresh error codes.

## Findings

### Minor

**F1. Report construction after the swap is unpinned (verified, M16).** Moving the `return {...}` of `Client.refresh` (with `report.lines()`)
out of the `try` leaves 329 tests passing. The code is right today; that move would turn a failure there back into a raw, untyped one.
Add to `cpg/tests/test_refresh_after_rename.py` (run: passes on the diff, fails on M16):

```python
def test_report_failed(rig, monkeypatch):
    monkeypatch.setattr(RF.RefreshReport, "lines", boom(RuntimeError("r")))
    with pytest.raises(RefreshFailed, match="live graph has been replaced"):
        rig.client.refresh()
```

**F2. A lock lost before the rename is unpinned on the client side (verified, M18).** Setting `res.renamed = None` above the lock check
(`cpg/ccg/store/swap.py`) survives: that refusal would then claim "may have been replaced" although nothing was renamed. Add (run: passes on the diff, fails on M18):

```python
def test_lock_lost_before_rename(rig, monkeypatch):
    def replay(conn, key, system):
        rig.fakes.shared[LOCK] = "someone-else"
        return 0
    monkeypatch.setattr(SW, "replay_verdicts", replay)
    with pytest.raises(StoreError) as info:
        rig.client.refresh()
    assert "replaced" not in str(info.value) and rig.fakes.shared[LIVE] == "old"
```

**F3. The backlog bullet is inaccurate and needs closing with the unit (verified by read and probe).** It says product code "strands" the store
with "no remedy". The stranding was the gate's (closed earlier); the product defect was the misreport this diff fixes. Delete the bullet at
close, and record the fix in `docs/HISTORY.md` with that distinction. Neither is in the diff.

### Nit

**F4. A regression in interrupt handling aborts the pytest session instead of failing a test (verified, M07).** With `except Exception` in the
client, the run ends with "3 passed" and exit 2; the rest of the file never runs. It is still red, but easy to misread. In the interrupt cases
(offline and live), `pytest.raises(BaseException)` then `assert isinstance(info.value, RefreshFailed)` would report a failure (suggestion not run).

**F5. `except ResponseError: res.renamed = False` depends on zero retries (inferred).** A retried, already applied `RENAME` would answer
"no such key", a `ResponseError`, and be reported as not replaced. Production connections use `loader.zero_retry()`, which existing tests pin,
and my real-socket probe reported correctly. A half-line comment at the `except` would stop someone enabling retries without seeing this.

## What is solid

- `renamed` is set before the command is sent and settled only by a reply, so an interrupt on either side of the call reports the uncertain state.
- The result object is filled in place, so it survives any raise. `ccg.refresh.refresh` still raises the original exception to `gate_run`.
- Failures and interrupts before the rename behave as before.
- The new tests run the real `refresh` and `swap`, and their expected values are literals.

## Open questions

None.

## Appendix

### A1. Real-socket probe

A TCP proxy between `Client` and the throwaway forwarded `RENAME` and then lost the reply; production `loader.connect` (4 s socket timeout).

| Case | Live replaced | Diff | `HEAD` |
|---|---|---|---|
| Connection dropped | yes | `refresh-failed`, `ConnectionError`, "may have been replaced" | `store-error` |
| Reply held until timeout | yes | `refresh-failed`, `TimeoutError`, "may have been replaced" | `store-error` |
| Reply held, real `SIGINT` | yes | `refresh-failed`, `KeyboardInterrupt`, "may have been replaced" | raw `KeyboardInterrupt` |
| `RENAME` refused by ACL | no | `store-error`, `NoPermissionError` | the same |

After the first three, the next refresh succeeded on both trees and no lock was left. After the refusal it failed again, as expected with `-rename` still revoked.

### A2. Mutants

"Red" means a test failed or the session aborted on the planted interrupt.

| Mutant | Result |
|---|---|
| M01 no `None` mark before `RENAME` | red |
| M02 refused `RENAME` not reset to `False` | red |
| M03 any `RENAME` failure counts as refused | red |
| M04 `swap` ignores `result=` | red |
| M05 `refresh` does not pass `result` | red |
| M06 client does not pass `swap_result` | red |
| M07 client catches `Exception` only | red, by session abort (F4) |
| M08 `None` treated as not renamed | red |
| M09 always "has been" | red |
| M10 always "may have been" | red |
| M11 no auth branch after the rename | red |
| M12 auth message drops the advice | red |
| M13 advice drops "run refresh again" | red |
| M14 pre-rename interrupt wrapped | red |
| M15 replaced case raises `StoreError` | red |
| M16 report built outside the guarded block | **survived** (F1) |
| M17 `renamed` never set `True` | red |
| M18 `None` set before the lock check | **survived** (F2) |
| M19 `None` set before the pre-rename replay | red |
