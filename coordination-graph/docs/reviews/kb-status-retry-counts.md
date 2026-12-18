# Review: kb-status retry counts (GAL-F0039, unit U1)

> **Status:** active · **Owner:** `analyst` · **Tracks:** GAL-F0039

## Scope and verdict

Reviewed the uncommitted U1 diff in `coordination-graph/` (`coordgraph/kbsync.py` `_retry_note` and `status(retry_max=...)`, `coordgraph/commands_kb.py`, `tests/test_kbsync.py`, `tests/test_kb_cli.py`) against `coordination-graph/docs/plans/kb-status-retry-counts-coordination.md`, root `REVIEW.md` and `coordination-graph/AGENTS.md`. The other in-flight unit's files and the spec update (U3) were not reviewed.

**Verdict: approve with suggestions.** No blocker or major. The feature does what the backlog item asks, changes no retry decision, and its tests have teeth.

CPG: considered, not relevant — a ~15-line read-only formatting change in a Python component with no loaded CPG, traced by hand and executed.

## Checks run

- `.venv/bin/python -m pytest -m 'not live' -q tests/test_kbsync.py tests/test_kb_cli.py` from `coordination-graph/`: 104 passed. Not run: the rest of the suite, because the other unit may be red mid-build.
- Probe of `_retry_note` over 17 row shapes (`/tmp/claude-1000/s/138383276419/scratchpad/probe.py`). Results:

| Row | Output |
|---|---|
| no `retryCount`, or 0, or null (even with `lastRetryAt`) | `no retry yet; limit 3` |
| 1 with `lastRetryAt` 1700000000000 | `retry 1 of 3, last 2023-11-14T22:13:20Z` |
| 2, `lastRetryAt` missing, null or 0 | `retry 2 of 3` (no crash; this was the untested case) |
| 3 | `retry 3 of 3, last …; limit reached` |
| 7 | `retry 7 of 3, …; limit reached` |
| string `"2"` and `"1700000000000"` | parsed like integers |
| float values | parsed |
| `retryCount` `"abc"`, `lastRetryAt` `"x"`, `lastRetryAt` 10**20 | raise `ValueError` or `OSError` |
| `retryCount` -1 | `retry -1 of 3` |

- The timestamp is read as epoch ms (`/1000`) and rendered UTC with a `Z` suffix. `RETRY` writes `timestamp()`, which is epoch ms (`kbsync.py:91`). A seconds value renders as 1970, and one test pins the ms reading.
- Output stays tab-separated: `StatusLine.render` is `kind\twhere\tdetail` (`kbsync.py:806-808`), and the note adds only parentheses, commas and a semicolon to the detail field, with no tabs. Consumers found by grep: `claude/scripts/audit-team.sh:467-476` splits on tab and reads only `$1`, so it is unaffected. `skills/coordination-graph/SKILL.md` has no format parse. The hook's message was not found parsing lines.
- `degraded` lines carry no count: the note sits only in the `not o.ready` branch (`kbsync.py:877-882`), and the test plants `retryCount=2` on a degraded row.
- Configured maximum: `kb_status_cmd` passes `cfg.kb_retry_max` (`commands_kb.py:131`), the same value `_engine` hands the engine, so display and retry decision cannot diverge. A CLI test with `COORDGRAPH_KB_RETRY_MAX=9` pins it.
- No retry decision changes: `status()` is read-only, `_retry_hold` (`kbsync.py:535-548`) is untouched, and `_retry_note` mutates nothing.

## Mutation re-run

Re-run on a copy in `/tmp/claude-1000/s/138383276419/scratchpad/m`, with `coordgraph.__file__` confirmed to point at the copy.

| Mutant | Result |
|---|---|
| `count >= retry_max` changed to `>` | killed (`test_a_failed_doc_line_at_the_limit_…`) |
| `retry_max=cfg.kb_retry_max` dropped from `kb_status_cmd` | killed (`test_kb_status_failed_doc_line_uses_the_configured_retry_maximum`) |
| `/1000` removed | killed, 4 failures including the CLI test |

The delegate's table is credible for these three. Its expected values are literals (`2023-11-14T22:13:20Z`, 3, 7, 9), not read from the constant.

## Findings

### F1 (minor) — a malformed counter makes the whole `kb-status` fail
`int(row.get("retryCount") or 0)` and `int(last)` (`kbsync.py:832-836`) raise on a non-numeric string or an out-of-range `lastRetryAt`. `kb_status_cmd` catches this and reports `kb-status failed` for the whole command, so one bad section hides every other line. `_retry_hold` has the same `int()` at `kbsync.py:537` and would crash `kb-sync` too, so the posture is consistent with the engine. But the diagnostic command is the one that should survive bad data. The writer only ever stores integers (`RETRY` uses `coalesce(...)+1` and `timestamp()`), so this needs hand-edited or corrupted graph data.
Suggestion: have `_retry_note` return `retry count unreadable` when the parse raises `ValueError`, `TypeError` or `OSError`, and add one test. Taking it or recording it as accepted are both fine.

### F2 (minor) — the line reads as contradictory at the limit
At the limit the detail is ``document failed and is not searchable; `kb-sync` retries it (retry 3 of 3, last …; limit reached)``. The first clause says `kb-sync` retries it, while the parenthesis says it will not. `_retry_hold` returns "edit the section to start over" at that point.
Suggestion: when `count >= retry_max`, replace "`kb-sync` retries it" with "`kb-sync` no longer retries it; edit the section to start over". This changes only the wording and the test assertions on `limit reached`.

### F3 (nit) — a count over the maximum prints `retry 7 of 3`
It is reachable after `COORDGRAPH_KB_RETRY_MAX` is lowered. It is truthful, and "limit reached" follows, so no change is needed. A negative count prints `retry -1 of 3`, and the writer cannot produce it.

### F4 (nit) — missing `lastRetryAt` with a positive count is unpinned
It works (`retry 2 of 3`, no `last`), but no test covers it, and the delegate flagged it. If F1 is fixed, add that case to the same test at the same time.

## GAL-F0038 edges against these lines

- Edge 1 (a `refused` section burns a retry count first): `sync_section` and `RETRY` ordering. Does not touch the new lines. Its fix would change what `retryCount` the note shows, but not the code.
- Edge 2 (the `embedded < chunks` snapshot racing an in-flight embed): sets `o.ready` in the observer. It decides `failed-doc` against `degraded` at `kbsync.py:877`, the line just above the new note. It would change which lines carry the note, not the note's code.
- Edge 3 (an already-superseded failed but embedded document reads `degraded`): the same branch and the same neighbour line. The merge-conflict risk is textual, in the 877-882 block. The new `_retry_note` call sits on a separate continuation line.
- Edge 4 (the hook says "not synced" on every edit of a held section): hook and message code. Unrelated to these lines.

None of the four conflicts with U1. Edges 2 and 3 should be done after U1 lands, because they edit the adjacent block.

## What's solid

- The change is small and read-only, and the default `retry_max=RETRY_MAX` keeps older callers working.
- The display and the retry engine read the same config value.
- All three mutants I re-ran were killed, and the degraded-has-no-count and zero-retry paths are pinned.
- The tab-separated format and the one external consumer (`audit-team.sh`, which reads `$1` only) are preserved.

## Open questions

- Is F1 worth a fix, or recorded as accepted? Owner's call.
- The U3 spec update must describe the new detail text for `failed-doc` in `coordination-graph/docs/FORMATS.md` or `DESIGN.md`. The only `retryCount` mention found is `FORMATS.md:286`, which does not cover the output.

## Spec check

Scope: the U3 spec update (`docs/DESIGN.md` §9, `docs/FORMATS.md` §9, `README.md`, `docs/BACKLOG.md`, `docs/HISTORY.md`) against the shipped diff (`kbsync.py` `_failed_doc_note`, `status(retry_max=...)`, `commands_kb.py`, the two test files), root `REVIEW.md` and `coordination-graph/AGENTS.md`. GAL-F0036 files ignored. CPG: considered, not relevant — a string-formatting change traced and executed.

**Verdict: approve with suggestions.** No blocker. U1's F1 and F2 are now applied in code (`_failed_doc_note` returns `(retry count unreadable)` and "no longer retries it"), and the spec describes the applied form.

Checks run:
- `_failed_doc_note(row, 3)` executed over 10 rows (`/tmp/claude-1000/s/138383276419/scratchpad/p2.py`); exact strings, not the tests' wording:

| Row | Output tail |
|---|---|
| `{}` or count 0 | `` `kb-sync` retries it (no retry yet; limit 3) `` |
| 1 + ms timestamp | `` `kb-sync` retries it (retry 1 of 3, last 2023-11-14T22:13:20Z) `` |
| 2, no timestamp | `` `kb-sync` retries it (retry 2 of 3) `` |
| 3 or 7 + timestamp | `` `kb-sync` no longer retries it (retry 3 of 3, last …Z); edit the section to start over `` |
| 3, no timestamp | `` … no longer retries it (retry 3 of 3); edit the section to start over `` |
| `"abc"`, `lastRetryAt` `"x"` or 10**20 | `` `kb-sync` retries it (retry count unreadable) `` |

- DESIGN §9's three quoted shapes, the `, last` omission and the unreadable text all match. "Never fails the command" holds for every unreadable case probed: the function returns instead of raising, and `status()` calls it per line with no other raise site.
- README row matches (`KB_RETRY_MAX`, count and last retry time). FORMATS §9 pointer cites DESIGN §9, which carries the text. No section renumbered.
- `git diff -- coordination-graph/docs/BACKLOG.md`: exactly the 8-line GAL-F0039 item removed, nothing else. HISTORY has its entry (`… (GAL-F0039 delivered)`), which `coordgraph/history.py` reads as delivery-shaped (`<ID> delivered`). `grep -rn GAL-F0039` over the repo: the registry event (`.work-items/registry.jsonl:135`, the `new` event only, nothing to edit), the HISTORY heading, the test banner, the plan and this review. No `Depends on` or other doc cites it.
- `.venv/bin/python -m coordgraph lint`: 1 error, 1 warning, both outside this work (`falkor-chat/docs/BACKLOG.md:169` GAL-I01-D0003 status; `docs/plans/cross-initiative-coordination.md` no-units). Nothing for the touched files. U1 tests re-run: 110 passed.
- Absolute/negative sweep: grep of README, DESIGN, FORMATS, `skills/coordination-graph/SKILL.md` and `coordination-graph/AGENTS.md` for sentences saying `kb-status` prints no count or has no check: none. SKILL.md has no retry text. DESIGN:514-515 ("the hold reason is the `failed` outcome's detail") is about `kb-sync`, still true. AGENTS.md:39-40 states the retry bound, no contradiction.
- Live-spec rules: DESIGN/FORMATS/README additions state current behaviour only, with no version or history language. Growth: new scope only (7 DESIGN lines, one FORMATS clause, one README clause); nothing restated.

### S1 (minor) — the "limit" clause is not in the quoted shapes' variable list
DESIGN §9 writes the at-limit text as `(retry <n> of <max>, last <time>)`, while a count over the maximum also prints (e.g. `retry 7 of 3`) and a missing timestamp drops `, last <time>` there too. The "count with no timestamp" sentence covers the second; "at or above it" covers the first. No change needed; noted so it is not re-flagged.

### S2 (nit) — HISTORY says "all applied" for the review's suggestions
F3/F4 were a nit and a test gap; F4 is covered by the added no-timestamp case (probed above). Accurate enough; no action.

Proposed `REVIEW.md` additions: none. (The existing live-spec lines on negative sentences and absolute words were applied here and found nothing.)
