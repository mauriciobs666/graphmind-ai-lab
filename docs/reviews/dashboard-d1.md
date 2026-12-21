# Dashboard D1 (foundation) — code review

> **Status:** archived · **Owner:** `analyst` · **Tracks:** GAL-F0056

## Scope and verdict

Unit D1 of `docs/plans/dashboard.md` §5: `dashboard/pyproject.toml`, `setup.sh`, `dashboard/__init__.py`, `config.py`, `model.py`, `checks/__init__.py`, `tests/test_config.py`, `tests/test_model.py`, `tests/fixtures/state_golden.json` (all untracked). Baseline: plan §3.5, §4.2, §5 row D1, §6 and `docs/requirements/dashboard.md`. Other units' files (`tests/test_compose.py`, `tests/fakes.py`) were ignored.

**Verdict: approve with suggestions.** There are no blockers. The §4.2 interfaces are complete and usable by D2 to D6. Two majors, both about config values that start silently wrong or pass untested.

CPG: considered, not relevant — new greenfield component, no loaded `cpg_dashboard`, no existing callers.

Evidence run (cwd `dashboard/`, `PYTHONDONTWRITEBYTECODE=1`, pycache cleared):
- `pytest -q tests/test_config.py tests/test_model.py` gave **46 passed**. The full `pytest -q` run fails at collection (`ModuleNotFoundError: dashboard.compose`) because D2's in-flight `test_compose.py` is present. That is not D1's fault.
- `ruff check` on the D1 files passed. `ruff format --check` reported the 4 D1 `.py` files already formatted. `bash -n setup.sh` passed.
- `pip list` in the venv shows pytest 9.2.0, ruff 0.14.14, FalkorDB 1.6.2, and `coordination-graph` and `dashboard` editable. The pins match `coordination-graph/pyproject.toml` and `mcp-monitor/pyproject.toml`.
- Mutation run (~30 mutants, each restored and the tree checked clean). Results below.

Note on method: the first mutation pass gave false survivors because same-length edits within one second reused a stale `.pyc`. I reran with `PYTHONDONTWRITEBYTECODE=1` and cleared `__pycache__`. Anyone mutating here should do the same.

## Findings

### Major

**M1. `DASHBOARD_MAX_CONNECTIONS` goes through `int(_num(...))` and can become 0 or absurd** (`config.py:~112`). Executed:
- `0.5` gives `max_connections=0`. D5's "connection cap" then refuses every connection, and startup does not notice.
- `3.9` gives 3.
- `1e308` gives a 309-digit int. A cap that is effectively none.
- `1e400` is refused (inf).

Fix: use an integer parser like `_port` (a plain `int()`, with a bounded range such as `1 <= n <= 1024`). Add a test for `0.5` (refused), `0` (refused), `3.9` (refused) and `1e308` (refused).

**M2. Pins missing for defaults a later unit consumes; 7 mutants survive** (`tests/test_config.py:12-20`). `test_defaults_are_the_documented_budget` pins bind, port, coord_key, cycle and timeout. These mutants all stayed green:
- `FALKORDB_DEV_PORT` 6379 to 6380.
- `CCG_PORT` 6390 to 6391. This is the ccg store's port.
- `FALKOR_CHAT_URL` default `:8200` to `:8201`.
- `COORD_PORT` 6379 to 6380.
- `CCG_HOST` `127.0.0.1` to `0.0.0.0`.
- `MAX_AGE_S` 45 to 46 (`model.py:19`). This is the plan §3.5 freshness number, and D2's compose reads it. The golden pins `POLL_S` and `SCHEMA_VERSION` but not `MAX_AGE_S`. A drift to 46 or 55 breaks the AC-1/AC-5 budget silently.
- `CheckResult.coverage` default `()` changed to `("a",)`.

The first five break probes that would point at the wrong host or port. Fix: one default-values test over all `Config` fields, with expected values written literally from plan §4.2 and §3.3, plus `assert MAX_AGE_S == 45.0` and an explicit `CheckResult("s", 0.0, (), None).coverage == ()`.

### Minor

**m1. An empty-string env value is accepted as a value.** Executed: `DASHBOARD_REPO_ROOT=""` gives `Path('.')`, so repo reads silently become cwd-relative. `DASHBOARD_BIND=""`, `COORD_KEY=""`, `CCG_HOST=""` and `FALKOR_CHAT_URL=""` all load. The numeric parsers do refuse `""`, so the policy is inconsistent. A unit file with `Environment=DASHBOARD_REPO_ROOT=` is plausible. Fix: treat empty as "unset, use default" in `_get`, or refuse with `ConfigError` (pick one and pin it).

**m2. Numeric leniency from `float()`/`int()`.** Executed: `" 5 "`, `"1_0"` and full-width digits (`PORT="８０"` gives 80) are accepted. `CYCLE_S=1e-9` is accepted, so the cycle spins nearly free. Suggest a lower bound (such as `>= 1`) for `CYCLE_S` and `CHECK_TIMEOUT_S`, and an ASCII-digits regex for ports. Low stakes.

**m3. The "never imports" test is weak.** `test_module_does_not_import_repo_code` only inspects column-0 `import`/`from` lines, so an indented or lazy `import coordgraph` would pass. The actual refusal behavior is sound: `load()` checks `COORDGRAPH_*` first and imports only `dashboard.model`. `test_planted_wilib_is_refused_and_never_executed` is a real positive control, because removing the check reddens `pytest.raises`. Stronger and simpler: assert `"coordgraph"` and `"wilib"` are absent from `sys.modules` after the planted load, in a subprocess.

**m4. `Finding` is frozen but not immutable or hashable.** Executed: `hash(f)` raises `unhashable type: 'dict'`, and `f.detail["x"]="y"` mutates in place. D2 and D5 must not put findings in sets or dict keys. Either wrap `detail` in `MappingProxyType` or document it. Also, `title` is whitespace-normalised but not length-bounded (a 10000-word title stays 9999 chars). It may carry untrusted question text, so D4a must clip it, or add `clip(title, N)` here to make "one line" cheap to hold.

**m5. The golden covers `problems` and `unreadable` only.** There is no `clear` or `stale` state. D6 owns those fixtures per §5, so this is fine. D2 should assert compose output against the golden shape, and the golden test never exercises `compose`.

### Nits

- `config.py` `RENDER_S` and `BUDGET_LIMIT_S` live in config but `POLL_S` lives in model. The worst-age arithmetic is in two places: the `worst_age_s` property and `load()` (`worst`). Make `load()` build the `Config` and then use the property, so one copy remains.
- `.venv`, `egg-info` and the caches are gitignored (verified with `git check-ignore`).

## What's solid

- §4.2 is matched line by line: `Finding` fields and cause rule, `CheckResult` including the `ReasonClass` validation in `__post_init__`, `Check` and `ResultStore` protocols, `ComposeFn` with the exact signature, Snapshot, AreaJson, FindingJson, NoticeJson. The closed `ReasonClass` set equals the plan's 14 values, and the test compares against a literal copy.
- Budget arithmetic matches §3.5: 15 + 12 + 10 + 1 = 38, boundary 55 allowed and 56 refused. Mutants `>` to `>=` and limit 56 were both killed. Since `cycle + timeout <= 44`, which is `< MAX_AGE_S` 45, a healthy result can never be older than the composer's cap. Nothing asserts this, but it holds.
- Seams refused without exactly `"1"` (empty and `true` refused), and mutants on `COORDGRAPH_` prefix, `no-fresh-result`, JSON keys `cause`, `source`, `detail`, `kind`, the golden key names, `POLL_S`, `SCHEMA_VERSION`, `DETAIL_CLIP` and `service-unhealthy` were killed. The `finding_id` recipe is pinned against an independent `hashlib.sha1`, and the golden carries literal ids.
- `DASHBOARD_CYPHER_COMMAND=""` without the flag is still refused (`is not None`). The check is correctly strict.

## Open questions

- Should `MAX_CONNECTIONS` keep float parsing for any reason? I assumed not (see M1).
- Does the owner want empty env values refused or defaulted (m1)? I recommend refuse.

## Pass 2

**Verdict: approve.** No blockers or majors remain. Run: D1 tests only (`test_config.py`, `test_model.py`), `PYTHONDONTWRITEBYTECODE=1`, pycache cleared. 123 passed, and ruff is clean on the four D1 `.py` files. All numbers below come from executing `load()` and from re-running 20 mutants.

| Finding | Disposition |
|---|---|
| M1 (`MAX_CONNECTIONS` via float) | Fixed. `_int` takes an ASCII-digit `fullmatch` and a range of 1-1024. `0.5`, `1e2`, `1\n` and `80\n` are refused. The upper-bound mutant (1, 100000) is killed. One mutant survives (see S1). |
| M2 (unpinned defaults) | Fixed. `test_every_default_is_pinned` kills all 7 previous survivors (`FALKORDB_DEV_PORT`, `CCG_PORT`, chat URL, `COORD_PORT`, `CCG_HOST`, `MAX_AGE_S`, `coverage`). New mutants on `COORD_HOST` and the `MCP_CONFIG` default are also killed. |
| m1 (empty env) | Fixed. `_get` refuses blank and whitespace-only values (`BIND=" "` and `DOCKER_HOST=""` refused). The mutant `raw.strip()` to `raw` is killed. |
| m2 (numeric leniency) | Mostly fixed. Seconds are bounded to 1-55. Ports and the connection cap are ASCII-only, and full-width digits are refused. `CYCLE_S="1_0"`, `" 5 "` and `"1e1"` are still accepted as float syntax. That is harmless inside bounds, and I am not asking for more. |
| m3, m4 | Not re-argued. Neither was claimed fixed, and both remain minor. |
| Nit (two copies of the budget formula) | Fixed. A module-level `worst_age_s()` is used by both `load()` and the property. The `RENDER_S` mutant is killed. |

**Cross-checks of the fixes against each other and the plan**
- The stricter 1-55 seconds bounds are compatible with the plan §3.5 defaults (15 and 12) and the 38 s worst case. The budget boundary tests still pass. `CYCLE_S=1` with `CHECK_TIMEOUT_S=1` loads. A single value of 55 is refused by the budget check, so the 55 upper bound is redundant but harmless.
- Blank refusal does not conflict with `DASHBOARD_ALLOWED_HOSTS`. That key reads the env directly, and `""` and `"  "` load as an empty tuple. This is correct, because a blank allowlist means no extra names (§3.6). The test `test_allowed_hosts_are_normalised` kills the mutant that drops lowercasing.
- Behavior change to carry into D7: a unit file with `Environment=DASHBOARD_DOCKER_HOST=` (blank) now refuses startup. §4.2 says "forwarded only when set". That is acceptable, but the README should say to omit the line rather than blank it.

**Survivors from the 20-mutant run**
- S1 (minor): `MAX_CONNECTIONS_BOUNDS=(0, 1024)` survives, so the zero case that M1 named is not pinned. Add `{"DASHBOARD_MAX_CONNECTIONS": "0"}` to the refused list.
- S2 (nit): `[0-9]{1,9}` widened to `{1,12}` survives. It is behaviorally covered by the upper bound, so I am not asking for a test.

All mutated files were restored, and `git status` shows only the untracked tree.
