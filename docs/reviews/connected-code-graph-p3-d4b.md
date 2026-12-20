# Gate D4b: the AC-8 harness extension for `ask --overlay` (C-1001 P3 Part D)

> **Status:** archived · **Owner:** `analyst` · **Tracks:** C-1001 (P3)

## Scope and verdict

Reviewed: the uncommitted diff under `cpg/` (`sandbox/ac8/component/provision.py`, `sandbox/ac8/run.sh`, new `tests/test_ac8_preview_entry.py`) against row D4b of `docs/plans/connected-code-graph-p3.md` §4.4, the 2026-12-19 AC-8 decision-log entry of `docs/requirements/connected-code-graph.md`, and `docs/reviews/connected-code-graph-p3-preview-security.md`. Static reading plus offline execution only: no Docker, no store, no sandbox run.

Ran (cwd `cpg/`, one pytest process): `tests/test_ac8_preview_entry.py`, `test_ac8_real.py`, `test_ac8_lib.py`, `test_ac8_assertions.py`, `test_ac8_window.py`: **448 passed**. Mutants ran on a scratch copy (`<scratchpad>/cpg`, the working tree untouched). The `expect()` function was extracted from `run.sh` and executed in bash.

CPG: considered, not relevant — the change is harness shell, a small Python provisioner and a test; every claim was settled by reading and running the code.

**Verdict: approve with suggestions.** Nothing is wrong in what the diff does. Two majors are gaps in what the new steps enforce: they decide whether D5 can read a green result honestly, so close them (or write them into D5's brief) before D5.

**Your correction is right.** `Client._reader` (`cpg/clients/common.py:526-541`) raises `PreviewExpired` in two places only: `GraphMissing` from `reader.read("snapshot")`, and an empty snapshot result. `self._previews.touch(...)` comes after both and its result is discarded. `Previews.touch` (`ccg/previews.py:247-255`) returns `False` for an unknown id and neither raises nor writes. So an absent record never produces `preview-expired`, and a planted record does not make an answer possible. The record is therefore not exercised by any answer in the drive. What does exercise the work-root part: with `CCG_WORK_ROOT` set, `work_root_path` (`common.py:206-218`) runs in every `Client.__init__`, and a missing or non-0700 root is a `BadRequest` that fails the already-judged P1 front steps.

## Findings

### F1 (major): the new `expect` verdicts never reach `report.json`, which is what `assertions.py` and D5 will read

`expect()` pushes `driveExpect` into `facts.json` and sets `EXPECT_FAIL`; `main_run` then returns 1 only after `assertions.py` returned 0 (`run.sh:590-593`). Nothing in `assertions.py` reads `driveExpect` (`grep driveExpect` finds only `run.sh`). So the written verdict, `report.json`, can say `pass` while the process exits 1, and the control `cli-ask-overlay-expired` appears in no row. `tests/test_ac8_preview_entry.py:145-148` pins the absence (`name not in A._DRIVE_STEPS`).

I verified the shell half by running `expect()` extracted from `run.sh`: exit 0 plus needle present gives ok; `nonzero` with needle gives ok; exit 0 where `nonzero` is wanted gives FAIL and `EXPECT_FAIL=1`; a missing file gives FAIL. The exit code does change. The gap is only that the evidence lives in the log and `facts.json`, not in the verdict.

Fix: a small round before D5. `drive_findings` in `assertions.py` takes each `driveExpect` entry with `ok:false` as a problem, and takes a missing entry for `cli-ask-overlay` or `cli-ask-overlay-expired` as a problem. Keep the guard out of D5's own change. A planted `driveExpect {ok:false}` in a scenario fixture turns it red, and the existing real run's facts (no entry) turn the missing-entry case red. If you leave it, put it in D5's brief: the verdict is the run.sh exit code and the `expect` lines, not `report.json` alone.

### F2 (major): the two prose rows can fail or be vacuous without anyone noticing

`cli-ask-prose-test-map` and `cli-ask-prose-review` (`run.sh:427-428`) have no `expect` and are not in `_DRIVE_STEPS`, which is the only place a model step gets (a) exit 0, (b) an R1 allow of `POST /v1/chat/completions` inside its own window, and (c) the `model-unavailable` to `incomplete` route. For these two rows:
- a nonzero exit (model not loaded, model emits something the route rejects) is recorded and passes;
- a run where the step never reached the broker (cached route, early typed error) passes;
- `cli-ask-prose` after them still proves the model route works, but not that these two prompts did.

The review row is legitimately "recorded, not judged" (the typed `not-built` is model-dependent). The test-map row is the AC-8 claim ("the model route emits test-map"), and it needs at least a typed-error-or-answer check. Fix: add `cli-ask-prose-test-map` to `_DRIVE_STEPS` with `model=True` so it gets (a)-(c) (this assumes it exits 0 with a model loaded; if the route can legitimately exit 2, use an `expect ... nonzero` on the typed code instead and say why). Leave the review row recorded, and have D5 read its output by hand (see F5).

### F3 (minor): the pin holds for `build_preview`, not for the client path

Mutants on the scratch copy (the plan's two, plus three of mine):

| Mutant | Result |
|---|---|
| `Steps.build_units` set to a wrapper (plan 1) | red (`test_the_default_steps_...`) |
| `build_preview` default `steps` set to a `Steps(build_units=wrapper)` (plan 2) | red |
| `_assemble_side` call passes `steps=Steps()` (`overlay.py:176`) | red (`test_a_preview_build_calls_...`) |
| `build_preview` passes `steps=Steps()` to the side builder (`overlay.py:242`) | red |
| `assemble` calls `ccg.build.build_units` directly, ignoring `steps` (`pipeline.py:146`) | red |
| `Client.preview_create` default builder wrapped to pass its own `Steps` (`common.py:845`) | **survives** |

What the pin does not cover: the real preview path is `Client.preview_create`, which defaults to `overlay_mod.build_preview` (`common.py:845`) and could pass its own `steps` (the mutant above survives). It is a bound, not proof, that "a preview build" enters `build_units`. The "no preview built" check is a regex over `run.sh` only (`test_run_sh_drives_ask_overlay...`), not over `drive_mcp.py` or `component/*`. Fix (cheap): add one test that calls `Client.preview_create` with the same stub `build` and a recording `Steps` through `preview_builder=functools.partial(build_preview, steps=...)`, or at least assert `inspect.getsource(Client.preview_create)` has no `steps=`. Say plainly in the D5 brief that the pin covers `build_preview`.

### F4 (minor): the `expect cli-ask-overlay` needle is weaker than it reads

The needle is `$OVERLAY_ID`. The CLI puts the id in the request (`cli/main.py:142-147`), and the answer echoes the request (`ccg/answer.py:621`), so the string would appear in any answer that was built at all. Exit 0 carries the proof (a missing overlay exits 2 `preview-expired`), but the needle is not independent evidence. Better: `"__ov_$OVERLAY_ID"` if `recipe.overlay` holds the graph key (I read `answer.py:1488` and `sysname.overlay_key`, I did not run it; D5 will show it). Otherwise leave it and rely on the exit code.

### F5 (minor): the provisioned preview is half of one; what D5 must not claim from it

`provision.py` loads only the head key `ccg_<system>__ov_<id>`. A real preview also has the `-base` key (`previews.base_id`) and, for a patch, a `patchSha`; `_ask_change_on_preview`, `preview drop` and `_preview_keys_present` read both. So the drive covers `ask --overlay` for a non-change anchor only (`common.py:579-594`: one `_reader(overlay)`). A change-anchor `ask --overlay` and the review rendering over an overlay are **not** driven here. Fine for the stated narrower claim; D5 should not read "ask --overlay passed" as covering them.

### F6 (nit)
`os.chmod(root, 0o700)` in `plant_record` is untested in the "umask permits" case (`makedirs(mode=0o700)` already yields 0700 under umask 022); a mutant deleting it survives. Harmless. `head_overlay_rows` pins `overlayId`, `overlayBaseSnapshotId`, `overlayChangedUnits` in the test but not `overlayBuiltAt`.

## Answers to the numbered checks

1. **Pin**: see F3. Default binding is correct (`pipeline.py:116` binds at class definition; the tests compare identity, never patch the module attribute; `build_preview`'s `steps: Steps = Steps()` default is compared by dataclass equality, so a wrapper in any field turns it red). The recording `Steps` in `test_a_preview_build_calls_the_steps_build_units` calls the real `build_units`, so the stage really runs. No monkeypatch of `ccg.build.build_units` anywhere. The one monkeypatch the file does perform (`previews.Previews` in `test_the_record_is_finished...`) is restored in `finally` and only observes call order.
2. **`run.sh`**: `expect`/`EXPECT_FAIL` change the exit code (executed; F1 for the verdict gap). The plant is `docker exec -i ... python - ... < provision.py`: no new mount, network, capability or env flag; the only new env is `-e CCG_WORK_ROOT=/tmp/ac8-work` on the front container, which `FORBIDDEN_ENV` (`assertions.py:54-58`) does not match and `_COMPONENT_MOUNTS` does not involve (tmpfs mounts are skipped, `assertions.py:630`). It runs after `confine_record` and before `probe_components start` and `window opens`, so it is outside the witnessed window (and opens no connection: `plant_record` touches no store). The work root is created by the exec user under the `/tmp` tmpfs, then `chmod 0700`, so `st_uid == getuid()` holds for the same user that later runs `ask`. The `--overlay-id` on the provision container changes no mount or capability. Unjudged prose rows: F2.
3. **`provision.py --overlay-id`**: the stamp (`overlayId`, `overlayBaseSnapshotId`, `overlayChangedUnits`, `overlayBuiltAt`) matches `ccg/overlay.py:253` and the flat-only rule of `load_overlay` (`loader.py:478-490`); the key is `overlay_key(system, id)`. The answer path reads the snapshot and the graph; nothing outside `overlay.py` reads the stamp properties (`grep` over `ccg/` and `clients/`). `engine`/`raw` ACLs cover `~ccg_<s>__ov_*` and `build` has `+del`/`+expire` there (`acl.py:75-78`). The id is 32 hex, a valid token for `_ID_RE`; the planted record uses `Previews.begin` then `finish`, the client's own API. So a real `ask --overlay` should accept it; only D5 proves it against the real store.
4. **No preview build in the window**: true by reading. `run.sh` holds no `preview create/drop`, `build_preview` or `ccg-patch.sh`; the review prose row is expected to return typed `not-built` (D3), which I did not execute. The test's regex (`test_run_sh_drives_ask_overlay...`) is a bound (see F3).
5. **What only D5 proves**, and brief sufficiency: below.

## What only D5's real run can prove

- `load_overlay` under the real `build` ACL: key creation, `EXPIRE`, and the empty-list `overlayChangedUnits` property on a real FalkorDB (the unit tests use `ExpStore`).
- That a read of the absent graph by the `engine` user is `GraphMissing` (the `preview-expired` control) and not a `NOPERM`/other `ReaderError` mapped to `store-error`.
- That the answer over the overlay is a real impact answer (needle, recipe, exit 0).
- That `docker exec -i ... python - < provision.py` finds `ccg` in `COMP_IMG` and the work root is accepted by `work_root_path` (all front steps depend on it).
- The model's behavior on the test-map and review prose, and the broker's allow/deny rows for them (F2).
- P-h, the allow-list and window checks over the new steps' network activity.

**Brief sufficiency: not quite.** D5's brief (row "D5 review, then gate") names `run.sh run --real --id <id>` and the read paths but not: (a) verdict = exit code + `expect` lines + `driveExpect` in `facts.json`, not `report.json` alone (F1); (b) the review prose row and, unless F2 is fixed, the test-map row must be read by hand from `drive/*.txt`; (c) a chat model must be loaded (`model-unavailable` makes `cli-ask-prose` incomplete, but the two new rows would just exit nonzero); (d) the pin covers `build_preview`, not the client path (F3); (e) the overlay is head-only (F5).

## What's solid

- The `Steps` pin: five of six mutants red, including both from the plan; the test never patches `ccg.build.build_units`.
- The plant step: no new confinement surface, correct order, goes through the store's own API, work-root rule matches `work_root_path`.
- `expect()` is correct on exit and needle in the cases I ran; the overlay stamp matches the real preview's.
- The correction about `preview-expired` is correct and the plan row's description of the record (only `patch_sha`, `preview create`, and `touch` use it) matches `common.py`.

## Open questions

None blocking. Decision stated: F1 and F2 are majors for D5's honesty rather than blockers for D4b, because the builder's shell checks do fail the run and the gap is in the verdict channel; a stricter reading would make F1 a blocker for D5, not for this unit.
