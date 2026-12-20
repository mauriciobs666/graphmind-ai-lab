"""The AC-8 harness and the preview (C-1001 P3 D4b, closed in the witnessed-preview unit; ``docs/plans/connected-code-graph-p3.md`` §4.4 D4b; ``docs/reviews/connected-code-graph-p3-preview-security.md`` §4).

The witnessed window holds a REAL preview build (``build_witness.py --preview``, ``test_ac8_preview_witness.py``, judged by ``assertions.pre_i``). Still pinned here: that a preview build enters
the build stage through the function the witness wraps, ``ccg.build.build_units``, by identity (never by patching ``ccg.build.build_units`` by name: ``Steps`` binds the function at class
definition), which also covers ``Client.preview_create``'s default builder. And the harness's own provisioning of the preview that ``ask --overlay`` reads (record, work root, repository, both
overlays) and what ``run.sh`` drives. No Docker, no store."""
from __future__ import annotations

import inspect
import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from ac8_helpers import AC8
from loader_helpers import tiny_rows
from test_overlay_preview import SYSTEM, ExpStore, Spy, kw, two_commits, world  # noqa: F401  (``world`` is the fixture)

from ccg import build as B
from ccg import overlay, previews
from ccg.pipeline import Steps

sys.path.insert(0, str(AC8 / "component"))
import provision as P  # noqa: E402

# ---------------------------------------------------------------------------------------------- the pin


def test_the_default_steps_build_through_the_function_the_ac8_build_witness_runs():
    assert Steps().build_units is B.build_units
    assert "build_units" in (AC8 / "build_witness.py").read_text() and "from ccg.build import BuildContext, build_units" in (AC8 / "build_witness.py").read_text()


def test_build_preview_defaults_to_those_steps():
    default = inspect.signature(overlay.build_preview).parameters["steps"].default
    assert default == Steps()
    assert default.build_units is B.build_units


def test_a_preview_build_calls_the_steps_build_units(world):
    calls = []

    def recording(*args, **kwargs):
        calls.append(args[0])
        return B.build_units(*args, **kwargs)

    c0, c1, c2 = two_commits(world)
    spy = Spy()
    overlay.build_preview(SYSTEM, overlay.Change("r2", c1, head=c2), build=spy, steps=Steps(build_units=recording), **kw(world))
    assert calls and spy.seen                       # the stage reached ``build_units`` and the stub ``build`` it was given


def test_the_clients_preview_create_builds_through_build_preview_with_the_default_steps(tmp_path, monkeypatch):
    """``Client.preview_create`` (the real preview path) must call ``build_preview`` and never pass its own ``steps``: with the pin above, a client preview enters ``build_units``."""
    import time
    from test_preview_lifecycle import Builder, Store, SYSTEM as LSYSTEM
    from test_clients import write_credentials
    from types import SimpleNamespace
    from clients.common import Client
    write_credentials()
    store = Store()
    builder, seen = Builder(store), []

    def build_preview(*args, **kwargs):
        seen.append(kwargs)
        return builder(*args, **kwargs)

    monkeypatch.setattr(overlay, "build_preview", build_preview)
    client = Client(LSYSTEM, host="127.0.0.1", port=16399, connect=lambda *a, **k: SimpleNamespace(connection=store), work_root=tmp_path / "work", preview_cap=2,
                    clock=time.time)                                                                 # no ``preview_builder``: the default
    client.preview_create({"repo": "r1", "base": "b0", "head": "h1"})
    assert len(seen) == 1 and "steps" not in seen[0]


# ---------------------------------------------------------------------------------------------- what the harness provisions


def test_the_planted_record_is_a_ready_preview_in_a_private_work_root(tmp_path):
    root = tmp_path / "ac8-work"
    P.plant_record(str(root), "sys", "a8" * 16, now=1000.0)
    assert stat.S_IMODE(root.stat().st_mode) == 0o700 and root.stat().st_uid == os.getuid()
    p = previews.Previews(root)
    assert p.touch("sys", "a8" * 16, now=1001.0) is True              # recorded: a use is known
    assert p.touch("sys", "b7" * 16, now=1001.0) is False             # any other id is not
    entries = json.loads(p.path.read_text())
    assert [e["state"] for e in _entries(entries)] == [previews.READY]


def test_an_existing_work_root_of_a_wider_mode_is_made_private(tmp_path):
    root = tmp_path / "w"
    root.mkdir(mode=0o755)
    root.chmod(0o755)
    P.plant_record(str(root), "sys", "a8" * 16)
    assert stat.S_IMODE(root.stat().st_mode) == 0o700


def _entries(doc):
    """The entries of the one system of a ``state.json`` document (whatever its nesting key is called)."""
    found = []

    def walk(node):
        if isinstance(node, dict):
            if "state" in node and "expiresAt" in node:
                found.append(node)
            else:
                for v in node.values():
                    walk(v)
    walk(doc)
    return found


def test_the_record_is_finished_for_the_overlay_it_was_begun_for(tmp_path):
    calls = []

    class Spying(previews.Previews):
        def begin(self, system, ov_id, **kw):
            calls.append(("begin", ov_id))
            return super().begin(system, ov_id, **kw)

        def finish(self, system, ov_id, **kw):
            calls.append(("finish", ov_id))
            return super().finish(system, ov_id, **kw)

    real = previews.Previews
    previews.Previews = Spying
    try:
        P.plant_record(str(tmp_path / "w"), "sys", "a8" * 16)
    finally:
        previews.Previews = real
    assert calls == [("begin", "a8" * 16), ("finish", "a8" * 16)]


def _units(rows, root_paths=("", "ui")):
    rows.nodes["Unit"] = [{"unitId": f"U{i}", "rootPath": r, "flowAvailable": False} for i, r in enumerate(root_paths)]
    return rows


def test_the_preview_sides_are_the_live_graph_stamped_as_a_head_and_as_its_base_and_load_as_two_previews():
    from ccg.store import loader as L
    rows = _units(tiny_rows("shop"))
    rows.snapshot.update({"snapshotId": "s" * 32})
    head, base = P.preview_sides(rows, "shop", "a8" * 16)
    assert head.snapshot["overlayId"] == "a8" * 16 and head.snapshot["overlayBaseSnapshotId"] == "s" * 32
    assert head.snapshot["overlayChangedUnits"] == ["U0"] and head.snapshot["overlayBuiltAt"] == "2026-01-01T00:00:00Z"        # the units of the repository's root changed
    assert base.snapshot["overlayId"] == previews.base_id("a8" * 16) and "overlayChangedUnits" not in base.snapshot
    assert rows.snapshot.get("overlayId") is None and head.nodes is rows.nodes                                              # the live rows are not stamped
    store = ExpStore()
    keys = [L.load_overlay(store, side, "shop", ov, ttl_s=60).build_key for side, ov in ((base, previews.base_id("a8" * 16)), (head, "a8" * 16))]
    assert keys == ["ccg_shop__ov_" + "a8" * 16 + "-base", "ccg_shop__ov_" + "a8" * 16]


def test_a_preview_holds_both_sides_so_a_change_anchor_has_its_base_graph():
    """Mutant it names: a head-only provisioned preview (the old behaviour) has no base key, and `ask_change` reads the base."""
    rows = _units(tiny_rows("shop"))
    rows.snapshot.update({"snapshotId": "s" * 32})
    sides = P.preview_sides(rows, "shop", "a8" * 16)
    assert len(sides) == 2 and sides[0].snapshot["overlayId"] != sides[1].snapshot["overlayId"]
    assert "load_overlay" in inspect.getsource(P.main) and "base_id(a.overlay_id)" in inspect.getsource(P.main)


def test_the_planted_record_carries_the_sha_of_the_patch_the_preview_was_built_from(tmp_path):
    import hashlib
    sha = hashlib.sha256(P.world_patch().encode("utf-8")).hexdigest()
    P.plant_record(str(tmp_path / "w"), "sys", "a8" * 16, now=1000.0, patch_sha=sha)
    p = previews.Previews(tmp_path / "w")
    assert p.patch_sha("sys", "a8" * 16) == sha
    P.plant_record(str(tmp_path / "w2"), "sys", "a8" * 16, now=1000.0)
    assert previews.Previews(tmp_path / "w2").patch_sha("sys", "a8" * 16) is None


# ---------------------------------------------------------------------------------------------- the planted repository and the change


def test_the_plant_mode_records_the_patch_sha_and_plants_the_repository_and_says_so(tmp_path, capsys):
    import hashlib
    assert P.main(["--plant-record", str(tmp_path / "w"), "--repo-root", str(tmp_path / "r"), "--system", "sys", "--overlay-id", "a8" * 16]) == 0
    out = capsys.readouterr().out
    commit = subprocess.run(["git", "-C", str(tmp_path / "r"), "rev-parse", "HEAD"], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"}).stdout.strip()
    assert f"REPO {commit}" in out and f"PROVISION-DONE record={'a8' * 16}" in out
    assert previews.Previews(tmp_path / "w").patch_sha("sys", "a8" * 16) == hashlib.sha256(P.world_patch().encode("utf-8")).hexdigest()


def test_the_planted_repository_has_one_commit_with_the_same_id_every_time(tmp_path):
    a, b = P.plant_repo(str(tmp_path / "a")), P.plant_repo(str(tmp_path / "b"))
    assert a == b and len(a) == 40
    assert (tmp_path / "a" / P.APP_PATH).read_text() == "\n".join(P.APP_LINES) + "\n"
    log = subprocess.run(["git", "-C", str(tmp_path / "a"), "log", "--format=%H"], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"}).stdout.split()
    assert log == [a]


def test_the_patch_applies_to_the_planted_commit_and_a_changed_old_line_does_not_match_it(tmp_path):
    from ccg import change
    commit = P.plant_repo(str(tmp_path / "r"))
    files = change.parse_diff(P.world_patch())
    assert [f.old_path for f in files] == [P.APP_PATH] and files[0].removed == (15,) and files[0].added == (15,)
    assert all(change.patch_matches(tmp_path / "r", commit, f) for f in files)
    stale = change.parse_diff(P.world_patch().replace('detail["version"] = version()', 'detail["version"] = other()', 1))
    assert not all(change.patch_matches(tmp_path / "r", commit, f) for f in stale)           # the planted commit holds the old lines, not the doctored ones


def test_the_changed_line_is_inside_the_function_the_rows_define():
    assert APP_HEALTH[0] <= 15 <= APP_HEALTH[1] and P.APP_LINES[APP_HEALTH[0] - 1] == "def health():" and P.APP_LINES[APP_HEALTH[1] - 1].strip() == "# end of health"


APP_HEALTH = (10, 20)


def test_the_rows_name_the_planted_commit_the_file_and_the_two_requests(tmp_path):
    import subprocess as sp
    out = tmp_path / "rows.json"
    cp = sp.run([sys.executable, str(Path(__file__).resolve().parent.parent / "sandbox" / "ac8" / "component" / "make_rows.py"), str(out)], capture_output=True, text=True)
    assert cp.returncode == 0, cp.stderr
    doc, change_doc = json.loads(out.read_text()), json.loads((tmp_path / "change.json").read_text())
    commit = P.plant_repo(str(tmp_path / "r"))
    assert {u["builtCommit"] for u in doc["nodes"]["Unit"]} == {commit} and doc["nodes"]["Repo"][0]["headCommit"] == commit
    sym = next(n for n in doc["nodes"]["Symbol"] if n["qname"] == "srv/app.py::health")
    assert (sym["lineStart"], sym["lineEnd"]) == APP_HEALTH
    assert [n["path"] for n in doc["nodes"]["File"]] == [P.APP_PATH]
    defines = next(rows for s_, t_, d_, rows in doc["edges"] if (s_, t_, d_) == ("File", "DEFINES", "Symbol"))
    assert defines == [{"s": doc["nodes"]["File"][0]["fileId"], "t": sym["symbolId"]}]
    for use_case in ("impact", "review"):
        req = change_doc[use_case]
        assert req["useCase"] == use_case and req["anchor"] == {"kind": "change", "repo": "graphmind-ai-lab", "patch": P.world_patch()}


# ---------------------------------------------------------------------------------------------- what run.sh drives


def _run_sh() -> str:
    return (AC8 / "run.sh").read_text()


def test_run_sh_passes_the_work_root_to_the_front_only_and_plants_before_the_window():
    text = _run_sh()
    assert text.count('wr=(-e "CCG_WORK_ROOT=$AC8_WORK_ROOT" -e "CCG_REPO_ROOT=$AC8_REPO_ROOT")') == 1 and '"${wr[@]}"' in text
    assert re.search(r"front\)\s+cmd=.*\n\s+wr=", text) and not re.search(r"answer\)[^\n]*\n[^\n]*wr=", text)
    assert text.index("plant_preview_record; fi") < text.index('say "== window opens"')
    assert '--plant-record "$AC8_WORK_ROOT" --repo-root "$AC8_REPO_ROOT" --system "$SYSTEM_NAME" --overlay-id "$OVERLAY_ID"' in text
    assert text.count('-e "CCG_REPO_ROOT=$AC8_REPO_ROOT"') == 1                                      # one place, in the front's branch only, like the work root
    assert '--overlay-id "$OVERLAY_ID" >/dev/null' in text                                            # the provision container loads the same overlay


def _drive_block() -> str:
    text = _run_sh()
    return text[text.index("drive_real() {"):text.index("# ---", text.index("drive_real() {"))]


def test_run_sh_drives_the_overlay_reads_with_their_controls_and_the_preview_is_built_by_the_witness_only():
    text = _run_sh()
    block = _drive_block()
    assert '--overlay "$OVERLAY_ID"' in block and '--overlay "$ABSENT_OVERLAY_ID"' in block
    assert re.search(r"expect cli-ask-overlay-expired .* nonzero 'preview-expired'", block)
    assert re.search(r'expect cli-ask-overlay .* 0 "\$OVERLAY_ID"', block)
    assert 'blocked_step cli-ask-prose-test-map "$gw"' in block and "review branch main" in block      # the test-map prose is blocked with the other model steps (no gateway in the image); the review refusal still runs
    code = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))
    assert not re.search(r"\bpreview\s+create\b|build_preview", code)                                 # run.sh builds no preview: `build_witness.py --preview` does, in the window
    assert "EXPECT_FAIL" in text[text.index("== assertions"):]                                        # a failed expectation fails the run


def test_run_sh_drives_the_change_anchor_the_review_and_the_drop_over_the_provisioned_preview():
    block = _drive_block()
    assert re.search(r'drive_step cli-ask-overlay-change "\$fr" .*--request "\$\(change impact\)" --overlay "\$OVERLAY_ID" --format json', block)
    assert re.search(r'drive_step cli-review-overlay "\$fr" .*--request "\$\(change review\)" --overlay "\$OVERLAY_ID" --format markdown', block)
    assert "expect cli-review-overlay" in block and "'# Connected code graph: review report'" in block
    assert re.search(r'expect cli-ask-overlay-change .* 0 "\\"preview\\":\\"\$OVERLAY_ID\\""', block)             # the change ask names the preview it read
    assert re.search(r'drive_step preview-drop "\$fr" python -m clients.cli.main preview drop "\$OVERLAY_ID"', block) and "expect preview-drop" in block and '"dropped":true' in block
    assert re.search(r"expect cli-ask-overlay-dropped .* nonzero 'preview-expired'", block)
    order = [block.index(m) for m in ("drive_step cli-ask-overlay-change", "drive_step cli-review-overlay", "blocked_step mcp-session", "drive_step preview-drop", "drive_step cli-ask-overlay-dropped")]
    assert order == sorted(order)                                                                    # the drop is after every read of the preview, its control last


def test_run_sh_builds_the_witness_with_preview_and_records_what_it_printed():
    text = _run_sh()
    assert '[ "$PREVIEW" = 1 ] && pv=(--preview)' in text and '"${pv[@]}"' in text and 'set "$FACTS" previewBuild "$("$PY"' in text
    assert '\\"preview\\":$([ "$PREVIEW" = 1 ]' in text.replace('"preview\\"', '"preview\\"')
    assert "--real) " in text and "REAL_BUILD=1; PREVIEW=1; DRIVE=1" in text                          # the acceptance run asks for it
    assert '[ "$PREVIEW" = 1 ] && [ "$REAL_BUILD" != 1 ] && die' in text


def test_the_p1_drive_table_judges_the_test_map_prose_as_a_model_step_and_the_rest_through_expectations():
    import assertions as A
    assert A._DRIVE_STEPS["cli-ask-prose-test-map"] == ("front", True)
    assert set(A._DRIVE_EXPECTED) == {"cli-ask-overlay", "cli-ask-overlay-change", "cli-review-overlay", "cli-ask-overlay-expired", "preview-drop", "cli-ask-overlay-dropped",
                                      "cli-ask-prose-review"} and not set(A._DRIVE_EXPECTED) & set(A._DRIVE_STEPS)
