"""The AC-8 witness and the preview build (C-1001 P3 D4b; ``docs/plans/connected-code-graph-p3.md`` §4.4 D4b; ``docs/reviews/connected-code-graph-p3-preview-security.md`` §4).

The AC-8 re-run witnesses no preview build (carried to P5): what stands in for it is that a preview build enters the build stage through the very function
``sandbox/ac8/build_witness.py --real-build`` witnesses, ``ccg.build.build_units``. The pin is by identity, never by patching ``ccg.build.build_units`` by name:
``Steps`` binds the function at class definition, so a patch of the module attribute proves nothing. Also the harness's own provisioning of the preview that
``ask --overlay`` reads (record, work root, head overlay) and what ``run.sh`` drives. No Docker, no store.

The pin is a bound, not a proof of "no preview build": it covers ``build_preview`` and ``Client.preview_create``'s default builder. The regex over ``run.sh`` that finds no
preview command is a bound too (it does not read ``drive_mcp.py`` or ``component/*``)."""
from __future__ import annotations

import inspect
import json
import os
import re
import stat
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


def test_the_head_overlay_is_the_live_graph_stamped_as_a_preview_head_and_loads_as_one():
    from ccg.store import loader as L
    rows = tiny_rows("shop")
    rows.snapshot.update({"snapshotId": "s" * 32})
    stamped = P.head_overlay_rows(rows, "shop", "a8" * 16)
    assert stamped.snapshot["overlayId"] == "a8" * 16 and stamped.snapshot["overlayBaseSnapshotId"] == "s" * 32
    assert stamped.snapshot["overlayChangedUnits"] == [] and stamped.snapshot["overlayBuiltAt"] == "2026-01-01T00:00:00Z" and rows.snapshot.get("overlayId") is None       # the live rows are not stamped
    store = ExpStore()
    report = L.load_overlay(store, stamped, "shop", "a8" * 16, ttl_s=60)
    assert report.build_key == "ccg_shop__ov_" + "a8" * 16


# ---------------------------------------------------------------------------------------------- what run.sh drives


def _run_sh() -> str:
    return (AC8 / "run.sh").read_text()


def test_run_sh_passes_the_work_root_to_the_front_only_and_plants_before_the_window():
    text = _run_sh()
    assert text.count('wr=(-e "CCG_WORK_ROOT=$AC8_WORK_ROOT")') == 1 and '"${wr[@]}"' in text
    assert re.search(r"front\)\s+cmd=.*\n\s+wr=", text) and not re.search(r"answer\)[^\n]*\n[^\n]*wr=", text)
    assert text.index("plant_preview_record; fi") < text.index('say "== window opens"')
    assert '--plant-record "$AC8_WORK_ROOT" --system "$SYSTEM_NAME" --overlay-id "$OVERLAY_ID"' in text
    assert '--overlay-id "$OVERLAY_ID" >/dev/null' in text                                            # the provision container loads the same overlay


def test_run_sh_drives_ask_overlay_with_its_control_and_builds_no_preview():
    text = _run_sh()
    block = text[text.index("drive_real() {"):text.index("# ---", text.index("drive_real() {"))]
    assert '--overlay "$OVERLAY_ID"' in block and '--overlay "$ABSENT_OVERLAY_ID"' in block
    assert re.search(r"expect cli-ask-overlay-expired .* nonzero 'preview-expired'", block)
    assert re.search(r'expect cli-ask-overlay .* 0 "\$OVERLAY_ID"', block)
    assert "which tests" in block and "review branch main" in block                                   # the test-map and review prose, through the model route
    assert not re.search(r"\bpreview\s+(create|drop)\b|build_preview", text)                          # no preview BUILD anywhere in the harness
    assert "EXPECT_FAIL" in text[text.index("== assertions"):]                                        # a failed expectation fails the run


def test_the_p1_drive_table_judges_the_test_map_prose_as_a_model_step_and_the_rest_through_expectations():
    import assertions as A
    assert A._DRIVE_STEPS["cli-ask-prose-test-map"] == ("front", True)
    assert set(A._DRIVE_EXPECTED) == {"cli-ask-overlay", "cli-ask-overlay-expired", "cli-ask-prose-review"} and not set(A._DRIVE_EXPECTED) & set(A._DRIVE_STEPS)
