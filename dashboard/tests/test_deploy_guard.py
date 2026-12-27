"""Guards over `run.sh` (security review M4, D7).

It may not mention the seams flag or an environment file: an agent-editable repo file must not
be able to switch the test seams on at the next restart. The guard is a function over a set of
files so a planted violation proves it can fail; the real file must then pass. The settings and
the environment of the dashboard's unit are tested in `dev-env/tests/unit/`.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUN_SH = ROOT / "run.sh"
FORBIDDEN = re.compile(r"DASHBOARD_TEST_SEAMS|EnvironmentFile|TEST_SEAMS", re.IGNORECASE)


def violations(files: list[Path]) -> list[str]:
    return [
        f"{f.name}:{n}: {line.strip()}"
        for f in files
        for n, line in enumerate(f.read_text().splitlines(), 1)
        if FORBIDDEN.search(line)
    ]


def test_run_sh_names_neither_the_seams_flag_nor_an_environment_file():
    assert violations([RUN_SH]) == []


@pytest.mark.parametrize(
    "planted",
    [
        "Environment=DASHBOARD_TEST_SEAMS=1",
        "EnvironmentFile=/repo/dashboard/env",
        "#environmentfile=-/x",
        "export DASHBOARD_TEST_SEAMS=1",
    ],
)
def test_the_guard_fails_on_a_planted_violation(tmp_path, planted):
    f = tmp_path / "x.service"
    f.write_text(f"[Service]\n{planted}\n")
    assert len(violations([f])) == 1


def test_run_sh_is_valid_bash_and_executable():
    assert RUN_SH.stat().st_mode & 0o111
    subprocess.run(["bash", "-n", str(RUN_SH)], check=True)
