"""Guards over `run.sh` and `deploy/` (plan 3.6, security review M4, D7).

Neither may mention the seams flag or an environment file: an agent-editable repo file must
not be able to switch the test seams on at the next restart. Each guard is a function over a
set of files so a planted violation proves it can fail; the real files must then pass.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
UNIT = ROOT / "deploy" / "dashboard.service"
RUN_SH = ROOT / "run.sh"
FORBIDDEN = re.compile(r"DASHBOARD_TEST_SEAMS|EnvironmentFile|TEST_SEAMS", re.IGNORECASE)


def deploy_files() -> list[Path]:
    return [RUN_SH, *sorted(p for p in (ROOT / "deploy").rglob("*") if p.is_file())]


def violations(files: list[Path]) -> list[str]:
    return [
        f"{f.name}:{n}: {line.strip()}"
        for f in files
        for n, line in enumerate(f.read_text().splitlines(), 1)
        if FORBIDDEN.search(line)
    ]


def test_the_real_deploy_files_name_neither_the_seams_flag_nor_an_environment_file():
    assert deploy_files() == [RUN_SH, UNIT]  # the guard sees every deploy file
    assert violations(deploy_files()) == []


@pytest.mark.parametrize(
    "planted",
    [
        "Environment=DASHBOARD_TEST_SEAMS=1",
        "EnvironmentFile=/repo/dashboard/deploy/env",
        "#environmentfile=-/x",
        "export DASHBOARD_TEST_SEAMS=1",
    ],
)
def test_the_guard_fails_on_a_planted_violation(tmp_path, planted):
    f = tmp_path / "x.service"
    f.write_text(f"[Service]\n{planted}\n")
    assert len(violations([f])) == 1


def unit_lines() -> list[str]:
    return [
        ln.strip()
        for ln in UNIT.read_text().splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]


def test_the_unit_carries_the_hardening_list_and_restart_policy():
    lines = unit_lines()
    for expected in (
        "Restart=always",
        "RestartPreventExitStatus=2",
        "RestartSec=5",
        "NoNewPrivileges=yes",
        "PrivateTmp=yes",
        "RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6",
        "LockPersonality=yes",
        "ProtectKernelTunables=yes",
        "ProtectKernelModules=yes",
        "ProtectControlGroups=yes",
        "RestrictRealtime=yes",
        "RestrictNamespaces=yes",
        "UMask=0077",
        "SystemCallFilter=@system-service",
        "CapabilityBoundingSet=",
        "KillMode=control-group",
    ):
        assert expected in lines
    for prefix in ("TasksMax=", "MemoryMax="):
        (value,) = [ln for ln in lines if ln.startswith(prefix)]
        assert value != prefix  # a real limit, not an empty one


def test_the_unit_configures_by_environment_lines_and_starts_run_sh():
    lines = unit_lines()
    assert all("=" in ln for ln in lines if not ln.startswith("["))
    assert [ln for ln in lines if ln.startswith("ExecStart=")] == [
        "ExecStart=%h/prg/graphmind-ai-lab/dashboard/run.sh"
    ]
    envs = [ln for ln in lines if ln.startswith("Environment=")]
    assert envs and all(re.fullmatch(r"Environment=DASHBOARD_[A-Z_]+=\S+", ln) for ln in envs)
    assert not any("COORDGRAPH" in ln for ln in lines)  # the service refuses it anyway


def test_the_unit_is_a_template_that_installs_nothing_by_itself():
    text = UNIT.read_text()
    assert "Never installed automatically" in text
    assert not list((ROOT / "deploy").glob("*.sh"))


def test_run_sh_is_valid_bash_and_executable():
    assert RUN_SH.stat().st_mode & 0o111
    subprocess.run(["bash", "-n", str(RUN_SH)], check=True)


@pytest.mark.skipif(shutil.which("systemd-analyze") is None, reason="no systemd-analyze")
def test_systemd_accepts_the_unit_file(tmp_path):
    proc = subprocess.run(
        ["systemd-analyze", "--user", "verify", str(UNIT)], capture_output=True, text=True
    )
    unknown = [
        ln for ln in proc.stderr.splitlines() if "Unknown key" in ln or "Unknown section" in ln
    ]
    assert unknown == [], proc.stderr


def test_the_unit_stops_restarting_on_exactly_the_refusal_exit_status():
    from dashboard.__main__ import EXIT_BIND, EXIT_REFUSED

    (line,) = [ln for ln in unit_lines() if ln.startswith("RestartPreventExitStatus=")]
    assert line == f"RestartPreventExitStatus={EXIT_REFUSED}"
    assert EXIT_REFUSED != EXIT_BIND  # a bind failure may still be retried
