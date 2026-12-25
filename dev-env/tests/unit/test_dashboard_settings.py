"""The dashboard's unit: exactly the intended settings, and all that its program is told (plan 3.2, 3.9).

`test_units.py` checks that each setting is there and how every launch is made. Here: nothing
more, nothing twice, and that systemd and the dashboard's own code agree with the list.
"""

import ast
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests.support import StubTree

from devenv import launch
from devenv.config import DASHBOARD

REPO = Path(__file__).resolve().parents[3]

# Written out, never read from `launch.py`. Not here, because this system refuses them and the unit
# would not start: ProtectKernelModules=, CapabilityBoundingSet=.
EXPECTED = [
    "KillMode=control-group",  # reaps a leaked `docker run`
    "LockPersonality=yes",
    "MemoryDenyWriteExecute=yes",
    "MemoryMax=512M",
    "NoNewPrivileges=yes",
    "PrivateTmp=yes",
    "ProtectControlGroups=yes",
    "ProtectKernelTunables=yes",
    "Restart=on-failure",
    "RestartPreventExitStatus=2",
    "RestartSec=5",
    "RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6",
    "RestrictNamespaces=yes",
    "RestrictRealtime=yes",
    "RestrictSUIDSGID=yes",
    "StartLimitBurst=5",
    "StartLimitIntervalSec=300",
    "SystemCallFilter=@system-service",
    "TasksMax=512",
    "UMask=0077",
]
REFUSED_HERE = ("ProtectKernelModules", "CapabilityBoundingSet")
# What every unit gets, the servers' too.
COMMON = {"TimeoutStopSec", "UnsetEnvironment", "StandardOutput", "StandardError", "ExecStopPost"}


def exit_statuses() -> dict[str, int]:
    """The `EXIT_*` constants of the dashboard, read without importing its packages."""
    tree = ast.parse((REPO / "dashboard/dashboard/__main__.py").read_text())
    return {t.id: node.value.value for node in tree.body if isinstance(node, ast.Assign)
            for t in node.targets if isinstance(t, ast.Name) and t.id.startswith("EXIT_")}


class DashboardUnit(unittest.TestCase):
    def setUp(self):
        self.box = StubTree()
        self.addCleanup(self.box.close)
        self.built = launch.server(self.box.cfg, DASHBOARD, self.box.environ())
        self.argv = launch.unit_command(self.box.cfg, self.built)
        self.properties = [a.removeprefix("--property=") for a in self.argv
                           if a.startswith("--property=")]

    def test_exactly_these_settings(self):
        own = [p for p in self.properties if p.partition("=")[0] not in COMMON]
        self.assertEqual(sorted(own), EXPECTED)
        self.assertEqual([p for p in self.properties if p.partition("=")[0] in REFUSED_HERE], [])

    def test_a_property_can_only_come_in_the_form_read_above(self):
        """`-p X=Y` or `--property X=Y` would pass the exact list unseen."""
        self.assertEqual([a for a in self.argv if a == "--property" or a.startswith("-p")], [])

    def test_only_a_refused_configuration_is_not_retried(self):
        """The dashboard's own exit statuses: a taken port and the watchdog's exit are retried."""
        statuses = exit_statuses()
        self.assertEqual(self.properties.count(f"RestartPreventExitStatus={statuses['EXIT_REFUSED']}"), 1)
        self.assertNotEqual(statuses["EXIT_BIND"], statuses["EXIT_REFUSED"])

    def test_it_runs_run_sh_and_is_told_nothing_else(self):
        """No test seam, no further host name, no environment file: only these six settings."""
        self.assertEqual(self.argv[-1], f"{self.box.tree}/dashboard/run.sh")
        self.assertEqual({k for k in self.built.env if k.startswith("DASHBOARD_")}, {
            "DASHBOARD_BIND", "DASHBOARD_PORT", "DASHBOARD_FALKORDB_DEV_PORT",
            "DASHBOARD_COORD_PORT", "DASHBOARD_CCG_PORT", "DASHBOARD_FALKOR_CHAT_URL"})

    @unittest.skipUnless(shutil.which("systemd-analyze"), "no systemd-analyze")
    def test_systemd_knows_every_setting(self):
        """An unknown name or value is only a warning, so a misspelt setting protects nothing."""
        with tempfile.TemporaryDirectory() as folder:
            unit = Path(folder, "devenv-test-dashboard.service")

            def complaints(lines):
                start_limit = [p for p in lines if p.startswith("StartLimit")]
                service = [p for p in lines if not p.startswith("StartLimit")]
                unit.write_text("\n".join(["[Unit]", *start_limit, "[Service]", "ExecStart=/bin/true",
                                           *service, ""]))
                done = subprocess.run(["systemd-analyze", "--user", "verify", unit],
                                      capture_output=True, text=True, timeout=60)
                return [ln for ln in done.stderr.splitlines() if unit.name in ln]

            self.assertEqual(complaints(self.properties), [])
            self.assertEqual(len(complaints([*self.properties, "NoNewPrivilege=yes"])), 1)
            self.assertEqual(len(complaints([*self.properties, "UMask=rwx"])), 1)


if __name__ == "__main__":
    unittest.main()
