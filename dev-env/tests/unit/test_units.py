"""The record of a unit's ends, and the commands that launch one (plan 3.2)."""

import json
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from tests.support import StubTree

from devenv import launch, units
from devenv.config import AGENTS, CCG, DASHBOARD, DATABASE, MAIN, Config

ROOT = Path(__file__).resolve().parents[2]
RECORD_END = ROOT / "libexec/record-end"


class Records(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = Path(self.dir.name, "some dir", "x.ends")
        self.path.parent.mkdir()

    def record(self, **env):
        subprocess.run([RECORD_END, self.path], env={"PATH": "/usr/bin:/bin"} | env, check=True)

    def test_one_line_per_end_with_systemds_values(self):
        before = time.time()
        self.record(INVOCATION_ID="a1", SERVICE_RESULT="exit-code", EXIT_CODE="exited", EXIT_STATUS="7")
        self.record(INVOCATION_ID="b2", SERVICE_RESULT="timeout", EXIT_CODE="killed", EXIT_STATUS="KILL")
        first, second = [json.loads(ln) for ln in self.path.read_text().splitlines()]
        self.assertEqual({k: v for k, v in first.items() if k != "at"},
                         {"invocation": "a1", "result": "exit-code", "code": "exited", "status": "7"})
        self.assertTrue(before - 0.01 <= first["at"] <= second["at"] <= time.time())
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        ends = units.read_ends(self.path)
        self.assertEqual([(e.invocation, e.result, e.code, e.status) for e in ends],
                         [("a1", "exit-code", "exited", "7"), ("b2", "timeout", "killed", "KILL")])
        self.assertEqual(ends[1].at, second["at"])

    def test_the_time_is_right_early_in_a_second(self):
        """`date +%3N` of Ubuntu's coreutils loses leading zeros, and only shows it here."""
        for _ in range(3):
            time.sleep(1.005 - time.time() % 1)
            before = time.time()
            self.record()
            end = units.read_ends(self.path)[-1]
            self.assertTrue(before - 0.01 <= end.at <= time.time(), (before, end.at))

    def test_missing_variables_are_empty_not_an_error(self):
        self.record()
        (end,) = units.read_ends(self.path)
        self.assertEqual((end.invocation, end.result, end.code, end.status), ("", "", "", ""))

    def test_no_file_and_broken_lines(self):
        self.assertEqual(units.read_ends(self.path), [])
        self.path.write_text('{"at":1}\nnot json\n[]\n{"at":2,"invocation":"i","result":"success",'
                             '"code":"exited","status":"0"}\n{"at":3,"invo')
        self.assertEqual([e.at for e in units.read_ends(self.path)], [2])


class Commands(unittest.TestCase):
    """Values are written out here, never read from the code that builds the command."""

    def setUp(self):
        self.box = StubTree()
        self.addCleanup(self.box.close)
        self.cfg = self.box.cfg
        self.planted = {
            "PYTHONPATH": "/planted", "LD_PRELOAD": "/planted.so", "BASH_ENV": "/planted", "ENV": "/planted",
            "PYTHONSTARTUP": "/planted", "CCG_FALKORDB_NAME": "ccg-falkordb", "CCG_FALKORDB_PORT": "6390",
            "FALKORCHAT_WS_ID": "planted", "FALKORCHAT_ENABLE_AGENT": "0", "FALKORDB_ARGS": "planted",
            "FALKORCHAT_STOREFRONT_ENABLED": "1", "WEB_CONCURRENCY": "2", "UVICORN_ARGS": "--reload",
            "COORDGRAPH_WI_ROOT": "/planted", "DASHBOARD_TEST_SEAMS": "1",
        }
        self.env = self.box.environ(https_proxy="http://proxy:1/p%40$x", **self.planted)

    def built(self, service):
        return launch.server(self.cfg, service, self.env)

    def argv(self, service):
        return launch.unit_command(self.cfg, self.built(service))

    def after(self, argv, option):
        return [a[len(option):] for a in argv if a.startswith(option)]

    def test_the_two_servers(self):
        for service, script, port, workspace in (
                (AGENTS, "start_agent_team.sh", self.cfg.agents_port, "agent-team"),
                (MAIN, "start_server.sh", self.cfg.main_port, "acme")):
            with self.subTest(service):
                argv = self.argv(service)
                self.assertEqual(argv[:3], ["/usr/bin/systemd-run", "--user", "--collect"])
                self.assertEqual(self.after(argv, "--unit="), [self.box.prefix + service])
                self.assertEqual(self.after(argv, "--description="), [service])
                self.assertEqual(argv[-1], f"{self.box.tree}/falkor-chat/scripts/{script}")
                env = self.built(service).env
                self.assertEqual(env["UVICORN_ARGS"],
                                 f"--port {port} --workers 1 --timeout-graceful-shutdown 10")
                self.assertEqual(env["FALKORCHAT_WS_ID"], workspace)
                self.assertEqual(env["FALKORCHAT_DRAIN_FILE"], f"{self.box.tmp}/state/drain")
                self.assertEqual(
                    [env[k] for k in ("FALKORDB_HOST", "FALKORDB_PORT", "FALKORDB_CONTAINER_NAME",
                                      "FALKORDB_VOLUME", "FALKORDB_WEB_PORT")],
                    ["127.0.0.1", str(self.cfg.db_port), self.box.prefix + "db",
                     self.box.prefix + "data", str(self.cfg.db_web_port)])
                props = self.after(argv, "--property=")
                self.assertIn("KillMode=mixed", props)
                self.assertFalse([p for p in props if p.startswith("Restart")])

    def test_the_time_to_stop_is_the_configs(self):
        self.box.change(stop_wait_s=17)
        self.cfg = self.box.cfg
        for service in (AGENTS, MAIN, DASHBOARD):
            self.assertIn("TimeoutStopSec=17", self.after(self.argv(service), "--property="))

    def test_the_agents_server_runs_under_its_lock_without_a_process_in_between(self):
        argv = self.argv(AGENTS)
        at = argv.index("/usr/bin/flock")
        self.assertEqual(argv[at + 1:at + 5], [
            "--no-fork", "-n", "-E", "75"])
        self.assertEqual(argv[at + 5], f"{self.box.tmp}/state/agent-team-{self.cfg.agents_port}.lock")
        self.assertNotIn("/usr/bin/flock", self.argv(MAIN))

    def test_every_launch_starts_from_an_empty_environment(self):
        for service in (AGENTS, MAIN, DASHBOARD):
            with self.subTest(service):
                argv = self.argv(service)
                at = argv.index("/usr/bin/env")
                self.assertEqual(argv[at + 1], "-i")
                self.assertIn("UnsetEnvironment=LD_PRELOAD BASH_ENV ENV PYTHONPATH",
                              self.after(argv, "--property="))
                env = self.built(service).env
                self.assertEqual({k for k in env if k in self.planted}
                                 - {"UVICORN_ARGS", "FALKORCHAT_WS_ID"}, set())
                self.assertEqual([a for a in argv if "planted" in a or "--reload" in a], [])
                self.assertEqual(env["https_proxy"], "http://proxy:1/p%40$x")
                self.assertIn(f"HOME={self.box.home}", argv[at:])
        for built in (launch.database(self.cfg, self.env, 1), launch.ccg_up(self.cfg, self.env),
                      launch.ccg_ready(self.cfg, self.env)):
            self.assertEqual({k for k in built.env if k in self.planted}
                             - {"CCG_FALKORDB_NAME", "CCG_FALKORDB_PORT"}, set())
            self.assertNotIn("planted", " ".join(built.env.values()))

    def test_the_everyday_environment(self):
        """The addresses and names of plan 2, written out."""
        cfg = Config.live("/repo", {"HOME": "/h"})
        self.assertEqual(
            (cfg.db_container, cfg.db_volume, cfg.db_port, cfg.db_web_port, cfg.db_web_port_2),
            ("falkordb-dev", "falkordb-data", 6379, 3000, 3001))
        self.assertEqual((cfg.agents_workspace, cfg.agents_port, cfg.main_workspace, cfg.main_port),
                         ("agent-team", 8200, "acme", 8000))
        self.assertEqual((cfg.ccg_container, cfg.ccg_port, cfg.ccg_config_dir, cfg.ccg_credentials_dir),
                         ("ccg-falkordb", 6390, None, None))
        self.assertEqual((cfg.dashboard_bind, cfg.dashboard_port, cfg.unit("dashboard")),
                         ("0.0.0.0", 8300, "graphmind-dashboard"))
        state = "/h/.local/state/graphmind-ai-lab"
        self.assertEqual([str(p) for p in (cfg.lock_file, cfg.drain_file, cfg.agents_lock_file)],
                         [f"{state}/dev-env.lock", f"{state}/drain", f"{state}/agent-team-8200.lock"])
        self.assertEqual((cfg.lock_wait_s, cfg.ready_wait_s, cfg.stop_wait_s), (600, 120, 45))
        self.assertEqual(dict(cfg.extra_env), {})

    def test_systemd_expands_nothing_in_the_command(self):
        self.assertIn("--expand-environment=no", self.argv(MAIN))

    def test_the_databases(self):
        db = launch.database(self.cfg, self.env, 4711)
        self.assertEqual(db.argv, (f"{self.box.tree}/falkor-chat/scripts/start_falkordb.sh", "-d"))
        self.assertEqual((db.service, db.env["FALKORDB_WEB_PORT"], db.env["FALKORDB_CONTAINER_NAME"],
                          db.env["FALKORDB_VOLUME"], db.env["FALKORDB_PORT"]),
                         (DATABASE, "4711", self.box.prefix + "db", self.box.prefix + "data",
                          str(self.cfg.db_port)))
        up, ready = launch.ccg_up(self.cfg, self.env), launch.ccg_ready(self.cfg, self.env)
        self.assertEqual(up.argv, (f"{self.box.tree}/cpg/infra/ccg-falkordb.sh", "up"))
        self.assertEqual(ready.argv, (f"{self.box.tree}/cpg/.venv/bin/python", "-I", "-m", "ccg.store.ready"))
        for built in (up, ready):
            self.assertEqual((built.service, built.env["CCG_FALKORDB_NAME"], built.env["CCG_FALKORDB_PORT"],
                              built.env["CCG_CONFIG_DIR"], built.env["CCG_CREDENTIALS_DIR"]),
                             (CCG, self.box.prefix + "ccg", str(self.cfg.ccg_port),
                              f"{self.box.tmp}/ccg", f"{self.box.tmp}/ccg/keys"))

    def test_the_dashboards_settings(self):
        """The list of plan 3.2: today's unit file but for the two settings this system refuses."""
        props = self.after(self.argv(DASHBOARD), "--property=")
        for expected in (
                "NoNewPrivileges=yes", "PrivateTmp=yes",
                "RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6", "LockPersonality=yes",
                "ProtectKernelTunables=yes", "ProtectControlGroups=yes", "RestrictRealtime=yes",
                "RestrictNamespaces=yes", "UMask=0077", "SystemCallFilter=@system-service",
                "TasksMax=512", "MemoryMax=512M", "KillMode=control-group", "Restart=on-failure",
                "RestartSec=5", "RestartPreventExitStatus=2", "StartLimitIntervalSec=300",
                "StartLimitBurst=5"):
            self.assertIn(expected, props)
        self.assertEqual([p for p in props if p.startswith(
            ("ProtectKernelModules", "CapabilityBoundingSet", "KillMode=mixed"))], [])
        env = self.built(DASHBOARD).env
        self.assertEqual((env["DASHBOARD_BIND"], env["DASHBOARD_PORT"]),
                         ("127.0.0.1", str(self.cfg.dashboard_port)))


if __name__ == "__main__":
    unittest.main()
