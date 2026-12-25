"""The harness refuses live values: in the Config, and in what a launch would really get."""

import os
import unittest

import tests.support as support
from tests.support import StubTree

import guard
from devenv import launch
from devenv.config import Config


class Refusals(unittest.TestCase):
    def setUp(self):
        self.box = StubTree()
        self.addCleanup(self.box.close)

    def refused(self, why, **values):
        """By the runner, before it does anything."""
        self.box.change(**values)
        done = self.box.dev_env("start", "--json")
        self.assertEqual((done.returncode, done.stdout), (70, ""), done.stderr)
        self.assertIn("REFUSED", done.stderr)
        self.assertIn(why, done.stderr)

    def test_a_live_value_in_the_config(self):
        good = self.box.cfg
        guard.check_config(good)
        home = os.path.expanduser("~")
        for key, live in {
            "db_container": "falkordb-dev", "db_volume": "falkordb-data", "ccg_container": "ccg-falkordb",
            "unit_prefix": "graphmind-", "db_port": 6379, "db_web_port": 3000, "db_web_port_2": 3001,
            "agents_port": 8200, "main_port": 8000, "ccg_port": 6390, "dashboard_port": 8300,
            "state_dir": f"{home}/.local/state/graphmind-ai-lab", "ccg_config_dir": f"{home}/.config/ccg",
            "ccg_credentials_dir": f"{home}/.config/ccg/keys", "dashboard_bind": "0.0.0.0",
        }.items():
            with self.subTest(key):
                self.box.cfg = good
                self.refused(key, **{key: live})
        self.assertFalse((self.box.tmp / "state").exists())
        self.assertEqual(self.box.launches(), [])

    def test_the_everyday_config_is_refused(self):
        with self.assertRaises(guard.Refused):
            guard.check_config(Config.live("/repo", {"HOME": os.path.expanduser("~")}))

    def test_unset_ccg_directories_and_the_real_home(self):
        good = self.box.cfg
        for key in ("ccg_config_dir", "ccg_credentials_dir"):
            self.box.cfg = good
            self.refused(key, **{key: None})
        self.box.cfg = good
        done = self.box.dev_env("start", env=self.box.environ(HOME=os.path.expanduser("~")))
        self.assertEqual(done.returncode, 70)

    def test_a_live_or_missing_value_in_a_launchs_environment(self):
        """The Config is fine here: what is wrong is only in the environment that is built."""
        good = self.box.cfg
        for service, name, value in (
                ("database", "FALKORDB_VOLUME", "falkordb-data"), ("database", "FALKORDB_PORT", "6379"),
                ("database", "FALKORDB_CONTAINER_NAME", ""), ("database", "FALKORDB_WEB_PORT", "3000"),
                ("ccg-database", "CCG_FALKORDB_NAME", "ccg-falkordb"),
                ("dashboard", "DASHBOARD_BIND", "0.0.0.0"), ("dashboard", "DASHBOARD_PORT", "8300")):
            with self.subTest(name):
                self.box.cfg = good
                self.box.change(extra_env={service: {name: value}})
                done = self.box.dev_env("start", "--only", service)
                self.assertEqual(done.returncode, 70, done.stdout + done.stderr)
                self.assertIn(name, done.stderr)
        self.assertEqual(self.box.launches(), [])

    def test_a_servers_command_is_read_back(self):
        """From the finished systemd-run command, each of the variables missing in turn."""
        env = self.box.environ()
        for service in ("agents-server", "main-server"):
            what = launch.server(self.box.cfg, service, env)
            seen = guard.command_environment(launch.unit_command(self.box.cfg, what))
            self.assertEqual(seen, dict(what.env))
            guard.check_launch(service, seen)
            for name in ("FALKORDB_PORT", "FALKORDB_CONTAINER_NAME", "FALKORDB_VOLUME",
                         "FALKORDB_WEB_PORT", "FALKORCHAT_DRAIN_FILE", "HOME"):
                with self.subTest(service=service, missing=name), self.assertRaises(guard.Refused):
                    guard.check_launch(service, {k: v for k, v in seen.items() if k != name})
            live = os.path.expanduser("~/.local/state/graphmind-ai-lab/drain")
            with self.assertRaises(guard.Refused):
                guard.check_launch(service, seen | {"FALKORCHAT_DRAIN_FILE": live})
        argv = launch.unit_command(self.box.cfg, what)
        with self.assertRaises(guard.Refused):
            guard.command_environment([a for a in argv if a != "-i"])

    def test_a_paid_model_is_refused(self):
        self.box.our_database()
        self.box.write_models("https://api.anthropic.com/v1")
        done = self.box.dev_env("start", "--only", "main-server")
        self.assertEqual(done.returncode, 70)
        self.assertIn("127.0.0.1", done.stderr)
        self.assertEqual(self.box.launches(), [])

    def test_the_shipped_entry_has_no_test_switch(self):
        text = (support.HERE.parent / "dev-env").read_text()
        # Its environment is only replaced, never asked (test_entry.py: nothing planted gets through).
        self.assertEqual([ln for ln in text.splitlines() if "os.environ" in ln], [
            "own = fixed_environment(os.environ)", "os.environ.clear()", "os.environ.update(own)"])
        self.assertIn("Config.live(", text)

    def test_a_real_refresh_is_refused(self):
        guard.check_rebuild(["/usr/bin/env", "-i", "/x/devenv-test-1/tree/cpg/.venv/bin/python", "-I"])
        for argv in (["/usr/bin/env", "/home/x/repo/cpg/.venv/bin/python", "refresh"], ["python", "refresh"]):
            with self.assertRaises(guard.Refused):
                guard.check_rebuild(argv)


if __name__ == "__main__":
    unittest.main()
