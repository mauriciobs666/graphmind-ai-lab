"""The harness refuses live values: in the Config, and in what a launch would really get."""

import dataclasses
import os
import subprocess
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
        for live in ("", f"{home}/.local/state/ccg/broker/broker.sock"):
            self.box.cfg = good
            self.refused("broker_socket", broker_socket=live)
        with self.assertRaisesRegex(guard.Refused, "claude"):  # not through the runner: it would run
            guard.check_config(dataclasses.replace(good, claude=f"{home}/.local/bin/claude"))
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
                ("database", "FALKORDB_CONTAINER_NAME", ""),
                ("database", "FALKORDB_LOG_DIR", os.path.expanduser("~/.local/state/graphmind-ai-lab/db-logs")),
                ("database", "FALKORDB_WEB_PORT", "3000"),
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
                         "FALKORDB_WEB_PORT", "FALKORDB_LOG_DIR", "FALKORCHAT_DRAIN_FILE", "HOME"):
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

    def test_the_questions_of_stop(self):
        """Each refused by itself, whatever the Config says: `claude` only as a stand-in, `ss` and the
        database only on a port of a test."""
        port = self.box.cfg.db_port
        guard.check_question([self.box.cfg.claude, "agents", "--json"])
        guard.check_question(["/usr/bin/ss", "-Htnpe", f"( sport = :{port} or dst 172.17.0.9:6379 )"])
        for argv in (["claude", "agents"], [os.path.expanduser("~/.local/bin/claude"), "agents"],
                     ["/usr/bin/ss", "-Htnpe"], ["/usr/bin/ss", "( sport = :6379 )"],
                     ["/usr/bin/ss", f"( sport = :{port} or dport = :6379 )"],
                     ["/usr/bin/ss", f"( sport = :{port} or sport = :8200 )"], ["/usr/bin/nc", "x"], [],
                     [self.box.cfg.ss, "( sport = :6379 )"]):
            with self.subTest(argv), self.assertRaises(guard.Refused):
                guard.check_question(argv)
        guard.check_database(port)
        for live in (6379, 6390, None):
            with self.subTest(live), self.assertRaises(guard.Refused):
                guard.check_database(live)

    def test_the_shutdown_reaches_only_containers_of_a_test(self):
        """By the name that Docker gives for the id: a stand-in answers here, so nothing live is asked."""
        docker, id_ = str(self.box.tree / "bin/docker"), "a" * 64
        ours = self.box.our_database()
        guard.check_docker([docker, "exec", ours["Id"], "redis-cli", "SAVE"])
        guard.check_docker([docker, "wait", id_])  # it has gone
        self.box.set_containers([ours | {"Id": id_, "Name": "/falkordb-dev"}])
        for argv in ([docker, "exec", id_, "redis-cli", "SHUTDOWN", "SAVE"], [docker, "wait", id_],
                     [docker, "wait", "falkordb-dev"], [docker, "stop", id_], [docker, "kill", id_],
                     [docker, "wait", id_[:12]]):
            with self.subTest(argv), self.assertRaises(guard.Refused):
                guard.check_docker(argv)

    def test_a_signal_reaches_only_processes_of_a_test(self):
        for argv, mark, refused in ((["sleep", "60"], {}, True), (["sleep", "60"], {"X": guard.PREFIX}, False),
                                    (["/bin/bash", "-c", "read", guard.PREFIX], {}, False)):
            p = subprocess.Popen(argv, env={"PATH": "/usr/bin"} | mark, stdin=subprocess.PIPE)
            self.addCleanup(p.stdin.close)
            self.addCleanup(p.wait)
            self.addCleanup(p.kill)
            with self.subTest(argv, mark=mark):
                if refused:
                    with self.assertRaises(guard.Refused):
                        guard.check_signal(p.pid)
                else:
                    guard.check_signal(p.pid)

    def test_the_runner_asks_the_guard(self):
        """A live value that gets past the Config is refused at the moment of the question."""
        text = f'''
import runpy, sys, unittest.mock as m
sys.path[:0] = [{str(support.HERE.parent)!r}, {str(support.HERE)!r}]
import guard
from devenv import cli, connections, tools
def planted(argv, cfg):
    WHAT
with m.patch.object(cli, "main", planted):
    sys.argv = ["run-dev-env", sys.argv[1], "status"]
    runpy.run_path({str(support.RUNNER)!r}, run_name="__main__")
'''
        self.box.write_config()  # what is planted touches nothing live, should the guard fail
        for what, why in (('tools.run(["/usr/bin/ss", "-V", "( sport = :6379 )"], {}, 5)', "live port"),
                          ('tools.run(["/usr/bin/true"], {}, 5)', "no stand-in"),
                          ('connections.Database(6379, 1)', "live port"),
                          ('tools.docker(["/usr/bin/true", "stop", "falkordb-dev"], {})', "full id"),
                          ('tools.Handle(__import__("os").getppid())', "was not started")):
            with self.subTest(what):
                done = subprocess.run(["/usr/bin/python3", "-I", "-B", "-c", text.replace("WHAT", what),
                                       self.box.tmp / "config.json"], env=self.box.environ(),
                                      capture_output=True, text=True)
                self.assertEqual(done.returncode, 70, done.stderr)
                self.assertIn(why, done.stderr)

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

    def test_the_real_broker_is_refused(self):
        guard.check_program([str(self.box.tree / "cpg/infra/ccg-broker.sh"), "status"])
        real = str(support.HERE.parents[1] / "cpg/infra/ccg-broker.sh")
        for argv in ([real, "status"], ["/usr/bin/systemd-run", "--scope", "/usr/bin/env", "-i", "A=b", real, "start"],
                     [f"{support.HERE.parents[1]}/llm-gateway/bin/simple-key", "check"], ["ccg-broker.sh", "status"],
                     ["/x/python", "-m", "ccg.broker.server"], ["/x/python", "-m", "llmgateway.simplekey_cli"]):
            with self.subTest(argv), self.assertRaises(guard.Refused):
                guard.check_program(argv)
        # And by the runner, for each of the three calls. A link of a test to the real place is no stand-in; its
        # target is missing here, so that nothing runs should the guard fail.
        entry = self.box.tree / "cpg/infra/ccg-broker.sh"
        entry.unlink()
        entry.write_text("#!/bin/bash\necho ran >>\"$0.ran\"\n")
        entry.chmod(0o755)
        elsewhere = support.Path(support.SCRATCH) / f"no-test-{self.box.token}"
        self.addCleanup(support.shutil.rmtree, elsewhere)
        elsewhere.mkdir()
        entry.rename(elsewhere / "ccg-broker.sh")
        entry.symlink_to(elsewhere / "ccg-broker.sh")
        for call in (["start", "--only", "broker"], ["status"], ["stop", "--yes"]):
            with self.subTest(call):
                done = self.box.dev_env(*call)
                self.assertEqual(done.returncode, 70, done.stdout + done.stderr)
                self.assertIn("the broker's entry point", done.stderr)
        self.assertEqual([p.name for p in elsewhere.iterdir()], ["ccg-broker.sh"])

    def test_a_real_download_is_refused(self):
        self.box.docker_says("images")
        guard.check_pull(["/usr/bin/env", "-i", "PATH=/x", self.box.cfg.docker, "pull", "x:1"])
        path = self.box.tree / "falkor-chat/scripts/start_falkordb.sh"
        path.write_text('FALKORDB_IMAGE="${FALKORDB_IMAGE:-devenv-test-no-such-image:0}"\n')
        real = self.box.tree / "real-docker"  # refused at the launch: only its question about the image is real
        real.symlink_to("/usr/bin/docker")
        self.refused("no stand-in", docker=str(real))
        self.assertEqual(self.box.units(), [])


if __name__ == "__main__":
    unittest.main()
