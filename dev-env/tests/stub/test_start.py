"""`start` as a process, in real user units, against a stand-in repository with stub services."""

import contextlib
import fcntl
import json
import os
import subprocess
import time
import unittest

from tests.support import CLEAN, StubTree, alive, by_name, containers, until

from devenv.lock import is_held

ALL = ["database", "agents-server", "main-server", "ccg-database", "dashboard", "broker"]


class StartCase(unittest.TestCase):
    def setUp(self):
        self.box = StubTree()
        self.addCleanup(self.box.close)
        self.cfg = self.box.cfg

    def change(self, **values):
        self.box.change(**values)
        self.cfg = self.box.cfg

    def ready(self, result):
        return {name: s["ready"] for name, s in result["services"].items()}

    def outcome(self, result):
        return {name: s["outcome"] for name, s in result["services"].items()}

    def launched(self):
        return sorted(line.split()[0] for line in self.box.launches())


class Everything(StartCase):
    def test_all_five_come_up_and_a_second_start_changes_nothing(self):
        code, result = self.box.start()
        self.assertEqual(code, 0, result)
        self.assertEqual(result["exit"], 0)
        self.assertEqual(list(result["services"]), ALL)
        self.assertEqual(self.ready(result), dict.fromkeys(ALL[:5], True) | {"broker": None})
        self.assertEqual(self.outcome(result), dict.fromkeys(ALL[:5], "launched now") | {"broker": None})
        self.assertIsNone(result["waited"])
        self.assertIn("not available yet", result["services"]["broker"]["reason"])
        self.assertEqual(result["services"]["ccg-database"]["graphs"], {"sandbox-system": "empty"})
        self.assertEqual(result["services"]["dashboard"]["address"],
                         f"http://127.0.0.1:{self.cfg.dashboard_port}/")
        # the database first, then the agents' server, then the rest
        self.assertEqual([ln.split()[0] for ln in self.box.launches()[:2]],
                         ["start_falkordb.sh", "start_agent_team.sh"])

        servers = {"agents-server": self.cfg.agents_port, "main-server": self.cfg.main_port,
                   "dashboard": self.cfg.dashboard_port}
        groups = set()
        for name, port in servers.items():
            who = self.box.who(port)
            groups.add(who["cgroup"])
            self.assertTrue(who["cgroup"].endswith(f"/{self.box.prefix}{name}.service"), who["cgroup"])
            self.assertEqual(result["services"][name]["pid"], who["pid"])
            show = self.box.systemctl("show", f"{self.box.prefix}{name}", "-pMainPID", "-pDescription")
            self.assertEqual(sorted(show.split("\n"))[1:], [f"Description={name}", f"MainPID={who['pid']}"])
            self.assertEqual((self.box.tmp / f"state/{name}.log").stat().st_mode & 0o777, 0o600)
        self.assertEqual(len(groups), 3)
        for name in ("agents-server", "main-server"):
            argv = self.box.who(servers[name])["argv"]
            self.assertEqual(argv[argv.index("--workers") + 1], "1")
            self.assertNotIn("--reload", argv)

        launches = self.launched()
        server_file = self.box.tree / "falkor-chat/server/.venv/bin/uvicorn"
        os.utime(server_file)
        code, again = self.box.start()
        self.assertEqual(code, 0, again)
        self.assertEqual(self.outcome(again), dict.fromkeys(ALL[:5], "already running") | {"broker": None})
        for name in ALL[:5]:
            for key in ("pid", "container"):
                self.assertEqual(again["services"][name].get(key), result["services"][name].get(key))
        # ccg's script is asked each time: it is what gives lost limits back
        self.assertEqual([ln for ln in self.launched() if ln not in ("ccg-falkordb.sh", "ccg-python")],
                         [ln for ln in launches if ln not in ("ccg-falkordb.sh", "ccg-python")])

    def test_two_at_once_launch_everything_once_and_the_later_one_says_it_waited(self):
        first, second = (self.box.dev_env("start", "--json", wait=False) for _ in range(2))
        results = []
        for p in (first, second):
            out, err = p.communicate(timeout=200)
            self.assertEqual(p.returncode, 0, out + err)
            results.append(by_name(json.loads(out)))
        waited = [r["waited"] for r in results]
        self.assertEqual(sum(w is None for w in waited), 1, waited)
        (later,) = [r for r in results if r["waited"]]
        self.assertEqual(later["waited"]["for"], ["start"])
        self.assertGreater(later["waited"]["seconds"], 0)
        self.assertEqual(set(self.outcome(later).values()), {"already running", None})
        self.assertEqual(self.launched().count("start_falkordb.sh"), 1)
        self.assertEqual(self.launched().count("start_agent_team.sh"), 1)
        for name in ("agents-server", "main-server", "dashboard"):
            self.assertEqual(results[0]["services"][name]["pid"], results[1]["services"][name]["pid"])

    def test_the_text_output(self):
        self.box.behave("run.sh", "echo planted trouble; exit 2")
        done = self.box.dev_env("start")
        self.assertEqual(done.returncode, 1, done.stderr)
        lines = done.stdout.splitlines()
        self.assertRegex(lines[0], rf"^Main database +ready +127\.0\.0\.1:{self.cfg.db_port}$")
        (dash,) = [ln for ln in lines if ln.startswith("Dashboard")]
        self.assertRegex(dash, r"not ready .*exit status 2")
        self.assertTrue([ln for ln in lines if "planted trouble" in ln])
        self.assertRegex(done.stdout, r"ccg's broker +not available yet")
        again = self.box.dev_env("start")
        self.assertRegex(again.stdout, r"Main server +already running +http://127")


class OneFails(StartCase):
    def test_no_database_no_dependents_and_the_rest_is_ready(self):
        self.box.behave("start_falkordb.sh", "echo planted: no space left; exit 1")
        code, result = self.box.start()
        self.assertEqual(code, 1)
        self.assertEqual(self.ready(result), {
            "database": False, "agents-server": False, "main-server": False,
            "ccg-database": True, "dashboard": True, "broker": None})
        self.assertIn("planted: no space left", " ".join(result["services"]["database"]["logTail"]))
        for name in ("agents-server", "main-server"):
            self.assertIn("main database is not ready", result["services"][name]["reason"])
            self.assertIsNone(result["services"][name]["outcome"])
        self.assertNotIn("start_agent_team.sh", self.launched())
        self.assertNotIn("start_server.sh", self.launched())

    def test_each_of_the_others_in_turn(self):
        self.change(ready_wait_s=90)
        for script, name in (("start_agent_team.sh", "agents-server"), ("start_server.sh", "main-server"),
                             ("ccg-falkordb.sh", "ccg-database"), ("run.sh", "dashboard")):
            with self.subTest(name):
                self.box.behave(script, f"echo planted trouble of {name}; exit 2")
                began = time.monotonic()
                code, result = self.box.start()
                self.assertEqual(code, 1)
                self.assertEqual([n for n, ok in self.ready(result).items() if ok is False], [name])
                failed = result["services"][name]
                self.assertIn(f"planted trouble of {name}", " ".join(failed["logTail"]))
                self.assertIn("exit status 2", failed["reason"])
                self.assertLess(time.monotonic() - began, 60)  # said at once, not after the limit
                (self.box.tree / "behaviour" / script).unlink()
                for unit in self.box.units():
                    self.box.systemctl("stop", unit)

    def test_ccg_that_cannot_be_read_is_not_ready_with_ccgs_own_reason(self):
        self.box.behave("ccg-ready", "echo 'system=sandbox-system graph=unknown reason=store-auth'; "
                                     "echo 'ccg.store.ready: planted sentence' >&2; exit 1")
        code, result = self.box.start("--only", "ccg-database")
        self.assertEqual(code, 1)
        reason = result["services"]["ccg-database"]["reason"]
        self.assertIn("store-auth", reason)
        self.assertIn("planted sentence", reason)
        self.assertEqual(result["services"]["ccg-database"]["graphs"], {"sandbox-system": "unknown"})

    def test_ccgs_passwords_are_not_sent_to_a_container_that_is_not_ccgs_after_all(self):
        self.box.behave("ccg-falkordb.sh", """
            /usr/bin/python3 -I "$tree/fakes/add_container.py" "$tree/bin/containers.json" falkordb-dev \\
              "$CCG_FALKORDB_NAME" "$CCG_FALKORDB_PORT"; exit 0""")
        code, result = self.box.start("--only", "ccg-database")
        self.assertEqual(code, 1)
        self.assertIn("label", result["services"]["ccg-database"]["reason"])
        self.assertEqual(self.launched(), ["ccg-falkordb.sh"])

    def test_a_slow_server_is_still_starting_and_the_next_start_waits_for_it(self):
        self.change(ready_wait_s=2)
        self.box.our_database()
        self.box.behave("start_server.sh", "sleep 8")
        code, result = self.box.start("--only", "main-server")
        self.assertEqual(code, 1)
        slow = result["services"]["main-server"]
        self.assertIn("still starting", slow["reason"])
        self.assertEqual(slow["outcome"], "launched now")
        self.change(ready_wait_s=60)
        code, result = self.box.start("--only", "main-server")
        self.assertEqual((code, result["services"]["main-server"]["outcome"]), (0, "already starting"))
        self.assertEqual(self.launched().count("start_server.sh"), 1)

    def test_a_server_that_answers_503_is_not_ready(self):
        self.change(ready_wait_s=2)
        self.box.our_database()
        self.box.server(self.cfg.main_port, "acme", STUB_STATUS="503")
        code, result = self.box.start("--only", "main-server")
        self.assertEqual(code, 1)
        self.assertIn("503", result["services"]["main-server"]["reason"])


class Database(StartCase):
    def only(self):
        code, result = self.box.start("--only", "database")
        return code, result["services"]["database"]

    def test_the_console_moves_to_the_second_port_once(self):
        self.box.fake_database(self.cfg.db_web_port)
        code, db = self.only()
        self.assertEqual(code, 0, db)
        self.assertIn(f"web={self.cfg.db_web_port_2}", self.box.launches()[0])
        self.assertIn(str(self.cfg.db_web_port_2), " ".join(db["notes"]))
        self.assertIn(str(self.cfg.db_web_port), " ".join(db["notes"]))

    def test_with_both_console_ports_taken_it_is_not_ready(self):
        self.box.fake_database(self.cfg.db_web_port)
        self.box.fake_database(self.cfg.db_web_port_2)
        code, db = self.only()
        self.assertEqual(code, 1)
        self.assertIn(str(self.cfg.db_web_port), db["reason"])
        self.assertIn(str(self.cfg.db_web_port_2), db["reason"])
        self.assertEqual(self.box.launches(), [])

    def test_it_must_answer_pong(self):
        self.change(ready_wait_s=1.5)
        self.box.our_database("loading")
        code, db = self.only()
        self.assertEqual(code, 1)
        self.assertRegex(db["reason"], "PING got .*LOADING")

    def test_it_must_have_the_graph_module(self):
        self.change(ready_wait_s=1.5)
        self.box.our_database("plain")
        code, db = self.only()
        self.assertEqual(code, 1)
        self.assertIn("GRAPH.LIST", db["reason"])

    def test_a_silent_one_ends_at_the_limit(self):
        self.change(ready_wait_s=1.5)
        self.box.our_database("silent")
        began = time.monotonic()
        code, db = self.only()
        self.assertEqual(code, 1)
        self.assertLess(time.monotonic() - began, 30)

    def test_nothing_is_sent_to_a_foreign_one_and_the_servers_are_skipped(self):
        log = self.box.fake_database(self.cfg.db_port)
        foreign = containers()["falkordb-dev"]
        foreign["Name"] = "/someone-elses"
        foreign["Mounts"][0]["Name"] = "someone-elses"
        foreign["NetworkSettings"]["Ports"]["6379/tcp"][0]["HostPort"] = str(self.cfg.db_port)
        self.box.set_containers([foreign])
        code, result = self.box.start()
        self.assertEqual(code, 1)
        self.assertIn("someone-elses", result["services"]["database"]["reason"])
        self.assertEqual([self.ready(result)[n] for n in ("agents-server", "main-server")], [False] * 2)
        self.assertFalse(log.exists(), "something connected to the foreign database")
        self.assertNotIn("start_falkordb.sh", self.launched())

    def test_docker_out_of_reach(self):
        (self.box.tree / "bin/docker.down").touch()
        code, db = self.only()
        self.assertEqual(code, 1)
        self.assertIn("Docker does not answer", db["reason"])
        self.assertEqual(self.box.launches(), [])


class SomethingElse(StartCase):
    def test_a_foreign_process_on_a_servers_port_gets_nothing(self):
        self.box.our_database()
        for name, port in (("main-server", self.cfg.main_port), ("dashboard", self.cfg.dashboard_port)):
            log = self.box.fake_database(port)
            code, result = self.box.start("--only", name)
            self.assertEqual(code, 1)
            self.assertRegex(result["services"][name]["reason"], r"process \d+ \(python3\) holds port")
            self.assertFalse(log.exists(), "something connected to the foreign process")
        self.assertEqual(self.box.launches(), [])

    def test_the_storefront_demo_on_the_port_is_left_alone(self):
        self.box.our_database()
        demo = self.box.server(self.cfg.main_port, "demo", FALKORCHAT_STOREFRONT_ENABLED="1")
        code, result = self.box.start("--only", "main-server")
        self.assertEqual(code, 1)
        self.assertIn("storefront", result["services"]["main-server"]["reason"])
        self.assertIsNone(demo.poll())
        self.assertFalse((self.box.tree / "requests.log").exists())


class Drain(StartCase):
    def setUp(self):
        super().setUp()
        self.box.our_database()
        self.drain = self.box.tmp / "state/drain"
        self.drain.parent.mkdir()

    def test_a_leftover_is_removed_before_a_launch_and_said(self):
        self.drain.touch()
        self.box.behave("start_server.sh", f'[ ! -e "{self.drain}" ] || {{ echo still there; exit 3; }}')
        code, result = self.box.start("--only", "main-server")
        self.assertEqual(code, 0, result)
        self.assertFalse(self.drain.exists())
        self.assertEqual([n["kind"] for n in result["notes"]], ["leftover-drain"])
        self.assertIn(str(self.drain), result["notes"][0]["text"])

    def test_a_leftover_is_removed_when_both_servers_already_run_and_they_accept_work(self):
        for port, ws in ((self.cfg.agents_port, "agent-team"), (self.cfg.main_port, "acme")):
            self.box.server(port, ws, FALKORCHAT_DRAIN_FILE=str(self.drain))
        self.drain.touch()
        for name in ("agents-server", "main-server"):
            code, result = self.box.start("--only", name)
            self.assertEqual((code, result["services"][name]["outcome"]), (0, "already running"))
        self.assertFalse(self.drain.exists())

    def test_none_no_note(self):
        code, result = self.box.start("--only", "main-server")
        self.assertEqual((code, result["notes"]), (0, []))
        self.assertEqual(self.box.who(self.cfg.main_port)["env"]["FALKORCHAT_DRAIN_FILE"], str(self.drain))

    def test_a_server_that_watches_another_file_is_not_ready(self):
        other = self.box.tmp / "another-drain"
        other.touch()
        self.box.server(self.cfg.main_port, "acme", FALKORCHAT_DRAIN_FILE=str(other))
        code, result = self.box.start("--only", "main-server")
        self.assertEqual(code, 1)
        reason = result["services"]["main-server"]["reason"]
        self.assertIn("refuses new work", reason)
        self.assertIn(str(other), reason)


class Locks(StartCase):
    def test_exit_2_after_the_limit_and_nothing_is_done(self):
        self.change(lock_wait_s=0.5)
        (self.box.tmp / "state").mkdir()
        drain = self.box.tmp / "state/drain"
        drain.touch()
        with open(self.box.tmp / "state/dev-env.lock", "w") as f:
            f.write('{"command": "stop", "pid": 1}')
            f.flush()
            fcntl.flock(f, fcntl.LOCK_EX)
            done = self.box.dev_env("start", "--json")
        self.assertEqual(done.returncode, 2)
        result = json.loads(done.stdout)
        self.assertEqual((result["exit"], result["services"], result["waited"]["for"]), (2, [], ["stop"]))
        self.assertIn("waiting for a stop", done.stderr)
        self.assertTrue(drain.exists())
        self.assertEqual(self.box.launches(), [])

    def test_the_lock_is_free_when_start_returns_and_no_child_has_it(self):
        path = self.box.tmp / "state/dev-env.lock"
        for manager in (True, False):
            with self.subTest(user_manager=manager):
                if not manager:
                    self.box.close()
                    self.setUp()
                    path = self.box.tmp / "state/dev-env.lock"
                env = self.box.environ() if manager else self.box.environ(XDG_RUNTIME_DIR=str(self.box.tmp))
                code, result = self.box.start(env=env)
                self.assertEqual(code, 0, result)
                with open(path) as f:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)  # raises when held
                for port in (self.cfg.agents_port, self.cfg.main_port, self.cfg.dashboard_port):
                    pid = self.box.who(port)["pid"]
                    links = []
                    for fd in os.listdir(f"/proc/{pid}/fd"):
                        with contextlib.suppress(FileNotFoundError):
                            links.append(os.readlink(f"/proc/{pid}/fd/{fd}"))
                    self.assertNotIn(str(path), links)

    def agents_lock(self):
        (self.box.tmp / "state").mkdir(exist_ok=True)
        return str(self.box.tmp / f"state/agent-team-{self.cfg.agents_port}.lock")

    def start_while_the_agents_lock_is_held(self, then):
        """The holder of the lock goes on with `then` only once the start has looked at the server."""
        self.box.our_database()
        go = self.box.tmp / "go"
        self.box.spawn(["flock", "-n", self.agents_lock(), "sh", "-c",
                        f"until [ -e {go} ]; do sleep 0.1; done; {then}"],
                       env=CLEAN | {"FALKORCHAT_WS_ID": "agent-team"})
        # Trying the lock would take it for a moment, and the holder's `flock -n` would give up.
        self.assertTrue(until(lambda: is_held(self.agents_lock())))
        p = self.box.dev_env("start", "--json", "--only", "agents-server", wait=False)
        asked = self.box.tree / f"db-{self.cfg.db_port}.bytes"
        self.assertTrue(until(lambda: asked.exists() and b"GRAPH.LIST" in asked.read_bytes(), 30))
        time.sleep(3)
        self.assertIsNone(p.poll())
        go.touch()
        out, err = p.communicate(timeout=100)
        self.assertEqual(self.box.launches(), [])
        self.assertEqual(self.box.units(), [])
        return p.returncode, by_name(json.loads(out))["services"]["agents-server"]

    def test_an_agents_server_already_being_started_is_waited_for(self):
        """By the older hook or by hand: its lock is held and its port is still silent."""
        venv = self.box.tree / "falkor-chat/server/.venv/bin"
        code, agents = self.start_while_the_agents_lock_is_held(
            f"exec {venv}/python3 {venv}/uvicorn falkorchat.app:app --port {self.cfg.agents_port}")
        self.assertEqual((code, agents["outcome"]), (0, "already starting"))

    def test_one_that_gives_up_while_we_wait_is_not_ready_at_once(self):
        self.change(ready_wait_s=90)
        began = time.monotonic()
        code, agents = self.start_while_the_agents_lock_is_held("exit 1")
        self.assertEqual((code, agents["ready"]), (1, False))
        self.assertLess(time.monotonic() - began, 60)


class Units(StartCase):
    def test_a_unit_waiting_for_its_automatic_restart_is_waited_for(self):
        self.box.behave("run.sh", 'n="$here/../attempts"; echo x >>"$n"; '
                                  'if [ "$(wc -l <"$n")" -lt 2 ]; then echo planted trouble; exit 1; fi')
        first = self.box.dev_env("start", "--json", "--only", "dashboard", wait=False)
        unit = f"{self.box.prefix}dashboard"
        self.assertTrue(until(lambda: "auto-restart" in self.box.systemctl("show", unit, "-pSubState")))
        first.kill()  # frees the lock, so that the second one meets the waiting unit
        first.wait()
        code, result = self.box.start("--only", "dashboard")
        dash = result["services"]["dashboard"]
        self.assertEqual((code, dash["outcome"], dash["reason"]), (0, "already starting", None))
        self.assertEqual(self.launched(), ["run.sh", "run.sh"])

    def test_a_unit_that_is_ending_is_waited_for_and_then_launched_anew(self):
        self.box.our_database()
        self.box.behave("start_server.sh", "trap 'sleep 4; exit 0' TERM; while :; do sleep 0.1; done")
        unit = f"{self.box.prefix}main-server"
        self.change(ready_wait_s=1, stop_wait_s=20)
        self.box.start("--only", "main-server")
        (self.box.tree / "behaviour/start_server.sh").unlink()
        self.change(ready_wait_s=60)
        self.box.systemctl("stop", "--no-block", unit)
        self.assertTrue(until(lambda: "deactivating" in self.box.systemctl("show", unit, "-pActiveState")))
        code, result = self.box.start("--only", "main-server")
        self.assertEqual((code, result["services"]["main-server"]["outcome"]), (0, "launched now"))

    def systemd_run(self, shell):
        stub = self.box.tree / "bin/systemd-run"
        stub.write_text(f"#!/bin/bash\n{shell}\n")
        stub.chmod(0o755)
        self.change(systemd_run=str(stub))

    def test_a_name_that_was_loaded_a_moment_earlier_is_no_failure(self):
        """The unit appears between the look at it and the launch: the launch is refused."""
        self.box.our_database()
        self.systemd_run('/usr/bin/systemd-run "$@"; echo "Unit x was already loaded" >&2; exit 1')
        code, result = self.box.start("--only", "main-server")
        main = result["services"]["main-server"]
        self.assertEqual((code, main["reason"], main["pid"]),
                         (0, None, self.box.who(self.cfg.main_port)["pid"]))
        self.assertEqual(self.launched(), ["start_server.sh"])

    def test_a_launch_that_systemd_refuses_is_reported_with_its_words(self):
        self.box.our_database()
        self.systemd_run('echo x >>"$(dirname "$0")/tries"; echo "planted refusal" >&2; exit 1')
        code, result = self.box.start("--only", "main-server")
        self.assertEqual(code, 1)
        self.assertIn("planted refusal", result["services"]["main-server"]["reason"])
        self.assertEqual((self.box.tree / "bin/tries").read_text().split(), ["x"] * 5)

    def test_the_end_of_a_unit_is_recorded(self):
        self.box.our_database()
        self.box.start("--only", "main-server")
        unit = f"{self.box.prefix}main-server"
        invocation = self.box.systemctl("show", unit, "-pInvocationID").strip().split("=")[1]
        before = time.time()
        self.box.systemctl("stop", unit)
        (end,) = [json.loads(ln) for ln in (self.box.tmp / f"state/{unit}.ends").read_text().splitlines()]
        self.assertGreaterEqual(end.pop("at"), before - 0.01)
        self.assertEqual(end, {"invocation": invocation, "result": "success", "code": "killed",
                               "status": "TERM"})

    def test_an_end_by_force_is_recorded_as_one(self):
        self.change(stop_wait_s=1)
        self.box.our_database()
        # Our own server that ignores SIGTERM: what a stop past its time limit leaves in the record.
        stub = self.box.tree / "falkor-chat/server/.venv/bin/uvicorn"
        stub.write_text("import signal; signal.signal(signal.SIGTERM, signal.SIG_IGN)\n" + stub.read_text())
        code, result = self.box.start("--only", "main-server")
        self.assertEqual(code, 0, result)
        unit = f"{self.box.prefix}main-server"
        self.box.systemctl("stop", unit)
        (end,) = [json.loads(ln) for ln in (self.box.tmp / f"state/{unit}.ends").read_text().splitlines()]
        self.assertEqual((end["result"], end["code"], end["status"]), ("timeout", "killed", "KILL"))

    def test_a_service_that_keeps_failing_is_given_up_with_every_end_recorded(self):
        self.change(ready_wait_s=80)
        self.box.behave("run.sh", "echo planted trouble; exit 1")
        code, result = self.box.start("--only", "dashboard")
        dash = result["services"]["dashboard"]
        self.assertEqual(code, 1)
        self.assertIn("exit status 1, after 5 attempts", dash["reason"])
        self.assertEqual(dash["logTail"], ["planted trouble"] * 5)
        self.assertEqual(self.launched(), ["run.sh"] * 5)
        lines = (self.box.tmp / f"state/{self.box.prefix}dashboard.ends").read_text().splitlines()
        self.assertEqual([json.loads(ln)["status"] for ln in lines[:5]], ["1"] * 5)

    def test_paths_that_systemd_would_expand_are_taken_as_they_are(self):
        self.change(state_dir=str(self.box.tmp / 'a b%h$HOME"x\\y'))
        self.box.our_database()
        code, result = self.box.start("--only", "main-server")
        self.assertEqual(code, 0, result)
        unit = f"{self.box.prefix}main-server"
        self.box.systemctl("stop", unit)
        names = sorted(p.name for p in (self.box.tmp / 'a b%h$HOME"x\\y').iterdir())
        self.assertEqual(names, ["dev-env.lock", f"{unit}.ends", "main-server.log"])

    def test_without_a_user_manager_it_says_whose_control_group_it_shares(self):
        env = self.box.environ(XDG_RUNTIME_DIR=str(self.box.tmp))
        code, result = self.box.start(env=env)
        self.assertEqual(code, 0, result)
        self.assertEqual(self.box.units(), [])
        for name, port in (("agents-server", self.cfg.agents_port), ("main-server", self.cfg.main_port),
                           ("dashboard", self.cfg.dashboard_port)):
            self.assertIn("control group", " ".join(result["services"][name]["notes"]))
            self.assertTrue(alive(self.box.who(port)["pid"]))
        self.assertNotIn("control group", " ".join(result["services"]["database"]["notes"]))


class Environment(StartCase):
    def test_planted_variables_have_no_effect(self):
        planted = {name: f"/planted/{name}" for name in (
            "PYTHONPATH", "PYTHONSTARTUP", "BASH_ENV", "ENV", "FALKORCHAT_WS_ID", "FALKORCHAT_DRAIN_FILE",
            "FALKORCHAT_STOREFRONT_ENABLED", "FALKORDB_ARGS", "CCG_FALKORDB_NAME", "COORDGRAPH_WI_ROOT")}
        # The loader complains about this one on stderr, and goes on.
        planted |= {"LD_PRELOAD": "/planted/LD_PRELOAD.so", "WEB_CONCURRENCY": "2", "UVICORN_ARGS": "--reload"}
        code, result = self.box.start(env=self.box.environ(**planted))
        self.assertEqual(code, 0, result)
        seen = [self.box.who(p)["env"] for p in (self.cfg.agents_port, self.cfg.main_port,
                                                 self.cfg.dashboard_port)]
        seen += [dict(ln.split("=", 1) for ln in (self.box.tree / f).read_text().splitlines() if "=" in ln)
                 for f in ("start_falkordb.env", "ccg.env")]
        for env in seen:
            self.assertNotIn("planted", " ".join(env.values()))
            self.assertNotIn("WEB_CONCURRENCY", env)
        argv = self.box.who(self.cfg.main_port)["argv"]
        self.assertEqual(argv[1:], ["falkorchat.app:app", "--port", str(self.cfg.main_port),
                                    "--workers", "1", "--timeout-graceful-shutdown", "10"])
        for log in (self.box.tmp / "state").glob("*.log"):
            self.assertNotIn("LD_PRELOAD", log.read_text())

    def test_the_user_managers_environment_does_not_get_through(self):
        """The one variable this suite ever plants there: harmless, unique, removed at once."""
        name = f"DEVENV_TEST_PROBE_{os.urandom(4).hex()}"
        self.addCleanup(self.box.systemctl, "unset-environment", name)
        self.box.our_database()
        self.box.systemctl("set-environment", f"{name}=1")
        control = subprocess.run(
            ["/usr/bin/systemd-run", "--user", "--collect", "--quiet", "--pipe", "--wait",
             f"--unit={self.box.prefix}control", "--description=control", "/usr/bin/env"],
            capture_output=True, text=True, timeout=30)
        code, result = self.box.start("--only", "main-server")
        self.box.systemctl("unset-environment", name)
        self.assertEqual(code, 0, result)
        self.assertIn(name, control.stdout)
        self.assertNotIn(name, self.box.who(self.cfg.main_port)["env"])
        self.assertNotIn(name, self.box.systemctl("show-environment"))

    def test_the_journal_does_not_show_a_proxy_password(self):
        secret = f"not-a-secret-{os.urandom(6).hex()}"
        env = self.box.environ(https_proxy=f"http://user:{secret}@127.0.0.1:1", no_proxy="127.0.0.1")
        code, result = self.box.start(env=env)
        self.assertEqual(code, 0, result)
        self.assertIn(secret, self.box.who(self.cfg.main_port)["env"]["https_proxy"])
        for name in ("agents-server", "main-server", "dashboard"):
            self.box.systemctl("stop", f"{self.box.prefix}{name}")

        def journal():
            return subprocess.run(
                ["journalctl", "--user", "--no-pager", "-o", "verbose", "--since=-3min"],
                capture_output=True, text=True, errors="replace").stdout
        text = until(lambda: (j := journal()).count(f"{self.box.prefix}main-server.service") > 1 and j)
        self.assertIn(f"{self.box.prefix}main-server.service", text or "")
        self.assertNotIn(secret, text)
        self.assertNotIn(secret, json.dumps(result))
        for path in (self.box.tmp / "state").iterdir():
            self.assertNotIn(secret, path.read_text())
        # Control: with the default description the journal has it.
        subprocess.run(["/usr/bin/systemd-run", "--user", "--collect", "--quiet",
                        f"--unit={self.box.prefix}control", "/bin/true", secret], timeout=30)
        self.assertTrue(until(lambda: secret in journal()))


class Usage(StartCase):
    def test_wrong_use_is_64_and_touches_nothing(self):
        for args in ([], ["begin"], ["start", "--only", "falkordb-dev"], ["start", "--bogus"]):
            with self.subTest(args):
                self.assertEqual(self.box.dev_env(*args).returncode, 64)
        self.assertFalse((self.box.tmp / "state").exists())

    def test_only_one_service_and_its_database_is_looked_at_but_not_started(self):
        code, result = self.box.start("--only", "main-server")
        self.assertEqual((code, list(result["services"])), (1, ["main-server"]))
        self.assertIn("main database is not ready", result["services"]["main-server"]["reason"])
        self.assertEqual(self.box.launches(), [])
        code, result = self.box.start("--only", "dashboard")
        self.assertEqual((code, self.launched()), (0, ["run.sh"]))

    def test_an_interrupted_start_frees_the_lock_and_leaves_no_command_running(self):
        """Once for the command of the main thread and once for one that runs beside it."""
        for script, more in (("start_falkordb.sh", ()), ("ccg-falkordb.sh", ("--only", "ccg-database"))):
            with self.subTest(script):
                path = self.box.tree / f"{script}.pid"
                self.box.behave(script, f'echo $$ >"{path}"; sleep 60')
                p = self.box.dev_env("start", "--json", *more, wait=False)
                self.assertTrue(until(lambda: path.exists() and path.read_text().strip()))
                p.terminate()
                self.assertNotEqual(p.wait(10), 0)
                self.assertTrue(until(lambda: not alive(int(path.read_text()))))
                with open(self.box.tmp / "state/dev-env.lock") as f:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)


if __name__ == "__main__":
    unittest.main()
