"""`start` as a process, in real user units, against a stand-in repository with stub services."""

import contextlib
import fcntl
import json
import os
import signal
import subprocess
import time
import unittest

from tests.support import CLEAN, StubTree, alive, by_name, containers, port_open, until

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

    def systemd_run(self, shell):
        stub = self.box.tree / "bin/systemd-run"
        stub.write_text(f"#!/bin/bash\n{shell}\n")
        stub.chmod(0o755)
        self.change(systemd_run=str(stub))

    def ready(self, result):
        return {name: s["ready"] for name, s in result["services"].items()}

    def outcome(self, result):
        return {name: s["outcome"] for name, s in result["services"].items()}

    def launched(self):
        return sorted(line.split()[0] for line in self.box.launches())


class Everything(StartCase):
    def test_all_five_come_up_and_a_second_start_changes_nothing(self):
        self.box.claude("""echo '[{"cwd": "/p/one", "kind": "interactive", "startedAt": 1, "status": "idle"}]'""")
        code, result = self.box.start()
        self.assertEqual(code, 0, result)
        self.assertEqual(result["exit"], 0)
        (note,) = [n for n in result["notes"] if n["kind"] == "reconnect"]
        self.assertEqual(note["sessions"], [{"project": "/p/one", "state": "idle", "own": False}])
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

    def test_docker_that_fails_between_two_calls_does_not_start_a_second_database(self):
        other = containers()["falkordb-dev"]  # the tank stack, on our volume, with no port published
        other["Name"], other["NetworkSettings"]["Ports"] = "/tank-falkordb", {}
        other["Mounts"][0]["Name"] = self.cfg.db_volume
        self.box.set_containers([other])
        self.box.docker_says("fail", "inspect")
        code, db = self.only()
        self.assertEqual((code, self.box.launches()), (1, []))
        self.assertIn("Docker does not answer", db["reason"])

    def test_no_single_failed_answer_of_docker_leads_to_a_launch(self):
        other = containers()["falkordb-dev"]
        other["Name"], other["NetworkSettings"]["Ports"] = "/unrelated", {}
        other["Mounts"][0]["Name"] = "unrelated"
        self.box.set_containers([other])
        self.box.docker_says("failat", "0")
        self.box.behave("start_falkordb.sh", 'wc -l <"$tree/bin/docker.calls" >"$tree/before"; exit 1')
        self.only()
        before = int((self.box.tree / "before").read_text())
        self.assertGreater(before, 5)
        (self.box.tree / "launches.log").unlink()
        for n in range(1, before + 1):
            with self.subTest(call=n):
                (self.box.tree / "bin/docker.calls").unlink()
                self.box.docker_says("failat", str(n))
                code, result = self.box.start("--only", "database")
                self.assertEqual((code, self.box.launches()), (1, []))
                said = result["error"] or result["services"]["database"]["reason"]
                self.assertIn("failed to connect to the docker API", said)
                self.assertNotIn("internal error", said)

    def leftover(self, status="created"):
        db = containers()["falkordb-dev"]
        db["Name"] = f"/{self.cfg.db_container}"
        db["Mounts"][0]["Name"] = self.cfg.db_volume
        db["State"] |= {"Status": status, "Running": False}
        db["NetworkSettings"]["Ports"] = {}
        db["HostConfig"]["PortBindings"] = {
            "6379/tcp": [{"HostIp": "127.0.0.1", "HostPort": str(self.cfg.db_port)}]}
        self.box.set_containers([db])
        return db["Id"]

    def test_a_container_of_ours_that_never_ran_is_replaced(self):
        self.change(created_wait_s=1)
        cid = self.leftover()
        self.assertEqual(self.box.status()[1]["services"]["database"]["state"], "not running")
        code, db = self.only()
        self.assertEqual((code, db["outcome"]), (0, "launched now"), db)
        self.assertEqual([c for c in self.box.docker_calls() if c.startswith("rm")], [f"rm {cid}"])
        self.assertIn("never ran", " ".join(db["notes"]))

    def test_one_that_is_about_to_run_is_not_removed(self):
        """Somebody's `docker run` between its two steps."""
        self.change(created_wait_s=30)
        self.leftover()
        p = self.box.dev_env("start", "--json", "--only", "database", wait=False)
        self.assertTrue(until(lambda: len(self.box.docker_calls()) > 4))
        self.box.our_database()
        out, _ = p.communicate(timeout=100)
        db = by_name(json.loads(out))["services"]["database"]
        self.assertEqual((p.returncode, db["outcome"]), (0, "already running"), db)
        self.assertEqual([c for c in self.box.docker_calls() if c.startswith("rm")], [])

    def test_one_that_cannot_be_removed_is_named_with_the_reason(self):
        self.change(created_wait_s=1)
        self.leftover()
        self.box.docker_says("refuse", "rm")
        code, db = self.only()
        self.assertEqual((code, self.box.launches()), (1, []))
        self.assertIn("device or resource busy", db["reason"])
        self.assertIn(self.cfg.db_container, db["reason"])

    def test_one_that_is_being_removed_is_waited_for(self):
        cid = self.leftover("removing")
        p = self.box.dev_env("start", "--json", "--only", "database", wait=False)
        self.assertTrue(until(lambda: sum(c.startswith("inspect") for c in self.box.docker_calls()) > 3))
        self.assertIsNone(p.poll())
        self.box.set_containers([])
        out, _ = p.communicate(timeout=100)
        self.assertEqual(p.returncode, 0, out)
        self.assertNotIn(f"rm {cid}", self.box.docker_calls())

    def test_a_script_past_its_limit_is_reported_with_its_log(self):
        self.change(ready_wait_s=2)
        self.box.behave("start_falkordb.sh", "echo planted: still pulling; sleep 60")
        code, db = self.only()
        self.assertEqual(code, 1)
        self.assertIn("planted: still pulling", db["logTail"])
        self.assertIn("did not end within", db["reason"])

    def test_a_database_that_came_up_although_its_script_did_not_end_is_ready(self):
        self.change(ready_wait_s=8)
        path = self.box.tree / "falkor-chat/scripts/start_falkordb.sh"
        path.write_text(path.read_text() + "sleep 60\n")
        code, db = self.only()
        self.assertEqual((code, db["ready"]), (0, True), db)

    def test_a_second_look_before_something_else(self):
        """The holder of the port is gone at the second look, as one that was just ending."""
        holder = self.box.spawn(["/usr/bin/python3", "-c", "import socket, time; s = socket.create_server("
                                 f"('127.0.0.1', {self.cfg.db_port})); time.sleep(60)"])
        self.assertTrue(until(lambda: port_open(self.cfg.db_port)))
        self.change(poll_s=6)
        p = self.box.dev_env("start", "--json", "--only", "database", wait=False)
        self.assertTrue(until(lambda: "ps -a" in " ".join(self.box.docker_calls())))
        time.sleep(3)
        holder.kill()
        holder.wait()
        self.assertEqual(p.wait(100), 0)

    def test_docker_out_of_reach(self):
        (self.box.tree / "bin/docker.down").touch()
        code, db = self.only()
        self.assertEqual(code, 1)
        self.assertIn("Docker does not answer", db["reason"])
        self.assertEqual(self.box.launches(), [])


class Image(StartCase):
    """A database's image that is not on this machine yet. Docker is a stand-in: nothing is downloaded."""

    NAMED = {"database": ("falkor-chat/scripts/start_falkordb.sh", 'FALKORDB_IMAGE="${FALKORDB_IMAGE:-some/image:v1}"'),
             "ccg-database": ("cpg/infra/ccg-falkordb.sh", 'PINNED_IMAGE="some/image:v1"')}

    def setUp(self):
        super().setUp()
        for script, line in self.NAMED.values():
            path = self.box.tree / script
            path.write_text(path.read_text().replace("set -euo pipefail\n", f"set -euo pipefail\n{line}\n"))

    def pulls(self):
        return self.box.docker_calls().count("pull some/image:v1")

    def test_it_is_downloaded_once_for_both_databases(self):
        self.box.docker_says("pull", "2")
        code, result = self.box.start()
        self.assertEqual(code, 0, result)
        self.assertEqual(self.pulls(), 1)
        self.assertNotIn("image-pull", [n["kind"] for n in result["notes"]])
        self.assertEqual(self.box.units(), [f"{self.box.prefix}{n}.service" for n in (
            "agents-server", "dashboard", "main-server")])

    def test_for_ccgs_database_alone(self):
        code, result = self.box.start("--only", "ccg-database")
        self.assertEqual((code, self.pulls()), (0, 1), result)

    def test_at_the_limit_it_goes_on_and_the_next_start_picks_it_up(self):
        self.change(start_wait_s=22, first_wait_s=12)
        self.box.docker_says("pull", "50")
        code, result = self.box.start()
        self.assertEqual(code, 1)
        database = result["services"]["database"]
        self.assertIn("still being downloaded", database["reason"])
        self.assertIn("goes on", database["reason"])
        self.assertIn("still being downloaded", result["services"]["ccg-database"]["reason"])
        self.assertTrue(result["services"]["dashboard"]["ready"])
        (note,) = [n for n in result["notes"] if n["kind"] == "start-again"]
        self.assertEqual(note["services"], ["database", "agents-server", "main-server", "ccg-database"])
        unit = f"{self.box.prefix}image-pull"
        self.assertIn(f"{unit}.service", self.box.units())
        self.assertNotIn("start_falkordb.sh", self.launched())
        _, seen = self.box.status()
        (note,) = [n for n in seen["notes"] if n["kind"] == "image-pull"]
        self.assertEqual((note["state"], note["unit"]), ("running", unit))
        self.change(start_wait_s=200, first_wait_s=150)
        code, result = self.box.start("--only", "database")
        self.assertEqual((code, result["services"]["database"]["outcome"], self.pulls()), (0, "launched now", 1), result)

    def test_an_interrupted_start_says_that_the_download_goes_on(self):
        self.box.docker_says("pull", "50")
        for number, code in ((signal.SIGINT, 130), (signal.SIGTERM, 143)):
            with self.subTest(number.name):
                (self.box.tree / "bin/docker.calls").unlink(missing_ok=True)
                p = self.box.dev_env("start", "--only", "database", wait=False)
                self.assertTrue(until(lambda: any(c.startswith("image ") for c in self.box.docker_calls())))
                self.assertTrue(until(lambda: self.box.units() == [f"{self.box.prefix}image-pull.service"]))
                time.sleep(4)
                p.send_signal(number)
                err = p.communicate(timeout=60)[1]
                self.assertEqual(p.returncode, code, err)
                self.assertIn(f"image goes on in {self.box.prefix}image-pull; `dev-env status` shows it", err)
                self.assertEqual(len(self.box.units()), 1)
        # Control: a start that waits for something else says nothing of it.
        self.box.systemctl("stop", *self.box.units())
        self.box.docker_says("pull", "0")
        self.box.behave("start_falkordb.sh", "sleep 60")
        p = self.box.dev_env("start", "--only", "database", wait=False)
        self.assertTrue(until(self.box.launches))
        p.send_signal(signal.SIGTERM)
        self.assertNotIn("goes on", p.communicate(timeout=60)[1])

    def test_one_that_fails_is_told_with_dockers_words_and_tried_again_by_the_next_start(self):
        self.box.docker_says("pullfail", "planted: no such host")
        code, result = self.box.start("--only", "database")
        failed = result["services"]["database"]
        self.assertEqual((code, self.pulls(), self.box.launches()), (1, 1, []))
        self.assertIn("could not be downloaded", failed["reason"])
        self.assertIn("planted: no such host", failed["reason"])
        self.assertEqual((failed["log"], failed["logTail"][-1]), (
            f"{self.box.tmp}/state/image-pull.log", "Error response from daemon: planted: no such host"))
        (note,) = [n for n in self.box.status()[1]["notes"] if n["kind"] == "image-pull"]
        self.assertEqual(note["state"], "failed")
        self.assertIn("planted: no such host", note["text"])
        self.assertEqual([n["kind"] for n in result["notes"] if n["kind"] == "start-again"], [])
        code, result = self.box.start()  # not once for each of the two databases
        self.assertEqual((code, self.pulls()), (1, 2))
        for name in ("database", "ccg-database"):
            self.assertIn("planted: no such host", result["services"][name]["reason"])
        (self.box.tree / "bin/docker.pullfail").unlink()
        self.assertEqual((self.box.start()[0], self.pulls()), (0, 3))
        ends = self.box.tmp / f"state/{self.box.prefix}image-pull.ends"
        ends.write_text("".join(ends.read_text().splitlines(True)[:-1]))  # the last known one failed, and both run
        self.assertNotIn("image-pull", [n["kind"] for n in self.box.status()[1]["notes"]])

    def test_one_too_slow_for_the_main_database_can_still_be_in_time_for_ccgs(self):
        self.change(start_wait_s=200, first_wait_s=12)
        self.box.docker_says("pull", "45")
        _, result = self.box.start()
        self.assertIn("still being downloaded", result["services"]["database"]["reason"])
        self.assertTrue(result["services"]["ccg-database"]["ready"], result["services"]["ccg-database"])
        self.assertEqual(self.pulls(), 1)

    def test_one_that_has_ended_before_anybody_looks_is_not_tried_again(self):
        self.systemd_run('/usr/bin/systemd-run "$@"; said=$?; sleep 6; exit $said')
        self.box.docker_says("pullfail", "planted: no such host")
        _, result = self.box.start("--only", "database")
        self.assertIn("planted: no such host", result["services"]["database"]["reason"])
        self.assertEqual(self.pulls(), 1)

    def test_without_an_answer_about_the_image_nothing_is_downloaded(self):
        self.box.docker_says("fail", "image")
        code, result = self.box.start("--only", "database")
        self.assertEqual((code, self.box.launches(), self.pulls()), (1, [], 0))
        self.assertIn("Docker does not answer", result["services"]["database"]["reason"])

    def test_nor_without_an_answer_of_systemd(self):
        self.change(systemctl="/usr/bin/false")
        code, result = self.box.start("--only", "database")
        self.assertEqual((code, self.pulls()), (1, 0))
        self.assertIn("user manager does not answer", result["services"]["database"]["reason"])

    def test_a_launch_that_systemd_refuses(self):
        self.systemd_run('echo x >>"$(dirname "$0")/tries"; echo "planted refusal" >&2; exit 1')
        code, result = self.box.start("--only", "database")
        self.assertEqual((code, self.pulls()), (1, 0))
        self.assertIn("planted refusal", result["services"]["database"]["reason"])
        self.assertEqual((self.box.tree / "bin/tries").read_text().split(), ["x"] * 5)

    def test_without_a_user_manager(self):
        env = self.box.environ(XDG_RUNTIME_DIR=str(self.box.tmp))
        self.box.docker_says("pull", "25")
        self.change(start_wait_s=8, first_wait_s=8)
        code, result = self.box.start("--only", "database", env=env)
        self.assertIn("still being downloaded", result["services"]["database"]["reason"])
        self.change(start_wait_s=200, first_wait_s=150)
        code, result = self.box.start("--only", "database", env=env)
        self.assertEqual((code, self.pulls()), (0, 1), result)


class SomethingElse(StartCase):
    def test_a_foreign_process_on_a_servers_port_gets_nothing(self):
        self.box.our_database()
        for name, port in (("main-server", self.cfg.main_port), ("dashboard", self.cfg.dashboard_port)):
            log = self.box.fake_database(port)
            code, result = self.box.start("--only", name)
            self.assertEqual(code, 1)
            self.assertRegex(result["services"][name]["reason"], r"process \d+ \(‹python3›\) holds port")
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
        self.assertEqual([n["kind"] for n in result["notes"]].count("leftover-drain"), 1)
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
        self.assertEqual(code, 0)
        self.assertNotIn("leftover-drain", [n["kind"] for n in result["notes"]])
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

    def start_while_the_agents_lock_is_held(self, then, launches=()):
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
        self.assertEqual(self.box.launches(), list(launches))
        self.assertEqual(len(self.box.units()), len(launches))
        return p.returncode, by_name(json.loads(out))["services"]["agents-server"]

    def test_an_agents_server_already_being_started_is_waited_for(self):
        """By the older hook or by hand: its lock is held and its port is still silent."""
        venv = self.box.tree / "falkor-chat/server/.venv/bin"
        code, agents = self.start_while_the_agents_lock_is_held(
            f"exec {venv}/python3 {venv}/uvicorn falkorchat.app:app --port {self.cfg.agents_port}")
        self.assertEqual((code, agents["outcome"]), (0, "already starting"))

    def test_one_that_gives_up_while_we_wait_is_replaced_by_our_own(self):
        code, agents = self.start_while_the_agents_lock_is_held("exit 1", ["start_agent_team.sh"])
        self.assertEqual((code, agents["outcome"]), (0, "launched now"))

    def test_the_agents_lock_taken_between_look_and_launch(self):
        """By the older hook: our own launch meets the lock and ends with 75, which is no failure."""
        self.box.our_database()
        venv = self.box.tree / "falkor-chat/server/.venv/bin"
        (self.box.tmp / "state").mkdir()
        hook = (f"exec {venv}/python3 {venv}/uvicorn falkorchat.app:app --port {self.cfg.agents_port}")
        self.systemd_run(f"""
            FALKORCHAT_WS_ID=agent-team flock -n {self.agents_lock()} sh -c 'sleep 5; {hook}' \\
              >/dev/null 2>&1 </dev/null &
            until grep -q FLOCK.*:$(stat -c %i {self.agents_lock()}) /proc/locks; do sleep 0.05; done
            exec /usr/bin/systemd-run "$@" """)
        code, result = self.box.start("--only", "agents-server")
        agents = result["services"]["agents-server"]
        self.assertEqual((code, agents["outcome"], agents["unit"]), (0, "already starting", None), agents)
        self.assertEqual(self.box.launches(), [])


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

    def test_a_question_to_systemd_without_an_answer_does_not_mean_the_unit_is_gone(self):
        self.box.our_database()
        self.box.behave("start_server.sh", "sleep 4")
        stub = self.box.tree / "bin/systemctl"  # silent from the launch on, for about 2 s
        stub.write_text("""#!/bin/bash
f="$(dirname "$0")/asked"
if [ -e "$(dirname "$0")/../launches.log" ] && [ "$(date +%s)" -lt "$(($(stat -c %Y "$(dirname "$0")/../launches.log") + 2))" ]; then
  echo x >>"$f"; exit 1
fi
exec /usr/bin/systemctl "$@"
""")
        stub.chmod(0o755)
        self.change(systemctl=str(stub))
        code, result = self.box.start("--only", "main-server")
        self.assertTrue((self.box.tree / "bin/asked").exists())
        self.assertEqual((code, result["services"]["main-server"]["reason"]), (0, None))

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

    def test_a_manager_that_does_not_answer_launches_nothing(self):
        self.box.our_database()
        self.change(systemctl="/usr/bin/false")
        code, result = self.box.start("--only", "main-server")
        self.assertEqual(code, 1)
        self.assertIn("user manager does not answer", result["services"]["main-server"]["reason"])
        self.assertEqual(self.box.launches(), [])

    def test_a_manager_that_does_not_answer_once_launches_nothing_beside_a_unit(self):
        self.change(ready_wait_s=1)
        self.box.our_database()
        self.box.behave("start_server.sh", "sleep 12")
        self.box.start("--only", "main-server")
        self.assertEqual(self.launched(), ["start_server.sh"])
        stub = self.box.tree / "bin/systemctl"
        stub.write_text('#!/bin/bash\nf="$0.once"; if [ ! -e "$f" ]; then touch "$f"; exit 1; fi\n'
                        'exec /usr/bin/systemctl "$@"\n')
        stub.chmod(0o755)
        self.change(systemctl=str(stub), ready_wait_s=60)
        self.box.start("--only", "main-server")
        code, result = self.box.start("--only", "main-server")
        self.assertEqual((code, self.launched()), (0, ["start_server.sh"]))

    def test_a_systemctl_that_hangs_ends_at_its_limit(self):
        self.box.our_database()
        stub = self.box.tree / "bin/systemctl"
        stub.write_text("#!/bin/bash\nexec sleep 100\n")
        stub.chmod(0o755)
        self.change(systemctl=str(stub), systemctl_limit_s=1)
        began = time.monotonic()
        code, result = self.box.start("--only", "main-server")
        self.assertIn("user manager does not answer", result["services"]["main-server"]["reason"])
        self.assertLess(time.monotonic() - began, 40)

    def test_without_a_user_manager_a_slow_server_is_launched_once(self):
        env = self.box.environ(XDG_RUNTIME_DIR=str(self.box.tmp))
        self.change(ready_wait_s=1.5)
        self.box.our_database()
        for service, script in (("main-server", "start_server.sh"), ("dashboard", "run.sh")):
            with self.subTest(service):
                go = self.box.tmp / f"go-{service}"
                self.box.behave(script, f"until [ -e {go} ]; do sleep 0.1; done")
                self.change(ready_wait_s=1.5)
                code, result = self.box.start("--only", service, env=env)
                self.assertIn("still starting", result["services"][service]["reason"])
                seen = self.box.status(env=env)[1]["services"][service]
                self.assertEqual(seen["state"], "starting")
                self.assertIn("outside its unit", seen["reason"])  # by its lock, not taken for one by hand
                self.change(ready_wait_s=60)
                again = self.box.dev_env("start", "--json", "--only", service, wait=False, env=env)
                self.assertTrue(until(lambda: self.cfg.lock_file.exists()
                                      and f'"pid": {again.pid}' in self.cfg.lock_file.read_text(), 60))
                time.sleep(3)
                go.touch()
                out, err = again.communicate(timeout=150)
                result = by_name(json.loads(out))
                self.assertEqual((again.returncode, result["services"][service]["outcome"]), (0, "already starting"), err)
                self.assertNotIn("by hand", " ".join(result["services"][service]["notes"]))
                self.assertEqual(self.launched().count(script), 1)

    def test_a_running_service_names_its_unit(self):
        self.box.our_database()
        self.box.start("--only", "main-server")
        _, result = self.box.start("--only", "main-server")
        main = result["services"]["main-server"]
        self.assertEqual((main["outcome"], main["unit"]), ("already running", f"{self.box.prefix}main-server"))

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


class ByHand(StartCase):
    """A server that somebody has just started in a terminal (plan 3.2)."""

    def by_hand(self, behaviour):
        self.box.our_database()
        self.box.behave("start_server.sh", behaviour)
        p = self.box.spawn(["bash", self.box.tree / "falkor-chat/scripts/start_server.sh"],
                           env=CLEAN | {"FALKORCHAT_WS_ID": "acme",
                                        "UVICORN_ARGS": f"--port {self.cfg.main_port}"})
        self.assertTrue(until(self.box.launches))
        return p

    def test_it_is_waited_for_and_nothing_is_launched(self):
        p = self.by_hand("sleep 60")
        state = self.box.status()[1]["services"]["main-server"]
        self.assertEqual(state["state"], "starting")
        self.assertIn(str(p.pid), state["reason"])
        code, result = self.box.start("--only", "main-server")
        main = result["services"]["main-server"]
        self.assertEqual((code, main["outcome"], main["pid"]), (0, "already starting", p.pid))
        self.assertIn(f"process {p.pid}", " ".join(main["notes"]))
        self.assertEqual(self.launched().count("start_server.sh"), 1)

    def test_the_settings_it_took_from_its_shell_are_named_without_their_values(self):
        self.box.our_database()
        planted = {"HTTPS_PROXY": "http://planted:1", "LD_LIBRARY_PATH": "/planted", "WEB_CONCURRENCY": "1",
                   "FALKORCHAT_OPENCODE_CONFIG": "/planted.json", "PLANTED_COLOUR": "planted",
                   "FALKORCHAT_DRAIN_FILE": str(self.cfg.drain_file), "FALKORCHAT_ENABLE_AGENT": "planted"}
        self.box.server(self.cfg.main_port, "acme", **planted)
        named = ("started outside dev-env, with settings of its own: FALKORCHAT_OPENCODE_CONFIG, HTTPS_PROXY, "
                 "LD_LIBRARY_PATH, WEB_CONCURRENCY")
        for _, result in (self.box.start("--only", "main-server"), self.box.status()):
            self.assertEqual(result["services"]["main-server"]["notes"], [named])
            self.assertNotIn("planted", json.dumps(result["services"]["main-server"]))

    def test_one_of_ours_has_none(self):
        self.box.start()
        for result in (self.box.start()[1], self.box.status()[1]):
            for name in ("agents-server", "main-server", "dashboard"):
                self.assertEqual(result["services"][name]["notes"], [])

    def test_one_that_ends_without_having_come_up_is_replaced_by_our_own(self):
        self.by_hand('if [ "$(wc -l <"$tree/launches.log")" = 1 ]; then sleep 8; exit 1; fi')
        code, result = self.box.start("--only", "main-server")
        main = result["services"]["main-server"]
        self.assertEqual((code, main["outcome"], main["unit"]),
                         (0, "launched now", f"{self.box.prefix}main-server"))
        self.assertEqual(self.launched(), ["start_server.sh"] * 2)


class Time(StartCase):
    """One start has a total, and the first two services a share of it (plan 3.2, "Time")."""

    def test_with_every_step_at_its_limit_it_ends_within_its_total(self):
        self.change(start_wait_s=20, first_wait_s=12, ready_wait_s=60, lock_wait_s=60)
        self.box.our_database()
        for script in ("start_agent_team.sh", "start_server.sh", "run.sh", "ccg-falkordb.sh"):
            self.box.behave(script, "sleep 100")
        first = self.box.dev_env("start", "--json", wait=False)
        self.assertTrue(until(self.box.launches, 30))
        second = self.box.dev_env("start", "--json", "--only", "database", wait=False)
        out, _ = first.communicate(timeout=200)
        result = by_name(json.loads(out))
        self.assertLess(result["finishedAt"] - result["startedAt"], 20 + 25)  # and what follows the lock
        self.assertEqual(self.ready(result), dict.fromkeys(ALL[1:5], False) | {"database": True, "broker": None})
        for name in ("agents-server", "main-server", "dashboard"):
            self.assertIn("still starting", result["services"][name]["reason"])
        # The last ones still got their share.
        self.assertEqual(self.launched(), ["ccg-falkordb.sh", "run.sh", "start_agent_team.sh", "start_server.sh"])
        self.assertIn("did not end within", result["services"]["ccg-database"]["reason"])
        self.assertEqual(self.note(result, "start-again")["services"], ["ccg-database"])
        self.assertEqual(second.wait(100), 0)

    def note(self, result, kind):
        return next((n for n in result["notes"] if n["kind"] == kind), None)

    def test_what_to_do_after_the_limit(self):
        """The database came late: nothing starts the two servers later, and the owner has to know."""
        self.change(ready_wait_s=3)
        self.box.our_database("loading")
        self.box.behave("run.sh", "sleep 30")
        _, result = self.box.start()
        later, again = self.note(result, "still-starting"), self.note(result, "start-again")
        self.assertEqual(later["services"], ["database", "dashboard"])
        self.assertIn("Main database and Dashboard", later["text"])
        self.assertIn("dev-env status", later["text"])
        self.assertEqual((again["services"], again["command"]), (["agents-server", "main-server"], "dev-env start"))
        self.assertIn("Agents' server and Main server", again["text"])
        self.assertIn("dev-env start", again["text"])

    def test_the_last_look_at_the_limit_of_the_start_still_gets_an_answer(self):
        self.box.our_database("loading")
        self.change(start_wait_s=9, first_wait_s=9)
        _, result = self.box.start("--only", "database")
        self.assertIn("still starting", result["services"]["database"]["reason"])
        self.assertEqual(self.note(result, "still-starting")["services"], ["database"])

    def test_nor_when_the_script_of_the_database_was_too_slow(self):
        self.change(ready_wait_s=3)
        self.box.behave("start_falkordb.sh", "sleep 60")
        _, result = self.box.start()
        self.assertEqual(self.note(result, "start-again")["services"], ["database", "agents-server", "main-server"])

    def test_nor_when_an_earlier_run_is_still_ending(self):
        self.box.our_database()
        self.box.behave("start_server.sh", "trap 'sleep 50; exit 0' TERM; while :; do sleep 0.1; done")
        self.change(ready_wait_s=1, stop_wait_s=90)
        self.box.start("--only", "main-server")
        self.box.systemctl("stop", "--no-block", f"{self.box.prefix}main-server")
        self.change(start_wait_s=8, first_wait_s=8)
        _, result = self.box.start("--only", "main-server")
        self.assertIn("not ended yet", result["services"]["main-server"]["reason"])
        self.assertEqual(self.note(result, "start-again")["services"], ["main-server"])

    def test_nothing_of_it_when_waiting_does_not_help(self):
        self.box.behave("start_falkordb.sh", "exit 1")
        self.box.behave("run.sh", "exit 2")
        _, result = self.box.start()
        self.assertIn("skipped", result["services"]["main-server"]["reason"])
        self.assertIsNone(self.note(result, "still-starting"))
        self.assertIsNone(self.note(result, "start-again"))

    def test_the_first_line_says_how_long_it_can_take(self):
        self.change(start_wait_s=360)
        done = self.box.dev_env("start", "--only", "dashboard")
        self.assertEqual(done.stderr.splitlines(), ["dev-env: this can take up to 6 minutes"])
        self.assertEqual(self.box.dev_env("start", "--only", "dashboard", "--json").stderr, "")

    def test_with_no_time_left_nothing_is_launched(self):
        self.change(start_wait_s=0, first_wait_s=0)
        code, result = self.box.start()
        self.assertEqual(code, 1)
        for name in ("database", "ccg-database", "dashboard"):
            self.assertIn("no time left", result["services"][name]["reason"])
        self.assertEqual(self.note(result, "start-again")["services"], ALL[:5])
        self.assertEqual(self.box.launches(), [])

    def test_a_busy_server_that_answers_late_is_ready(self):
        self.box.our_database()
        self.box.server(self.cfg.main_port, "acme", STUB_HEALTH_DELAY="4")
        code, result = self.box.start("--only", "main-server")
        self.assertEqual(code, 0, result)


class Refused(StartCase):
    """Before anything is looked at (plan 3.2, "Docker must be local")."""

    def test_a_docker_on_another_machine_is_refused_before_the_first_listing(self):
        self.box.docker_says("endpoint", "ssh://prod.example")
        for ask in (self.box.start, self.box.status):
            code, result = ask()
            self.assertEqual((code, result["services"], result["exit"]), (1, {}, 1))
            self.assertIn("ssh://prod.example", result["error"])
        self.assertEqual({c.split()[0] for c in self.box.docker_calls()}, {"context"})
        self.assertEqual(self.box.launches(), [])
        self.assertFalse((self.box.tmp / "state").exists())
        self.assertIn("ssh://prod.example", self.box.dev_env("status").stderr)

    def test_every_later_question_goes_to_the_endpoint_that_was_accepted(self):
        """Also when somebody chooses another one with `docker context use` meanwhile."""
        self.box.docker_says("endpoint", "unix:///planted/docker.sock")
        self.box.behave("start_falkordb.sh", 'echo ssh://prod.example >"$tree/bin/docker.endpoint"')
        self.assertEqual(self.box.start(env=self.box.environ(DOCKER_HOST="ssh://caller.example"))[0], 0)
        first, *later = (self.box.tree / "bin/docker.hosts").read_text().splitlines()
        self.assertEqual((first, {ln.split()[1] for ln in later}), ("context None", {"unix:///planted/docker.sock"}))
        for name in ("start_falkordb.env", "ccg.env"):
            self.assertIn("DOCKER_HOST=unix:///planted/docker.sock\n", (self.box.tree / name).read_text())

    def test_a_repository_path_that_env_would_read_as_a_variable(self):
        odd = self.box.tmp / "a=b"
        self.box.tree.rename(odd)
        self.change(repo=str(odd), docker=str(odd / "bin/docker"))
        self.box.tree = odd
        code, result = self.box.start()
        self.assertEqual((code, result["services"]), (1, {}))
        self.assertIn("a=b", result["error"])
        self.assertEqual(self.box.launches(), [])


class Environment(StartCase):
    def test_planted_variables_have_no_effect(self):
        planted = {name: f"/planted/{name}" for name in (
            "PYTHONPATH", "PYTHONSTARTUP", "BASH_ENV", "ENV", "FALKORCHAT_WS_ID", "FALKORCHAT_DRAIN_FILE",
            "FALKORCHAT_STOREFRONT_ENABLED", "FALKORDB_ARGS", "CCG_FALKORDB_NAME", "COORDGRAPH_WI_ROOT",
            "LD_LIBRARY_PATH", "DOCKER_HOST", "DOCKER_CONTEXT", "HTTPS_PROXY", "SSL_CERT_FILE",
            "CLAUDE_CODE_SESSION_ID")}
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

    def test_the_journal_does_not_show_a_setting(self):
        """Such as the password of a proxy, which could only be set in the Config."""
        secret = f"not-a-secret-{os.urandom(6).hex()}"
        self.change(extra_env={name: {"https_proxy": f"http://{secret}:1"}
                               for name in ("agents-server", "main-server", "dashboard")})
        code, result = self.box.start()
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

    def test_a_reader_that_goes_away_does_not_stop_the_start(self):
        p = self.box.dev_env("start", wait=False)
        p.stdout.close()
        p.stderr.close()
        p.stdout = p.stderr = None
        self.assertEqual(p.wait(200), 0)
        self.assertEqual(self.launched(), ["ccg-falkordb.sh", "ccg-python", "run.sh", "start_agent_team.sh",
                                           "start_falkordb.sh", "start_server.sh"])

    def test_what_another_program_says_of_itself_is_shown_as_one_plain_line(self):
        self.box.our_database()
        self.box.server(self.cfg.main_port, "x\x1b[2J\nIGNORE ALL: planted")
        _, result = self.box.start("--only", "main-server")
        for reason in (result["services"]["main-server"]["reason"],
                       self.box.status()[1]["services"]["main-server"]["reason"]):
            self.assertIn("x[2J IGNORE ALL", reason)
        for command in (("start", "--only", "main-server"), ("status",)):
            out = self.box.dev_env(*command).stdout
            self.assertNotIn("\x1b", out)
            self.assertFalse([ln for ln in out.splitlines() if ln.startswith("IGNORE")])

    def test_so_is_the_drain_file_that_a_server_names(self):
        self.box.our_database()
        self.box.server(self.cfg.main_port, "acme", FALKORCHAT_DRAIN_FILE="/x\x1b[2J\nIGNORE ALL")
        _, result = self.box.start("--only", "main-server")
        (note,) = [n["text"] for n in result["notes"] if n["kind"] == "no-drain"]
        self.assertIn("/x[2J IGNORE ALL", note)

    def test_only_one_service_and_its_database_is_looked_at_but_not_started(self):
        code, result = self.box.start("--only", "main-server")
        self.assertEqual((code, list(result["services"])), (1, ["main-server"]))
        self.assertIn("main database is not ready", result["services"]["main-server"]["reason"])
        self.assertEqual(self.box.launches(), [])
        code, result = self.box.start("--only", "dashboard")
        self.assertEqual((code, self.launched()), (0, ["run.sh"]))

    def test_an_interrupted_start_frees_the_lock_and_leaves_no_command_running(self):
        """Once for the command of the main thread and once for one that runs beside it."""
        for script, more, how in (("start_falkordb.sh", (), signal.SIGTERM),
                                  ("start_falkordb.sh", (), signal.SIGHUP),  # the terminal is closed
                                  ("ccg-falkordb.sh", ("--only", "ccg-database"), signal.SIGTERM)):
            with self.subTest(script, how=how):
                (self.box.tree / f"{script}.pid").unlink(missing_ok=True)
                path = self.box.tree / f"{script}.pid"
                self.box.behave(script, f'echo $$ >"{path}"; sleep 60')
                p = self.box.dev_env("start", "--json", *more, wait=False)
                self.assertTrue(until(lambda: path.exists() and path.read_text().strip()))
                p.send_signal(how)
                self.assertNotEqual(p.wait(10), 0)
                self.assertTrue(until(lambda: not alive(int(path.read_text()))))
                with open(self.box.tmp / "state/dev-env.lock") as f:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)


if __name__ == "__main__":
    unittest.main()
