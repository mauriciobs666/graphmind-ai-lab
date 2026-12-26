"""`status` as a process, in real user units, against a stand-in repository with stub services."""

import json
import re
import time
import unittest

from tests.support import CLEAN, until
from tests.stub.test_start import ALL, StartCase

FIVE = ALL[:5]


class StatusCase(StartCase):
    def states(self, result):
        return {name: s["state"] for name, s in result["services"].items()}

    def kinds(self, result):
        return [n["kind"] for n in result["notes"]]

    def ends(self, service, *records):
        path = self.box.tmp / f"state/{self.box.prefix}{service}.ends"
        path.parent.mkdir(exist_ok=True)
        path.write_text("".join(json.dumps(
            {"at": at, "invocation": "i", "result": result, "code": code, "status": status}) + "\n"
            for at, result, code, status in records))

    def log(self, service, text):
        path = self.box.tmp / f"state/{service}.log"
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
        return str(path)


class Everything(StatusCase):
    def test_nothing_runs(self):
        code, result = self.box.status()
        self.assertEqual((code, result["exit"], result["command"], result["schema"]), (1, 1, "status", 1))
        self.assertEqual(list(result["services"]), ALL)
        self.assertEqual(self.states(result), dict.fromkeys(FIVE, "not running")
                         | {"broker": "not available yet"})
        self.assertEqual(self.ready(result), dict.fromkeys(FIVE, False) | {"broker": None})
        self.assertEqual((result["running"], result["drain"], result["error"]), (None, None, None))
        self.assertFalse((self.box.tmp / "state").exists())  # it made nothing

    def test_all_five_run_and_status_only_reads(self):
        _, started = self.box.start()
        launched = self.launched()
        state = self.box.tmp / "state"

        def everything():
            return {str(p): (p.stat().st_mtime_ns, p.stat().st_size) for p in state.iterdir()}
        before = everything()
        for name in ("docker.calls",):
            (self.box.tree / "bin" / name).write_text("")
        (self.box.tree / "db.bytes").write_bytes(b"")
        code, result = self.box.status()

        self.assertEqual(code, 0, result)
        self.assertEqual(self.states(result), dict.fromkeys(FIVE, "running") | {"broker": "not available yet"})
        self.assertEqual(self.ready(result), dict.fromkeys(FIVE, True) | {"broker": None})
        for name in FIVE:
            for key in ("title", "address", "pid", "container", "reason"):
                self.assertEqual(result["services"][name][key], started["services"][name][key], (name, key))
            self.assertNotIn("outcome", result["services"][name])
        for name in ("agents-server", "main-server", "dashboard"):
            self.assertEqual(result["services"][name]["unit"], self.box.prefix + name)
        self.assertEqual(result["services"]["ccg-database"]["graphs"], {"sandbox-system": "present"})

        self.assertEqual(everything(), before)
        calls = (self.box.tree / "bin/docker.calls").read_text().splitlines()
        self.assertTrue(calls)
        self.assertEqual({c.split()[0] for c in calls if not c.startswith("context inspect ")}, {"ps", "inspect"})
        sent = (self.box.tree / "db.bytes").read_bytes()
        self.assertEqual(set(re.findall(rb"\r\n([A-Z][A-Z.]+)\r\n", sent)), {b"PING", b"GRAPH.LIST"})
        # not `ccg.store.ready`, which makes new passwords when it is refused
        new = self.launched()[:]
        for line in launched:
            new.remove(line)
        self.assertEqual(set(new), {"ccg-python"})
        tail = self.box.launches()[len(launched):]
        self.assertFalse([ln for ln in tail if "ccg.store.ready" in ln or "refresh" in ln], tail)

    def test_a_held_lock_is_not_waited_for_and_says_what_runs(self):
        for command, text in (("stop", "a stop"), ("start", "a start"), (None, "another dev-env")):
            with self.subTest(command):
                holder = self.box.spawn(["/usr/bin/python3", "-c", f"""
import fcntl, json, os, time
os.makedirs({str(self.box.tmp / "state")!r}, exist_ok=True)
f = open({str(self.cfg.lock_file)!r}, "w")
fcntl.flock(f, fcntl.LOCK_EX)
f.write({json.dumps(command and {"command": command, "pid": 4711})!r} if {command!r} else ""); f.flush()
open({str(self.box.tmp / "held")!r}, "w").close()
time.sleep(60)
"""])
                self.assertTrue(until((self.box.tmp / "held").exists))
                began = time.monotonic()
                _, result = self.box.status()
                self.assertLess(time.monotonic() - began, 40)
                self.assertEqual(result["running"], {"command": command, "pid": 4711 if command else None})
                (note,) = [n for n in result["notes"] if n["kind"] == "running"]
                self.assertIn(f"{text} is running", note["text"])
                holder.kill()
                holder.wait()
                (self.box.tmp / "held").unlink()
        # what an ended holder left in the file is not somebody who runs
        self.cfg.lock_file.write_text('{"command": "stop", "pid": 4711}')
        self.assertIsNone(self.box.status()[1]["running"])

    def test_the_text_output(self):
        at = time.mktime((2026, 12, 24, 22, 10, 0, 0, 0, -1))
        self.box.our_database()
        self.ends("dashboard", (at, "exit-code", "exited", "3"))
        log = self.log("dashboard", "planted trouble\n")
        done = self.box.dev_env("status")
        self.assertEqual(done.returncode, 1, done.stderr)
        text = done.stdout
        self.assertRegex(text, rf"(?m)^Main database +running +127\.0\.0\.1:{self.cfg.db_port}$")
        self.assertRegex(text, r"(?m)^Main server +not running$")
        self.assertRegex(text, r"(?m)^Dashboard +not running, its last run in its unit failed at 2026-12-24 22:10:00 with exit status 3$")
        self.assertIn(f"    | planted trouble\n    log: {log}\n", text)
        self.assertRegex(text, r"(?m)^ccg's broker +not available yet$")


class Ends(StatusCase):
    def test_ccg_without_its_python_environment(self):
        """A fresh checkout: its database runs all the same."""
        self.box.start("--only", "ccg-database")
        (self.box.tree / "cpg/.venv/bin/python").unlink()
        seen = self.box.status()[1]["services"]["ccg-database"]
        self.assertEqual((seen["state"], seen["ready"]), ("running", False))
        self.assertRegex(seen["reason"], "ccg cannot be asked: No such file or directory: .*/cpg/.venv/bin/python")

    def one(self, service="dashboard"):
        code, result = self.box.status()
        self.assertEqual(code, 1)
        return result["services"][service]

    def test_after_a_clean_stop_it_is_no_failure(self):
        self.ends("dashboard", (1, "exit-code", "exited", "1"), (2.5, "success", "killed", "TERM"))
        self.log("dashboard", "bye\n")
        dash = self.one()
        self.assertEqual((dash["state"], dash["reason"], dash["logTail"]), ("not running", None, []))
        self.assertEqual(dash["lastEnd"], {"at": 2.5, "result": "success", "code": "killed", "status": "TERM"})

    def test_after_an_end_by_force(self):
        at = time.mktime((2026, 12, 24, 22, 10, 7, 0, 0, -1))
        self.ends("main-server", (at, "timeout", "killed", "KILL"))
        dash = self.one("main-server")
        self.assertEqual((dash["state"], dash["reason"]), ("ended by force", "its last run in its unit was ended by force at 2026-12-24 22:10:07"))

    def test_out_of_memory(self):
        """Its unit has a limit of its own."""
        at = time.mktime((2026, 12, 24, 22, 10, 7, 0, 0, -1))
        self.ends("dashboard", (at, "oom-kill", "killed", "TERM"))
        dash = self.one()
        self.assertEqual((dash["state"], dash["reason"], dash["lastEnd"]["result"]),
                         ("gave up", "its last run in its unit failed at 2026-12-24 22:10:07: out of memory", "oom-kill"))
        self.assertRegex(self.box.dev_env("status").stdout,
                         r"(?m)^Dashboard +not running, its last run in its unit failed at 2026-12-24 22:10:07: out of memory$")

    def test_after_its_last_attempt(self):
        """A real unit that fails five times."""
        self.box.behave("run.sh", "echo planted trouble; exit 1")
        self.change(ready_wait_s=80)
        self.assertEqual(self.box.start("--only", "dashboard")[0], 1)
        ends = self.box.tmp / f"state/{self.box.prefix}dashboard.ends"
        at = json.loads(ends.read_text().splitlines()[-1])["at"]
        dash = self.one()
        when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(at))
        self.assertEqual((dash["state"], dash["reason"], dash["unit"]),
                         ("gave up", f"its last run in its unit failed at {when} with exit status 1", None))
        self.assertEqual(dash["logTail"], ["planted trouble"] * 5)
        self.assertEqual(dash["lastEnd"]["status"], "1")

    def test_while_a_restart_is_pending(self):
        self.box.behave("run.sh", "echo planted trouble; exit 7")
        p = self.box.dev_env("start", "--json", "--only", "dashboard", wait=False)
        unit = f"{self.box.prefix}dashboard"
        self.assertTrue(until(lambda: "auto-restart" in self.box.systemctl("show", unit, "-pSubState")))
        p.kill()
        p.wait()
        # each wait lasts 5 s: the look falls into one of them, though not surely the first
        dash = until(lambda: (d := self.one())["state"] == "restarting after a failure" and d, 40)
        self.assertTrue(dash, "never seen between two attempts")
        self.assertEqual((dash["ready"], dash["unit"]), (False, unit))
        self.assertIn("exit status 7", dash["reason"])
        self.assertEqual(dash["logTail"][-1], "planted trouble")

    def test_starting_and_stopping(self):
        self.box.our_database()
        self.box.behave("start_server.sh", "trap 'sleep 25; exit 0' TERM; while :; do sleep 0.1; done")
        self.change(ready_wait_s=1, stop_wait_s=60)
        self.box.start("--only", "main-server")
        unit = f"{self.box.prefix}main-server"
        main = self.one("main-server")
        self.assertEqual((main["state"], main["ready"], main["unit"], main["pid"]), ("starting", False, unit, None))
        self.box.systemctl("stop", "--no-block", unit)
        self.assertTrue(until(lambda: "deactivating" in self.box.systemctl("show", unit, "-pActiveState")))
        self.assertEqual(self.one("main-server")["state"], "stopping")

    def test_a_unit_is_named_only_for_its_own_process(self):
        """The dashboard's unit waits for its restart, or is ending, and one started by hand is on the port."""
        p = self.box.spawn([self.box.tree / "dashboard/run.sh"], env=CLEAN | {
            "DASHBOARD_PORT": str(self.cfg.dashboard_port), "DASHBOARD_BIND": "127.0.0.1", "HOME": str(self.box.home)})
        self.box.who(self.cfg.dashboard_port)
        stub = self.box.tree / "bin/systemctl"
        for state in ("activating SubState=auto-restart", "deactivating SubState=stop-post"):
            with self.subTest(state):
                stub.write_text(f"""#!/bin/bash
case " $* " in
*" show {self.cfg.unit('dashboard')}.service "*) printf '%s\\n' LoadState=loaded ActiveState={state} \\
    MainPID=0 InvocationID=x ActiveEnterTimestamp= ;;
*) exec /usr/bin/systemctl "$@" ;;
esac
""")
                stub.chmod(0o755)
                self.change(systemctl=str(stub))
                dash = self.one()
                self.assertEqual((dash["state"], dash["pid"], dash["unit"]), ("running", p.pid, None))
                if "auto" in state:  # `start` waits for a unit that is ending
                    dash = self.box.start("--only", "dashboard")[1]["services"]["dashboard"]
                    self.assertEqual((dash["outcome"], dash["pid"], dash["unit"]), ("already running", p.pid, None))

    def test_the_agents_server_started_by_hand_and_still_silent(self):
        lock = self.cfg.agents_lock_file
        lock.parent.mkdir(parents=True)
        self.box.spawn(["flock", "-n", lock, "sleep", "60"])
        self.assertTrue(until(lambda: lock.exists() and self.one("agents-server")["state"] == "starting", 30))


class Trouble(StatusCase):
    def test_something_else_gets_nothing(self):
        log = self.box.fake_database(self.cfg.db_port)  # no container of ours
        self.box.fake_database(self.cfg.main_port)
        self.box.server(self.cfg.agents_port, "another-workspace")
        code, result = self.box.status()
        self.assertEqual(code, 1)
        self.assertEqual([self.states(result)[n] for n in ("database", "agents-server", "main-server")],
                         ["something else", "not managed", "something else"])
        self.assertIn(f"holds port {self.cfg.db_port}", result["services"]["database"]["reason"])
        self.assertIn("another-workspace", result["services"]["agents-server"]["reason"])
        self.assertFalse(log.exists())
        self.assertFalse((self.box.tree / "requests.log").exists())

    def test_docker_out_of_reach_is_not_the_same_as_absent(self):
        (self.box.tree / "bin/docker.down").touch()
        _, result = self.box.status()
        self.assertEqual([self.states(result)[n] for n in ("database", "ccg-database")], ["unknown"] * 2)
        self.assertIn("Docker does not answer", result["services"]["database"]["reason"])

    def test_systemd_out_of_reach_is_not_the_same_as_not_running(self):
        self.ends("main-server", (1, "exit-code", "exited", "1"))
        self.box.server(self.cfg.agents_port, "agent-team")
        self.change(systemctl="/usr/bin/false")
        _, result = self.box.status()
        self.assertEqual([self.states(result)[n] for n in ("agents-server", "main-server", "dashboard")],
                         ["running", "unknown", "unknown"])
        self.assertIn("systemd does not answer", result["services"]["main-server"]["reason"])
        self.assertEqual([r["state"] for r in result["rebuilds"]], ["unknown"])

    def test_running_but_not_ready(self):
        self.box.our_database("loading")
        self.box.server(self.cfg.agents_port, "agent-team", STUB_STATUS="503")
        self.change(status_wait_s=1)
        self.box.server(self.cfg.main_port, "acme", STUB_HEALTH_DELAY="30")
        code, result = self.box.status()
        s = result["services"]
        for name, reason in (("database", "LOADING"), ("agents-server", "HTTP 503"),
                             ("main-server", "busy or stuck")):
            self.assertEqual((s[name]["state"], s[name]["ready"]), ("running", False), name)
            self.assertIn(reason, s[name]["reason"])
        self.assertEqual(code, 1)

    def test_ccg_that_cannot_be_read(self):
        self.box.start("--only", "ccg-database")
        self.box.behave("ccg-graphs", 'echo "system=sandbox-system graph=unknown reason=store-auth"; exit 1')
        _, result = self.box.status()
        ccg = result["services"]["ccg-database"]
        self.assertEqual((ccg["state"], ccg["ready"], ccg["graphs"]),
                         ("running", False, {"sandbox-system": "unknown"}))
        self.assertIn("store-auth", ccg["reason"])


class Drain(StatusCase):
    def setUp(self):
        super().setUp()
        self.drain = self.box.tmp / "state/drain"
        self.box.our_database()
        for name in ("agents-server", "main-server"):
            self.assertEqual(self.box.start("--only", name)[0], 0)
        self.drain.touch()

    def test_a_leftover(self):
        code, result = self.box.status()
        self.assertEqual(code, 1)
        self.assertEqual(result["drain"], {"path": str(self.drain), "leftover": True})
        (note,) = [n for n in result["notes"] if n["kind"] == "leftover-drain"]
        self.assertIn("dev-env start", note["text"])
        for name in ("agents-server", "main-server"):
            s = result["services"][name]
            self.assertEqual((s["state"], s["ready"]), ("running", False))
            self.assertIn("leftover drain file", s["reason"])
        self.assertTrue(self.drain.exists())

    def test_the_one_of_a_running_stop_is_no_leftover(self):
        self.cfg.lock_file.write_text('{"command": "stop", "pid": 4711}')
        self.box.spawn(["flock", self.cfg.lock_file, "sleep", "60"])
        self.assertTrue(until(lambda: self.box.status()[1]["running"], 30))
        code, result = self.box.status()
        self.assertEqual(code, 1)
        self.assertEqual(result["drain"], {"path": str(self.drain), "leftover": False})
        self.assertNotIn("leftover-drain", self.kinds(result))
        reason = result["services"]["main-server"]["reason"]
        self.assertIn("a stop is running", reason)
        self.assertNotIn("leftover", reason)


if __name__ == "__main__":
    unittest.main()
