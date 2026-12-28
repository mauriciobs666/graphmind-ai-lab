"""The end of the main database in `start`, `status` and `stop` (plan 3.2, 3.3, 3.5)."""

import json
import unittest

from tests.stub.test_shutdown import ShutdownCase
from tests.stub.test_stop import STOP

MISSING = "ended without `dev-env stop`; writes since its last save may be missing"


class LastEnd(ShutdownCase):
    def database(self):
        """One without --rm: its container stays."""
        db = self.box.our_database()
        db["HostConfig"]["AutoRemove"] = False
        self.box.set_containers([db])
        return db

    def the_one(self):
        (c,) = json.loads((self.box.tree / "bin/containers.json").read_text())
        return c

    def start(self):
        code, result = self.box.start("--only", "database")
        self.assertEqual(code, 0, result)
        return result["services"]["database"]

    def test_start_after_a_crash(self):
        old = self.box.ended_database(139, [])
        s = self.start()
        self.assertEqual((s["outcome"], s["container"] == old["Id"]), ("launched now", False))
        path = f"{self.cfg.state_dir}/db-logs/2026-12-25T100000.123456789Z-{old['Id'][:12]}-139.log"
        self.assertTrue(s["notes"][0].startswith(f"its last run {MISSING} (exit code 139, at 2026-12-25 "), s["notes"])
        self.assertTrue(s["notes"][0].endswith(f"; its log: {path}"), s["notes"])

    def test_start_when_the_log_is_lost(self):
        self.box.ended_database(139, [])
        full = self.cfg.db_log_dir.with_name("db-logs.full")
        full.parent.mkdir(parents=True, exist_ok=True)
        full.touch()
        self.assertTrue(self.start()["notes"][0].endswith("; its log could not be kept"))

    def test_start_when_nothing_is_launched(self):
        old = self.box.ended_database(139, [])
        self.box.behave("start_falkordb.sh", "exit 3")
        self.box.change(ready_wait_s=3)
        code, result = self.box.start("--only", "database")
        self.assertEqual(code, 1)
        self.assertIn(f"; its log: docker logs {old['Id'][:12]}", result["services"]["database"]["notes"][0])

    def test_start_after_a_proven_end(self):
        self.box.ended_database()
        notes = self.start()["notes"]
        self.assertRegex(notes[0], "^its last run was saved when it ended, at 2026-12-25 ")
        self.assertNotIn("missing", " ".join(notes))

    def test_status(self):
        for args, words in (((), "saved when it ended, at 2026"), ((139, []), MISSING)):
            with self.subTest(words):
                old = self.box.ended_database(*args)
                s = self.box.status()[1]["services"]["database"]
                self.assertEqual(s["state"], "not running")
                self.assertIn(words, s["reason"])
                self.assertEqual(f"docker logs {old['Id'][:12]}" in s["reason"], bool(args))
        self.box.set_containers([])
        self.assertEqual(self.box.status()[1]["services"]["database"]["reason"], "how it last ended is not known")

    def test_stop_with_the_database_down(self):
        """Exit 0 needs the proof."""
        for args, code_wanted, words in (
                ((), 0, "was not running; saved when it ended, at 2026"),
                ((139, []), 1, f"was not running; {MISSING} (exit code 139"),
                ((0, []), 1, f"was not running; {MISSING} (exit code 0")):
            with self.subTest(words):
                old = self.box.ended_database(*args)
                code, text = self.stop("--yes")
                self.assertIn(words, self.line(text, "Main database"))
                self.assertEqual(code, code_wanted, text)
                self.assertEqual(f"docker logs {old['Id'][:12]}" in text, code_wanted == 1)
        self.box.set_containers([])
        code, text = self.stop("--yes")
        self.assertIn("not running; how it last ended is not known", self.line(text, "Main database"))
        self.assertEqual(code, 1, text)

    def test_a_stop_and_the_next_one(self):
        """Its container stays, and proves the end a second time."""
        self.database()
        code, text = self.stop("--yes")
        self.assertEqual((code, self.the_one()["State"]["Status"]), (0, "exited"), text)
        self.assertIn("stopped; every write that it had confirmed is saved", self.line(text, "Main database"))
        code, text = self.stop("--yes")
        self.assertEqual(code, 0, text)
        self.assertIn("was not running; saved when it ended", self.line(text, "Main database"))
        self.assertNotIn("missing", " ".join(self.start()["notes"]))

    def test_another_run_of_the_same_container(self):
        """After the first list, or after the second one: it is saved and stopped, and there is no exit 0."""
        for late in (False, True):
            with self.subTest(late=late):
                db = self.database()
                self.list_sessions({})
                again = db | {"State": db["State"] | {"StartedAt": "2026-12-25T23:00:00Z"}}
                self.drain.unlink(missing_ok=True)
                if late:
                    self.box.broker_by_hand()
                    self.box.broker_says(stop=[{"sleep": 6, "after": True}])
                t = self.box.terminal(STOP, env=self.env())
                t.until("[y/N]")
                if not late:
                    self.box.set_containers([again])
                t.type("y\n")
                if late:
                    t.until("Stopping the dashboard")
                    self.box.set_containers([again])
                else:
                    t.until("Stop now and cut that off?")
                    t.type("y\n")
                code, text = t.ended()
                self.assertIn("stopped; every write", self.line(text, "Main database"))
                self.assertIn(f"The main database of the first list {MISSING}", text)
                self.assertEqual(code, 1, text)

    def test_a_restart_policy(self):
        db = self.database()
        db["HostConfig"]["RestartPolicy"]["Name"] = "always"
        self.box.set_containers([db])
        self.assertIn("restart policy ‹always›", " ".join(self.box.status()[1]["services"]["database"]["notes"]))
        self.box.docker_says("fail", "update")
        code, text = self.stop("--yes")
        self.assertEqual(code, 1, text)
        self.assertRegex(self.line(text, "Main database"), "saved at .* and left running, because its restart policy "
                                                           "‹always› could not be taken off")
        self.database_stays(text)
        self.box.docker_says("fail")
        self.assertIn("restart policy ‹always› was taken off", " ".join(self.start()["notes"]))
        self.assertEqual(self.the_one()["HostConfig"]["RestartPolicy"]["Name"], "no")
        db["HostConfig"]["RestartPolicy"]["Name"] = "always"
        self.box.set_containers([db])
        code, text = self.stop("--yes")
        self.assertEqual((code, self.the_one()["HostConfig"]["RestartPolicy"]["Name"]), (0, "no"), text)

    def test_started_again_between_the_save_and_the_shutdown(self):
        """The run that would be ended is not the one that was saved."""
        self.database()
        docker = self.box.tree / "bin/docker"
        self.stub("docker", "false", docker, first=f"""
if [ "$1" = wait ]; then /usr/bin/sed -i 's/"StartedAt": "[^"]*"/"StartedAt": "2026-12-25T23:00:00Z"/' \
  "{self.box.tree}/bin/containers.json"; fi""")
        code, text = self.stop("--yes")
        self.assertEqual(code, 1, text)
        self.assertIn("left running, because it was started again since", self.line(text, "Main database"))
        self.database_stays(text)

    def test_ended_between_the_save_and_the_shutdown(self):
        """The waiter would print the exit code of an end that saved nothing."""
        self.database()
        docker = self.box.tree / "bin/docker"
        self.stub("docker", "false", docker, first=f"""
if [ "$1" = wait ]; then /usr/bin/sed -i 's/"Status": "running"/"Status": "exited"/' "{self.box.tree}/bin/containers.json"
  {{ echo 0; exit; }}; fi""")
        code, text = self.stop("--yes")
        self.assertEqual(code, 1, text)
        self.assertRegex(self.line(text, "Main database"), "it ended by itself, so its last save is not confirmed.*; its "
                                                           "log: docker logs ")
        self.assertNotIn("every write", text)

    def test_the_settings_of_a_running_one(self):
        """`status` names one from before: without the save rule, and with --rm."""
        db = self.box.our_database()
        notes = " ".join(self.box.status()[1]["services"]["database"]["notes"])
        self.assertIn("does not save by itself every 5 minutes, and its log goes with it when it ends (--rm)", notes)
        db["HostConfig"]["AutoRemove"], db["Config"]["Env"] = False, ["REDIS_ARGS=--save 300 1 60 10000"]
        self.box.set_containers([db])
        self.assertEqual(self.box.status()[1]["services"]["database"]["notes"], [])

    def test_it_refuses_writes(self):
        """At once: waiting does not make its saves work."""
        self.box.our_database("misconf")
        code, result = self.box.start("--only", "database")
        self.assertEqual(code, 1)
        self.assertEqual(result["services"]["database"]["reason"], "refuses writes: its last save failed")


if __name__ == "__main__":
    unittest.main()
