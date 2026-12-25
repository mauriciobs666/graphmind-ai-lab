"""`--rebuild-ccg` and the notes after `start`, as a process. The refresh is a stub."""

import json
import time
import unittest

from tests.support import until
from tests.stub.test_start import StartCase


class RebuildCase(StartCase):
    system = "sandbox-system"

    def setUp(self):
        super().setUp()
        self.unit = f"{self.box.prefix}ccg-rebuild-{self.system}"

    def refreshes(self):
        return [ln for ln in self.box.launches() if " refresh" in ln]

    def rebuild(self, *args):
        code, result = self.box.start("--only", "ccg-database", "--rebuild-ccg", *args)
        return code, result, result["rebuild"]

    def shown(self):
        _, result = self.box.status()
        (one,) = [r for r in result["rebuilds"] if r["system"] == self.system]
        return one

    def ended(self):
        self.assertTrue(until(lambda: self.shown()["state"] != "running", 60))
        return self.shown()

    def note(self, result, kind):
        found = [n for n in result["notes"] if n["kind"] == kind]
        self.assertEqual(len(found), 1, result["notes"])
        return found[0]

    def two_systems(self):
        self.box.behave("ccg-projects", 'printf "system=second\\tmanifest=/m2\\troot=/r2\\n"')


class Asked(RebuildCase):
    def test_a_normal_start_reports_an_empty_graph_and_rebuilds_nothing(self):
        code, result = self.box.start()
        self.assertEqual(code, 0, result)
        note = self.note(result, "ccg-graph")
        self.assertEqual((note["system"], note["graph"], note["minutes"]), (self.system, "empty", 36))
        self.assertIn(f"dev-env start --rebuild-ccg {self.system}", note["text"])
        self.assertIn("36 minutes", note["text"])
        self.assertIsNone(result["rebuild"])
        self.assertEqual(self.refreshes(), [])
        self.assertEqual(self.shown()["state"], "never")
        self.assertEqual(self.refreshes(), [])

    def test_in_its_own_unit_and_start_does_not_wait_for_it(self):
        self.box.behave("refresh", "echo planted line; sleep 30")
        began = time.monotonic()
        code, result, rebuild = self.rebuild()
        self.assertLess(time.monotonic() - began, 29)
        self.assertEqual(code, 0, result)
        log = f"{self.box.tmp}/state/ccg-rebuild-{self.system}.log"
        self.assertEqual(rebuild, {"system": self.system, "outcome": "launched now", "reason": None,
                                   "unit": self.unit, "log": log, "minutes": 36})
        self.assertTrue(until((self.box.tree / "refresh.cwd").exists))
        (line,) = self.refreshes()
        tree = self.box.tree
        self.assertEqual(line, f"ccg-python -I -m clients.cli.main --system {self.system} --manifest "
                               f"{tree}/system.yaml --repo-root {tree} refresh")
        self.assertIn(f"/{self.unit}.service", (tree / "refresh.cgroup").read_text())
        self.assertEqual((tree / "refresh.cwd").read_text().strip(), f"{tree}/cpg")
        env = dict(ln.split("=", 1) for ln in (tree / "refresh.env").read_text().splitlines() if "=" in ln)
        self.assertEqual(
            [env[k] for k in ("CCG_FALKORDB_NAME", "CCG_FALKORDB_PORT", "CCG_CREDENTIALS_DIR", "CCG_WORK_ROOT")],
            [self.box.prefix + "ccg", str(self.cfg.ccg_port), f"{self.box.tmp}/ccg/keys", f"{self.box.tmp}/work"])

        shown = self.shown()
        self.assertEqual((shown["state"], shown["unit"]), ("running", self.unit))
        self.assertAlmostEqual(shown["at"], time.time(), delta=60)
        # a second request launches nothing beside it
        code, _, again = self.rebuild(self.system)
        self.assertEqual((code, again["outcome"], again["unit"]), (0, "already running", self.unit))
        self.assertEqual(len(self.refreshes()), 1)

    def test_finished_and_the_next_note_gives_the_measured_time(self):
        self.box.behave("refresh", "sleep 2")
        self.rebuild()
        shown = self.ended()
        self.assertEqual((shown["state"], shown["unit"], shown["reason"]), ("finished", None, None))
        self.assertGreaterEqual(shown["seconds"], 2)
        self.assertLess(shown["seconds"], 60)
        # as if it had taken 50 minutes
        path = self.box.tmp / f"state/{self.unit}.ends"
        end = json.loads(path.read_text())
        path.write_text(json.dumps(end | {"launched": end["at"] - 3000}) + "\n")
        _, result = self.box.start("--only", "ccg-database")
        self.assertEqual(self.note(result, "ccg-graph")["minutes"], 50)

    def test_failed(self):
        self.box.behave("refresh", "echo planted trouble; exit 2")
        self.assertEqual(self.rebuild()[0], 0)
        shown = self.ended()
        self.assertEqual((shown["state"], shown["logTail"]), ("failed", ["planted trouble"]))
        self.assertIn("exit status 2", shown["reason"])
        text = self.box.dev_env("status").stdout
        self.assertRegex(text, rf"(?m)^ccg rebuild +{self.system}: failed at .* with exit status 2$")
        self.assertIn("    | planted trouble\n", text)
        self.assertEqual(self.rebuild()[2]["outcome"], "launched now")  # it may be tried again

    def test_stopped(self):
        self.box.behave("refresh", "sleep 60")
        self.rebuild()
        self.assertTrue(until((self.box.tree / "refresh.cwd").exists))
        self.box.systemctl("stop", self.unit)
        shown = self.shown()
        self.assertEqual((shown["state"], shown["seconds"]), ("stopped", None))

    def test_exit_75_is_another_one_that_was_running(self):
        self.box.behave("refresh", "exit 75")
        self.rebuild()
        shown = self.ended()
        self.assertEqual(shown["state"], "not run")
        self.assertIn("another rebuild", shown["reason"])

    def test_one_that_somebody_else_runs(self):
        lock = self.box.tmp / f"work/refresh-{self.system}.lock"
        lock.parent.mkdir()
        self.box.spawn(["flock", lock, "sleep", "90"])
        self.assertTrue(until(lambda: self.shown()["state"] == "running", 30))
        shown = self.shown()
        self.assertEqual(shown["unit"], None)
        self.assertIn("outside dev-env", shown["reason"])
        code, _, rebuild = self.rebuild()
        self.assertEqual((code, rebuild["outcome"], rebuild["unit"]), (0, "already running", None))
        self.assertEqual(self.refreshes(), [])


class Which(RebuildCase):
    def test_with_two_systems_a_name_is_needed(self):
        self.two_systems()
        done = self.box.dev_env("start", "--rebuild-ccg", "--only", "ccg-database")
        self.assertEqual((done.returncode, done.stdout), (64, ""))
        self.assertIn("second", done.stderr)
        self.assertIn(self.system, done.stderr)
        self.assertNotIn("ccg-falkordb.sh up", self.box.launches())
        self.assertEqual(self.rebuild("second")[2]["system"], "second")
        self.assertTrue(until(self.refreshes))
        self.assertIn("--system second --manifest /m2 --repo-root /r2 refresh", self.refreshes()[0])
        self.assertEqual([r["system"] for r in self.box.status()[1]["rebuilds"]], ["second", self.system])

    def test_wrong_use(self):
        for args in (["--rebuild-ccg", "nobody"], ["--rebuild-ccg", "--only", "dashboard"],
                     ["--rebuild-ccg", "-x"]):
            with self.subTest(args):
                done = self.box.dev_env("start", *args)
                self.assertEqual(done.returncode, 64, done.stdout)
        self.assertFalse((self.box.tmp / "state").exists())

    def test_not_ready_not_rebuilt(self):
        self.box.behave("ccg-ready", 'echo "system=sandbox-system graph=unknown reason=store-auth"; exit 1')
        code, result, rebuild = self.rebuild()
        self.assertEqual((code, rebuild["outcome"]), (1, None))
        self.assertIn("ccg's database is not ready", rebuild["reason"])
        self.assertEqual(self.refreshes(), [])

    def test_a_lookup_that_fails_holds_nothing_else_back(self):
        self.box.behave("ccg-projects", "echo planted lookup trouble >&2; exit 1")
        code, result, rebuild = self.rebuild()
        self.assertEqual((code, rebuild["outcome"]), (1, None))
        self.assertIn("planted lookup trouble", rebuild["reason"])
        self.assertTrue(result["services"]["ccg-database"]["ready"])
        _, result = self.box.status()
        self.assertEqual(result["rebuilds"], [])
        self.assertIn("planted lookup trouble", self.note(result, "ccg-systems")["text"])


class Notes(RebuildCase):
    def memory(self, kb):
        (self.box.tmp / "meminfo").write_text(f"MemAvailable: {kb} kB\n")
        self.change(meminfo=str(self.box.tmp / "meminfo"))

    def test_little_memory_is_a_warning_and_no_refusal(self):
        self.memory(3400 * 1024)
        code, result, rebuild = self.rebuild()
        self.assertEqual((code, rebuild["outcome"]), (0, "launched now"))
        self.assertIn("3.3 GB", self.note(result, "rebuild-memory")["text"])
        self.assertEqual(self.ended()["state"], "finished")
        self.memory(3700 * 1024)
        self.assertNotIn("rebuild-memory", [n["kind"] for n in self.rebuild()[1]["notes"]])

    def test_after_a_start(self):
        self.memory(5 * 1024 * 1024)
        _, result = self.box.start()
        self.assertEqual(self.note(result, "memory")["availableMb"], 5120)
        self.assertIn("/mcp reconnect falkor-chat-agent-team", self.note(result, "reconnect")["text"])
        self.assertIs(self.note(result, "model-server")["answers"], False)
        self.assertNotIn("no-drain", [n["kind"] for n in result["notes"]])
        # it does not depend on who launched the server
        _, again = self.box.start()
        self.assertEqual(again["services"]["agents-server"]["outcome"], "already running")
        self.note(again, "reconnect")
        # nor is it said when there is no server to connect to
        _, result = self.box.start("--only", "dashboard")
        self.assertNotIn("reconnect", [n["kind"] for n in result["notes"]])

    def test_a_server_that_cannot_drain(self):
        self.box.our_database()
        self.box.server(self.cfg.main_port, "acme")  # by hand, without a drain file
        code, result = self.box.start("--only", "main-server")
        self.assertEqual(code, 0, result)
        note = self.note(result, "no-drain")
        self.assertEqual(note["service"], "main-server")
        self.assertIn("no drain file", note["text"])
        self.assertEqual(self.note(self.box.status()[1], "no-drain")["service"], "main-server")

    def test_as_text(self):
        done = self.box.dev_env("start", "--rebuild-ccg")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertRegex(done.stdout, rf"(?m)^ccg rebuild +{self.system}: launched now, about 36 minutes; log: ")
        self.assertRegex(done.stdout, r"(?m)^note: .*knowledge-base search will not work")
        self.assertRegex(done.stdout, r"(?m)^note: .* GB of memory available")


if __name__ == "__main__":
    unittest.main()
