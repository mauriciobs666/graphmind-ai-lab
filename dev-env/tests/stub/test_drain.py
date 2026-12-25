"""Waiting until both servers have nothing unfinished: stub servers, short limits."""

import json
import os
import time
import unittest

from tests.support import StubTree

from devenv import drain, identity
from devenv.config import AGENTS, MAIN

LIMIT = 6.0


class Case(unittest.TestCase):
    def setUp(self):
        self.box = StubTree(drain_wait_s=LIMIT, drain_pause_s=0.2)
        self.addCleanup(self.box.close)
        self.cfg = self.box.cfg
        self.file = drain.DrainFile(self.cfg)
        self.addCleanup(self.file.remove)

    def up(self, *names):
        self.ports = {AGENTS: self.cfg.agents_port, MAIN: self.cfg.main_port}
        found = {}
        for name in names or (AGENTS, MAIN):
            self.box.server(self.ports[name], {AGENTS: "agent-team", MAIN: "acme"}[name],
                            FALKORCHAT_DRAIN_FILE=str(self.cfg.drain_file))
            found[name] = identity.find(self.cfg, name, {}).process
        return found

    def wait(self, servers):
        self.file.create()
        began = time.monotonic()
        result = drain.wait(self.cfg, {}, servers)
        self.took = time.monotonic() - began
        return result


class Waiting(Case):
    def test_idle_servers_are_done_at_the_first_reply(self):
        result = self.wait(self.up())
        self.assertEqual({n: r.confirmed for n, r in result.items()}, {AGENTS: True, MAIN: True})
        self.assertLess(self.took, LIMIT / 2)
        for port in self.ports.values():
            self.assertEqual([w for w, _ in self.box.health_log(port)], ["asked", "answered"])

    def test_nobody_to_ask(self):
        self.assertEqual(self.wait({}), {})
        self.assertLess(self.took, 1)

    def test_both_are_read_at_the_same_time(self):
        servers = self.up()
        for port in self.ports.values():
            self.box.health(port, drained=[{"delay": 2.5}])
        self.assertTrue(all(r.confirmed for r in self.wait(servers).values()))
        asked = [self.box.health_log(port)[0][1] for port in self.ports.values()]
        self.assertLess(abs(asked[0] - asked[1]), 2)

    def test_a_silent_one_does_not_use_up_the_others_time(self):
        servers = self.up()
        self.box.health(self.ports[AGENTS], drained=[{"delay": 60}])
        result = self.wait(servers)
        self.assertTrue(result[MAIN].confirmed)
        self.assertFalse(result[AGENTS].confirmed)
        self.assertIn("no answer", result[AGENTS].seen)
        self.assertGreater(self.took, LIMIT - 0.5)
        self.assertLess(self.took, LIMIT + 5)
        # one read, open until the end, and no second one beside it
        self.assertEqual([w for w, _ in self.box.health_log(self.ports[AGENTS])], ["asked"])

    def test_one_that_falls_silent_after_a_reply(self):
        servers = self.up(AGENTS)
        self.box.change(drain_wait_s=9)
        self.cfg = self.box.cfg
        self.box.health(self.ports[AGENTS], drained=[{"counts": {"requests": 1}}, {"delay": 60}])
        self.assertRegex(self.wait(servers)[AGENTS].seen, "still unfinished: 1 request, then no answer for [6789] s")

    def test_a_late_reply_counts(self):
        servers = self.up(AGENTS)
        self.box.health(self.ports[AGENTS], drained=[{"delay": LIMIT - 2.5}])
        self.assertTrue(self.wait(servers)[AGENTS].confirmed)

    def test_never_two_reads_open_on_one_server(self):
        servers = self.up(AGENTS)
        self.box.health(self.ports[AGENTS], drained=[{"delay": 0.8, "counts": {"requests": 1}}])
        self.box.change(drain_pause_s=2, drain_wait_s=20)
        self.cfg = self.box.cfg
        self.wait(servers)
        log = [w for w, _ in self.box.health_log(self.ports[AGENTS])]
        self.assertGreater(len(log), 5)
        for asked, answered in zip(log[::2], log[1::2]):
            self.assertEqual((asked, answered), ("asked", "answered"))
        pauses = [b[1] - a[1] for a, b in zip(*[iter(self.box.health_log(self.ports[AGENTS])[1:])] * 2)]
        self.assertGreater(min(pauses), 1.9)

    def test_one_reading_above_zero_proves_nothing(self):
        servers = self.up(AGENTS)
        self.box.health(self.ports[AGENTS], drained=[{"counts": {"requests": 1}}, {}])
        self.assertTrue(self.wait(servers)[AGENTS].confirmed)

    def test_each_kind_of_work_is_waited_for(self):
        servers = self.up(AGENTS)
        self.box.change(drain_wait_s=1.5)
        self.cfg = self.box.cfg
        for kind, words in (("requests", "2 requests"), ("mcpJobs", "2 background jobs"), ("sweep", "workflow sweep")):
            with self.subTest(kind):
                self.box.health(self.ports[AGENTS], drained=[{"counts": {kind: 2}}])
                result = self.wait(servers)[AGENTS]
                self.assertFalse(result.confirmed)
                self.assertIn(words, result.seen)

    def test_what_is_never_taken_for_zero(self):
        servers = self.up(AGENTS)
        self.box.change(drain_wait_s=1.5)
        self.cfg = self.box.cfg
        zero = {"requests": 0, "mcpJobs": 0, "sweep": 0}
        for name, reply, words in (
                ("not draining", {"draining": False}, "does not refuse new work"),
                ("draining by another word", {"draining": "yes"}, "does not refuse new work"),
                ("503 without the fields", {"status": 503, "raw": '{"detail": "FalkorDB unreachable"}'}, "does not say"),
                ("not JSON", {"raw": "<html>"}, "does not say"), ("a list", {"raw": "[]"}, "does not say"),
                ("no counts", {"raw": '{"draining": true}'}, "does not say"),
                ("empty counts", {"raw": '{"draining": true, "inFlight": {}}'}, "does not say"),
                ("a count is missing", {"raw": '{"draining": true, "inFlight": {"requests": 0, "sweep": 0}}'}, "does not say"),
                ("null", {"counts": {"requests": None}}, "does not say"),
                ("false", {"counts": {"mcpJobs": False}}, "does not say"),
                ("below zero", {"counts": {"sweep": -1}}, "does not say"),
                ("a new kind of work", {"counts": {"exports": 1}}, "unfinished"),
                ("another status", {"status": 500}, "HTTP 500")):
            with self.subTest(name):
                self.box.health(self.ports[AGENTS], drained=[reply])
                result = self.wait(servers)[AGENTS]
                self.assertFalse(result.confirmed)
                self.assertIn(words, result.seen)
        self.box.health(self.ports[AGENTS], drained=[
            {"status": 503, "raw": json.dumps({"detail": "FalkorDB unreachable", "inFlight": zero, "draining": True})}])
        self.assertTrue(self.wait(servers)[AGENTS].confirmed)

    def test_a_server_that_ends_meanwhile(self):
        servers = self.up(AGENTS)
        self.box.health(self.ports[AGENTS], drained=[{"counts": {"requests": 1}}, {"exit": True}])
        result = self.wait(servers)[AGENTS]
        self.assertFalse(result.confirmed)
        self.assertIn("ended by itself", result.seen)
        self.assertLess(self.took, LIMIT - 1)

    def test_another_server_in_its_place_is_not_asked_for_it(self):
        servers = self.up(AGENTS)
        old = self.box.processes[-1]
        old.kill()
        old.wait()
        self.up(AGENTS)
        result = self.wait(servers)[AGENTS]
        self.assertFalse(result.confirmed)
        self.assertEqual(self.box.health_log(self.ports[AGENTS]), [])


class File(Case):
    def test_it_is_there_until_removed(self):
        self.file.create()
        self.assertTrue(os.path.isfile(self.cfg.drain_file))
        self.assertEqual(os.stat(self.cfg.drain_file).st_mode & 0o777, 0o600)
        self.assertIsNone(self.file.remove())
        self.assertFalse(os.path.lexists(self.cfg.drain_file))
        self.assertIsNone(self.file.remove())

    def test_a_leftover_is_taken_over(self):
        os.makedirs(self.cfg.state_dir)
        elsewhere = self.box.tmp / "elsewhere"
        for leftover in (lambda p: open(p, "w").close(), lambda p: os.symlink(elsewhere, p)):
            leftover(self.cfg.drain_file)
            self.file.create()
            self.assertTrue(os.path.isfile(self.cfg.drain_file))
            self.assertFalse(os.path.islink(self.cfg.drain_file))
            self.assertFalse(elsewhere.exists())
            self.file.remove()
            self.assertFalse(os.path.lexists(self.cfg.drain_file))

    def test_one_that_cannot_be_removed_is_told(self):
        self.file.create()
        os.chmod(self.cfg.state_dir, 0o500)
        self.addCleanup(os.chmod, self.cfg.state_dir, 0o700)
        said = self.file.remove()
        self.assertIn(str(self.cfg.drain_file), said)
        self.assertIn("dev-env start", said)


if __name__ == "__main__":
    unittest.main()
