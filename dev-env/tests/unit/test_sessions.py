"""The open agent sessions, from what `claude agents --json` prints (its fields were recorded from
version 2.1.358 and agree with the documentation of agent view)."""

import json
import os
import subprocess
import unittest
from unittest import mock

from tests.support import CLEAN, StubTree

from devenv import sessions, tools

ME = os.getpid()
ONE = {"pid": 99000001, "cwd": "/home/x/prg/one", "kind": "interactive", "startedAt": 1798131127569,
       "sessionId": "aaaa-1", "name": "a private title", "status": "busy"}
# Above any real process id: the first of these runs in a session that is really open.
TWO = ONE | {"pid": 99000002, "cwd": "/home/x/prg/two", "sessionId": "bbbb-2", "status": "idle"}
NO_PROCESS = {"id": "7f3a", "cwd": "/home/x/prg/three", "kind": "background", "startedAt": 1798131127569,
              "state": "blocked"}


class Reading(unittest.TestCase):
    def read(self, printed, session_id=None):
        env = {"HOME": "/h"} | ({"CLAUDE_CODE_SESSION_ID": session_id} if session_id else {})
        return sessions.read(printed if isinstance(printed, str) else json.dumps(printed), env)

    def test_each_session_with_its_project_and_state(self):
        one, two, three = self.read([ONE, TWO, NO_PROCESS])
        self.assertEqual((one.pid, one.project, one.state), (99000001, "/home/x/prg/one", "busy"))
        self.assertEqual((two.pid, two.state), (99000002, "idle"))
        self.assertEqual((three.pid, three.project, three.state), (None, "/home/x/prg/three", "blocked"))
        self.assertAlmostEqual(one.since, 1798131127.569, 2)
        self.assertNotIn("private title", " ".join(map(str, (one, two, three))))

    def test_the_callers_own_by_its_id(self):
        self.assertEqual([s.own for s in self.read([ONE, TWO], "bbbb-2")], [False, True])
        self.assertEqual([s.own for s in self.read([ONE, TWO], "cccc")], [False, False])
        self.assertEqual([s.own for s in self.read([ONE, TWO])], [False, False])

    def test_the_callers_own_by_ancestry_only_the_nearest(self):
        parent, grand = os.getppid(), sessions.ancestors(ME)[1]
        self.assertEqual(sessions.ancestors(ME)[0], parent)
        inner, outer = ONE | {"pid": parent}, TWO | {"pid": grand}
        self.assertEqual([s.own for s in self.read([outer, inner])], [False, True])
        # the id wins: a session that only contains the caller's is another one
        self.assertEqual([s.own for s in self.read([outer, inner], "bbbb-2")], [True, False])

    def test_two_entries_without_an_id_are_nobodys(self):
        bare = {k: v for k, v in ONE.items() if k != "sessionId"}
        self.assertEqual([s.own for s in self.read([bare, bare | {"pid": 99000003}])], [False, False])

    def test_what_cannot_be_read_is_never_an_empty_list(self):
        self.assertEqual(self.read([]), [])
        for printed in ("", "no sessions", "{}", "null", '["x"]', '[{"pid": "99000001"}]', '[{"cwd": 3}]',
                        '[{"cwd": "/x", "pid": true}]'):
            with self.subTest(printed), self.assertRaises(tools.NoAnswer):
                self.read(printed)

    def test_who_started_a_process(self):
        child = subprocess.Popen(["sleep", "30"], env=CLEAN)
        self.addCleanup(child.wait)
        self.addCleanup(child.kill)
        mine = self.read([TWO, ONE | {"pid": ME}])
        self.assertEqual(sessions.owner(child.pid, mine).pid, ME)
        self.assertEqual(sessions.owner(ME, mine).pid, ME)
        self.assertIsNone(sessions.owner(child.pid, self.read([TWO, NO_PROCESS])))


class Asking(unittest.TestCase):
    def setUp(self):
        self.box = StubTree()
        self.addCleanup(self.box.close)

    def ask(self, shell, **more):
        self.box.claude(shell)
        return sessions.open_sessions(self.box.cfg, self.box.environ(**more), 10)

    def test_the_call(self):
        """Its full path, no terminal, and nothing of the caller's session in its environment."""
        found = self.ask('echo "$0 $*" >"$here/call"; env >"$here/env"; tty >>"$here/call"; pwd >>"$here/call"\n'
                         "echo '[]'", CLAUDE_CODE_SESSION_ID="planted", FOREIGN="planted")
        self.assertEqual(found, [])
        call = (self.box.tree / "bin/call").read_text().splitlines()
        self.assertEqual(call, [f"{self.box.cfg.claude} agents --json", "not a tty", "/"])
        env = (self.box.tree / "bin/env").read_text()
        self.assertNotIn("planted", env)
        self.assertIn(f"HOME={self.box.home}\n", env)

    def test_no_answer(self):
        for shell, why in (("echo planted trouble >&2; exit 1", "planted trouble"), ("echo '[]'; exit 3", "exit status 3")):
            with self.subTest(shell), self.assertRaisesRegex(tools.NoAnswer, why):
                self.ask(shell)
        self.box.change(command_limit_s=1)
        with self.assertRaisesRegex(tools.NoAnswer, "did not answer within 1 s"):
            self.ask("sleep 30")
        for path, why in ((str(self.box.tmp / "gone"), "No such file"), ("", "not known")):
            self.box.change(claude=path)
            with self.subTest(path), self.assertRaisesRegex(tools.NoAnswer, why):
                sessions.open_sessions(self.box.cfg, self.box.environ(), 10)

    def test_the_everyday_path(self):
        from devenv.config import Config
        self.assertEqual(Config.live("/repo", {"HOME": "/home/x"}).claude, "/home/x/.local/bin/claude")


class ReconnectNote(unittest.TestCase):
    """`start` names the open sessions beside the way to reconnect."""

    NOTE = {"kind": "reconnect", "command": "/mcp reconnect x", "text": "type /mcp reconnect x"}

    def note(self, found):
        with mock.patch.object(sessions, "open_sessions", **found) as asked:
            (note,) = sessions.with_sessions([self.NOTE], None, {})
        asked.assert_called_once_with(None, {}, 5)  # a start does not wait longer for a note
        return note

    def test_it_names_them(self):
        found = [sessions.Session(1, "/p/one", "busy", 0, True), sessions.Session(2, "/p/two", "idle", 0)]
        note = self.note({"return_value": found})
        self.assertEqual(note["sessions"], [{"project": "/p/one", "state": "busy", "own": True},
                                            {"project": "/p/two", "state": "idle", "own": False}])
        self.assertEqual(note["text"], "type /mcp reconnect x; open now: ‹/p/one› (‹busy›, this session), ‹/p/two› (‹idle›)")

    def test_none_and_unknown_are_told_apart(self):
        note = self.note({"return_value": []})
        self.assertEqual((note["sessions"], note["text"]), ([], self.NOTE["text"]))
        note = self.note({"side_effect": tools.NoAnswer("planted")})
        self.assertEqual((note["sessions"], note["text"]), (None, self.NOTE["text"]))

    def test_no_note_no_question(self):
        with mock.patch.object(sessions, "open_sessions", side_effect=AssertionError):
            self.assertEqual(sessions.with_sessions([], None, {}), [])


if __name__ == "__main__":
    unittest.main()
