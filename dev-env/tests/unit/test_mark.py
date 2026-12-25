"""When `start` believes a database that was told to shut down: what stub databases cannot time."""

import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from tests.support import SCRATCH

from devenv import identity, mark
from devenv.config import Config


class Settle(unittest.TestCase):
    def settle(self, answers, ids=("one",)):
        """`ids`: of the container at each look; the last one stays. (the reason, PINGs that were asked)."""
        with tempfile.TemporaryDirectory(dir=SCRATCH) as d:
            cfg = Config.live("/repo", {"HOME": d})
            ids, asked = list(ids), []

            def find(name):
                id_ = ids.pop(0) if len(ids) > 1 else ids[0]
                return SimpleNamespace(kind=identity.OURS, container=SimpleNamespace(id=id_), what="")

            def ping(port, *words, timeout_s):
                asked.append(words)
                return answers[len(asked) - 1]
            mark.write(cfg, "one")
            with mock.patch.object(mark.probe, "redis", ping), mock.patch.object(mark.time, "sleep"):
                trouble = mark.settle(cfg, find, 60)
            self.assertIsNone(mark.read(cfg))
            return trouble, len(asked)

    def test_three_answers_in_a_row(self):
        self.assertEqual(self.settle(["+PONG"] * 3), (None, 3))
        self.assertEqual(self.settle(["+PONG", "+PONG", "", "+PONG", "+PONG", "+PONG"]), (None, 6))
        self.assertEqual(self.settle(["-LOADING", "+PONG", "+PONG", "+PONG"]), (None, 4))

    def test_another_container_after_the_answers(self):
        """Looked at again also after the last answer."""
        self.assertEqual(self.settle(["+PONG"] * 3, ("one", "one", "one", "two")), (None, 3))
        self.assertEqual(self.settle(["+PONG"], ("one", "two")), (None, 1))


if __name__ == "__main__":
    unittest.main()
