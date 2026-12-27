"""What `status` says about the download of the databases' image (plan 3.2)."""

import json
import unittest
from pathlib import Path

from tests.support import StubTree

from devenv import image, launch


class Note(unittest.TestCase):
    def setUp(self):
        self.box = StubTree()
        self.addCleanup(self.box.close)
        cfg = self.box.cfg
        Path(cfg.state_dir).mkdir()
        self.ends = cfg.ends_file(cfg.unit(launch.IMAGE_PULL))

    def note(self, needed=True):
        return image.note(self.box.cfg, self.box.environ(), needed)

    def ended(self, result, code, status):
        with open(self.ends, "a") as f:
            f.write(json.dumps({"at": 1, "invocation": "i", "result": result, "code": code, "status": status}) + "\n")

    def test_only_a_failed_one_that_matters_is_told(self):
        self.assertEqual(self.note(), [])
        self.ended("exit-code", "exited", "1")
        (note,) = self.note()
        self.assertEqual(note["state"], "failed")
        self.assertIn("exit status 1", note["text"])  # there is no log to quote
        self.assertEqual(self.note(needed=False), [])
        self.ended("success", "exited", "0")
        self.assertEqual(self.note(), [])

    def test_a_limit_that_has_passed_is_not_told_as_a_docker_or_systemd_that_does_not_answer(self):
        def fetch():
            image.fetch(self.box.cfg, self.box.environ(), "some/image:v1", lambda: 0)
        self.box.docker_says("images", "some/image:v1")
        fetch()
        self.box.docker_says("images")
        with self.assertRaisesRegex(image.Missing, "no time left to download it"):
            fetch()


if __name__ == "__main__":
    unittest.main()
