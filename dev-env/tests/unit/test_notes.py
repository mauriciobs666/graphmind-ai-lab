"""The notes after `start`: where the model server's address comes from, and memory."""

import json
import os
import subprocess
import unittest
from pathlib import Path

from tests.support import HERE, StubTree

from devenv import identity, notes, services

REPO = Path(os.environ.get("DEVENV_TEST_REPO") or HERE.parents[1])
SECRET = "planted-secret-value"


class ModelServer(unittest.TestCase):
    def setUp(self):
        self.box = StubTree()
        self.addCleanup(self.box.close)
        self.opencode = self.box.home / ".config/opencode"
        (self.opencode / "opencode.local.json").unlink()
        self.overlay = self.box.home / ".config/graphmind-ai-lab/models.json"

    def write(self, path, doc):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(doc if isinstance(doc, str) else json.dumps(doc))

    def providers(self, name="opencode.json", **urls):
        self.write(self.opencode / name, {"provider": {
            k: {"options": {"baseURL": u, "apiKey": SECRET, "headers": {"x": SECRET}}} for k, u in urls.items()}})

    def shared(self, embedding="lmstudio/embed", **more):
        self.write(self.box.tree / "falkor-chat/config/models.json", {"defaults": {
            "embedding": embedding, "agent": "other/chat"}} | more)

    def address(self):
        return notes.model_address(self.box.cfg, self.box.environ())

    def test_the_provider_of_the_embedding_model(self):
        self.shared()
        self.providers(lmstudio="http://127.0.0.1:4711/v1", other="http://127.0.0.1:4712")
        self.assertEqual(self.address(), ("127.0.0.1", 4711))

    def test_the_local_file_wins_over_the_shared_one(self):
        self.shared()
        self.providers(lmstudio="http://127.0.0.1:4711")
        self.providers("opencode.local.json", lmstudio="http://127.0.0.1:4713")
        self.assertEqual(self.address(), ("127.0.0.1", 4713))

    def test_the_machines_overlay_wins_and_its_provider_address_too(self):
        self.shared()
        self.providers(lmstudio="http://127.0.0.1:4711", second="http://127.0.0.1:4714")
        self.write(self.overlay, {"defaults": {"embedding": "second/e"}})
        self.assertEqual(self.address(), ("127.0.0.1", 4714))
        self.write(self.overlay, {"defaults": {"embedding": "second/e"},
                                  "providers": {"second": {"baseURL": "http://localhost:4715/x"}}})
        self.assertEqual(self.address(), ("localhost", 4715))

    def test_a_role_names_its_first_model(self):
        self.shared("small", roles={"small": {"models": ["second/e", "lmstudio/e"]}})
        self.providers(lmstudio="http://127.0.0.1:4711", second="http://127.0.0.1:4716")
        self.assertEqual(self.address(), ("127.0.0.1", 4716))

    def test_addresses_that_are_not_asked(self):
        """Another machine's may be a paid service; an indirect one could name a file with a key."""
        self.shared()
        for url in ("https://api.example.com/v1", "http://8.8.8.8:80", "http://u" + ":" + SECRET + "@" + "example.com/",
                    "{env:PLANTED}", "{file:/planted}", "http://127.0.0.1:notaport", "ftp://127.0.0.1", 7):
            with self.subTest(url):
                self.providers(lmstudio=url)
                self.assertIsNone(self.address())
                note = notes.model_server(self.box.cfg, self.box.environ())
                self.assertIsNone(note["answers"])
                self.assertNotIn(SECRET, json.dumps(note))
                self.assertNotIn("example", json.dumps(note))

    def test_unusable_files_are_no_address_and_show_nothing_of_themselves(self):
        self.shared()
        for text in ("", "[1]", f'{{"provider": {{"lmstudio": "{SECRET}"}}}}', f"{SECRET} not json"):
            with self.subTest(text):
                self.write(self.opencode / "opencode.json", text)
                note = notes.model_server(self.box.cfg, self.box.environ())
                self.assertEqual((note["address"], note["answers"]), (None, None))
                self.assertNotIn(SECRET, json.dumps(note))
        (self.opencode / "opencode.json").unlink()
        self.assertIsNone(self.address())

    def test_what_is_said(self):
        self.shared()
        self.providers(lmstudio=f"http://127.0.0.1:{self.box.dead_port}")
        note = notes.model_server(self.box.cfg, self.box.environ())
        self.assertEqual((note["kind"], note["address"], note["answers"]),
                         ("model-server", f"127.0.0.1:{self.box.dead_port}", False))
        self.assertIn("knowledge-base search will not work", note["text"])
        self.box.server(self.box.cfg.dashboard_port)  # anything that speaks HTTP
        self.providers(lmstudio=f"http://127.0.0.1:{self.box.cfg.dashboard_port}")
        note = notes.model_server(self.box.cfg, self.box.environ())
        self.assertIs(note["answers"], True)
        self.assertNotIn("not work", note["text"])

    def test_the_same_files_as_the_start_scripts(self):
        """Against the real resolvers, in each of their cases."""
        script = ('set -eu; . "$1/opencode_config.sh"; . "$1/model_overlay.sh"; resolve_opencode_config; '
                  'resolve_model_overlay; echo "$FALKORCHAT_OPENCODE_CONFIG"; echo "${FALKORCHAT_MODEL_CONFIG:-}"')

        def compare():
            env = self.box.environ()
            out = subprocess.run(["bash", "-c", script, "-", str(REPO / "falkor-chat/scripts/shlib")], env=env,
                                 capture_output=True, text=True, check=True).stdout.splitlines()
            opencode, overlay = notes.model_files(self.box.cfg, env)
            self.assertEqual([str(opencode), str(overlay)],
                             [out[0], out[1] or str(self.box.tree / "falkor-chat/config/models.json")])
        compare()
        self.providers(lmstudio="http://127.0.0.1:1")
        compare()
        self.providers("opencode.local.json", lmstudio="http://127.0.0.1:1")
        compare()
        self.write(self.overlay, {})
        self.assertEqual(notes.model_files(self.box.cfg, self.box.environ())[1], self.overlay)
        self.write(self.overlay, {"defaults": {}})
        compare()


class Memory(unittest.TestCase):
    def test_what_is_available_and_not_what_is_free(self):
        box = StubTree()
        self.addCleanup(box.close)
        path = box.tmp / "meminfo"
        path.write_text("MemTotal:  7505072 kB\nMemFree:  100 kB\nMemAvailable:  2097152 kB\n")
        box.change(meminfo=str(path))
        note = notes.memory(box.cfg)
        self.assertEqual((note["kind"], note["availableMb"]), ("memory", 2048))
        self.assertIn("2.0 GB", note["text"])
        box.change(meminfo="/nowhere")
        self.assertIsNone(notes.memory(box.cfg))


class CannotDrain(unittest.TestCase):
    def setUp(self):
        self.box = StubTree()
        self.addCleanup(self.box.close)
        self.drain = str(self.box.cfg.drain_file)

    def why(self, *argv, body=b'{"inFlight": {"requests": 0}, "draining": false}', **env):
        env = {"FALKORCHAT_DRAIN_FILE": self.drain} | env
        p = identity.Process(1, 1, ("python3", "uvicorn", "falkorchat.app:app", *argv),
                             {k: v for k, v in env.items() if v}, "/")
        return services.cannot_drain(self.box.cfg, p, body)

    def test_one_that_can(self):
        self.assertIsNone(self.why())
        self.assertIsNone(self.why("--workers", "1", WEB_CONCURRENCY="4"))
        self.assertIsNone(self.why("--workers=1"))
        for body in (None, b"not json", b"[]"):  # no answer, or an odd one: nothing is known against it
            self.assertIsNone(self.why(body=body))

    def test_the_same_file_through_a_link(self):
        Path(self.box.cfg.state_dir).mkdir()
        link = self.box.tmp / "link"
        link.symlink_to(self.box.cfg.state_dir)
        self.assertIsNone(self.why(FALKORCHAT_DRAIN_FILE=f"{link}/drain"))

    def test_the_ones_that_cannot(self):
        for text, why in (
                ("no drain file", self.why(FALKORCHAT_DRAIN_FILE="")),
                ("/other/drain", self.why(FALKORCHAT_DRAIN_FILE="/other/drain")),
                ("2 workers", self.why("--workers", "2")), ("3 workers", self.why("--workers=3")),
                ("2 workers", self.why(WEB_CONCURRENCY="2")),
                ("before", self.why(body=b'{"status": "ok"}')),
                ("before", self.why(body=b'{"draining": false}'))):
            with self.subTest(text):
                self.assertIn(text, why or "None")


if __name__ == "__main__":
    unittest.main()
