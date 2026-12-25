"""The settings that a server started by hand took from its caller (plan 3.3)."""

import os
import re
import unittest
from pathlib import Path

from tests.support import HERE, StubTree

from devenv import identity, launch, outside
from devenv.config import AGENTS, DASHBOARD, MAIN

REPO = Path(os.environ.get("DEVENV_TEST_REPO") or HERE.parents[1])


class Settings(unittest.TestCase):
    def setUp(self):
        self.box = StubTree()
        self.addCleanup(self.box.close)

    def named(self, service=MAIN, **env):
        p = identity.Process(1, os.getuid(), ("python3",), env, "/")
        return outside.settings(self.box.cfg, service, self.box.environ(), p)

    def test_names_that_change_what_a_server_does(self):
        for name in ("https_proxy", "HTTP_PROXY", "NO_PROXY", "ALL_PROXY", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE",
                     "CURL_CA_BUNDLE", "LD_PRELOAD", "PYTHONPATH", "BASH_ENV", "DOCKER_HOST", "FALKORCHAT_SOMETHING",
                     "FALKORDB_SOMETHING", "OPENAI_API_KEY", "ANTHROPIC_BASE_URL", "UVICORN_ARGS", "WEB_CONCURRENCY"):
            with self.subTest(name):
                self.assertEqual(self.named(**{name: "x"}), [name])
        self.assertEqual(self.named(DASHBOARD, DASHBOARD_CYCLE_S="1", COORDGRAPH_X="1"), ["COORDGRAPH_X", "DASHBOARD_CYCLE_S"])

    def test_the_rest_of_a_shell_is_not_named(self):
        self.assertEqual(self.named(TERM="x", DISPLAY=":0", HOME="/x", PATH="/x", EDITOR="vi", ENVIRONMENT="x"), [])

    def test_what_a_launch_of_ours_would_have_too(self):
        for service in (AGENTS, MAIN, DASHBOARD):
            env = dict(launch.server(self.box.cfg, service, self.box.environ()).env)
            self.assertEqual(self.named(service, **env), [])

    def test_what_the_start_scripts_set_by_themselves(self):
        """Read from the scripts: a new `export` of theirs must not be laid at the caller's door."""
        exported = set()
        for path in (REPO / "falkor-chat/scripts/start_server.sh", REPO / "falkor-chat/scripts/start_agent_team.sh",
                     *(REPO / "falkor-chat/scripts/shlib").glob("*.sh")):
            for line in re.findall(r"(?m)^\s*export ([A-Z][^#\n]*)", path.read_text()):
                exported |= {w.split("=")[0] for w in line.split() if re.match(r"[A-Z_]+(=|$)", w)}
        self.assertGreater(len(exported), 10)
        self.assertEqual(exported - outside.SET_BY_SCRIPTS - outside.MODEL_FILES, set())
        self.assertEqual(self.named(**dict.fromkeys(outside.SET_BY_SCRIPTS, "x")), [])

    def test_the_two_model_files_are_named_only_when_they_are_not_the_usual_ones(self):
        """The scripts export them always, so their presence alone says nothing."""
        usual = {"FALKORCHAT_OPENCODE_CONFIG": str(self.box.home / ".config/opencode/opencode.local.json"),
                 "FALKORCHAT_MODEL_CONFIG": str(self.box.tree / "falkor-chat/config/models.json")}
        self.assertEqual(self.named(**usual), [])
        for name in usual:
            self.assertEqual(self.named(**usual | {name: "/other.json"}), [name])


if __name__ == "__main__":
    unittest.main()
