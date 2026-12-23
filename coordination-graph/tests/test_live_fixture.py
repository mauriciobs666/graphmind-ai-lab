"""The scratch falkor-chat of the live tests can reach the fake provider only (offline check of its set-up)."""
from __future__ import annotations

import json
from pathlib import Path

from tests.fixtures.live import EphemeralFalkorDB, FakeEmbedServer, ScratchFalkorChat


def test_the_scratch_server_inherits_no_provider_setting_or_credential(monkeypatch):
    planted = {"FALKORCHAT_MODEL_CONFIG": "/real/models.json", "FALKORCHAT_OPENCODE_CONFIG": "/real/opencode.json",
               "ANTHROPIC_API_KEY": "planted", "ANTHROPIC_BASE_URL": "https://real.example",
               "OPENAI_API_KEY": "planted", "SOME_AUTH_TOKEN": "planted", "HOME": "/real/home"}
    for name, value in planted.items():
        monkeypatch.setenv(name, value)
    fake = FakeEmbedServer(port=45678)  # neither is started
    fc = ScratchFalkorChat(EphemeralFalkorDB(port=45679), fake, port=45680)
    try:
        env = fc._env()
        assert not set(planted.values()) & set(env.values())
        assert env["HOME"] == str(fc.tmp)
        providers = json.loads(Path(env["FALKORCHAT_OPENCODE_CONFIG"]).read_text())["provider"]
        assert [p["options"] for p in providers.values()] == [{"baseURL": "http://127.0.0.1:45678/v1"}]
        overlay = json.loads(Path(env["FALKORCHAT_MODEL_CONFIG"]).read_text())
        assert set(overlay["defaults"]) == {"agent", "step", "guard", "extraction", "embedding"}
        assert all(ref.split("/")[0] in providers for ref in [*overlay["defaults"].values(), *overlay["models"]])
    finally:
        fc.stop()
