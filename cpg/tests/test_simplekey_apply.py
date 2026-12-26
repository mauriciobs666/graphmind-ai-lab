"""What ``llm-gateway/bin/simple-key apply-ccg`` writes is what ccg and its broker accept (docs/plans/simple-hosted-key.md §3.5): the command of the gateway
with the shipped template and manifest, judged by ccg's own functions. The command's behaviour is tested in ``llm-gateway/tests/test_simplekey_ccg.py``.

    cd cpg && .venv/bin/python -m pytest tests/test_simplekey_apply.py      # needs llm-gateway installed or on PYTHONPATH
"""
from __future__ import annotations

import random
import shutil

import pytest
import yaml

from ccg import manifest as mf
from ccg.broker import control, ownerprot
from ccg.gateway import manifestmarkers, simplesettings, startup
from llmgateway import config as gateway_config
from llmgateway import policy, simplekey_cli
from llmgateway.types import Request
from simple_key_helpers import CPG, OWNER, home, real_private_folder_untouched  # noqa: F401
from simplekey_harness import CCG_FILES, FakeBroker

# pytest's fixtures are used by their argument names
# ruff: noqa: F811


def anchored(read, home):
    """The shipped owner check, started at the home: the folders above a test's one are not this account's alone."""
    return lambda path, trusted, **kw: read(path, trusted, **{**kw, "anchor": home})


class Place:
    def __init__(self, tmp_path, home, monkeypatch):
        home.chmod(0o755)
        self.cpg, self.monkeypatch = tmp_path / "cpg", monkeypatch
        for name in CCG_FILES:
            (self.cpg / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(CPG / name, self.cpg / name)
        FakeBroker(self.cpg)
        self.tracked = self.cpg / "ccg" / "system.yaml"
        self.folder = home / ".config" / "llmgateway" / "simple"
        for module in (gateway_config, simplesettings, startup, simplekey_cli, ownerprot, manifestmarkers):
            monkeypatch.setattr(module, "read_owner_file", anchored(module.read_owner_file, home))
        monkeypatch.setattr(simplesettings, "TRACKED_MANIFEST", self.tracked)
        monkeypatch.setattr(simplekey_cli, "_CPG", self.cpg)
        monkeypatch.setattr(simplekey_cli, "require_terminal", lambda: None)
        monkeypatch.setattr(simplekey_cli, "_confirmed", lambda question: True)
        monkeypatch.delenv("CLAUDE_CODE_CHILD_SESSION", raising=False)

    def apply(self, model):
        assert simplekey_cli.main(["apply-ccg", "--model", model], environ=OWNER) == 0

    def states(self):
        """(what the front says is wrong, what the broker's entry point says)."""
        places = control.Places()
        places.tracked = self.tracked
        return simplesettings.simple_settings().fault(), control.settings_state(places)[0]


@pytest.fixture
def place(tmp_path, home, monkeypatch):
    return Place(tmp_path, home, monkeypatch)


@pytest.mark.parametrize("model, provider, hosted", [("haiku", "anthropic", True), ("local", "lmstudio", False)])
def test_ccg_and_its_broker_accept_what_is_applied(place, model, provider, hosted):
    assert place.states() == (simplesettings.NOT_SET_UP, "not-set-up")
    place.apply(model)
    assert place.states() == (None, "applied")
    settings = simplesettings.simple_settings()
    config = gateway_config.ConfigSource(settings.config, settings.trusted_uids).get()
    assert config.protected and config.reason == ""
    assert {name: site["chain"] for name, site in config.call_sites.items()} == {"ccg_interpret": [provider], "ccg_summarize": [provider]}
    assert config.provider_is_hosted(provider) is hosted
    assert mf.load_manifest(settings.manifest) == mf.load_manifest(CPG / "ccg" / "system.yaml")


@pytest.mark.parametrize("damage", ["moved on", "open to others", "a link", "gone"])
def test_what_ccg_refuses_is_repaired_by_the_same_command(place, damage):
    place.apply("local")
    applied = place.folder / "ccg-system.yaml"
    if damage == "moved on":
        place.tracked.write_text(place.tracked.read_text().replace("egress: hosted", "egress: local-only"))
        expected = (simplesettings.NOT_APPLIED, "not-applied")
    elif damage == "open to others":
        applied.chmod(0o666)
        expected = (simplesettings.UNUSABLE, "unsafe")
    elif damage == "a link":
        applied.rename(place.folder / "elsewhere")
        applied.symlink_to(place.folder / "elsewhere")
        expected = (simplesettings.UNUSABLE, "unsafe")
    else:
        applied.unlink()
        expected = (simplesettings.NOT_SET_UP, "not-set-up")
    assert place.states() == expected
    place.apply("local")
    assert place.states() == (None, "applied")


@pytest.mark.parametrize("model, answers", [("haiku", False), ("local", True)])
def test_one_local_only_codebase_keeps_the_hosted_model_off_as_the_owner_is_told(place, capsys, model, answers):
    """And taking it out of the manifest opens the hosted model again, which is why that has a line of its own."""
    shipped = place.tracked.read_text()
    place.tracked.write_text(f"{shipped}  - repoId: secret\n    path: x\n    policy:\n      egress: local-only\n")
    place.apply(model)
    settings = simplesettings.simple_settings()
    request = Request(call_site="ccg_interpret", messages=[{"role": "user", "content": "x"}])

    def resolve():
        config = gateway_config.ConfigSource(settings.config, settings.trusted_uids).get()
        return policy.resolve(config, request, manifestmarkers.ManifestMarkers(settings.manifest, settings.trusted_uids))

    if answers:
        assert not resolve().has_hosted
    else:
        with pytest.raises(policy.PolicyRefused) as refused:
            resolve()
        assert refused.value.reason == "restricted_hosted"
    assert ("Codebase secret is local-only, so ccg answers no question with Claude Haiku." in capsys.readouterr().out) is not answers
    place.tracked.write_text(shipped)
    place.apply(model)
    assert resolve().has_hosted is not answers
    assert "Codebase secret is no longer listed; until now it was local-only." in capsys.readouterr().out


def test_the_command_waits_longer_for_the_brokers_script_than_that_may_take():
    """Ended too early, a restart would be left half-way: the old broker stopped and no new one started."""
    restart = control.LOCK_LIMIT_S + control.STOP_LIMIT_S + control.START_LIMIT_S
    assert simplekey_cli._BROKER_LIMIT > restart + control.ANSWER_LIMIT_S + 2 * control.GIT_LIMIT_S


# ------------------------------------------------------------------ the marks, read without a YAML parser


def marks_by_yaml(text):
    return {str(repo["repoId"]): repo["policy"]["egress"] for repo in yaml.safe_load(text)["repos"]}


def test_the_shipped_manifest_is_in_the_form_the_command_can_read():
    text = (CPG / "ccg" / "system.yaml").read_bytes()
    assert simplekey_cli._marks(text) == marks_by_yaml(text) != {}


BASE = """\
schemaVersion: 1
egress:
  note: some words
  hosted: []
repos:
  - repoId: shop
    path: .
    policy:
      egress: hosted
    exclusions:
      paths:
        - "docs/**"
  - repoId: secret
    policy:
      egress: local-only
"""
PIECES = ["repos:", "  - repoId: other", "    policy:", "      egress: hosted", "      egress: local-only", '  note: "', '"', "  note: |", "  note: >-", "  x: '",
          "'", "---", "...", "# c", " # c", "  <<: *a", "    policy: &a", "    policy: *a", "    policy: {egress: hosted}", '    "policy":', "    ? policy", "    -",
          "    - egress: hosted", "      egress: hosted # c", "      egress: hosted#c", "      egress: !!str hosted", "", "  ", "   policy:", "     egress: hosted",
          "x: {", "}", "x: [", "]", "%TAG ! x", "\tegress: hosted", "      hosted", "    path: a", "    policy: ", "# a\x85      egress: hosted", "  - egress: hosted",
          "repos: # c", "repos:  ", "repos:#c", "        - 'a/**'", "        - 'a' # b", "        - 'a'b'", "        - 'it''s'", '        - "a[b, {c"', '        - "a\\"b"',
          '        - "a": b', "        - 'x", "        - \"it's\" #", "    exclusions:", "      paths:"]


def test_no_text_is_read_in_another_way_than_yaml_reads_it():
    """Random edits: the command may refuse a manifest, but when it reads the marks, YAML gives the same ones."""
    rng, agreed, refused = random.Random(20261225), 0, 0
    for _ in range(6000):
        lines = BASE.split("\n")
        for _ in range(rng.randint(1, 4)):
            at, kind = rng.randrange(len(lines)), rng.random()
            if kind < 0.55:
                lines.insert(at, rng.choice(PIECES))
            elif kind < 0.7:
                del lines[at]
            elif kind < 0.85:
                lines[at] = rng.choice(["  ", " "]) + lines[at] if rng.random() < 0.5 else lines[at][rng.randint(1, 2):]
            else:
                lines.insert(at, rng.choice(lines))
        text = "\n".join(lines)
        try:
            mine = simplekey_cli._marks(text.encode())
        except ValueError:
            refused += 1
            continue
        try:
            theirs = marks_by_yaml(text.encode())
        except (yaml.YAMLError, KeyError, TypeError):
            continue                                                        # ccg refuses it, so no mark counts
        assert mine == theirs, text
        agreed += 1
    assert agreed > 250 and refused > 250


@pytest.mark.parametrize("change", [("repos:", "repos: # the codebases"), ('- "docs/**"', "- 'docs/**'"), ('- "docs/**"', '- "d[oó]cs/@+" # why')])
def test_likely_edits_are_read_as_yaml_reads_them(change):
    text = BASE.replace(*change)
    assert text != BASE and simplekey_cli._marks(text.encode()) == marks_by_yaml(text) == {"shop": "hosted", "secret": "local-only"}
