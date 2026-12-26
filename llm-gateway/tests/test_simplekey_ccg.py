"""`simple-key apply-ccg` and ccg's part of `simple-key setup` (docs/plans/simple-hosted-key.md
§3.3, §3.5). Most run here with the terminal replaced and a stand-in for the broker's script; the
last part runs the real command. That ccg and its broker accept what is written is tested in
`cpg/tests/test_simplekey_apply.py`, with their own functions."""

import os
import shutil
import time
import tomllib

import pytest
from simple_key_env import home, random_key  # noqa: F401
from simplekey_harness import CPG, NOT_RUNNING, Box, broker_line, git, tree
from test_simplekey_key import PREFIX, desk, mode, umask  # noqa: F401

from llmgateway import simplekey_cli

MANIFEST = """\
schemaVersion: 1
system: lab
egress:
  hosted: []
repos:
  - repoId: shop
    path: .
    policy:
      egress: hosted
"""
SECRET = """\
  - repoId: secret
    path: x
    policy:
      egress: local-only
"""
PAID, FREE = "Claude Haiku (claude-haiku-5-5)", "the local model"
PROVIDER = {"haiku": "anthropic", "local": "lmstudio"}


@pytest.fixture
def lab(desk):  # noqa: F811
    """The desk, with a manifest of the test's own and the shipped template."""
    desk.manifest, desk.config = desk.folder / "ccg-system.yaml", desk.folder / "gateway.toml"
    desk.tracked = desk.cpg / "ccg" / "system.yaml"
    desk.template = desk.cpg / "ccg" / "gateway" / "gateway.simple.toml"
    desk.tracked.write_text(MANIFEST)
    return desk


def short(out: str) -> str:
    return out[out.index("In short") :]


def chains(path) -> list:
    return [site["chain"] for site in tomllib.loads(path.read_text())["call_sites"].values()]


def apply(lab, model="haiku", typed=(b"y\n",)):  # noqa: F811
    return lab.run("apply-ccg", "--model", model, typed=typed)


# --- what is written ------------------------------------------------------------------------------


@pytest.mark.parametrize("mask", [0o000, 0o002, 0o022, 0o077], ids=oct)
@pytest.mark.parametrize("model", PROVIDER)
def test_both_files_are_written_private_and_the_model_is_filled_in(lab, model, mask):
    with umask(mask):
        status, out = apply(lab, model)
    assert status == 0 and len(lab.asked) == 1, out
    assert lab.manifest.read_text() == MANIFEST
    shipped = (CPG / "ccg" / "gateway" / "gateway.simple.toml").read_text()
    assert lab.config.read_text() == shipped.replace("@PROVIDER@", PROVIDER[model])
    assert chains(lab.config) == [[PROVIDER[model]]] * 2
    assert [mode(lab.manifest), mode(lab.config), mode(lab.folder)] == [0o600, 0o600, 0o700]
    assert sorted(os.listdir(lab.folder)) == ["ccg-system.yaml", "gateway.toml"]


def test_the_local_model_needs_no_key_and_is_said_to_be_free(lab):
    status, out = apply(lab, "local")
    assert status == 0 and not lab.key.exists()
    assert f"use {FREE}, in LM Studio. That costs nothing and needs no key" in short(out)
    assert "money" not in out and "No real key" not in out


@pytest.mark.parametrize("saved", ["none", "test key", "real"])
def test_haiku_is_said_to_cost_money_and_a_missing_real_key_is_named(lab, saved):
    key = (PREFIX if saved == "test key" else "") + random_key()
    if saved != "none":
        lab.save(key)
    status, out = apply(lab)
    assert status == 0 and key not in out
    line = next(line for line in short(out).split("\n") if PAID in line)
    assert "costs a little money, also when an agent asks" in line and "Anthropic" in line
    assert ("No real key is saved" in out) is (saved != "real")


def test_everything_that_is_written_is_shown_with_control_characters_escaped(lab):
    lab.tracked.write_text(MANIFEST + "# \x1b[2K hidden\n")
    status, out = apply(lab)
    assert status == 0 and "\x1b" not in out and "+# \\x1b[2K hidden" in out
    for path in (lab.manifest, lab.config):
        for line in path.read_text().replace("\x1b", "\\x1b").split("\n"):
            assert f"\n+{line}\n" in out
    assert lab.manifest.read_bytes() == lab.tracked.read_bytes()


def test_a_second_run_asks_and_changes_nothing(lab):
    lab.broker.runs()
    apply(lab)
    os.utime(lab.manifest, (1, 1))
    os.utime(lab.config, (1, 1))
    before, calls = tree(lab.home), len(lab.broker.calls())
    status, out = apply(lab, typed=())
    assert status == 0 and lab.asked == [] and tree(lab.home) == before
    assert "already applied and stay as they are" in out
    assert "restart" not in lab.broker.calls()[calls:]


@pytest.mark.parametrize("answer", [b"n\n", b"\n", b"", KeyboardInterrupt])
def test_declined_nothing_is_written_and_no_broker_restarted(lab, answer):
    lab.broker.runs()
    before = tree(lab.home)
    status, out = apply(lab, typed=[answer])
    assert status == 1 and tree(lab.home) == before and "Nothing was changed" in out
    assert lab.broker.calls() == []


# --- repair ---------------------------------------------------------------------------------------


def damage_file(lab, path, how):  # noqa: F811
    elsewhere = lab.home / "elsewhere"
    if how == "missing":
        path.unlink()
    elif how == "different":
        path.write_text(path.read_text() + "#\n")
    elif how == "readable":
        path.chmod(0o644)
    elif how == "writable":
        path.chmod(0o660)
    elif how == "folder open":
        lab.folder.chmod(0o755)
    else:
        shutil.copy(path, elsewhere)  # as private as the file: only the link is wrong
        path.unlink()
        path.symlink_to(elsewhere if how == "link" else lab.home / "nowhere")
    return elsewhere


DAMAGE = ["missing", "different", "readable", "writable", "folder open", "link", "dangling link"]


@pytest.mark.parametrize("command", ["apply-ccg", "setup"])
@pytest.mark.parametrize("name", ["ccg-system.yaml", "gateway.toml"])
@pytest.mark.parametrize("how", DAMAGE)
def test_a_missing_unsafe_or_different_file_is_written_anew(lab, name, how, command):
    lab.run("setup", typed=[b"y\n"])
    path = lab.folder / name
    right = path.read_bytes()
    elsewhere = damage_file(lab, path, how)
    linked = elsewhere.read_bytes() if elsewhere.exists() else None
    args = ("setup",) if command == "setup" else ("apply-ccg", "--model", "haiku")
    status, out = lab.run(*args, typed=[b"y\n"])
    assert status == 0, out
    assert path.read_bytes() == right and not path.is_symlink()
    assert mode(path) == 0o600 and mode(lab.folder) == 0o700
    assert (elsewhere.read_bytes() if elsewhere.exists() else None) == linked
    assert "guard program" not in out
    assert lab.run(*args)[0] == 0 and lab.asked == []


def test_a_folder_in_the_place_of_a_file_is_reported(lab):
    lab.config.mkdir(parents=True)
    before = tree(lab.home)
    status, out = apply(lab, typed=())
    assert status == 1 and f"{lab.config} is a folder" in out and "again" in out
    assert tree(lab.home) == before


@pytest.mark.parametrize("command", ["apply-ccg", "setup"])
def test_a_folder_that_only_passes_on_its_group_is_private(lab, command):
    lab.run("setup", typed=[b"y\n"])
    lab.folder.chmod(0o2700)
    status, out = apply(lab, typed=()) if command == "apply-ccg" else lab.run("setup")
    assert status == 0 and lab.asked == [] and mode(lab.folder) == 0o2700, out


def test_the_manifest_is_written_first_and_an_interrupted_change_goes_on(lab, monkeypatch):
    """The codebases' marks count before the model does; the next run completes the pair."""
    apply(lab, "local")
    lab.tracked.write_text(MANIFEST + SECRET)
    write = simplekey_cli._write

    def stop_at_the_second(path, *args):
        if path == lab.config:
            raise KeyboardInterrupt
        write(path, *args)

    monkeypatch.setattr(simplekey_cli, "_write", stop_at_the_second)
    assert apply(lab, "haiku")[0] == 130
    assert lab.manifest.read_text() == MANIFEST + SECRET
    assert chains(lab.config) == [["lmstudio"]] * 2
    monkeypatch.setattr(simplekey_cli, "_write", write)
    assert apply(lab, "haiku")[0] == 0 and chains(lab.config) == [["anthropic"]] * 2


@pytest.mark.parametrize("which", [".", ".config", ".config/llmgateway"])
def test_a_folder_that_ccg_would_not_accept_is_named_before_the_question(lab, which):
    lab.folder.mkdir(parents=True, mode=0o700)
    place = lab.home / which
    place.chmod(0o775)
    before = tree(lab.home)
    status, out = apply(lab, typed=())
    assert status == 1 and lab.asked == [] and tree(lab.home) == before
    assert f"chmod go-w {place}" in out
    place.chmod(0o755)
    assert apply(lab)[0] == 0


@pytest.mark.parametrize("which", [".config", ".config/llmgateway", ".config/llmgateway/simple"])
def test_a_linked_folder_is_refused(lab, which):
    place = lab.home / which
    place.parent.mkdir(parents=True, exist_ok=True)
    (lab.home / "real").mkdir()
    place.symlink_to(lab.home / "real")
    status, out = apply(lab, typed=())
    assert status == 1 and f"{place} is a link" in out and os.listdir(lab.home / "real") == []


@pytest.mark.parametrize("command", ["apply-ccg", "setup"])
def test_what_ccg_does_not_accept_after_all_is_said(lab, monkeypatch, command):
    refused = simplekey_cli.read_owner_file("relative", {0})
    monkeypatch.setattr(simplekey_cli, "read_owner_file", lambda path, trusted: refused)
    status, out = apply(lab) if command == "apply-ccg" else lab.run("setup", typed=[b"y\n"])
    last = out.strip().split("\n")[-1]
    assert status == 1 and "does not accept" in last and "absolute" in last
    assert "settings are applied" not in out and lab.broker.calls() == []
    if command == "setup":
        assert lab.guard.exists() and lab.key.exists()


# --- a fault in ccg's part, in setup --------------------------------------------------------------


def no_manifest(lab):
    lab.tracked.unlink()
    return "cpg/ccg/system.yaml is missing"


def no_template(lab):
    lab.template.unlink()
    return "cpg/ccg/gateway/gateway.simple.toml is missing"


def wrong_template(lab):
    lab.template.write_text(lab.template.read_text() + "[[scope_overrides]]\n")
    return "cannot be made from cpg/ccg/gateway/gateway.simple.toml"


def unreadable_marks(lab):
    lab.tracked.write_text(MANIFEST.replace("repos:", "repos: []"))
    return "cannot be told from cpg/ccg/system.yaml which codebases must stay local: line 5"


def open_folder(lab):
    (lab.home / ".config").mkdir(exist_ok=True)
    (lab.home / ".config").chmod(0o775)
    return "other accounts may change"


def folder_for_a_file(lab):
    lab.config.unlink(missing_ok=True)
    lab.config.mkdir(parents=True)
    return "is a folder"


FAULTS = [
    no_manifest, no_template, wrong_template, unreadable_marks, open_folder, folder_for_a_file,
]  # fmt: skip


def ccg_files(lab):
    return {k: v for k, v in tree(lab.home).items() if "ccg-system" in k or "gateway.toml" in k}


@pytest.mark.parametrize("before", ["nothing", "applied", "guard damaged"])
@pytest.mark.parametrize("fault", FAULTS)
def test_a_fault_in_ccgs_part_leaves_only_ccg_out_of_setup(lab, fault, before):
    """The guard is installed or repaired and the test key saved; never exit code 0 without ccg."""
    if before != "nothing":
        lab.run("setup", typed=[b"y\n"])
        lab.broker.runs(reason="not-enabled", hosted="off")
    if before == "guard damaged":
        lab.guard.write_text("damaged")
    says, files, calls = fault(lab), ccg_files(lab), lab.broker.calls()
    status, out = lab.run("setup", typed=[] if before == "applied" else [b"y\n"])
    assert status == 1, out
    assert lab.guard.read_bytes() == b"the guard\n" and lab.key.read_text().startswith(PREFIX)
    assert ccg_files(lab) == files and lab.broker.calls() == calls
    last = out.strip().split("\n")[-1]
    assert last.startswith("ccg's settings were left as they are: ") and says in last
    assert last.endswith(", then run `llm-gateway/bin/simple-key setup` again.")
    assert "Nothing was changed" not in out and "nothing was changed" not in out
    assert "questions use" not in out and "ccg's settings are applied" not in out
    if before != "applied":
        assert f"- ccg's settings are left as they are: {last[38:60]}" in short(out)


def test_a_fault_in_ccgs_part_is_said_also_when_setup_stops_at_the_check(lab):
    no_manifest(lab)
    lab.report.faults.append("a planted fault")
    status, out = lab.run("setup", typed=[b"y\n"])
    assert status == 1 and "a planted fault" in out
    assert "cpg/ccg/system.yaml is missing" in out.strip().split("\n")[-1]


def test_a_file_of_ccg_that_cannot_be_written_does_not_stop_setup(lab, monkeypatch):
    write = simplekey_cli._write

    def full(path, *args, **more):
        if path == lab.config:
            raise OSError(28, "No space left on device")
        write(path, *args, **more)

    monkeypatch.setattr(simplekey_cli, "_write", full)
    status, out = lab.run("setup", typed=[b"y\n"])
    last = out.strip().split("\n")[-1]
    assert status == 1 and str(lab.config) in last and "No space left" in last
    assert lab.guard.exists() and lab.key.read_text().startswith(PREFIX)
    assert "settings are applied" not in out and "apply-ccg --model" not in out  # no model is shown


# --- the model that is chosen, and setup ----------------------------------------------------------


def test_setup_applies_haiku_the_first_time_with_its_one_question(lab):
    status, out = lab.run("setup", typed=[b"y\n"])
    assert status == 0 and len(lab.asked) == 1, out
    assert chains(lab.config) == [["anthropic"]] * 2 and lab.manifest.read_text() == MANIFEST
    summary = short(out)
    assert "guard program" in summary and "test key" in summary and PAID in summary
    assert "- Codebase shop: a hosted model is allowed.\n" in summary


def test_setup_never_moves_the_owner_from_the_local_model_to_a_paid_one(lab):
    apply(lab, "local")
    status, out = lab.run("setup", typed=[b"y\n"])  # the guard and the test key are missing
    assert status == 0 and chains(lab.config) == [["lmstudio"]] * 2
    assert f"questions use {FREE}." in out and "cannot be told" not in out
    lab.tracked.write_text(MANIFEST + SECRET)
    status, out = lab.run("setup", typed=[b"y\n"])
    assert status == 0 and lab.manifest.read_text() == MANIFEST + SECRET
    assert chains(lab.config) == [["lmstudio"]] * 2
    assert f"stay on {FREE}." in short(out) and "money" not in out


@pytest.mark.parametrize("model, other", [("haiku", "local"), ("local", "haiku")])
def test_a_change_of_the_model_names_the_one_before(lab, model, other):
    apply(lab, other)
    status, out = apply(lab, model)
    names = {"haiku": PAID, "local": FREE}
    assert status == 0 and f"use {names[model]} instead of {names[other]}" in short(out)
    assert chains(lab.config) == [[PROVIDER[model]]] * 2


@pytest.mark.parametrize("text", ["", "=", "call_sites = 1", "[call_sites.a]\nchain = [[]]\n"])
def test_with_an_applied_file_that_names_no_model_setup_says_haiku_and_its_price(lab, text):
    apply(lab, "local")
    lab.config.write_text(text)
    status, out = lab.run("setup", typed=[b"y\n"])
    assert status == 0 and f"use {PAID}. Each one costs a little money" in short(out)
    assert "instead of" not in out
    assert UNKNOWN_MODEL in short(out).split("\n")
    lab.config.write_text(text)  # who names the model is not asked to choose it again
    assert UNKNOWN_MODEL not in apply(lab)[1]


UNKNOWN_MODEL = (
    "- Which model you had cannot be told. For the local model, run "
    "`llm-gateway/bin/simple-key apply-ccg --model local` afterwards."
)


@pytest.mark.parametrize("left", ["neither", "manifest", "configuration"])
def test_that_the_earlier_model_cannot_be_told_is_said_only_when_there_was_one(lab, left):
    if left != "neither":
        apply(lab, "local")
        (lab.config if left == "manifest" else lab.manifest).unlink()
    out = short(lab.run("setup", typed=[b"y\n"])[1])
    assert (UNKNOWN_MODEL in out) is (left == "manifest")
    assert (UNKNOWN_MARKS in out) is (left == "configuration")


UNKNOWN_MARKS = (
    "- Which codebases were local-only until now, and which addresses ccg's broker could use, "
    "cannot be told."
)


def test_an_applied_override_is_not_taken_for_the_local_model(lab):
    apply(lab, "local")
    override = '[[scope_overrides]]\nscope = "ccg:x"\nchain = ["anthropic"]\n'
    lab.config.write_text(lab.config.read_text() + override)
    out = short(lab.run("setup", typed=[b"y\n"])[1])
    assert PAID in out and UNKNOWN_MODEL in out


def test_setup_says_that_ccgs_settings_are_applied_and_only_when_it_did_that(lab):
    done = "\nccg's settings are applied.\n"
    assert done in lab.run("setup", typed=[b"y\n"])[1]
    assert done not in lab.run("setup")[1]
    lab.guard.write_text("damaged")
    assert done not in lab.run("setup", typed=[b"y\n"])[1]


def test_a_mixed_configuration_is_not_taken_for_the_local_model(lab):
    apply(lab, "local")
    lab.config.write_text(lab.config.read_text().replace('["lmstudio"]', '["anthropic"]', 1))
    assert PAID in short(lab.run("setup", typed=[b"y\n"])[1])


def test_setup_that_has_nothing_to_do_still_says_the_model_and_the_broker(lab):
    lab.run("setup", typed=[b"y\n"])
    lab.broker.runs(hosted="off", reason="test-key")
    before = tree(lab.home)
    status, out = lab.run("setup")
    assert status == 0 and lab.asked == [] and tree(lab.home) == before
    assert "Everything is already set up; nothing was changed." in out
    assert f"questions use {PAID}. For {FREE}: `llm-gateway/bin/simple-key apply-ccg" in out
    assert f"ccg's broker: {broker_line(hosted='off', reason='test-key')}\n" in out


def test_setup_declined_leaves_ccg_as_it_was(lab):
    before = tree(lab.home)
    assert lab.run("setup", typed=[b"n\n"])[0] == 1
    assert tree(lab.home) == before and lab.broker.calls() == []


# --- the marks ------------------------------------------------------------------------------------


def test_a_codebase_that_was_local_only_has_a_line_of_its_own(lab):
    lab.tracked.write_text(MANIFEST + SECRET)
    first = short(apply(lab)[1])
    assert "Codebase shop: a hosted model is allowed." in first and "secret:" not in first
    lab.tracked.write_text(MANIFEST + SECRET.replace("local-only", "hosted"))
    status, out = lab.run("setup", typed=[b"y\n"])
    line = "- Codebase secret: a hosted model is allowed from now on; until now it was local-only."
    assert status == 0 and line in short(out).split("\n") and "Codebase shop" not in out
    lab.tracked.write_text(MANIFEST + SECRET)
    assert "a hosted model is allowed" not in short(lab.run("setup", typed=[b"y\n"])[1])


def test_an_applied_manifest_that_cannot_be_read_hides_no_codebase(lab):
    apply(lab)
    lab.manifest.write_text("repos: {}\n")
    out = short(apply(lab)[1])
    assert "Codebase shop: a hosted model is allowed." in out and UNKNOWN_MARKS in out


def test_with_the_local_model_the_codebases_line_says_that_the_choice_decides(lab):
    lab.tracked.write_text(MANIFEST + SECRET)
    first = short(apply(lab, "local")[1]).split("\n")
    assert "- Codebase shop: a hosted model is allowed if you choose Claude Haiku." in first
    lab.tracked.write_text(MANIFEST + SECRET.replace("local-only", "hosted"))
    assert (
        "- Codebase secret: a hosted model is allowed from now on if you choose Claude Haiku; "
        "until now it was local-only."
    ) in short(apply(lab, "local")[1]).split("\n")


GONE = "- Codebase secret is no longer listed; until now it was local-only."


@pytest.mark.parametrize("model", PROVIDER)
@pytest.mark.parametrize("change", ["removed", "renamed", "removed hosted"])
def test_a_local_only_codebase_that_is_no_longer_listed_has_a_line(lab, change, model):
    mark = "hosted" if change == "removed hosted" else "local-only"
    lab.tracked.write_text(MANIFEST + SECRET.replace("local-only", mark))
    apply(lab, model)
    renamed = SECRET.replace("secret", "Secret").replace("local-only", "hosted")
    lab.tracked.write_text(MANIFEST + (renamed if change == "renamed" else ""))
    out = short(apply(lab, model)[1])
    assert (GONE in out.split("\n")) is (change != "removed hosted")
    assert ("- Codebase Secret: a hosted model is allowed" in out) is (change == "renamed")


@pytest.mark.parametrize("model", PROVIDER)
def test_with_a_local_only_codebase_haiku_is_said_to_answer_nothing(lab, model):
    """ccg refuses the hosted model for the whole system then (`cpg/ccg/front/interpret.py`)."""
    lab.tracked.write_text(MANIFEST + SECRET)
    line = "- Codebase secret is local-only, so ccg answers no question with Claude Haiku."
    assert (line in short(apply(lab, model)[1]).split("\n")) is (model == "haiku")


ADDRESSES = "- The list of addresses that ccg's broker may use changes (`egress:` in {})."
EGRESS = [
    ("an address", "  hosted: []\n", "  hosted: []\n  outbound: [https://x.example:443]\n", True),
    ("one less", "  hosted: []\n", "", True),
    ("a comment", "egress:\n", "egress:\n  # a word\n", False),
    ("an exclusion", "repos:\n", 'promptBearingMarkdown:\n  - "a/**"\nrepos:\n', False),
    ("a line from elsewhere", "  hosted: []\n", "  hosted: *x\n", True),
]


@pytest.mark.parametrize("old, new, told", [e[1:] for e in EGRESS], ids=[e[0] for e in EGRESS])
def test_a_change_of_the_addresses_has_a_line(lab, old, new, told):
    first = short(apply(lab)[1])
    lab.tracked.write_text(MANIFEST.replace(old, new))
    line = ADDRESSES.format("cpg/ccg/system.yaml")
    assert line not in first
    assert (line in short(apply(lab)[1]).split("\n")) is told


def test_an_address_that_is_named_elsewhere_in_the_manifest_has_a_line_too(lab):
    text = MANIFEST.replace("system: lab", "system: &x lab").replace("hosted: []", "hosted: *x")
    lab.tracked.write_text(text)
    apply(lab)
    lab.tracked.write_text(text.replace("&x lab", "&x other"))
    assert ADDRESSES.format("cpg/ccg/system.yaml") in short(apply(lab)[1])


BAD = {
    "flow": MANIFEST.replace("policy:\n      egress: hosted", "policy: {egress: hosted}"),
    "quoted": MANIFEST.replace("egress: hosted", 'egress: "hosted"'),
    "no mark": MANIFEST.replace("    policy:\n      egress: hosted\n", ""),
    "other mark": MANIFEST.replace("egress: hosted", "egress: some"),
    "mark twice": MANIFEST + "      egress: local-only\n",
    "policy twice": MANIFEST + "    policy:\n      egress: local-only\n",
    "name twice": MANIFEST + SECRET.replace("secret", "shop"),
    "repos twice": MANIFEST + "repos:\n" + SECRET,
    "quoted repos": MANIFEST + '"repos":\n' + SECRET,
    "second document": MANIFEST + "---\n",
    "anchor": MANIFEST.replace("policy:", "policy: &p"),
    "continued": MANIFEST + "        more\n",
    "continued like a list": MANIFEST + "        - more\n",
    "another line end": MANIFEST + "# x\u2028repos: []\n",
    "carriage return": MANIFEST + "# x\rrepos: []\n",
    "no repos": MANIFEST[: MANIFEST.index("repos")],
    "empty": "",
    "unquoted exclusion": MANIFEST + "    exclusions:\n      paths:\n        - *.md\n",
    "half a quote": MANIFEST + "    exclusions:\n      paths:\n        - 'a' b'\n",
    "comment without a blank": MANIFEST.replace("repos:", "repos:#x"),
}


@pytest.mark.parametrize("text", BAD.values(), ids=BAD)
def test_a_manifest_whose_marks_cannot_be_told_changes_nothing(lab, text):
    lab.tracked.write_bytes(text.encode())
    before = tree(lab.home)
    status, out = apply(lab, typed=())
    assert status == 1 and "must stay local" in out and "Nothing was changed" in out
    assert tree(lab.home) == before and "\r" not in out


LINES = {
    "a value": ("flow", 8),
    "a mark": ("other mark", 9),
    "a second mark": ("mark twice", 10),
    "a blank": ("carriage return", 10),
    "the list": ("comment without a blank", 5),
    "a section": ("quoted repos", 10),
    "no mark": ("no mark", 6),
}


@pytest.mark.parametrize("which, line", LINES.values(), ids=LINES)
def test_the_refusal_names_the_line(lab, which, line):
    lab.tracked.write_bytes(BAD[which].encode())
    assert f"must stay local: line {line} " in apply(lab, typed=())[1]


def test_comments_and_other_entries_do_not_matter(lab):
    text = (
        "# é — comment\n" + MANIFEST.replace("egress: hosted", "egress: hosted  # as agreed")
        + '    exclusions:\n      paths:\n        - "docs/**/a*"\n        - cpg/\n\n# end\n'
    )  # fmt: skip
    lab.tracked.write_text(text)
    status, out = apply(lab)
    assert status == 0 and "Codebase shop: a hosted model is allowed." in short(out)
    assert lab.manifest.read_text() == text


@pytest.mark.parametrize("item", ["'docs/**/a*'", '"docs/[ab]/*"', "'á+@#b/' # why", '"it\'s"'])
def test_edits_that_are_likely_are_read(lab, item):
    text = MANIFEST.replace("repos:", "repos:  # the codebases")
    lab.tracked.write_text(f"{text}    exclusions:\n      paths:\n        - {item}\n")
    status, out = apply(lab)
    assert status == 0 and "Codebase shop: a hosted model is allowed." in short(out)


# --- the template ---------------------------------------------------------------------------------

WRONG_TEMPLATES = {
    "one marker": ("haiku", lambda t: t.replace("@PROVIDER@", "anthropic", 1)),
    "three markers": ("haiku", lambda t: t + "# @PROVIDER@\n"),
    "another @": ("haiku", lambda t: t + "# me@home\n"),
    "marker elsewhere": (
        "local",
        lambda t: t.replace("@PROVIDER@", "anthropic", 1) + "# @PROVIDER@\n",
    ),
    "another model beside it": ("haiku", lambda t: t.replace('["@', '["lmstudio", "@')),
    "no toml": ("haiku", lambda t: t + "=\n"),
    "a third call": ("haiku", lambda t: t + '[call_sites.x]\nchain = ["anthropic"]\n'),
    "another hosted model": ("haiku", lambda t: t.replace("claude-haiku-5-5", "claude-opus-5")),
    "another address": ("haiku", lambda t: t.replace("https://api.anthropic.com", "https://x.y")),
    "local that is not local": (
        "local",
        lambda t: t.replace('base_url = "http://127.0.0.1:1234"', 'base_url = "http://8.8.8.8:1"'),
    ),
    "local that is paid": ("local", lambda t: t.replace('kind = "lmstudio"', 'kind = "anthropic"')),
    "local with a key": (
        "local",
        lambda t: t.replace('kind = "lmstudio"', 'kind = "lmstudio"\nkey_ref = "x"'),
    ),
    "an override": (
        "local",
        lambda t: t + '[[scope_overrides]]\nscope = "ccg:x"\nchain = ["anthropic"]\n',
    ),
    "a chain for local-only": (
        "local",
        lambda t: t.replace("bind_loaded = true", 'local_chain = ["anthropic"]', 1),
    ),
    "no provider": ("local", lambda t: t.replace("[providers.lmstudio]", "[providers.other]")),
    "missing": ("haiku", None),
}


@pytest.mark.parametrize("model, change", WRONG_TEMPLATES.values(), ids=WRONG_TEMPLATES)
def test_a_wrong_template_changes_nothing(lab, model, change):
    before = tree(lab.home)
    if change is None:
        lab.template.unlink()
    else:
        text = change(lab.template.read_text())
        assert text != lab.template.read_text()
        lab.template.write_text(text)
    status, out = apply(lab, model, typed=())
    assert status == 1 and "gateway.simple.toml" in out and "Nothing was changed" in out
    assert tree(lab.home) == before


# --- the broker -----------------------------------------------------------------------------------


def test_a_broker_that_does_not_run_is_not_started(lab):
    status, out = apply(lab)
    assert status == 0 and set(lab.broker.calls()) == {"status"}
    assert NOT_RUNNING in out and "You need not start it: an agent may." in out


@pytest.mark.parametrize("command", ["apply-ccg", "setup"])
def test_a_running_broker_is_restarted_after_the_files_are_written(lab, command):
    lab.broker.runs()
    lab.broker.says(
        "restart", 0, broker_line(state="started", cut="2"), "calls cut off: 2.",
        then=f"cp {lab.manifest} {lab.config} {lab.cpg}",
    )  # fmt: skip
    status, out = apply(lab) if command == "apply-ccg" else lab.run("setup", typed=[b"y\n"])
    assert status == 0 and lab.broker.calls() == ["status", "restart", "status"], out
    assert (lab.cpg / "ccg-system.yaml").read_text() == MANIFEST
    assert "anthropic" in (lab.cpg / "gateway.toml").read_text()
    assert "now uses the applied settings" in out and "cut off by the restart: 2." in out
    assert "it is restarted" in short(out)


@pytest.mark.parametrize("model, other", [("haiku", "local"), ("local", "haiku")])
def test_a_change_of_the_model_alone_restarts_no_broker(lab, model, other):
    """The broker reads the manifest and never the model."""
    out = short(apply(lab, other)[1])
    assert "it is restarted" in out
    lab.broker.runs()
    status, out = apply(lab, model)
    assert status == 0 and "restart" not in lab.broker.calls() and "restart" not in short(out)


def test_a_broker_that_is_just_starting_is_restarted(lab):
    lab.broker.runs()
    lab.broker.says("status", 3, broker_line(state="not-running", reason="starting"), "starting")
    apply(lab)
    assert "restart" in lab.broker.calls()


FAILURES = {
    "still stopping": (5, "run `cpg/infra/ccg-broker.sh start` again."),
    "not ready": (4, "the broker ended while it started."),
    "nothing said": (4, ""),
}


@pytest.mark.parametrize("command", ["apply-ccg", "setup"])
@pytest.mark.parametrize("status, todo", FAILURES.values(), ids=FAILURES)
def test_a_restart_that_fails_is_said_last_with_a_remedy(lab, command, status, todo):
    lab.broker.runs()
    lab.broker.says("restart", status, broker_line(state="not-ready"), *filter(None, [todo]))
    done, out = apply(lab) if command == "apply-ccg" else lab.run("setup", typed=[b"y\n"])
    last = out.strip().split("\n")[-1]
    assert done == 1 and "settings are applied, but its broker did not restart" in last
    assert todo in last and "cpg/infra/ccg-broker.sh" in last and "an agent" in last.lower()
    assert lab.config.exists() and "now uses" not in out


def test_the_failed_restart_is_said_also_when_setup_stops_at_the_check(lab):
    lab.broker.runs()
    lab.broker.says("restart", 4, broker_line(state="not-ready"), "a planted reason")
    lab.report.faults.append("a planted fault")
    status, out = lab.run("setup", typed=[b"y\n"])
    assert status == 1 and "a planted fault" in out and "a planted reason" in out


def dated(lab, socket: int, manifest: int, config: int = 0, **fields):
    """A running broker, and the age of its socket and of the two files: seconds from now."""
    path, now = lab.home / "a socket", time.time()
    path.touch()
    for file, age in ((path, socket), (lab.manifest, manifest), (lab.config, config)):
        os.utime(file, (now + age,) * 2)
    lab.broker.runs(socket=str(path).replace(" ", "%20"), **fields)
    # A new broker makes its socket anew.
    lab.broker.says("restart", 0, broker_line(state="started"), then=f"touch '{path}'")


AGES = {
    "older": (-90, -60, 0, True),
    "newer": (-60, -90, 0, False),
    "newer than the manifest, not than the model": (-60, -90, -30, False),
    "clock set back after the broker's start": (90, -60, 0, True),
    "clock set back after both": (90, 60, 0, True),
    "clock set back after the writing": (-60, 90, 0, True),
}


@pytest.mark.parametrize("command", ["apply-ccg", "setup"])
@pytest.mark.parametrize("socket, manifest, config, renewed", AGES.values(), ids=AGES)
def test_the_same_command_again_restarts_a_broker_left_on_earlier_settings(
    lab, command, socket, manifest, config, renewed
):
    """Without a question, for no call is open; and once, also when the clock was set back."""
    lab.run("setup", typed=[b"y\n"])
    dated(lab, socket, manifest, config)
    for again in (renewed, False):
        calls = len(lab.broker.calls())
        status, out = apply(lab, typed=()) if command == "apply-ccg" else lab.run("setup")
        assert status == 0 and lab.asked == [] and "it is restarted" not in out
        assert ("restart" in lab.broker.calls()[calls:]) is again
        assert ("now uses the applied settings" in out) is again
        if command == "setup":
            assert ("Everything is already set up; nothing was changed." in out) is not again
            assert ("The guard and the key were already in place." in out) is again


@pytest.mark.parametrize("command", ["apply-ccg", "setup"])
def test_a_broker_started_before_the_settings_is_restarted_whatever_its_age(lab, command):
    lab.run("setup", typed=[b"y\n"])
    dated(lab, -60, -90, hosted="off", reason="not-enabled")
    status, _ = apply(lab, typed=()) if command == "apply-ccg" else lab.run("setup")
    assert status == 0 and "restart" in lab.broker.calls()


@pytest.mark.parametrize("command", ["apply-ccg", "setup"])
@pytest.mark.parametrize("count", ["1", "unknown"])
def test_without_a_question_no_open_call_is_cut_off(lab, command, count):
    lab.run("setup", typed=[b"y\n"])
    dated(lab, -90, -60, open=count)
    status, out = apply(lab, typed=()) if command == "apply-ccg" else lab.run("setup")
    last = out.strip().split("\n")[-1]
    assert status == 1 and "restart" not in lab.broker.calls() and "Everything" not in out
    assert "may still use earlier settings" in last and "answering a question" in last
    assert "`cpg/infra/ccg-broker.sh restart`" in last and "agent" in last


def test_a_broker_that_is_starting_is_left_alone_when_nothing_changed(lab):
    lab.run("setup", typed=[b"y\n"])
    dated(lab, -90, -60)
    left = str(lab.home / "a socket").replace(" ", "%20")  # by the broker before it
    line = broker_line(state="not-running", reason="starting", open="unknown", socket=left)
    lab.broker.says("status", 3, line, "a broker is starting")
    assert lab.run("setup")[0] == 0 and "restart" not in lab.broker.calls()


UNKNOWN = {
    "another program": ("other-program", "process 7 listens on the broker's socket."),
    "no python": ("no-python", "the Python environment cpg/.venv is missing."),
}


@pytest.mark.parametrize("command", ["apply-ccg", "setup"])
@pytest.mark.parametrize("reason, todo", UNKNOWN.values(), ids=UNKNOWN)
def test_a_broker_whose_state_cannot_be_told_after_a_change_is_no_success(
    lab, command, reason, todo
):
    """Only when earlier settings were replaced: before those no broker had any."""
    line = broker_line(state="not-running", hosted="unknown", reason=reason, open="unknown")
    lab.broker.says("status", 3, line, todo)

    def run(typed):
        if command == "apply-ccg":
            return apply(lab, typed=typed)
        return lab.run("setup", typed=typed)

    status, out = run([b"y\n"])
    assert status == 0 and "You need not start it" not in out and todo in out
    lab.tracked.write_text(MANIFEST + SECRET)
    status, out = run([b"y\n"])
    last = out.strip().split("\n")[-1]
    assert status == 1 and "may still use the earlier ones" in last and todo in last
    assert "restart" not in lab.broker.calls() and run([])[0] == 0


def test_a_broker_script_that_says_nothing_is_reported(lab):
    lab.broker.says("status", 1)
    status, out = apply(lab)
    assert status == 1 and "It cannot be told" in out.strip().split("\n")[-1]


def test_a_broker_script_that_cannot_run_or_hangs_is_reported(lab, monkeypatch):
    lab.broker.script.chmod(0o644)
    status, out = apply(lab)
    assert status == 1 and lab.config.exists() and "cannot be started" in out
    lab.broker.script.chmod(0o755)
    monkeypatch.setattr(simplekey_cli, "_BROKER_LIMIT", 0.5)
    lab.broker.says("status", 0, then="sleep 30")
    status, out = apply(lab, typed=())
    assert status == 1 and "did not end within" in out


PAUSE = (
    "hosted use is paused: the broker's code has uncommitted changes. Commit them, then run "
    "`cpg/infra/ccg-broker.sh restart`; an agent may do this."
)


@pytest.mark.parametrize("model", PROVIDER)
def test_paused_hosted_use_is_shown_with_the_brokers_own_remedy(lab, model):
    line = broker_line(hosted="off", reason="code-changed")
    lab.broker.says("status", 0, line, PAUSE)
    lab.broker.says("restart", 0, line, PAUSE)
    status, out = apply(lab, model)
    assert status == 0 and out.count(PAUSE) == 1 and f"ccg's broker: {line}\n" in out
    assert ("does not matter for the local model" in out) is (model == "local")


def test_what_the_broker_says_cannot_steer_the_terminal(lab):
    lab.broker.says("status", 3, broker_line(state="not-running"), then=r"printf 'a\033[2Kb\n'")
    out = apply(lab)[1]
    assert "\x1b" not in out and "a\\x1b[2Kb" in out


# --- the command itself ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "args", [(), ("--model",), ("--model", "opus"), ("--model=",), ("--mod", "local"), ("local",)]
)
def test_a_missing_or_wrong_model_is_wrong_use(lab, capsys, args):
    with pytest.raises(SystemExit) as end:
        simplekey_cli.main(["apply-ccg", *args], environ={})
    said = capsys.readouterr().err
    assert end.value.code == 2 and "--model {haiku,local}" in said and "opus" not in said
    assert not lab.folder.exists()


def test_the_help_names_the_command(capsys):
    for args in (["--help"], ["apply-ccg", "--help"]):
        with pytest.raises(SystemExit):
            simplekey_cli.main(args)
    out = capsys.readouterr().out
    assert "apply-ccg" in out and "costs money" in out and "no key" in out


@pytest.mark.parametrize("name", ["ccg/system.yaml", "ccg/gateway/gateway.simple.toml"])
def test_what_was_read_is_compared_with_the_commit_and_not_what_is_there_now(monkeypatch, name):
    """An edit that is put back after it was read still has its warning."""
    monkeypatch.setattr(simplekey_cli, "_CPG", CPG)
    committed = git(CPG, "show", f"HEAD:./{name}").encode()
    assert simplekey_cli._ccg_uncommitted({name: committed}) == []
    assert simplekey_cli._ccg_uncommitted({name: committed + b"#"}) == [f"cpg/{name}"]


def test_the_real_command_in_a_terminal(tmp_path):
    """The shipped files, with a real key saved that is never shown."""
    box = Box(tmp_path)
    key = "fake-" + random_key()
    box.save_key(key + "\n")
    box.key.chmod(0o600)
    box.key.parent.chmod(0o700)
    box.key.parent.parent.chmod(0o755)
    box.key.parent.parent.parent.chmod(0o755)
    before = tree(box.home)
    for env, run in (({}, box.run), ({"CLAUDE_CODE_CHILD_SESSION": "1"}, box.terminal)):
        refused = run("apply-ccg", "--model", "local", env=env)
        assert refused.status == 1 and tree(box.home) == before, refused.out
        assert ("agent's session" if env else "terminal") in refused.out
    box.broker.runs()
    done = box.terminal("apply-ccg", "--model", "local")
    assert done.status == 0 and key not in done.out, done.out[-3000:]
    assert "Use these settings for ccg?" in done.out and "WARNING" not in done.out
    applied = box.key.with_name("ccg-system.yaml")
    assert applied.read_bytes() == (CPG / "ccg" / "system.yaml").read_bytes()
    assert box.broker.calls() == ["status", "restart", "status"]
    assert box.key.read_text() == key + "\n"

    own = box.component / "src" / "llmgateway" / "config.py"
    own.write_text(own.read_text() + "# not committed\n")
    done = box.terminal("apply-ccg", "--model", "haiku", answer="n\n")
    assert "WARNING this command itself has uncommitted changes" in short(done.out)
    assert "llm-gateway/src/llmgateway/config.py)" in done.out
    done = box.terminal("apply-ccg", "--model", "local", answer=None)
    assert "WARNING this command itself has uncommitted changes" in done.out
    git(box.component, "commit", "-q", "-am", "own")

    tracked = box.cpg / "ccg" / "system.yaml"
    tracked.write_text(tracked.read_text() + "# not committed\n")
    done = box.terminal("apply-ccg", "--model", "local")
    assert done.status == 0 and "WARNING cpg/ccg/system.yaml: changed since the last" in done.out
    assert applied.read_text().endswith("# not committed\n")
    git(box.component, "commit", "-q", "-am", "manifest")
    done = box.terminal("apply-ccg", "--model", "haiku")
    assert done.status == 0 and "WARNING" not in done.out and "No real key" not in done.out
