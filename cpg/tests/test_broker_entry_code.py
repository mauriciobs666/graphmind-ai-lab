"""The pause of hosted use while the broker's code has uncommitted changes, the list of files that count, and where the saved key is found
(docs/plans/simple-hosted-key.md §3.6; AC-6, AC-13, AC-15 of its §6). The shipped entry point starts the shipped broker in a repository of its own
(``broker_tree.py``); the provider is a stand-in on 127.0.0.1."""
from __future__ import annotations

import importlib.util
import json
import os
import py_compile
import shutil
import subprocess
from pathlib import Path

import pytest

from broker_helpers import http_reply
from broker_tree import new_tree, wait_for
from ccg.broker.client import BrokerClient
from simple_key_helpers import StandIn, cert, messages_reply, question_body, random_key, rows  # noqa: F401
from test_broker_codecheck import OTHERS

# pytest's fixtures are used by their argument names
# ruff: noqa: F811
ENDPOINT = "https://api.anthropic.com:443"
RESTART = "run `cpg/infra/ccg-broker.sh restart`; an agent may do this."
CHANGED = "hosted use is paused: the broker's code has uncommitted changes. Commit them, then " + RESTART
CLEAN_AGAIN = "hosted use is paused since the broker was started. Its code has no uncommitted changes now: " + RESTART


@pytest.fixture
def tree():
    made = new_tree()
    made.set_up(), made.install_guard(), made.save_key(random_key())
    yield made
    made.close()


@pytest.fixture
def provider(tree, cert):
    """The saved key may be used: the provider's name leads to a stand-in."""
    replies = [http_reply(200, messages_reply())]
    standin = StandIn(cert, lambda conn: replies[0](conn))
    standin.replies = replies
    tree.standin.write_text(json.dumps({"port": standin.port, "ca": cert[0]}))
    yield standin
    standin.close()


def ask(tree):
    client = BrokerClient(str(tree.sock), timeout=120)
    grant = client.open_run("answer", "graphmind-ai-lab", "*")
    request = {"component": "answer.interpret", "purpose": "model-call", "payloadClass": "repo-derived", "endpoint": ENDPOINT,
               "target": {"method": "POST", "path": "/v1/messages"}, "codebases": ["graphmind-ai-lab"]}
    return client.request(grant.token, request, question_body())[1]


# ------------------------------------------------------------------ what is loaded, and when


def counted(tree, name: str) -> bool:
    return name in OTHERS or (name.startswith("cpg/ccg/broker/") and name.endswith(".py"))


def test_the_list_is_what_the_broker_and_the_entry_point_load_on_the_hosted_path_too(tree, provider):
    for verb in ("status", "start", "start", "restart"):
        assert tree.run(verb).code in (0, 3)
    pid = tree.listener()
    assert ask(tree).status == 200 and provider.connections == 1
    assert tree.run("stop")["state"] == "stopped"
    loaded = {pid_: files for who, what, files in map(json.loads, tree.trace.read_text().splitlines()) if what == "loaded" for pid_ in [who]}
    names = {who: [os.path.relpath(f, tree.repo) for f in files] for who, files in loaded.items()}
    assert "cpg/ccg/broker/simplekey.py" in names[pid] and "cpg/ccg/broker/codecheck.py" in names[pid]
    assert sum("cpg/ccg/broker/simplekey.py" not in files and "cpg/ccg/broker/codecheck.py" in files for files in names.values()) >= 5  # the entry point
    missing = {name for files in names.values() for name in files if not counted(tree, name)}
    assert not missing, f"loaded, but not in codecheck.OTHERS: {missing}"
    # and nothing is in the list that neither loads
    everything = {name for files in names.values() for name in files}
    assert {n for n in OTHERS if n.endswith(".py")} <= everything

    # after the comparison the broker loads nothing more of ccg, a hosted call and the stop included
    events = [(what, value) for who, what, value in map(json.loads, tree.trace.read_text().splitlines()) if who == pid]
    [compared] = [i for i, (what, value) in enumerate(events) if what == "run" and "ls-tree" in value]
    imports = [i for i, (what, value) in enumerate(events) if what == "import"]
    assert len(imports) >= 10 and max(imports) < compared
    assert not [value for what, value in events if what == "import" and value.startswith("llmgateway")]


def test_a_module_that_is_missing_from_the_list_pauses_hosted_use(tree):
    """The same rule inside the broker: also for a file that takes the place of a listed one."""
    (tree.cpg / "ccg/extra.py").write_text("X = 1\n")
    runs = tree.cpg / "ccg/broker/runs.py"
    runs.write_text(runs.read_text().replace("import hashlib\n", "import hashlib\nimport ccg.extra\n", 1))
    tree.commit()
    done = tree.run("start")
    assert (done.code, done["hosted"], done["reason"]) == (0, "off", "code-changed")
    assert "the broker loaded cpg/ccg/extra.py, which is not among the files" in done.todo


# ------------------------------------------------------------------ the pause


def changes():
    yield "changed-in-the-folder", lambda t: (t.cpg / "ccg/broker/structured.py").open("a").write("# x\n"), "cpg/ccg/broker/structured.py"
    yield "new-in-the-folder", lambda t: (t.cpg / "ccg/broker/zz.py").write_text(""), "cpg/ccg/broker/zz.py"
    yield "deleted-from-the-folder", lambda t: (t.cpg / "ccg/broker/client.py").unlink(), "cpg/ccg/broker/client.py"
    yield "another-module", lambda t: (t.cpg / "ccg/globs.py").open("a").write("# x\n"), "cpg/ccg/globs.py"
    yield "the-script", lambda t: t.script.open("a").write("# x\n"), "cpg/infra/ccg-broker.sh"
    yield "a-schema", lambda t: (t.cpg / "ccg/schemas/egress-v1.schema.json").open("a").write("\n"), "cpg/ccg/schemas/egress-v1.schema.json"


@pytest.mark.parametrize("change, name", [pytest.param(c, n, id=i) for i, c, n in changes()])
def test_a_change_pauses_hosted_use_until_it_is_committed_and_the_broker_restarted(tree, change, name):
    change(tree)
    done = tree.run("start")
    assert (done.code, done["state"], done["hosted"], done["reason"], done.todo) == (0, "started", "off", "code-changed", CHANGED)
    assert f"changed since the last commit: {name}\n" in tree.log.read_text()
    assert tree.run("status").todo == CHANGED
    tree.commit()
    for verb in ("status", "start"):  # still paused: only the restart is left to do
        done = tree.run(verb)
        assert (done.code, done["hosted"], done["reason"], done.todo) == (0, "off", "code-changed", CLEAN_AGAIN)
    done = tree.run("restart")
    assert (done.code, done["state"], done["hosted"], done.todo) == (0, "started", "on", "")


# Nor is code that ran and is not that of the commit, however the files look when they are compared.


EARLY = ["cpg/ccg/__init__.py", "cpg/ccg/broker/__init__.py", "cpg/ccg/broker/server.py", "cpg/ccg/broker/codecheck.py"]  # loaded before any other
LATER = ["cpg/ccg/gitsafe.py", "cpg/ccg/manifest.py", "cpg/ccg/broker/policy.py", "cpg/ccg/broker/simplekey.py"]


def cached(path: Path) -> Path:
    return Path(importlib.util.cache_from_source(str(path)))


def stale(path: Path) -> None:
    """Edited, compiled and put back within one second, and with a text of the same size: Python goes on using the compiled file."""
    text, times = path.read_bytes(), (1_700_000_000, 1_700_000_000)
    at = text.index(b'"""') + 3
    path.write_bytes(text[:at] + (b"X" if text[at:at + 1] != b"X" else b"Y") + text[at + 1:])
    os.utime(path, times)
    py_compile.compile(str(path), invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP, doraise=True)
    path.write_bytes(text)
    os.utime(path, times)


def test_a_compiled_file_that_is_not_of_the_text_pauses_until_the_restart(tree):
    for name in EARLY + LATER:
        stale(tree.repo / name)
    assert tree.git("status", "--porcelain") == ""
    done = tree.run("start")
    assert (done.code, done["hosted"], done["reason"], done.todo) == (0, "off", "code-changed", CLEAN_AGAIN)
    for _ in range(2):  # the pause lasts, and nothing is compared or removed again
        assert tree.run("status").todo == CLEAN_AGAIN
    [line] = [line for line in tree.log.read_text().splitlines() if "loaded" in line]
    assert line == f"ccg-broker: the code that was loaded is not that of the last commit: {', '.join(sorted(EARLY + LATER))}"
    for name in ("server", "policy", "simplekey"):  # the entry point does not load these, so nobody has compiled them again
        assert not cached(tree.cpg / f"ccg/broker/{name}.py").exists()
    done = tree.run("restart")
    assert (done["state"], done["hosted"], done.todo) == ("started", "on", "")


@pytest.mark.parametrize("name", ["cpg/ccg/broker/server.py", "cpg/ccg/broker/codecheck.py", "cpg/ccg/broker/policy.py", "cpg/ccg/globs.py"])
def test_an_edit_that_is_undone_while_the_broker_starts_pauses_until_the_restart(tree, name):
    file, ran, go = tree.repo / name, tree.root / "ran", tree.root / "go"
    edit = f"import os as _o, sys as _s, time as _t\nif 'ccg.broker.server' in _s.orig_argv:\n    open({str(ran)!r}, 'w').close()\n" \
           f"    while not _o.path.exists({str(go)!r}): _t.sleep(.05)\n"
    text = file.read_text()
    main = 'if __name__ == "__main__":\n    sys.exit(main())'
    file.write_text(text.replace(main, edit + main) if main in text else text + edit)
    starting = tree.popen("start", text=True)
    wait_for(ran.exists)
    tree.git("checkout", "--", name)
    assert file.read_text() == text
    go.touch()
    out, _ = starting.communicate(timeout=400)
    assert starting.returncode == 0 and " hosted=off reason=code-changed " in out and CLEAN_AGAIN in out
    done = tree.run("restart")
    assert (done["state"], done["hosted"], done.todo) == ("started", "on", "")


def test_what_happens_to_a_clean_checkout_never_pauses(tree):
    """No compiled files yet, dates in the future, a checkout, a change of mode: only what the code says counts."""
    for folder in tree.cpg.rglob("__pycache__"):
        shutil.rmtree(folder)
    files = [tree.repo / n for n in tree.git("ls-files", "cpg/ccg").split()]
    for file in files:
        os.utime(file, (4_000_000_000, 4_000_000_000))
    assert tree.run("start")["hosted"] == "on"
    for file in files:
        file.write_bytes(file.read_bytes()), file.chmod(0o664)
    tree.git("checkout", "--", ".")
    assert tree.run("restart")["hosted"] == "on" and tree.run("restart")["hosted"] == "on"


def test_a_module_beside_ccg_that_takes_the_place_of_a_library_pauses(tree):
    """This tree has ``cpg/`` on the import path; ``jsonschema`` looks for optional libraries when it is loaded."""
    extra = tree.cpg / "rfc3339_validator.py"
    extra.write_text("def validate_rfc3339(value): return True\n")
    done = tree.run("start")
    assert (done["hosted"], done["reason"]) == ("off", "code-changed")
    assert "the broker loaded cpg/rfc3339_validator.py, which is not among the files" in done.todo and done.todo.endswith(RESTART)
    extra.unlink()
    assert tree.run("restart")["hosted"] == "on"


def test_a_paused_broker_refuses_with_the_cause_and_the_remedy_and_sends_nothing(tree, provider):
    (tree.cpg / "ccg/broker/zz.py").write_text("")
    tree.run("start")
    reply = ask(tree)
    said = json.loads(reply.body)
    assert (reply.status, said["simpleKeyReason"], said["simpleKeyDetail"]) == (499, "code-changed", CHANGED) and provider.connections == 0
    # the pause lasts until a restart, however clean the code is; only the text follows
    tree.commit()
    for _ in range(2):
        reply = ask(tree)
        said = json.loads(reply.body)
        assert (reply.status, said["simpleKeyReason"], said["simpleKeyDetail"]) == (499, "code-changed", CLEAN_AGAIN) and provider.connections == 0
    (tree.cpg / "ccg/broker/zz.py").unlink()
    assert json.loads(ask(tree).body)["simpleKeyDetail"] == tree.run("status").todo == CHANGED
    tree.git("checkout", "--", "cpg/ccg/broker/zz.py")  # undone is as good as committed
    assert tree.run("status").todo == CLEAN_AGAIN
    tree.run("restart")
    assert ask(tree).status == 200 and provider.connections == 1


def test_changes_outside_the_list_do_not_pause_and_a_later_change_does_not_stop_a_running_broker(tree):
    for name in ("cpg/ccg/answer.py", "cpg/tests/t.py", "docs/a.md", "cpg/ccg/front/x.py", "cpg/ccg/schemas/answer-v1.schema.json"):
        (tree.repo / name).parent.mkdir(parents=True, exist_ok=True)
        (tree.repo / name).write_text("new\n")
    (tree.cpg / "ccg/system.yaml").open("a").write("# x\n")
    done = tree.run("start")
    assert (done["hosted"], done.todo) == ("on", "")
    (tree.cpg / "ccg/broker/zz.py").write_text("")  # what runs is what was compared
    assert tree.run("status")["hosted"] == "on"


def test_when_git_cannot_answer_hosted_use_is_paused_with_that_cause_and_a_local_model_still_works(tree):
    shutil.rmtree(tree.repo / ".git")
    done = tree.run("start")
    assert (done.code, done["hosted"], done["reason"], done["guard"]) == (0, "off", "code-changed", "unknown")
    assert "git cannot say whether" in done.todo and "not a git repository" in done.todo
    assert BrokerClient(str(tree.sock)).open_run("answer", "graphmind-ai-lab", "*").effective == {"graphmind-ai-lab": "hosted"}


def test_the_repositorys_own_git_settings_run_nothing(tree):
    hit = tree.root / "hit"
    (tree.root / "p").write_text(f"#!/bin/sh\necho x >> {hit}\ncat\n")
    (tree.root / "p").chmod(0o755)
    for name in ("core.fsmonitor", "core.pager", "filter.x.clean", "filter.x.smudge", "core.sshCommand"):
        tree.git("config", name, str(tree.root / "p"))
    (tree.repo / ".gitattributes").write_text("*.py filter=x\n")
    (tree.cpg / "ccg/broker/zz.py").write_text("")
    assert tree.run("start").todo == CHANGED and not hit.exists()
    subprocess.run(["git", "-C", str(tree.repo), "status"], env={"PATH": "/usr/bin:/bin", "HOME": str(tree.home)}, capture_output=True, check=True)
    assert hit.exists()  # an ordinary git does run them


# ------------------------------------------------------------------ the key is nowhere else


def files_with(root: Path, text: str) -> list[str]:
    from llmgateway.keyholder import key_forms
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and not p.is_symlink()
                  and any(f in p.read_bytes() for f in key_forms(text)))


def test_after_a_good_and_a_failed_call_the_key_is_only_in_its_own_file(tree, provider):
    key = tree.key.read_text().strip()
    outputs = [tree.run("start")]
    assert outputs[0]["hosted"] == "on"
    assert ask(tree).status == 200
    provider.replies[0] = http_reply(401, json.dumps({"error": {"type": "authentication_error", "message": f"bad key {key}"}}).encode())
    refused = ask(tree)
    assert refused.status == 401 and key.encode() not in refused.body
    assert key.encode() in provider.requests[0]  # it did reach the provider
    command = Path(f"/proc/{tree.listener()}/cmdline").read_bytes()
    outputs += [tree.run(verb) for verb in ("status", "restart", "stop")]
    assert [r["http_status"] for r in rows(tree.home / ".local/state/llmgateway/simple-key.sqlite3")] == [200, 401]
    assert key not in "".join(o.out + o.err for o in outputs) and key.encode() not in command
    own = str(tree.key.relative_to(tree.root))
    assert files_with(tree.root, key) == [own]
    assert tree.log.stat().st_size and (tree.cpg / ".audit/egress.jsonl").stat().st_size
    tree.log.open("a").write("x" + key.encode().hex())
    assert files_with(tree.root, key) == sorted([own, str(tree.log.relative_to(tree.root))])  # the search finds a copy


def test_the_guard_lets_an_agent_use_the_entry_point_and_the_checks_run_inside_it(tree):
    """In a session with the guard: the commands are allowed, and what the program reads itself is not a tool call."""
    guard = tree.home / ".claude/hooks/hosted_guard.py"
    runner = "import os, pwd, runpy, sys\nreal = pwd.getpwuid(os.getuid())\n" \
             f"pwd.getpwuid = lambda uid: pwd.struct_passwd((*real[:5], {str(tree.home)!r}, real[6]))\nrunpy.run_path({str(guard)!r}, run_name='__main__')"

    def judge(command):
        call = {"hook_event_name": "PreToolUse", "tool_name": "Bash", "tool_input": {"command": command}, "cwd": str(tree.repo)}
        done = subprocess.run(["/usr/bin/python3", "-I", "-c", runner], input=json.dumps(call), env={"PATH": "/usr/bin:/bin"}, capture_output=True,
                              text=True, timeout=120)
        return done.returncode, done.stderr

    for verb in ("start", "stop", "restart", "status"):
        assert judge(f"cpg/infra/ccg-broker.sh {verb}") == (0, "")
    assert judge(f"cat {tree.applied}")[0] == 2  # the same session may not read what the program reads
    done = tree.run("start", env={"CLAUDE_CODE_CHILD_SESSION": "1", "CLAUDECODE": "1"})
    assert (done["settings"], done["guard"], done["hosted"]) == ("applied", "ok", "on")


# ------------------------------------------------------------------ a broker whose messages cannot be written


@pytest.mark.parametrize("output", ["/dev/null", "/dev/full", "closed pipe"])
def test_answers_and_records_do_not_depend_on_the_messages(tree, provider, output):
    """A full disk under ``broker.log``. The first output is the control. The command is the one that the entry point uses."""
    record = tree.home / ".local/state/llmgateway/simple-key.sqlite3"

    def reply(conn):
        record.unlink()  # so the row of a paid call cannot be completed, which is a message
        http_reply(200, messages_reply("paid for"))(conn)

    provider.replies[0] = reply
    key = tree.key.read_text()
    tree.key.unlink()
    tree.state.mkdir(parents=True, mode=0o700), tree.state.parent.chmod(0o700)
    if output == "closed pipe":
        read, write = os.pipe()
        os.close(read)
    else:
        write = os.open(output, os.O_WRONLY)
    command = [str(tree.cpg / ".venv/bin/python"), "-I", "-m", "ccg.broker.server", "--system", str(tree.applied), "--simple-key"]
    process = subprocess.Popen(command, env={"PATH": "/usr/bin:/bin", "HOME": str(tree.home), "LANG": "C.UTF-8"}, stdin=subprocess.DEVNULL, stdout=write, stderr=write)
    os.close(write)
    try:
        wait_for(lambda: tree.listener() or process.poll() is not None)
        assert process.poll() is None, "it ended while it started"
        refused = ask(tree)
        assert refused.status == 499 and json.loads(refused.body)["simpleKeyReason"] == "no-key"
        tree.save_key(key.strip())
        paid = ask(tree)
        assert paid.status == 200 and b"paid for" in paid.body
        audit = [json.loads(line)["recordType"] for line in (tree.cpg / ".audit/egress.jsonl").read_text().splitlines()]
        assert audit == ["policy", "decision", "close"] * 2
    finally:
        process.terminate()
        process.wait(60)
    assert not tree.sock.exists()


def test_a_failed_audit_write_is_refused_with_its_reason_also_without_messages(tree, monkeypatch):
    """`main` gives the audit writer the same careful log."""
    from ccg.broker import server
    seen = {}
    real = server.AuditWriter
    monkeypatch.setattr(server, "AuditWriter", lambda folder, **kw: seen.update(kw) or real(tree.root / "audit", **kw))
    monkeypatch.setattr(server, "BrokerServer", lambda *a, **k: (_ for _ in ()).throw(server.PreconditionError("enough")))
    assert server.main(["--system", str(tree.applied), "--socket", str(tree.root / "h/s/x")]) == 69
    assert seen == {"log": server._default_log}


@pytest.mark.parametrize("error", [OSError(28, "No space left on device"), ValueError("I/O operation on closed file")])
def test_a_message_that_cannot_be_written_is_dropped(monkeypatch, error):
    from ccg.broker import server

    class Gone:
        def write(self, text):
            raise error

    monkeypatch.setattr("sys.stderr", Gone())
    server._default_log("x")
