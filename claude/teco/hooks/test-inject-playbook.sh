#!/usr/bin/env bash
# test-inject-playbook.sh — stdin test of teco's playbook hook: the wrapper
# claude/teco/hooks/inject-playbook.sh, the core claude/scripts/inject-playbook.sh
# and claude/teco/playbooks/selectors.tsv (plan claude/docs/plans/teco-prompt-split.md
# sections 9 and 10).
#
#   claude/teco/hooks/test-inject-playbook.sh             # test the shipped files
#   claude/teco/hooks/test-inject-playbook.sh --mutants   # also require every mutant red
# Exit: 0 all green (and every mutant red) · 1 a failure · 2 setup error.
# Needs: bash, python3.
#
# The three files run from copies in a throwaway sandbox, next to FIXTURE
# playbooks, with a temporary HOME and XDG_STATE_HOME: the real playbooks and
# ~/.local/state are never read or written. Mutants edit the copies only, and a
# mutant whose edit does not apply exactly once is a failure.
#
# NOT covered (needs a live model and the harness, plan section 10): hook
# registration and the `if` pre-filter, deny winning over the guard hooks'
# allow/ask, what the harness passes as transcript_path to a subagent.
set -uo pipefail
command -v python3 >/dev/null 2>&1 || { echo "SETUP ERROR: python3 not installed" >&2; exit 2; }
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"

exec python3 -I - "$HERE" "$@" <<'PY'
import itertools, json, os, shutil, subprocess, sys, tempfile

HERE = sys.argv[1]
CLAUDE = os.path.abspath(os.path.join(HERE, "..", ".."))
FILES = {
    "core": "scripts/inject-playbook.sh",
    "wrapper": "teco/hooks/inject-playbook.sh",
    "selectors": "teco/playbooks/selectors.tsv",
}
NAMES = ["integration-commit", "ledger", "ccg-impact-brief", "mutation-testing", "delegate-recovery"]
ids = itertools.count(1)

def heading(name):
    return "# Fixture heading %s" % name

def fixture(name, pad=0):
    text = "%s\n\nTechnique text." % heading(name)
    if pad:
        text += "x" * (pad - len(text))
    return "---\nname: frontmatter-%s\n---\n%s\n" % (name, text)

class Env:
    """One sandbox: copies of the shipped files, fixture playbooks, state, transcript."""
    def __init__(self, root):
        self.dir = tempfile.mkdtemp(dir=root)
        for rel in FILES.values():
            dst = os.path.join(self.dir, "claude", rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy(os.path.join(root, "src", rel), dst)
        self.books = os.path.join(self.dir, "claude/teco/playbooks")
        for name in NAMES:
            self.book(name, fixture(name))
        self.state = os.path.join(self.dir, "state")
        self.transcript = os.path.join(self.dir, "s1.jsonl")
        open(self.transcript, "w").close()
        self.hook = os.path.join(self.dir, "claude", FILES["wrapper"])
        self.rearm = None

    def book(self, name, text):
        with open(os.path.join(self.books, name + ".md"), "w") as fh:
            fh.write(text)

    def environ(self):
        env = {"PATH": os.environ["PATH"], "HOME": self.dir, "XDG_STATE_HOME": self.state}
        if self.rearm:
            env["TECO_PLAYBOOK_REARM_N"] = str(self.rearm)
        return env

    def start(self, stdin):
        proc = subprocess.Popen([self.hook], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, env=self.environ(), text=True)
        proc.stdin.write(stdin)
        proc.stdin.close()
        return proc

    def finish(self, proc):
        out, err = proc.stdout.read(), proc.stderr.read()
        code = proc.wait(timeout=20)
        proc.stdout.close(); proc.stderr.close()
        assert code == 0 and not err, "exit %s, stderr %r" % (code, err)
        if not out:
            return None
        spec = json.loads(out)["hookSpecificOutput"]
        assert spec["hookEventName"] == "PreToolUse" and spec["permissionDecision"] == "deny", spec
        return spec["permissionDecisionReason"]

    def raw(self, stdin):
        return self.finish(self.start(stdin))

    def payload(self, tool, tool_input, agent_type="teco", agent_id=None, transcript="", tuid=None):
        tuid = tuid or "toolu_%06d" % next(ids)
        data = {"hook_event_name": "PreToolUse", "session_id": "s1", "cwd": self.dir,
                "tool_name": tool, "tool_input": tool_input, "tool_use_id": tuid}
        if agent_type:
            data["agent_type"] = agent_type
        if agent_id:
            data["agent_id"] = agent_id
        if transcript is not None:
            data["transcript_path"] = transcript or self.transcript
        # As in a real transcript, the tool_use (same id) precedes the hook.
        self.log(self.transcript, {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": tuid, "name": tool, "input": tool_input}]}})
        return tuid, json.dumps(data)

    def call(self, tool, tool_input, **kw):
        tuid, stdin = self.payload(tool, tool_input, **kw)
        return Reply(tuid, self.raw(stdin))

    def batch(self, calls):
        """Same-instant hook processes."""
        made = [self.payload(*c) for c in calls]
        procs = [self.start(stdin) for _, stdin in made]
        return [Reply(m[0], self.finish(p)) for m, p in zip(made, procs)]

    def log(self, path, entry):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a") as fh:
            fh.write(json.dumps(entry) + "\n")

    def result(self, reply, agent_id=None):
        path = self.transcript
        if agent_id:
            path = os.path.join(self.dir, "s1", "subagents", "agent-%s.jsonl" % agent_id)
        self.log(path, {"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": reply.tuid, "content": "x"}]}})

    def session_start(self, source, agent_type="teco"):
        return self.raw(json.dumps({"hook_event_name": "SessionStart", "source": source,
                                    "session_id": "s1", "agent_type": agent_type}))

    def markers(self, who="s1"):
        path = os.path.join(self.state, "graphmind-ai-lab/teco-playbooks", who)
        return sorted(os.listdir(path)) if os.path.isdir(path) else []

class Reply:
    def __init__(self, tuid, reason):
        self.tuid, self.reason = tuid, reason
    @property
    def kind(self):
        if self.reason is None:
            return "pass"
        if "sibling of a denied call: revise and reissue" in self.reason:
            assert "# Fixture" not in self.reason, "sibling carries a playbook"
            return "sibling"
        return "counted"
    @property
    def books(self):
        return [n for n in NAMES if self.reason and heading(n) in self.reason]

def bash(cmd):   return ("Bash", {"command": cmd})
def agent(kind, prompt): return ("Agent", {"subagent_type": kind, "prompt": prompt})
def edit(path, tool="Edit"): return (tool, {"file_path": path})
SEND = ("SendMessage", {"to": "a1", "message": "status?"})
COMMIT = bash("git commit -m x -- a.md")
LEDGER = edit("/r/docs/plans/x-coordination.md")
CCG_OK = "CPG: cpg_x, built 2026-01-01, fresh."
CODE = "Implement the retry, suite green."       # code change, neither clause
# The stamp line of the `ccg` renderers, format copied from the emitting line
# (cpg/ccg/render/text.py and markdown.py); the cell below holds them to it.
STAMP_SOURCE = ("f\"Snapshot {doc['stamp']['snapshotId']}, verdict log offset "
                "{doc['stamp']['verdictLogOffset']}.\"")
RENDERED = "Snapshot %s, verdict log offset %d." % ("0123456789abcdef" * 2, 17)
BOTH = CODE + " no CPG found"                    # ccg satisfied, mutation missing
CONFORMING = CODE + " no CPG found. Mutation-test it."

CELLS = []
def cell(fn):
    CELLS.append(fn)
    return fn

def expect(reply, kind, books=None):
    assert reply.kind == kind, "expected %s, got %s: %r" % (kind, reply.kind, (reply.reason or "")[:120])
    if books is not None:
        assert reply.books == books, "expected playbooks %s, got %s" % (books, reply.books)

@cell
def denial_carries_heading_and_own_wording(new):
    for name, call, words in [
            ("integration-commit", COMMIT, "reissue the commit in its path-limited form"),
            ("ledger", LEDGER, "confirm placement"),
            ("ccg-impact-brief", agent("architect", CODE), "then re-dispatch"),
            ("mutation-testing", agent("coder", BOTH), "Add the mutation clause"),
            ("delegate-recovery", SEND, "Send the message again")]:
        r = new().call(*call)
        expect(r, "counted", [name])
        assert r.reason.startswith("teco playbook %s (" % name), r.reason[:80]
        assert words in r.reason, "%s lacks its instruction" % name
        assert r.reason.rstrip().split("\n")[-1].find(words) >= 0, "instruction is not last"
        assert "unchanged" not in r.reason and "frontmatter-" not in r.reason
        predicate = name in ("ccg-impact-brief", "mutation-testing")
        assert ("(held until the brief contains " in r.reason) == predicate
        assert ("(delivered once):" in r.reason) != predicate
    r = new().call(*agent("architect", CODE))
    for token in ("Snapshot <id>, verdict log offset <n>.", "snapshotId", "ccg unavailable: <reason>", "anchor-ambiguous", "anchor-unresolved",
                  "CPG: <graph>, built <date>", "no CPG found"):
        assert token in r.reason, "token %s not named" % token

@cell
def second_identical_event_is_silent(new):
    for call in (COMMIT, LEDGER, SEND):
        env = new()
        first = env.call(*call)
        expect(first, "counted")
        env.result(first)
        expect(env.call(*call), "pass")
        expect(env.call(*call), "pass")

@cell
def guard_silences_everyone_but_teco(new):
    env = new()
    for kw in ({"agent_type": "coder", "agent_id": "a9"}, {"agent_type": "Explore"}, {"agent_type": None}):
        expect(env.call(*COMMIT, **kw), "pass")
    assert env.markers() == [] and env.markers("a9") == []
    expect(env.call(*COMMIT), "counted")

@cell
def non_triggers_are_silent(new):
    env = new()
    for call in [bash("echo hello"), bash("git status"), bash("git log --oneline"),
                 bash("cat docs/plans/x-coordination.md"),
                 bash("sed -n 1,5p docs/plans/x-coordination.md"),
                 bash("grep -n U1 docs/plans/x-coordination.md 2>/dev/null"),
                 bash("echo '-> see x-coordination.md'"),
                 bash("python3 -c \"print(open('x-coordination.md').read())\""),
                 bash("echo x >> notes.md"), edit("/r/docs/plans/x.md"),
                 ("Read", {"file_path": "/r/x-coordination.md"}),
                 agent("analyst", CODE), agent("devops", CODE)]:
        expect(env.call(*call), "pass")
    assert env.markers() == []

@cell
def selectors_match_each_write_shape(new):
    f = "docs/plans/x-coordination.md"
    for cmd in ["sed -i 's/a/b/' " + f, "sed -E -i.bak s/a/b/ " + f, "echo r >> " + f,
                "printf r | tee -a " + f, "cat > " + f + " <<'EOF'\nr\nEOF",
                "cat <<'EOF' > " + f + "\nr\nEOF",
                "python3 - <<'EOF'\np.write_text(s)\n# " + f + "\nEOF",
                "python3 -c \"open('" + f + "', 'w')\""]:
        expect(new().call(*bash(cmd)), "counted", ["ledger"])
    for cmd in ["git commit -m x", "git -C /r commit -m x", "cd . && git commit -F - -- a"]:
        expect(new().call(*bash(cmd)), "counted", ["integration-commit"])
    expect(new().call(*edit("/r/" + f, "Write")), "counted", ["ledger"])
    for kind in ("coder", "tdd-engineer", "frontend-engineer"):
        r = new().call(*agent(kind, CODE))
        expect(r, "counted", ["ccg-impact-brief", "mutation-testing"])
        assert r.reason.index(heading("ccg-impact-brief")) < r.reason.index(heading("mutation-testing"))
    expect(new().call(*agent("architect", CODE)), "counted", ["ccg-impact-brief"])

@cell
def conforming_brief_passes_with_no_denial_or_marker(new):
    env = new()
    for token in ("snapshotId: 4f2a", "ccg unavailable: not-built", "anchor-ambiguous: pick one of these",
                  "anchor-unresolved; candidates below", CCG_OK, "No CPG found"):
        expect(env.call(*agent("architect", token)), "pass")
    for brief in (CONFORMING, CODE + " snapshotId 1. MUTATE the argument."):
        expect(env.call(*agent("coder", brief)), "pass")
    assert env.markers() == []
    expect(env.call(*agent("architect", "CPG: fresh, I think")), "counted", ["ccg-impact-brief"])

@cell
def rendered_stamp_line_passes(new):
    for name in ("text.py", "markdown.py"):
        source = load(os.path.join(CLAUDE, "..", "cpg", "ccg", "render", name))
        assert STAMP_SOURCE in source, "%s no longer prints this stamp line" % name
    env = new()
    for brief in (RENDERED, "Impact answer:\n\n" + RENDERED + "\nCode views used:"):
        expect(env.call(*agent("architect", brief)), "pass")
    assert env.markers() == []

@cell
def snapshot_in_prose_is_held(new):
    for brief in ("Take a snapshot of the repo first.", "Snapshot <id>, verdict log offset <n>.",
                  "Snapshot 4f2a, verdict log offset 3."):
        expect(new().call(*agent("architect", brief)), "counted", ["ccg-impact-brief"])

@cell
def no_code_brief_has_no_mutation_hold(new):
    env = new()
    expect(env.call(*agent("coder", "Summarize the README and reply ok. no CPG found")), "pass")
    assert env.markers() == []

@cell
def code_brief_without_mutation_is_held(new):
    expect(new().call(*agent("coder", BOTH)), "counted", ["mutation-testing"])

@cell
def code_brief_matching_only_by_file_path_is_held(new):
    expect(new().call(*agent("coder", "Change the timeout in cpg/ccg/store.py. no CPG found")),
           "counted", ["mutation-testing"])

@cell
def sibling_without_result_retry_with_result(new):
    env = new()
    first = env.call(*COMMIT)
    expect(env.call(*COMMIT), "sibling")
    env.result(first)
    expect(env.call(*COMMIT), "pass")
    env = new()
    first = env.call(*agent("architect", CODE))
    env.result(first)                        # already there when the retry arrives
    second = env.call(*agent("architect", CODE))
    expect(second, "counted", ["ccg-impact-brief"])
    # the new denial is the stamped one: its batch mates are siblings again
    expect(env.call(*agent("architect", CODE)), "sibling")

@cell
def failing_brief_is_denied_up_to_the_cap_then_passes(new):
    env = new()
    for _ in range(3):
        r = env.call(*agent("architect", CODE))
        expect(r, "counted", ["ccg-impact-brief"])
        env.result(r)
    for _ in range(2):
        expect(env.call(*agent("architect", CODE)), "pass")

@cell
def stamped_id_without_result_passes_within_sibling_bound(new):
    env = new()
    expect(env.call(*COMMIT), "counted")
    got = sorted(r.kind for r in env.batch([COMMIT] * 5))
    assert got == ["pass"] + ["sibling"] * 4, got

@cell
def batch_of_four_both_classes_then_revised_passes(new):
    env = new()
    first = [env.call(*agent("coder", CODE)) for _ in range(4)]
    assert [r.kind for r in first] == ["counted"] + ["sibling"] * 3, [r.kind for r in first]
    assert first[0].books == ["ccg-impact-brief", "mutation-testing"]
    for r in first:
        env.result(r)
    second = [env.call(*agent("coder", CONFORMING)) for _ in range(4)]
    assert [r.kind for r in second] == ["pass"] * 4, [r.kind for r in second]
    # siblings did not use up the counted cap: two counted denials remain
    for _ in range(2):
        r = env.call(*agent("coder", CODE))
        expect(r, "counted", ["ccg-impact-brief", "mutation-testing"])
        env.result(r)
    expect(env.call(*agent("coder", CODE)), "pass")

@cell
def concurrent_processes_yield_one_stamped_denial(new):
    for _ in range(3):
        env = new()
        got = env.batch([COMMIT] * 4)
        assert sorted(r.kind for r in got) == ["counted"] + ["sibling"] * 3, [r.kind for r in got]
        winner = [r for r in got if r.kind == "counted"][0]
        with open(os.path.join(env.state, "graphmind-ai-lab/teco-playbooks/s1",
                               "integration-commit/denial-1/id")) as fh:
            assert fh.read() == winner.tuid

@cell
def missing_or_unreadable_transcript_passes(new):
    for path in (None, "/nonexistent/t.jsonl"):
        env = new()
        expect(env.call(*COMMIT, transcript=path), "counted")   # first delivery still happens
        expect(env.call(*COMMIT, transcript=path), "pass")

@cell
def compact_and_clear_rearm_resume_does_not(new):
    for source, again in (("compact", "counted"), ("clear", "counted"), ("resume", "pass"),
                          ("startup", "pass")):
        env = new()
        first = env.call(*COMMIT)
        env.result(first)
        assert env.session_start(source) is None
        expect(env.call(*COMMIT), again)
    env = new()
    env.result(env.call(*COMMIT))
    env.session_start("compact", agent_type="coder")
    expect(env.call(*COMMIT), "pass")

@cell
def delegated_teco_reads_its_subagent_transcript(new):
    env = new()
    first = env.call(*COMMIT, agent_id="ag1")
    expect(first, "counted")
    env.result(first, agent_id="ag1")           # not in transcript_path
    expect(env.call(*COMMIT, agent_id="ag1"), "pass")
    assert env.markers("ag1") == ["integration-commit"] and env.markers("s1") == []

@cell
def delegated_teco_rearms_on_the_nth_match(new):
    for n, setting in ((5, 5), (40, None)):
        env = new()
        env.rearm = setting
        got = []
        for _ in range(n + 2):
            r = env.call(*COMMIT, agent_id="ag1")
            env.result(r, agent_id="ag1")
            got.append(r.kind)
        assert got == ["counted"] + ["pass"] * (n - 1) + ["counted", "pass"], (n, got)
    env = new()                                   # first-order never re-arms by count
    env.rearm = 2
    env.result(env.call(*COMMIT))
    for _ in range(3):
        expect(env.call(*COMMIT), "pass")

@cell
def bad_input_and_missing_files_are_silent(new):
    env = new()
    for stdin in ("", "not json", "[1]", json.dumps({"agent_type": "teco"}),
                  json.dumps({"agent_type": "teco", "session_id": "s1", "hook_event_name": "PreToolUse",
                              "tool_name": "Bash", "tool_input": "git commit", "tool_use_id": "t"})):
        assert env.raw(stdin) is None, stdin
    os.remove(os.path.join(env.books, "integration-commit.md"))
    expect(env.call(*COMMIT), "pass")
    assert env.markers() == []
    os.remove(os.path.join(env.books, "mutation-testing.md"))     # the other row still delivers
    expect(env.call(*agent("coder", CODE)), "counted", ["ccg-impact-brief"])
    os.remove(os.path.join(env.books, "selectors.tsv"))
    expect(env.call(*SEND), "pass")

@cell
def over_size_playbook_is_refused(new):
    env = new()
    env.book("integration-commit", fixture("integration-commit", pad=9001))
    expect(env.call(*COMMIT), "pass")
    assert env.markers() == []
    env.book("integration-commit", fixture("integration-commit", pad=9000))
    r = env.call(*COMMIT)
    expect(r, "counted")
    assert len(r.reason) < 10000, len(r.reason)
    env = new()                                   # combined bodies stay under the limit
    for name in ("ccg-impact-brief", "mutation-testing"):
        env.book(name, fixture(name, pad=5000))
    r = env.call(*agent("coder", CODE))
    expect(r, "counted", ["ccg-impact-brief"])
    assert env.markers() == ["ccg-impact-brief"]

@cell
def works_through_the_deployment_symlink(new):
    env = new()
    os.makedirs(os.path.join(env.dir, ".claude/agents"))
    os.symlink(os.path.join(env.dir, "claude/teco"), os.path.join(env.dir, ".claude/agents/teco"))
    env.hook = os.path.join(env.dir, ".claude/agents/teco/hooks/inject-playbook.sh")
    expect(env.call(*COMMIT), "counted", ["integration-commit"])

@cell
def commit_selector_takes_global_options_only(new):
    for cmd in ["git -c core.editor=true commit -m x", "git --no-pager commit", "git -P commit",
                'git -C "/a b" commit -m x', "git -C '/a b' -c k=v commit",
                'git -c user.name="A B" commit', "git --git-dir /r/.git --work-tree=/r commit",
                'git --git-dir="/a b/.git" commit']:
        r = new().call(*bash(cmd))
        assert r.books == ["integration-commit"], "missed: %s" % cmd
    env = new()
    for cmd in ["git log --grep commit", "git show commit", "git --no-pager log --grep=commit",
                "git -c k=v log --grep commit", "git -C /r diff commit"]:
        assert env.call(*bash(cmd)).kind == "pass", "matched: %s" % cmd

@cell
def delivered_playbook_does_not_use_the_size_budget(new):
    env = new()
    for name in ("integration-commit", "ledger"):
        env.book(name, fixture(name, pad=5000))
    first = env.call(*COMMIT)
    expect(first, "counted", ["integration-commit"])
    env.result(first)
    expect(env.call(*bash("git commit -m x -- a && echo r >> x-coordination.md")),
           "counted", ["ledger"])

@cell
def parse_error_in_core_never_blocks(new):
    env = new()
    path = os.path.join(env.dir, "claude", FILES["core"])
    text = load(path)
    assert text.count("set -uo pipefail\n") == 1
    with open(path, "w") as fh:
        fh.write(text.replace("set -uo pipefail\n", "set -uo pipefail\nif then\n"))
    for call in (COMMIT, LEDGER, SEND, bash("echo hi")):
        # run(), not start(): the broken core may exit before reading stdin
        proc = subprocess.run([env.hook], input=env.payload(*call)[1], capture_output=True,
                              text=True, env=env.environ(), timeout=20)
        assert "syntax error" in proc.stderr, "parse error was not planted: %r" % proc.stderr
        assert proc.returncode == 0 and not proc.stdout, \
            "exit %s, stdout %r" % (proc.returncode, proc.stdout)

# ── runner ──────────────────────────────────────────────────────────────────
def load(path):
    with open(path) as fh:
        return fh.read()

def run_suite(edits=()):
    """edits: (file key, old, new). Returns [(cell, message)] failures."""
    root = tempfile.mkdtemp()
    try:
        texts = {k: load(os.path.join(CLAUDE, rel)) for k, rel in FILES.items()}
        for key, old, new_text in edits:
            found = texts[key].count(old)
            if found != 1:
                raise LookupError("edit of %s matched %d times: %r" % (key, found, old))
            texts[key] = texts[key].replace(old, new_text)
        for key, rel in FILES.items():
            dst = os.path.join(root, "src", rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, "w") as fh:
                fh.write(texts[key])
            os.chmod(dst, 0o755)
        failures = []
        for fn in CELLS:
            try:
                fn(lambda: Env(root))
            except Exception as exc:
                failures.append((fn.__name__, "%s: %s" % (type(exc).__name__, str(exc)[:160])))
        return failures
    finally:
        shutil.rmtree(root, ignore_errors=True)

def tsv_row(playbook, column, value):
    for line in load(os.path.join(CLAUDE, FILES["selectors"])).splitlines():
        cols = line.split("\t")
        if cols[0] == playbook:
            old = line
            cols[column] = value(cols[column]) if callable(value) else value
            return ("selectors", old, "\t".join(cols))
    raise LookupError(playbook)

def core(old, new):
    return ("core", old, new)

def mutants():
    return [
        ("drop the guard",
         core('if data.get("agent_type") != agent:', 'if False:')),
        ("drop the dedupe",
         core('os.makedirs(marker, exist_ok=True)\n',
              'shutil.rmtree(marker, ignore_errors=True)\n    os.makedirs(marker, exist_ok=True)\n')),
        # check-then-create, with the window widened so the race is deterministic
        ("drop the atomic create",
         core('    try:\n        os.mkdir(path)\n        return True\n    except FileExistsError:\n        return False\n',
              '    if os.path.isdir(path):\n        return False\n    import time; time.sleep(0.5)\n'
              '    os.makedirs(path, exist_ok=True)\n    return True\n')),
        ("drop the sibling test",
         core('seen = has_result(data, denied)', 'seen = True')),
        ("drop the re-arm",
         core('shutil.rmtree(state, ignore_errors=True)', 'pass')),
        ("drop the ccg predicate", tsv_row("ccg-impact-brief", 4, "-")),
        ("drop the mutation predicate", tsv_row("mutation-testing", 4, "-")),
        ("drop the counted cap",
         core('COUNTED_MAX = 3 ', 'COUNTED_MAX = 99 ')),
        ("drop the sibling bound",
         core('SIBLING_MAX = 4 ', 'SIBLING_MAX = 99 ')),
        ("count siblings toward the cap",
         core('last >= COUNTED_MAX:',
              'last + sum(d.startswith("sibling-") for d in os.listdir(marker)) >= COUNTED_MAX:')),
        ("drop the mutation scope", tsv_row("mutation-testing", 5, "-")),
        ("narrow the scope to cue-only",
         tsv_row("mutation-testing", 5, lambda s: s.split("|\\b[\\w./-]+")[0])),
        ("4-batch needs a third round (revision held while siblings are on record)",
         core('            if data.get("agent_id"):\n',
              '            if conforms and os.path.isdir(os.path.join(marker, "sibling-1")):\n'
              '                result = sibling(marker)\n'
              '            if data.get("agent_id"):\n')),
        ("missing transcript reads as sibling",
         core('if seen is None:\n            return "pass"',
              'if seen is None:\n            return sibling(marker)')),
        ("sibling bound off by one",
         core('SIBLING_MAX = 4 ', 'SIBLING_MAX = 5 ')),
        ("ignore the subagent transcript",
         core('if data.get("agent_id"):\n        paths.append', 'if False:\n        paths.append')),
        ("drop the delegated count re-arm",
         core('if result == "pass" and os.path.getsize(path) >= rearm_n:', 'if False:')),
        ("wrapper execs the core",
         ("wrapper", '"$here/../../scripts/inject-playbook.sh" teco "$here/../playbooks"\nexit 0\n',
          'exec "$here/../../scripts/inject-playbook.sh" teco "$here/../playbooks"\n')),
        ("stamp predicate back to the JSON key only",
         tsv_row("ccg-impact-brief", 4, lambda s: s.replace(
             r"|\bsnapshot [0-9a-f]{32}, verdict log offset \d+", ""))),
        ("stamp predicate takes any snapshot",
         tsv_row("ccg-impact-brief", 4, lambda s: s.replace("(?i)", "(?i)snapshot|", 1))),
        ("commit selector back to -C only",
         tsv_row("integration-commit", 2, r"\bgit\s+(-C\s+\S+\s+)?commit\b")),
        ("delivered bodies use the size budget",
         core('                result = verdict(data, marker, predicated)\n'
              '                if result == "counted":       # only bodies that are sent use the budget\n'
              '                    size += len(text)\n',
              '                size += len(text)\n'
              '                result = verdict(data, marker, predicated)\n')),
    ]

failures = run_suite()
for name, message in failures:
    print("FAIL %s — %s" % (name, message))
print("%d cells, %d failed" % (len(CELLS), len(failures)))
ok = not failures
if "--mutants" in sys.argv[2:] and ok:
    survivors = 0
    listed = mutants()
    for label, edit_ in listed:
        try:
            red = run_suite([edit_])
        except LookupError as exc:
            print("mutant %s: DID NOT APPLY (%s)" % (label, exc)); survivors += 1
            continue
        if red:
            print("mutant %s: RED, killed by %s" % (label, ", ".join(n for n, _ in red)))
        else:
            print("mutant %s: SURVIVED" % label); survivors += 1
    print("%d mutants, %d not killed" % (len(listed), survivors))
    ok = survivors == 0
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
