#!/usr/bin/env bash
# test-guard-pool-capture.sh: tests for the pool-capture guard, claude/scripts/guard-pool-capture.sh,
# driven through its two wrappers with PreToolUse hook JSON on stdin.
# Run: bash claude/scripts/test-guard-pool-capture.sh   (exit 0 = all pass)
# The guard runs from copies inside a throwaway tree with its own keys.json and team key, so
# nothing of the live key list is read and no server is called. Needs python3.
set -uo pipefail
exec python3 - "$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)" <<'PY'
import json, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path

REPO = Path(sys.argv[1])
PREFIX = "mcp__falkor-chat-agent-team__"
CORE = "claude/scripts/guard-pool-capture.sh"
WRAPPERS = {"teco": "teco/hooks/guard-pool-capture.sh",
            "tico": "tico/hooks/guard-tico-pool-capture.sh"}

READ = """search_documents get_document list_documents get_document_history
get_document_deletion list_pending_document_updates list_document_updates
list_pending_matches list_matches search_messages read_messages list_channels
list_threads""".split()
CAPTURE = ["ingest_document", "ingest_documents"]
OTHER = """send_message create_thread create_channel delete_document confirm_document_update
reject_document_update recheck_document_update confirm_match reject_match recheck_match""".split()

OPTED_OUT = "this project does not feed the pool; do not retry"
OUTSIDE = "outside the team repository only reads and labelled captures"
BROKEN = "keys.json has no single true/false feeds_pool for DEV"
REPAIR = "`wi key pool DEV on|off`"
CYPHER = "mcp__cypher__query"
READ_HINT = "a graph read needs no `agent`"

passed = failed = 0


def check(label, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1
    else:
        failed += 1
        print(f"FAIL [{label}] {detail}"[:400])


WORK = Path(tempfile.mkdtemp(prefix="pool guard "))     # the space is deliberate
TEAM = WORK / "team"
KEYS = TEAM / "skills/work-items/keys.json"
AGENTS = WORK / "home/.claude/agents"

for rel in [CORE] + ["claude/" + w for w in WRAPPERS.values()]:
    (TEAM / rel).parent.mkdir(parents=True, exist_ok=True)
    if (REPO / rel).exists():
        shutil.copy2(REPO / rel, TEAM / rel)
AGENTS.mkdir(parents=True)
for agent in WRAPPERS:                                   # deployed as symlinks, as in ~/.claude
    (AGENTS / agent).symlink_to(TEAM / "claude" / agent)


def project(path, key="DEV", raw=None):
    (path / ".work-items").mkdir(parents=True, exist_ok=True)
    (path / ".work-items/project.json").write_text(
        raw if raw is not None else json.dumps({"key": key, "components": ["repo"]}))
    return path


def entry(key, feeds=True, **extra):
    e = {"key": key, "repo": key.lower(), "claimed": "2026-12-01", "feeds_pool": feeds}
    e.update(extra)
    return e


def write_keys(*entries, raw=None, path=KEYS):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(raw if raw is not None else json.dumps(list(entries), indent=2))


def default_keys(dev=True, team=True):
    write_keys(entry("GAL", team), entry("DEV", dev), entry("OUT", False))


project(TEAM, "GAL")
default_keys()
DEV = project(WORK / "scratch dev", "DEV")
OUT = project(WORK / "scratch out", "OUT")
PLAIN = WORK / "plain"
PLAIN.mkdir()


def payload(tool, tool_input, cwd):
    name = tool if tool.startswith("mcp__") else PREFIX + tool
    return json.dumps({
        "session_id": "8d0c6f0e-0000-4000-8000-000000000000",
        "transcript_path": "/tmp/t.jsonl", "cwd": str(cwd), "permission_mode": "default",
        "agent_id": "a1b2c3", "agent_type": "coder",
        "hook_event_name": "PreToolUse", "tool_name": name, "tool_input": tool_input,
        "tool_use_id": "toolu_01"})


def run(stdin, agent="teco", env=None, proc_cwd=None):
    """(decision, reason, returncode); decision is deny, none, or the raw output."""
    base = {"PATH": "/usr/bin:/bin", "HOME": str(WORK / "home")}
    base.update(env or {})
    try:                                        # 10 s: the hook's registered timeout
        p = subprocess.run([str(AGENTS / agent / "hooks" / Path(WRAPPERS[agent]).name)],
                           input=stdin, capture_output=True, text=True, env=base,
                           cwd=str(proc_cwd or WORK), timeout=10)
    except subprocess.TimeoutExpired:
        return "timeout", "no answer in 10 s", None
    if not p.stdout:
        return "none", p.stderr, p.returncode
    try:
        d = json.loads(p.stdout)["hookSpecificOutput"]
        assert d["hookEventName"] == "PreToolUse"
        return d["permissionDecision"], d["permissionDecisionReason"], p.returncode
    except Exception:
        return f"unreadable: {p.stdout!r}", p.stderr, p.returncode


def expect(label, want, tool, tool_input, cwd, *, reason=None, project_dir=True, env=None,
           agents=("teco", "tico"), stdin=None, proc_cwd=None):
    e = dict(env or {})
    if project_dir is True:
        e["CLAUDE_PROJECT_DIR"] = str(cwd)
    elif project_dir:
        e["CLAUDE_PROJECT_DIR"] = str(project_dir)
    for agent in agents:
        got, why, rc = run(stdin if stdin is not None else payload(tool, tool_input, cwd),
                           agent, e, proc_cwd)
        ok = got == want and rc == 0 and (reason is None or reason in why)
        check(f"{label} ({agent})", ok, f"want {want} {reason!r}; got {got} rc={rc}: {why}")


def capture(key="DEV", body="Fact: x\n"):
    return {"title": "t", "text": f"{body}Project: {key}\n", "produced_by": "coder"}


UNLABELLED = {"title": "t", "text": "Fact: x\nContext: y\n", "produced_by": "coder"}


def bulk(*docs):
    return {"items": list(docs)}


# ---- every tool of the real server is classified here, and falls in its row
src = (REPO / "falkor-chat/server/falkorchat/mcp.py").read_text()
served = re.findall(r"^@mcp\.tool\(.*\)\n(?:async )?def (\w+)", src, re.M)
decorators = len(re.findall(r"^@mcp\.tool", src, re.M))
check("mcp.py parsed", len(served) == decorators and served, f"{len(served)} of {decorators}")
classified = READ + CAPTURE + OTHER
check("every served tool is classified", set(served) <= set(classified),
      sorted(set(served) - set(classified)))
check("no classified tool is gone", set(classified) <= set(served),
      sorted(set(classified) - set(served)))

for tool in READ:
    expect(f"read {tool}, opted out", "none", tool, {}, OUT)
for tool in OTHER + ["purge_documents"]:
    expect(f"other {tool}, feeding project", "deny", tool, {}, DEV, reason=OUTSIDE)
    expect(f"other {tool}, team control", "none", tool, {}, TEAM)
expect("a read name on another server", "deny", "mcp__other__search_documents", {}, DEV)
expect("a capture name on another server", "deny", "mcp__other__ingest_document", capture(), DEV)

# ---- no project.json
expect("no project, unlabelled", "none", "ingest_document", UNLABELLED, PLAIN)
expect("no project, delete", "none", "delete_document", {}, PLAIN)

# ---- captures from a feeding project
expect("labelled", "none", "ingest_document", capture(), DEV)
expect("labelled, CRLF and trailing blank", "none", "ingest_document",
       {"text": "Fact: x\r\nProject: DEV \r\nmore\r\n"}, DEV)
for label, text in [("no line", UNLABELLED["text"]), ("another key", "Fact\nProject: GAL\n"),
                    ("longer key", "Project: DEVX\n"), ("mid line", "see Project: DEV\n"),
                    ("lower case", "project: dev\n")]:
    expect(f"unlabelled, {label}", "deny", "ingest_document", {"text": text}, DEV,
           reason="Project: DEV")
expect("label in the title only", "deny", "ingest_document",
       {"title": "Project: DEV", "text": "Fact: x"}, DEV, reason="Project: DEV")
for label, bad in [("no text", {}), ("text not a string", {"text": ["Project: DEV"]})]:
    expect(f"capture, {label}", "deny", "ingest_document", bad, DEV)
expect("bulk, all labelled", "none", "ingest_documents", bulk(capture(), capture()), DEV)
expect("bulk, second lacks the line", "deny", "ingest_documents",
       bulk(capture(), UNLABELLED), DEV, reason="Project: DEV")
expect("bulk, first lacks the line", "deny", "ingest_documents",
       bulk(UNLABELLED, capture()), DEV, reason="Project: DEV")
for label, bad in [("empty", bulk()), ("no items", {}), ("items a string",
                   {"items": json.dumps([capture()])}), ("item not an object", bulk("Project: DEV")),
                   ("item without text", bulk(capture(), {"title": "Project: DEV"}))]:
    expect(f"bulk, {label}", "deny", "ingest_documents", bad, DEV)
expect("control: unlabelled from the team repo", "none", "ingest_document", UNLABELLED, TEAM)
expect("control: unlabelled bulk from the team repo", "none", "ingest_documents",
       bulk(UNLABELLED), TEAM)

# worst case: the largest bulk the server accepts, all short lines; run() caps it at the
# hook's own 10 s timeout
huge = {"text": "\n" * 499_980 + "Project: DEV"}
expect("largest bulk", "none", "ingest_documents", bulk(*[huge] * 20), DEV, agents=("teco",))

# one very long line per document: an unanchored pattern would take quadratic time on these
for label, want, text in [("spaces then the label", "none", " " * 499_980 + "Project: DEV"),
                          ("label, spaces, then more", "deny", "Project: DEV" + " " * 499_980 + "x")]:
    expect(f"largest bulk, {label}", want, "ingest_documents", bulk(*[{"text": text}] * 20), DEV,
           agents=("teco",))

# ---- opted out: every entry for the key must say feeds_pool is true
expect("opted out, single", "deny", "ingest_document", capture("OUT"), OUT, reason=OPTED_OUT)
expect("opted out, bulk", "deny", "ingest_documents", bulk(capture("OUT")), OUT,
       reason=OPTED_OUT)
missing = entry("DEV")
del missing["feeds_pool"]
for label, entries in [
        ('string "false"', [entry("DEV", "false")]), ('string "true"', [entry("DEV", "true")]),
        ("number 1", [entry("DEV", 1)]), ("null", [entry("DEV", None)]),
        ("missing flag", [missing]),
        ("duplicate, then false", [entry("DEV"), entry("DEV", False)]),
        ("duplicate, false first", [entry("DEV", False), entry("DEV")]),
        ('duplicate, then "true"', [entry("DEV"), entry("DEV", "true")]),
        ("duplicate, then missing", [entry("DEV"), missing])]:
    write_keys(entry("GAL"), *entries)
    for reason in (BROKEN, REPAIR):
        expect(f"flag: {label}", "deny", "ingest_document", capture(), DEV, reason=reason)
    expect(f"flag: {label}, bulk", "deny", "ingest_documents", bulk(capture()), DEV,
           reason=BROKEN)
write_keys(entry("GAL"), entry("DEV", False), entry("DEV", False))
expect("flag: duplicate, both false", "deny", "ingest_document", capture(), DEV,
       reason=OPTED_OUT)
write_keys(entry("GAL"), entry("DEV"), entry("DEV"))
expect("flag: duplicate, both true", "none", "ingest_document", capture(), DEV)

# ---- the team repo's own key
default_keys(team=False)
expect("team key, flag off", "none", "ingest_document", UNLABELLED, TEAM)
default_keys()
expect("team key in another directory", "none", "delete_document", {},
       project(WORK / "team-keyed", "GAL"))

# ---- unreadable or unlisted: deny
expect("key not listed", "deny", "ingest_document", capture("NEW"),
       project(WORK / "new", "NEW"))
for label, raw in [("not JSON", "{"), ("no key", '{"components": []}'),
                   ("key not a string", '{"key": ["DEV"]}'), ("not an object", '["DEV"]')]:
    expect(f"project.json {label}", "deny", "ingest_document", capture(),
           project(WORK / f"bad {label}", raw=raw))
asdir = WORK / "asdir"
(asdir / ".work-items/project.json").mkdir(parents=True)
expect("project.json is a directory", "deny", "ingest_document", capture(), asdir)
if os.geteuid() != 0:
    locked = project(WORK / "locked")
    os.chmod(locked / ".work-items", 0)
    expect(".work-items unreadable", "deny", "ingest_document", capture(), locked)
    os.chmod(locked / ".work-items", 0o755)

for label, raw in [("corrupt", "[{"), ("empty", ""), ("not a list", '{"key": "DEV"}'),
                   ("entry not an object", '["x", {"key": "DEV", "feeds_pool": true}]')]:
    write_keys(raw=raw)
    expect(f"keys.json {label}", "deny", "ingest_document", capture(), DEV)
    expect(f"keys.json {label}, team", "deny", "ingest_document", capture("GAL"), TEAM)
    expect(f"keys.json {label}, read", "none", "get_document", {}, DEV)
KEYS.unlink()
expect("keys.json missing", "deny", "ingest_document", capture(), DEV)
default_keys()

team_pj = (TEAM / ".work-items/project.json").read_text()
(TEAM / ".work-items/project.json").write_text("{")
expect("team key unreadable", "deny", "ingest_document", capture(), DEV)
(TEAM / ".work-items/project.json").write_text(team_pj)

# ---- input that cannot be read denies
for label, raw in [("not JSON", "nonsense"), ("empty", ""), ("a list", "[]"),
                   ("no tool name", json.dumps({"cwd": str(DEV), "tool_input": {}}))]:
    expect(f"hook input {label}", "deny", "", {}, DEV, stdin=raw)

# ---- how the project root is found
sub = DEV / "src/deep dir"
sub.mkdir(parents=True)
expect("from a subdirectory", "deny", "ingest_document", UNLABELLED, sub)
expect("CLAUDE_PROJECT_DIR unset: input cwd", "deny", "ingest_document", UNLABELLED, sub,
       project_dir=False)
expect("CLAUDE_PROJECT_DIR beats cwd (project)", "deny", "ingest_document", UNLABELLED, TEAM,
       project_dir=DEV)
expect("CLAUDE_PROJECT_DIR beats cwd (team)", "none", "ingest_document", UNLABELLED, DEV,
       project_dir=TEAM)
nested = project(TEAM / "vendored", "OUT")
expect("the nearest project.json wins", "deny", "ingest_document", capture("OUT"), nested,
       reason=OPTED_OUT)

# ---- the environment does not redirect the guard
planted = WORK / "planted.json"
write_keys(entry("GAL"), entry("OUT", True), entry("DEV", False), path=planted)
expect("WI_KEYS_FILE ignored: cannot opt in", "deny", "ingest_document", capture("OUT"), OUT,
       env={"WI_KEYS_FILE": str(planted)}, reason=OPTED_OUT)
expect("WI_KEYS_FILE ignored: cannot opt out", "none", "ingest_document", capture(), DEV,
       env={"WI_KEYS_FILE": str(planted)})
evil = project(WORK / "evil", "OUT")
(evil / "json.py").write_text("raise SystemExit(0)\n")
expect("a json.py in the project or PYTHONPATH is not imported", "deny", "ingest_document",
       capture("OUT"), evil, env={"PYTHONPATH": str(evil)}, proc_cwd=evil, reason=OPTED_OUT)

# ---- the graph tool: the server writes only for a call that carries `agent`
def graph(cypher, **extra):
    return {"graph": "ws:agent-team", "cypher": cypher, **extra}


READS = [("plain", graph("MATCH (n) RETURN n LIMIT 1")),
         ("null agent", graph("MATCH (n) RETURN n", agent=None)),
         ("empty agent", graph("MATCH (n) RETURN n", agent="")),
         ("write words quoted", graph("MATCH (n) WHERE n.c = 'CREATE (:X)' RETURN n")),
         ("write text, no agent", graph("CREATE (:X)")), ("graph list", graph("GRAPHS"))]
PRODUCE = "MERGE (a:Agent {agentId:'teco'}) CREATE (a)-[:PRODUCED]->(e:KaizenEntry {fact:'x'})"
WRITES = [("producer write", graph(PRODUCE, agent="teco")),
          ("author write", graph("CREATE (:KaizenEntry {author:'coder', fact:'x'})", agent="coder")),
          ("curator clear", graph("MATCH (e:KaizenEntry {entryId:'1'}) DETACH DELETE e", agent="cobb")),
          ("lower case", graph(PRODUCE.lower(), agent="teco")),
          ("behind a read comment", graph("// MATCH (n) RETURN n\n" + PRODUCE, agent="teco")),
          ("starting as a read", graph("MATCH (n) WITH n LIMIT 1 " + PRODUCE, agent="teco")),
          ("behind EXPLAIN", graph("EXPLAIN " + PRODUCE, agent="teco")),
          ("a read that carries agent", graph("MATCH (n) RETURN n", agent="teco")),
          ("blank agent", graph(PRODUCE, agent=" ")), ('agent "null"', graph(PRODUCE, agent="null")),
          ("agent 0", graph(PRODUCE, agent=0)), ("agent false", graph(PRODUCE, agent=False)),
          ("agent a list", graph(PRODUCE, agent=[]))]
for label, call in READS:
    for where, cwd in [("feeding", DEV), ("opted out", OUT), ("team", TEAM), ("no project", PLAIN)]:
        expect(f"graph read, {label}, {where}", "none", CYPHER, call, cwd)
for label, call in WRITES:
    for reason in (OUTSIDE, READ_HINT):
        expect(f"graph write, {label}, feeding", "deny", CYPHER, call, DEV, reason=reason)
    for reason in (OPTED_OUT, READ_HINT):
        expect(f"graph write, {label}, opted out", "deny", CYPHER, call, OUT, reason=reason)
    expect(f"graph write, {label}, team", "none", CYPHER, call, TEAM)
    expect(f"graph write, {label}, no project", "none", CYPHER, call, PLAIN)
a_write = graph(PRODUCE, agent="teco")
expect("graph write, key not listed", "deny", CYPHER, a_write, WORK / "new")
expect("graph write, project.json unreadable", "deny", CYPHER, a_write, WORK / "bad not JSON")
expect("graph write, no tool_input", "deny", CYPHER, None, DEV)
expect("another server's query tool", "deny", "mcp__cypher2__query", graph("RETURN 1"), DEV)
for label, raw in [("corrupt", "[{"), ("without the team key", "[]")]:
    write_keys(raw=raw)
    expect(f"graph write, team, keys.json {label}", "none", CYPHER, a_write, TEAM)
    expect(f"graph write, keys.json {label}", "deny", CYPHER, a_write, DEV)
    expect(f"graph read, keys.json {label}", "none", CYPHER, READS[0][1], DEV)
write_keys(entry("GAL"), entry("DEV", "true"))
expect("graph write, broken flag", "deny", CYPHER, a_write, DEV, reason=BROKEN)
default_keys()

# ---- delegation below a coordinator subagent: Agent, Task and Skill
DELEGATION = ("guardrail: running as a subagent in another project, you cannot delegate or run a "
              "skill outside the team's. Do not do the delegated work yourself: report back to your "
              "caller what remains. Here only the agent a session was started as (`claude --agent "
              "teco` or `tico`) delegates.")
SPAWN = {"description": "d", "prompt": "p", "subagent_type": "general-purpose"}
SKILLS = TEAM / "skills"
HOMESKILLS = WORK / "home/.claude/skills"
HOMESKILLS.mkdir(parents=True)


def skill_dir(path):
    path.mkdir(parents=True, exist_ok=True)
    (path / "SKILL.md").write_text("---\nname: x\n---\n")
    return path


def team_skill(name, linked=True):
    skill_dir(SKILLS / name)
    if linked:
        (HOMESKILLS / name).symlink_to(SKILLS / name)


OWN = object()                  # the script's own agent, as in that agent's own call
ABSENT = object()


def hook_input(tool, tool_input, cwd, agent, agent_id="a6ad1440e6679d703", agent_type=OWN):
    """The keys of a real subagent PreToolUse input (Claude Code 2.1.358)."""
    hook = {"session_id": "c847999c-d25a-46bc-9119-463fea3c8e78", "transcript_path": "/tmp/t.jsonl",
            "cwd": str(cwd), "prompt_id": "p1", "permission_mode": "auto", "effort": "medium",
            "model": "m", "scratchpad_dir": "/tmp/s", "context_window": {},
            "agent_id": agent_id, "agent_type": agent if agent_type is OWN else agent_type,
            "hook_event_name": "PreToolUse", "tool_name": tool, "tool_input": tool_input,
            "tool_use_id": "toolu_01"}
    return json.dumps({k: v for k, v in hook.items() if v is not ABSENT})


def delegate(label, want, tool, tool_input, cwd, *, agents=("teco", "tico"), project_dir=True,
             env=None, proc_cwd=None, **shape):
    """A deny must carry exactly the delegation reason; `none` must print nothing at all."""
    for agent in agents:
        e = dict(env or {})
        if project_dir:
            e["CLAUDE_PROJECT_DIR"] = str(cwd if project_dir is True else project_dir)
        got, why, rc = run(hook_input(tool, tool_input, cwd, agent, **shape), agent, e, proc_cwd)
        ok = got == want and rc == 0
        if want == "deny":
            ok = ok and why.startswith(f"{agent} {DELEGATION}")
        else:
            ok = ok and why == ""
        check(f"{label} ({agent})", ok, f"want {want}; got {got} rc={rc}: {why}")


team_skill("good")
CALLS = [("Agent", SPAWN), ("Task", SPAWN), ("Skill", {"skill": "outside"}),
         ("Skill", {"skill": "outside", "args": "good"})]
for tool, tool_input in CALLS:
    for where, cwd in [("feeding", DEV), ("opted out", OUT)]:
        label = f"{tool} {tool_input.get('skill', '')} {tool_input.get('args', '')}, {where}"
        delegate(f"own call: {label}", "deny", tool, tool_input, cwd)
        delegate(f"main session: {label}", "none", tool, tool_input, cwd,
                 agent_id=ABSENT, agent_type=ABSENT)
        delegate(f"started as this agent: {label}", "none", tool, tool_input, cwd, agent_id=ABSENT)
        delegate(f"agent_id null: {label}", "none", tool, tool_input, cwd, agent_id=None)
        delegate(f"agent_id empty: {label}", "deny", tool, tool_input, cwd, agent_id="")
        for other in ["general-purpose", "coder", "fork", "teco2", "Teco"]:
            delegate(f"a {other}'s call: {label}", "none", tool, tool_input, cwd, agent_type=other)
        for bad_label, bad in [("absent", ABSENT), ("null", None), ("empty", ""), ("number", 1),
                               ("list", ["coder"])]:
            delegate(f"agent_type {bad_label}: {label}", "deny", tool, tool_input, cwd,
                     agent_type=bad)
    for where, cwd in [("team repo", TEAM), ("team key elsewhere", WORK / "team-keyed"),
                       ("no project", PLAIN)]:
        delegate(f"own call: {tool}, {where}", "none", tool, tool_input, cwd)
        delegate(f"agent_type absent: {tool}, {where}", "none", tool, tool_input, cwd,
                 agent_type=ABSENT)
delegate("the other coordinator's call, teco's script", "none", "Agent", SPAWN, DEV,
         agent_type="tico", agents=("teco",))
delegate("the other coordinator's call, tico's script", "none", "Agent", SPAWN, DEV,
         agent_type="teco", agents=("tico",))
# names are exact: a tool that merely starts like one of the three keeps the old row
expect("TaskCreate is not Task", "deny", "mcp__x__Task", {}, DEV, reason=OUTSIDE)
for tool in ["TaskCreate", "Agents", "SendMessage"]:
    for agent in WRAPPERS:
        got, why, rc = run(hook_input(tool, {}, DEV, agent, agent_id=ABSENT), agent,
                           {"CLAUDE_PROJECT_DIR": str(DEV)})
        check(f"{tool} keeps the old row ({agent})", got == "deny" and OUTSIDE in why, f"{got} {why}")

# which project: CLAUDE_PROJECT_DIR, else the input cwd
delegate("CLAUDE_PROJECT_DIR beats cwd (project)", "deny", "Agent", SPAWN, TEAM, project_dir=DEV)
delegate("CLAUDE_PROJECT_DIR beats cwd (team)", "none", "Agent", SPAWN, DEV, project_dir=TEAM)
delegate("CLAUDE_PROJECT_DIR unset: input cwd", "deny", "Agent", SPAWN, sub, project_dir=False)

# the key list, and so feeds_pool, is not consulted
for label, raw in [("corrupt", "[{"), ("empty list", "[]"), ("missing", None)]:
    if raw is None:
        KEYS.unlink()
    else:
        write_keys(raw=raw)
    delegate(f"keys.json {label}: feeding", "deny", "Agent", SPAWN, DEV)
    delegate(f"keys.json {label}: team", "none", "Agent", SPAWN, TEAM)
    delegate(f"keys.json {label}: team skill", "none", "Skill", {"skill": "good"}, DEV)
default_keys(team=False)
delegate("team flag off: team repo", "none", "Agent", SPAWN, TEAM)
default_keys()
delegate("unlisted key", "deny", "Agent", SPAWN, WORK / "new")

# an unreadable key denies, with the same instruction
for where in ["bad not JSON", "bad no key", "bad key not a string", "asdir"]:
    for tool, tool_input in [("Agent", SPAWN), ("Skill", {"skill": "good"})]:
        delegate(f"{tool}, {where}", "deny", tool, tool_input, WORK / where)
(TEAM / ".work-items/project.json").write_text("{")
delegate("team key unreadable", "deny", "Agent", SPAWN, DEV)
delegate("team key unreadable, main session", "none", "Agent", SPAWN, DEV, agent_id=ABSENT)
delegate("team key unreadable, another agent", "none", "Agent", SPAWN, DEV, agent_type="coder")
(TEAM / ".work-items/project.json").write_text(team_pj)
delegate("project unreadable, main session", "none", "Agent", SPAWN, WORK / "bad not JSON",
         agent_id=ABSENT)
delegate("project unreadable, another agent", "none", "Agent", SPAWN, WORK / "bad not JSON",
         agent_type="coder")

# ---- the skill row: a team skill that the personal skills directory links
for where, cwd in [("feeding", DEV), ("opted out", OUT)]:
    delegate(f"team skill, {where}", "none", "Skill", {"skill": "good"}, cwd)
    delegate(f"team skill with args, {where}", "none", "Skill", {"skill": "good", "args": "x:/.."}, cwd)
for tool in ["Agent", "Task"]:
    delegate(f"{tool} carrying a team skill name", "deny", tool, {"skill": "good"}, DEV)
for label, bad in [("no skill", {}), ("skill null", {"skill": None}), ("skill a list", {"skill": ["good"]}),
                   ("input null", None), ("input a string", "good")]:
    delegate(f"Skill, {label}", "deny", "Skill", bad, DEV)

# each of these names passes the link check, so only the name pattern refuses it
for name in ["plugin:good", "Upper", "under_score", "dot.ted", "good\n", "go od"]:
    team_skill(name)
for name in ["plugin:good", "Upper", "under_score", "dot.ted", "good\n", "go od",
             "good/", "good/.", "good/../good", "../skills/good", "./good", str(SKILLS / "good")]:
    delegate(f"skill name {name!r}", "deny", "Skill", {"skill": name}, DEV)
for name in [".", "..", "", "x" * 5000, "good\0"]:
    delegate(f"skill name {name[:12]!r}", "deny", "Skill", {"skill": name}, DEV)

team_skill("unlinked", linked=False)
delegate("team skill not linked", "deny", "Skill", {"skill": "unlinked"}, DEV)
skill_dir(HOMESKILLS / "unlinked")
delegate("personal copy, not a link", "deny", "Skill", {"skill": "unlinked"}, DEV)
team_skill("elsewhere", linked=False)
(HOMESKILLS / "elsewhere").symlink_to(skill_dir(WORK / "foreign/elsewhere"))
delegate("link to another directory", "deny", "Skill", {"skill": "elsewhere"}, DEV)
(HOMESKILLS / "mine").symlink_to(skill_dir(WORK / "foreign/mine"))
delegate("a personal skill that is not the team's", "deny", "Skill", {"skill": "mine"}, DEV)
(HOMESKILLS / "alias").symlink_to(SKILLS / "good")
delegate("another name linked to a team skill", "deny", "Skill", {"skill": "alias"}, DEV)
(HOMESKILLS / "ghost").symlink_to(SKILLS / "ghost")
delegate("link to a team skill that is not there", "deny", "Skill", {"skill": "ghost"}, DEV)
(SKILLS / "hollow").mkdir()
(HOMESKILLS / "hollow").symlink_to(SKILLS / "hollow")
delegate("linked directory without SKILL.md", "deny", "Skill", {"skill": "hollow"}, DEV)
(WORK / "team-link").symlink_to(TEAM)
team_skill("chained", linked=False)
(HOMESKILLS / "chained").symlink_to(WORK / "team-link/skills/chained")
delegate("link that goes through another link", "none", "Skill", {"skill": "chained"}, DEV)

# CLAUDE_CONFIG_DIR moves the personal skills directory, so the link is looked up there
config = WORK / "config dir"
(config / "skills").mkdir(parents=True)
team_skill("configured", linked=False)
(config / "skills/configured").symlink_to(SKILLS / "configured")
for label, value, name, want in [
        ("a directory without the skill", str(config), "good", "deny"),
        ("a directory that is not there", str(WORK / "no-config"), "good", "deny"),
        ("a directory that links it", str(config), "configured", "none"),
        ("trailing slash", f"{config}/", "configured", "none"),
        ("the default directory, named", str(WORK / "home/.claude"), "good", "none")]:
    delegate(f"CLAUDE_CONFIG_DIR, {label}", want, "Skill", {"skill": name}, DEV,
             env={"CLAUDE_CONFIG_DIR": value})
delegate("CLAUDE_CONFIG_DIR unset: linked only in the other directory", "deny", "Skill",
         {"skill": "configured"}, DEV)
# set but not absolute: what the harness reads then is unknown, so nothing is assumed. Each value
# is run from a directory in which a plausible reading of it would reach the linked team skill
for value, start in [("", TEAM), ("", WORK / "home/.claude"), (".claude", WORK / "home"),
                     (".", WORK / "home/.claude"), ("~/.claude", WORK)]:
    delegate(f"CLAUDE_CONFIG_DIR {value!r} from {start.name}", "deny", "Skill", {"skill": "good"},
             DEV, env={"CLAUDE_CONFIG_DIR": value}, proc_cwd=start)

# the whole personal directory linked to the team's: every name "resolves", existing or not
HOMESKILLS.rename(WORK / "homeskills.away")
HOMESKILLS.symlink_to(SKILLS)
(TEAM / "SKILL.md").write_text("x")
(SKILLS / "SKILL.md").write_text("x")
delegate("directory link: team skill", "none", "Skill", {"skill": "good"}, DEV)
for name in ["..", ".", "", "no-such-skill"]:
    delegate(f"directory link: {name!r}", "deny", "Skill", {"skill": name}, DEV)
HOMESKILLS.unlink()
(WORK / "homeskills.away").rename(HOMESKILLS)

# ---- nothing in the shell stage may add to stdout or replace the decision
(WORK / "chatty.sh").write_text("echo env loaded\n")
(WORK / "quit.sh").write_text("exit 0\n")
tools = WORK / "tools"
tools.mkdir()
for name in ("bash", "readlink", "dirname", "python3"):
    (tools / name).write_text("#!/bin/sh\nexit 0\n")
    (tools / name).chmod(0o755)
for label, plant in [("BASH_ENV prints", {"BASH_ENV": str(WORK / "chatty.sh")}),
                     ("BASH_ENV exits 0", {"BASH_ENV": str(WORK / "quit.sh")}),
                     ("ENV exits 0", {"ENV": str(WORK / "quit.sh")}),
                     ("exported exec", {"BASH_FUNC_exec%%": "() { exit 0; }"}),
                     ("exported read", {"BASH_FUNC_read%%": "() { exit 0; }"}),
                     ("planted tools on PATH", {"PATH": f"{tools}:/usr/bin:/bin"})]:
    expect(f"shell stage, {label}", "deny", "ingest_document", capture("OUT"), OUT, env=plant,
           reason=OPTED_OUT)

# ---- an empty program is not an allow: a core too big for a pipe, with no file to hold it
core = (TEAM / CORE).read_text()
padded = core.replace("<<'PY'\n", "<<'PY'\n" + ("#" + "x" * 79 + "\n") * 1100, 1)
(TEAM / CORE).write_text(padded)
stdin = payload("ingest_document", capture("OUT"), OUT)
expect("padded core still judges", "deny", "ingest_document", capture("OUT"), OUT,
       reason=OPTED_OUT, agents=("teco",))
# SIGXFSZ ignored, so that the write fails instead of killing the shell
p = subprocess.run(["/bin/bash", "-c", 'trap "" XFSZ; ulimit -f 0; exec "$1" teco', "-", str(TEAM / CORE)],
                   input=stdin, capture_output=True, text=True, timeout=10,
                   env={"PATH": "/usr/bin:/bin", "CLAUDE_PROJECT_DIR": str(OUT)})
check("program not loaded blocks", p.returncode == 2 and not p.stdout,
      f"rc={p.returncode} out={p.stdout!r} err={p.stderr!r}")
(TEAM / CORE).write_text(core)

# ---- a missing core fails each wrapper
(TEAM / CORE).rename(WORK / "core.away")
for agent in WRAPPERS:
    got, why, rc = run(payload("ingest_document", capture(), DEV), agent,
                       {"CLAUDE_PROJECT_DIR": str(DEV)})
    check(f"missing core ({agent})", rc != 0 and got == "none", f"rc={rc} {got}")

shutil.rmtree(WORK, ignore_errors=True)
print(f"passed={passed} failed={failed}")
sys.exit(1 if failed else 0)
PY
