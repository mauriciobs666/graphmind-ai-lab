#!/bin/bash -p
# Shared PreToolUse core for the shared-pool capture guard (frontmatter `hooks:`, two entries:
# matcher `mcp__falkor-chat-agent-team__.*|mcp__cypher__query` and matcher `Agent|Task|Skill`),
# thin-wrapped per agent: `teco` (teco/hooks/guard-pool-capture.sh) and `tico`
# (tico/hooks/guard-tico-pool-capture.sh). The hooks of the agent a session was started as also see
# its delegates' calls. It keeps a project that the
# stakeholder marked as not feeding the pool (skills/work-items/keys.json, `feeds_pool`) from
# writing to it, and makes every capture from another project name that project.
#
# The graph tool is covered because it can write into the pool's store. cypher-mcp/server.py
# writes only for a call with a non-empty `agent` (`authorize_write`); without one every
# statement goes through GRAPH.RO_QUERY. So a call without `agent` is a read, and a call with one
# is treated as a write, whatever its text says.
#
# It also judges `Agent`, `Task` and `Skill` (the second entry). A frontmatter `mcpServers` entry is inherited by every agent the owner spawns;
# a subagent's frontmatter hooks are not, they run for its own calls only. So a `teco` or `tico`
# running as a subagent would hand its delegates the tools with no guard.
#
# Usage: guard-pool-capture.sh <agent-name>   (hook input JSON on stdin)
#
# Decisions (exit 0; `deny` as stdout JSON, otherwise no output, so the normal permission flow
# decides). The first matching row wins.
#
# `Agent`, `Task` and `Skill`, and no other row applies to them (`keys.json` and `feeds_pool` are
# not consulted: an unguarded delegate is as unwanted in a project that feeds the pool):
#   none  no `agent_id` in the input: a main session (nothing on disk is read)
#   none  `agent_type` is a name other than <agent-name>: another agent's call (nothing is read)
#   none  no .work-items/project.json, found as below
#   deny  that key or the team repo's key is unreadable
#   none  the key is the team repo's own
#   none  `Skill` named [a-z0-9-]+ that has a SKILL.md and whose personal skill, <config>/skills/<name>,
#         resolves to <team>/skills/<name> (a personal skill wins over a project's of the same name).
#         <config> is ~/.claude, or CLAUDE_CONFIG_DIR when set; set to anything but an absolute
#         path (empty included), no skill passes
#   deny  everything else, a missing `agent_type` included
#
# Every other tool:
#   none  a read tool of the pool server
#   none  mcp__cypher__query without `agent` (nothing on disk is read for it)
#   none  no .work-items/project.json from $CLAUDE_PROJECT_DIR (else the input `cwd`) upwards
#   deny  that key or the team repo's key is unreadable
#   none  mcp__cypher__query from the team repo's own key
#   deny  keys.json is unreadable, or the key is not listed
#   none  the key is the team repo's own
#   deny  the key's `feeds_pool` is not one true/false value (a damaged list, said as such)
#   deny  the key's `feeds_pool` is false (the stakeholder's opt-out)
#   none  ingest_document(s) where every text has the line `Project: <KEY>`
#   deny  ingest_document(s) with a text lacking that line, and every other tool
#   deny  anything this script cannot read or that fails inside it
#
# keys.json and the team key are read relative to this file's resolved path. WI_KEYS_FILE is
# ignored (a project's settings can set it), and `python3 -I` keeps the project's directory and
# PYTHONPATH off the import path. `bash -p` and absolute paths keep BASH_ENV, exported functions
# and PATH out of the shell stage, whose output would otherwise sit in front of the decision. A script that cannot run at all is the registration's to
# block (`|| exit 2`, `onFailure: "block"`). Needs /usr/bin/python3.
#
# Test: claude/scripts/test-guard-pool-capture.sh

IFS= read -r -d '' code <<'PY'
import json
import os
import re
import sys

PREFIX = "mcp__falkor-chat-agent-team__"
READ_TOOLS = frozenset(PREFIX + name for name in (
    "search_documents", "get_document", "list_documents", "get_document_history",
    "get_document_deletion", "list_pending_document_updates", "list_document_updates",
    "list_pending_matches", "list_matches", "search_messages", "read_messages",
    "list_channels", "list_threads"))
SINGLE = PREFIX + "ingest_document"
BULK = PREFIX + "ingest_documents"
GRAPH = "mcp__cypher__query"
DELEGATING = frozenset(("Agent", "Task", "Skill"))
NO_DELEGATION = ("running as a subagent in another project, you cannot delegate or run a skill "
                 "outside the team's. Do not do the delegated work yourself: report back to your "
                 "caller what remains. Here only the agent a session was started as "
                 "(`claude --agent teco` or `tico`) delegates.")


class Deny(Exception):
    pass


def project_file(start):
    """The nearest .work-items/project.json, found as `wi` finds it; None when there is none."""
    current = os.path.realpath(start)
    while True:
        path = os.path.join(current, ".work-items", "project.json")
        try:
            os.stat(path)               # any error but "absent" denies, never "no project"
            return path
        except (FileNotFoundError, NotADirectoryError):
            pass
        parent = os.path.dirname(current)
        if parent == current:
            return None
        current = parent


def current_project(hook):
    return project_file(os.environ.get("CLAUDE_PROJECT_DIR") or hook.get("cwd") or os.getcwd())


def read_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def project_key(path):
    key = read_json(path)["key"]
    if not isinstance(key, str) or not key:
        raise Deny(f"{path} names no project key")
    return key


def key_entries(team, key):
    path = os.path.join(team, "skills", "work-items", "keys.json")
    entries = read_json(path)
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        raise Deny(f"{path} is not a list of key entries")
    found = [e for e in entries if e.get("key") == key]
    if not found:
        raise Deny(f"the project key {key} is not listed in {path}")
    return found


def captured_texts(tool, tool_input):
    documents = [tool_input] if tool == SINGLE else tool_input["items"]
    if not isinstance(documents, list) or not documents:
        raise Deny("the capture holds no list of documents")
    texts = [d["text"] for d in documents]
    if not all(isinstance(t, str) for t in texts):
        raise Deny("a captured document has no text")
    return texts


def linked_team_skill(name, team):
    """Whether the personal skill of this name is the team's own, so no project's can run."""
    if not isinstance(name, str) or not re.fullmatch("[a-z0-9-]+", name):
        return False
    config = os.environ.get("CLAUDE_CONFIG_DIR")
    if config is None:
        config = os.path.join(os.path.expanduser("~"), ".claude")
    elif not os.path.isabs(config):     # what the harness reads then is unknown
        return False
    personal = os.path.join(config, "skills", name)
    own = os.path.join(team, "skills", name)
    # the file test: with the whole personal directory linked, a missing name resolves alike
    return (os.path.isfile(os.path.join(own, "SKILL.md"))
            and os.path.realpath(personal) == os.path.realpath(own))


def judge_delegation(hook, team, agent):
    if hook.get("agent_id") is None:
        return
    caller = hook.get("agent_type")
    if isinstance(caller, str) and caller and caller != agent:
        return
    try:
        path = current_project(hook)
        if path is None:
            return
        if project_key(path) == project_key(os.path.join(team, ".work-items", "project.json")):
            return
        if hook["tool_name"] == "Skill" and linked_team_skill(hook["tool_input"]["skill"], team):
            return
    except Exception as error:
        raise Deny(f"{NO_DELEGATION} (the call could not be checked: {type(error).__name__}: "
                   f"{error})")
    raise Deny(NO_DELEGATION)


def judge(hook, team, agent):
    """Return for "no decision"; raise Deny to refuse."""
    tool = hook["tool_name"]
    if tool in DELEGATING:
        return judge_delegation(hook, team, agent)
    if tool in READ_TOOLS:
        return
    if tool == GRAPH and hook["tool_input"].get("agent") in (None, ""):
        return
    path = current_project(hook)
    if path is None:
        return
    key = project_key(path)
    team_key = project_key(os.path.join(team, ".work-items", "project.json"))
    if tool == GRAPH and key == team_key:       # graph writes there do not depend on the list
        return
    entries = key_entries(team, key)
    if key == team_key:
        return
    flags = [e.get("feeds_pool") for e in entries]
    if any(type(f) is not bool for f in flags) or len(set(flags)) > 1:
        raise Deny(f"keys.json has no single true/false feeds_pool for {key}; do not retry, tell "
                   f"the stakeholder, who sets it with `wi key pool {key} on|off`")
    if not flags[0]:
        raise Deny("this project does not feed the pool; do not retry")
    if tool not in (SINGLE, BULK):
        raise Deny("outside the team repository only reads and labelled captures")
    label = f"Project: {key}"
    line = re.compile(rf"^[ \t]*{re.escape(label)}[ \t\r]*$", re.MULTILINE)
    for text in captured_texts(tool, hook["tool_input"]):
        if not line.search(text):        # no per-line list: a bulk can hold millions of lines
            raise Deny(f"in another project every captured text needs the line `{label}`")


def main():
    script, agent = sys.argv[1], sys.argv[2]
    team = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(script))))
    hook = None
    try:
        hook = json.load(sys.stdin)
        judge(hook, team, agent)
        return
    except Deny as refusal:
        reason = str(refusal)
    except BaseException as error:      # fail closed: an error must not let the call through
        reason = f"the call could not be checked ({type(error).__name__}: {error})"
    if isinstance(hook, dict) and hook.get("tool_name") == GRAPH:
        reason += " (a graph read needs no `agent`: send it without one)"
    print(json.dumps({"hookSpecificOutput": {
        "hookEventName": "PreToolUse", "permissionDecision": "deny",
        "permissionDecisionReason": f"{agent} guardrail: {reason}"}}))


main()
PY

[ -n "$code" ] || { echo "pool guard: could not load" >&2; exit 2; }
exec /usr/bin/python3 -I -c "$code" "$(/usr/bin/readlink -f "$0")" "${1:-agent}"
