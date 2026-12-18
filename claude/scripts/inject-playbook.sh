#!/usr/bin/env bash
# inject-playbook.sh — shared core that delivers a playbook at the tool event
# that needs it, by denying the first such call with the playbook as the reason
# (deny-once). Spec: claude/docs/plans/teco-prompt-split.md sections 2 and 3;
# hook behaviour relied on: claude/docs/reviews/teco-split-hook-injection-spike.md.
# Thin wrapper per agent, in <agent>/hooks/:
#
#   inject-playbook.sh <agent-name> <playbooks-dir>     (hook input JSON on stdin)
#
# <playbooks-dir> holds selectors.tsv and <playbook>.md. selectors.tsv: six
# tab-separated columns, `#` lines ignored:
#   playbook    file stem
#   tool        regex, full match on tool_name
#   matcher     regex, searched in command (Bash), subagent_type (Agent),
#               file_path (Edit/Write); other tools are matched against ""
#   event-label the words the playbook's "Event:" lines use (not read here)
#   predicate   regex or `-`; a brief (tool_input.prompt) that matches passes
#   scope       regex or `-`; the predicate is checked only when the brief matches
#
# Events handled
#   PreToolUse   agent_type == <agent-name> only; anything else is silent (in a
#                first-order session the hook also fires on delegates' calls).
#   SessionStart source compact|clear: forget what was delivered (re-arm).
#                A delegated agent gets no such event; its marker re-arms on the
#                Nth selector match since the last delivery
#                (TECO_PLAYBOOK_REARM_N, default 40).
#
# State: ${XDG_STATE_HOME:-$HOME/.local/state}/graphmind-ai-lab/<agent>-playbooks/
#        <agent_id, else session_id>/<playbook>/
#   denial-<n>/id   counted denial n (mkdir is the atomic claim) and the denied
#                   tool_use_id; n <= 3
#   sibling-<k>/    one per sibling denial; k <= 4
#   matches         one byte per match since the last delivery (delegated only)
#
# A later call is a RETRY when the latest denied tool_use_id already has a
# tool_result in the transcript, else a SIBLING of the denied batch. A subagent's
# results are not in transcript_path but in <transcript>/subagents/
# agent-<agent_id>.jsonl, so both are read. No readable transcript = retry.
#
# Fail-open: every runtime error exits 0 with no output. A bash parse error in
# this file cannot be caught here (it exits 2); the wrapper must run this script
# as a child and exit 0.

set -uo pipefail

command -v python3 >/dev/null 2>&1 || exit 0

PROG=""
IFS= read -r -d '' PROG <<'PY' || true
import json, os, re, shutil, sys

COUNTED_MAX = 3      # counted denials per marker, then the call passes
SIBLING_MAX = 4      # sibling denials per marker, then the call passes
BODY_MAX = 9000      # characters of playbook body per denial (harness cap 10,000)

# Per playbook: what the denial tells the model to do; for a predicate class,
# the accepted tokens named in its header.
TEXT = {
    "integration-commit": (
        "Run these checks, then reissue the commit in its path-limited form.", None),
    "ledger": (
        "Apply this technique, reissue the ledger write, then confirm placement.", None),
    "ccg-impact-brief": (
        "Revise the brief with the stamped `ccg` answer, the `CPG:` line or "
        "`ccg unavailable: <reason>`, then re-dispatch. A token states a fact you obtained "
        "(`ccg unavailable` only if the answer was not obtained); it is not a way past the check.",
        "the answer's `Snapshot <id>, verdict log offset <n>.` line or `snapshotId`, "
        "`ccg unavailable: <reason>`, `anchor-ambiguous`/`anchor-unresolved` (only with candidates "
        "to pass on), `CPG: <graph>, built <date>` or `no CPG found`"),
    "mutation-testing": (
        "Add the mutation clause to the brief, then re-dispatch.",
        "`mutat`"),
    "delegate-recovery": (
        "Send the message again with these points applied.", None),
}

def safe(part):
    part = re.sub(r"[^A-Za-z0-9._-]", "_", part)
    return "" if part in (".", "..") else part

def rows(path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            cols = line.rstrip("\n").split("\t")
            if not line.startswith("#") and len(cols) == 6:
                yield cols

def body(pdir, name):
    with open(os.path.join(pdir, name + ".md"), encoding="utf-8") as fh:
        text = fh.read()
    return re.sub(r"\A---\r?\n.*?\r?\n---\r?\n", "", text, flags=re.S).strip()

def has_result(data, tool_use_id):
    """True/False, or None when no transcript can be read."""
    main = data.get("transcript_path")
    if not main:
        return None
    paths = [main]
    if data.get("agent_id"):
        paths.append(os.path.join(os.path.splitext(main)[0], "subagents",
                                  "agent-%s.jsonl" % safe(data["agent_id"])))
    readable = False
    for path in paths:
        try:
            with open(path, encoding="utf-8", errors="replace") as fh:
                readable = True
                for line in fh:
                    if tool_use_id not in line or "tool_result" not in line:
                        continue
                    try:
                        content = json.loads(line)["message"]["content"]
                        if any(b.get("type") == "tool_result" and b.get("tool_use_id") == tool_use_id
                               for b in content):
                            return True
                    except Exception:
                        continue
        except OSError:
            continue
    return False if readable else None

def claim(path):
    """Atomic: True for exactly one of any number of concurrent callers."""
    try:
        os.mkdir(path)
        return True
    except FileExistsError:
        return False

def stamp(slot, tool_use_id):
    tmp = os.path.join(slot, "id.tmp")
    with open(tmp, "w") as fh:
        fh.write(tool_use_id)
    os.replace(tmp, os.path.join(slot, "id"))

def sibling(marker):
    for k in range(1, SIBLING_MAX + 1):
        if claim(os.path.join(marker, "sibling-%d" % k)):
            return "sibling"
    return "pass"

def verdict(data, marker, predicated):
    """'counted', 'sibling' or 'pass' for a call that does not satisfy its row."""
    os.makedirs(marker, exist_ok=True)
    last = 0
    for n in range(1, COUNTED_MAX + 1):
        if os.path.isdir(os.path.join(marker, "denial-%d" % n)):
            last = n
    if last:
        try:
            with open(os.path.join(marker, "denial-%d" % last, "id")) as fh:
                denied = fh.read().strip()
        except OSError:
            denied = ""
        if not denied:                       # claimed, not stamped yet
            return sibling(marker)
        seen = has_result(data, denied)
        if seen is None:
            return "pass"
        if not seen:
            return sibling(marker)
        if not predicated or last >= COUNTED_MAX:
            return "pass"
    slot = os.path.join(marker, "denial-%d" % (last + 1))
    if not claim(slot):
        return sibling(marker)
    stamp(slot, data["tool_use_id"])
    return "counted"

def rearm_count(data, marker, result, rearm_n):
    """Delegated agent only: forget a delivery after rearm_n matches."""
    if not os.path.isdir(marker):
        return
    path = os.path.join(marker, "matches")
    with open(path, "w" if result == "counted" else "a") as fh:
        fh.write(".")
    if result == "pass" and os.path.getsize(path) >= rearm_n:
        shutil.rmtree(marker, ignore_errors=True)

def main():
    agent, pdir = sys.argv[1], sys.argv[2]
    data = json.load(sys.stdin)
    if data.get("agent_type") != agent:
        return
    who = safe(str(data.get("agent_id") or data.get("session_id") or ""))
    if not who:
        return
    base = os.environ.get("XDG_STATE_HOME") or os.path.join(os.environ["HOME"], ".local/state")
    state = os.path.join(base, "graphmind-ai-lab", safe(agent) + "-playbooks", who)

    if data.get("hook_event_name") == "SessionStart":
        if data.get("source") in ("compact", "clear"):
            shutil.rmtree(state, ignore_errors=True)
        return
    if data.get("hook_event_name") != "PreToolUse" or not data.get("tool_use_id"):
        return

    tool = data.get("tool_name") or ""
    args = data.get("tool_input") or {}
    key = {"Bash": "command", "Agent": "subagent_type", "Edit": "file_path", "Write": "file_path"}.get(tool)
    subject = str(args.get(key) or "") if key else ""
    brief = str(args.get("prompt") or "")
    try:
        rearm_n = int(os.environ.get("TECO_PLAYBOOK_REARM_N") or 40)
    except ValueError:
        rearm_n = 40

    seen, size, counted, held = set(), 0, [], []
    for name, tools, matcher, _label, predicate, scope in rows(os.path.join(pdir, "selectors.tsv")):
        if name in seen or not re.fullmatch(tools, tool) or not re.search(matcher, subject):
            continue
        seen.add(name)
        try:
            marker = os.path.join(state, safe(name))
            predicated = predicate != "-"
            conforms = predicated and ((scope != "-" and not re.search(scope, brief))
                                       or re.search(predicate, brief))
            result, text = "pass", ""
            if not conforms:
                text = body(pdir, name)
                if len(text) > BODY_MAX or size + len(text) > BODY_MAX:
                    continue
                result = verdict(data, marker, predicated)
                if result == "counted":       # only bodies that are sent use the budget
                    size += len(text)
            if data.get("agent_id"):
                rearm_count(data, marker, result, rearm_n)
        except Exception:                     # one broken row must not silence the others
            continue
        if result == "counted":
            instruction, tokens = TEXT.get(name, ("Apply this playbook, then issue the call again.", None))
            how = "held until the brief contains %s" % (tokens or "what it asks for") \
                if predicated else "delivered once"
            counted.append("%s playbook %s (%s):\n\n%s\n\n%s" % (agent, name, how, text, instruction))
        elif result == "sibling":
            held.append(name)

    if counted:
        reason = "\n\n---\n\n".join(counted)
    elif held:
        reason = "%s playbook %s: sibling of a denied call: revise and reissue." % (agent, ", ".join(held))
    else:
        return
    json.dump({"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                      "permissionDecision": "deny",
                                      "permissionDecisionReason": reason}}, sys.stdout)

try:
    main()
except Exception:
    pass
PY

python3 -I -c "$PROG" "$@" 2>/dev/null
exit 0
