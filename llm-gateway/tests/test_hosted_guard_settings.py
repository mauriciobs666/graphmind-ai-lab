"""The guard's settings entries (docs/plans/simple-hosted-key.md §3.2, layer 1). The expected
values are written out here from the plan, never read from the function."""

import json
import re

from llmgateway.simplekey_cli import guard_settings_entries


def test_deny_rules_cover_the_private_directory_the_user_settings_and_the_guard():
    entries = guard_settings_entries("/home/someone/.claude/hooks/hosted_guard.py")
    assert entries["permissions"] == {
        "deny": [
            "Read(~/.config/llmgateway/**)",
            "Edit(~/.config/llmgateway/**)",
            "Edit(~/.claude/settings.json)",
            "Edit(~/.claude/settings.local.json)",
            "Edit(~/.claude/hooks/hosted_guard.py)",
        ]
    }


def test_the_hooks_block_on_failure_and_cover_every_way_to_a_file_or_a_shell():
    """The file and shell tools by exact name, every MCP tool, and the shell commands a skill runs
    while it loads, for which Claude Code calls no `PreToolUse` hook."""
    entries = guard_settings_entries("/home/someone/.claude/hooks/hosted_guard.py")
    handler = {
        "type": "command",
        "command": "/usr/bin/python3 -I /home/someone/.claude/hooks/hosted_guard.py",
        "timeout": 10,
        "onFailure": "block",
    }
    assert entries["hooks"] == {
        "PreToolUse": [
            {
                "matcher": "Bash|PowerShell|Monitor|Read|Grep|Glob|Edit|Write|NotebookEdit"
                "|Artifact|SendUserFile|LSP",
                "hooks": [handler],
            },
            {"matcher": "mcp__.*", "hooks": [handler]},
        ],
        "PreSkillShellCommand": [{"matcher": "Bash|PowerShell", "hooks": [handler]}],
    }
    assert set(entries) == {"permissions", "hooks"}


def test_a_matcher_of_tool_names_stays_an_exact_list():
    """Claude Code reads a matcher as an unanchored regular expression as soon as it holds any
    character but these (hooks reference, "Matcher patterns")."""
    exact = [
        group["matcher"]
        for groups in guard_settings_entries("/a/guard.py")["hooks"].values()
        for group in groups
        if "Bash" in group["matcher"]
    ]
    assert len(exact) == 2 and all(re.fullmatch(r"[\w\-, |]+", matcher) for matcher in exact)


def test_only_the_script_path_changes_with_the_argument_and_it_is_quoted():
    normal = guard_settings_entries("/a/guard.py")
    spaced = guard_settings_entries("/a b/guard.py")
    assert spaced["permissions"] == normal["permissions"]
    changed = json.dumps(spaced).replace("'/a b/guard.py'", "/a/guard.py")
    assert json.dumps(spaced).count("'/a b/guard.py'") == 3
    assert json.loads(changed) == normal
