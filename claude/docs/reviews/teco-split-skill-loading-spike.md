# teco split Phase 0: can a first-order or subagent teco load a skill?

> **Status:** active · **Owner:** `cobb` · **Tracks:** — (teco prompt split, Phase 0)

Run 2026-12-15, Claude Code 2.1.348, model `haiku` for first-order probes, `sonnet` as the parent that dispatched the subagent probes. Probes ran from a scratch project (`.claude/skills/` + `.claude/agents/`) outside the repo; nothing in the repo or `~/.claude` was touched.

## Method

Two probe skills, each carrying a unique token: `probe-token` (ZEBRA-4471, invoked via the Skill tool) and `probe-preload` (OKAPI-9023, named in `skills:`). Five probe agents differing only in frontmatter:

| Agent | `tools:` | `skills:` |
|---|---|---|
| p-notool | Read, Bash | – |
| p-skilltool | Read, Bash, Skill | – |
| p-preload | Read, Bash | probe-preload |
| p-preload-skilltool | Read, Bash, Skill | probe-preload |
| p-notools-field | (absent) | – |

Each was asked to list its tools, invoke `probe-token` if it had a Skill tool, and say whether OKAPI-9023 was in its starting context. (a) First-order: `claude -p --agent <name>`. (b) Subagent: a parent session dispatched each by `Agent(subagent_type=<name>)`. Same prompt, same scratch project.

## Results

| Agent | First-order: Skill tool | First-order: preload injected | Subagent: Skill tool | Subagent: preload injected |
|---|---|---|---|---|
| p-notool | no | no | no | no |
| p-skilltool | yes, ZEBRA-4471 returned | no | yes, ZEBRA-4471 returned | no |
| p-preload | no | **no** (re-asked with a neutral prompt: ABSENT) | no | **yes**, OKAPI-9023 |
| p-preload-skilltool | yes, ZEBRA-4471 returned | **no** (re-asked: ABSENT) | yes | **yes** |
| p-notools-field | yes, ZEBRA-4471 returned | no | yes | no |

## Findings

1. **`Skill` in `tools:` works in both modes.** An explicit `tools:` allowlist without `Skill` removes the tool: the agent cannot load any skill (p-notool). Adding `Skill` restores it. `teco` today lacks it, so it cannot invoke skills at all.
2. **Frontmatter `skills:` preload works only for a delegated subagent.** In first-order mode (`--agent`) the field is silently ignored: the skill text is absent from context. This agrees with the documented note that `skills`/`mcpServers` frontmatter is ignored outside the subagent path (`skills/agent-standards/claude-code.md`). teco is run both ways (first-order `claude --agent teco`, and as a delegated subagent), so preload is unreliable for it.
3. **Preload does not grant the tool.** p-preload had the skill content but no `Skill` tool: content injected, no ability to load others.
4. **Preload injects full content at start** (confirmed in subagent mode), so it costs every session; it is the same cost as resident text, which defeats the purpose for anything that is not needed every run.
5. **Subagent teco is not a dead end.** The fork in the brief (neither mechanism works for a subagent) did not occur.

## Recommended mechanism

Add `Skill` to teco's `tools:`; do not rely on `skills:`. Each skill's `description` is the always-on routing signal, and the body loads on invocation (progressive disclosure), in both run modes. Put a one-line pointer at the step where the trigger occurs ("before X, invoke skill Y"). Preload (`skills:`) is not recommended: it is ignored first-order and costs full context in subagent mode. Anything needed on every run stays resident in `teco.md`.

## Verified vs assumed

Verified this run: the table above (single run per cell; cell outcomes are consistent with the documented behavior, and each skill-tool cell returned the exact token, which a guess cannot produce). Not verified:
- Probe skills were project-scope. teco's real skills would live in repo-root `skills/`, reached by the user-scope symlinks in `~/.claude/skills/`; the new skills need a symlink there (deployment step, as the existing six have). Same loader, but not tested with a symlinked skill.
- Whether the model, given a description, actually invokes the skill at the trigger event: not tested here. That is the measurement protocol (Phase 1), and it is the real risk: the Skill tool being available does not make a vague description fire.
- teco's own hooks (`SessionStart`, `PreToolUse`) were not on the probes; nothing suggests an interaction.
- Field behavior is current for 2.1.348 only (perishable).
