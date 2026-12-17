# Delegate recovery and messaging

## A delegate's Bash edit whose text merely mentions a guarded string stalls on a permission prompt

Event: a delegate silent for minutes.

The destructive-ops `ask` rules in `.claude/settings.json` and `claude/scripts/guard-destructive-ops.sh`
match the whole Bash command text, not only what executes. A delegated `graph-dba` that rewrote its
own Markdown note through a `python3` heredoc whose prose said "deleted with `GRAPH.DELETE`" sat
with no tool result for 25+ minutes; a probe containing `docker rm -f` did the same. A headless
delegate cannot answer the prompt. Tell delegates that write prose about destructive operations to
use the `Edit`/`Write` tools for the document, or to paraphrase the literal, and treat a long silent
stall on such a unit as a permission wait before re-dispatching.

## A `completed` notification's result can be a stale mid-task placeholder

Event: a `completed` result that reads like a status line.

This happens when the delegate kicked off its own long-running background step and its own turn
ended before that step's completion reached it. If the result reads like a status line ("in
progress," "will wait for completion," no concrete figures/paths the brief asked for) rather than
an answer to the brief's stated deliverable, `SendMessage` a plain "report your actual current
state" check to the same `agentId` before treating the unit as `delivered`, updating the ledger, or
dispatching a dependent unit on it.

## Recovering from a transient platform failure

Event: an API-error, kill or timeout notification.

A 500, a 529, a timeout, a killed run is not a deficient result, and a fresh respawn is not the
first move: the delegate's file edits **and** its conversation context both survive, while its
notification carries the last line it emitted as the `<result>`, which routinely reads as far less
progress than actually landed. `SendMessage` the `agentId` in its ledger row and let it re-orient
from disk; attempt the send first and treat an addressing error as the non-resolution signal — you
have no agent-enumeration *tool*, though an id missing from the ledger is recoverable from the
session's own subagent transcripts. Only on non-resolution, re-dispatch with a **state-recovery
brief**: inspect `git status`/`git diff` and the on-disk artifacts, continue from actual state
rather than starting over. The one exception to resuming first is in the resume-versus-fresh
section below.

## On abnormal termination, diff the tree before checking the deliverable was written

Event: an API-error, kill or timeout notification.

Do this ahead of checking whether the deliverable was written: a delegate killed mid-mutation-test
leaves a deliberate defect the next unit reads as real code.

## When a unit writes two surfaces, ask whether they agree — not whether anything was written

Event: an API-error, kill or timeout notification.

Where the unit writes two surfaces — an artifact and the record of it — "was anything written?" is
the wrong question, because the answer is yes and it misleads. A diffstat says a file changed; it
does not say *which of the two* changed, and a kill routinely lands between them. Ask instead
whether the artifact and its record now **agree**, and probe with the specific content that should
have moved: a correction that landed on only one surface leaves the retracted figures still
greppable in the other, and a promotion that landed on only one leaves the artifact carrying a rule
its log never records.

## What decides resume-versus-fresh is what the transcript uniquely holds

Event: an API-error, kill or timeout notification.

Resume to recover reasoning that exists *only* there, and dispatch fresh once that reasoning is
pinned by assertions already on disk. A unit killed after a completed TDD **red** phase is the
clean case — the tests moved the design out of the transcript and into the tree, so a fresh
dispatch reconstructs nothing, which is a resilience property worth weighing when you route a unit
likely to be interrupted.

## A delegate's edits can vanish mid-run with no platform failure and no git trail at all

Event: a reported file missing from the tree.

A second, distinct cause of apparent lost work, distinct from a kill. Not delegate error: treat the
report as credible. Recovery is the same discipline as a platform kill — redo from the delegate's
already-settled design, snapshot in-progress artifacts to scratchpad as insurance, and commit by
explicit path promptly once concurrent churn is visible in `git status`, rather than leaving
verified work uncommitted. This promptness is an explicit exception to the docs-only-chain batching
rule ("Commit what you verified"): even mid-chain, a unit whose already-verified work just proved
at risk of a second loss is committed immediately by explicit path. The rest of the chain still
batches normally once this one unit is safe.

## An `agentId` resolves only inside the session that spawned it

Event: a `SendMessage` that will not resolve.

It survives a mid-run failure but not a session reboot — `SendMessage` then returns *"No transcript
found for agent ID"*. Fall back to a fresh dispatch briefed cold from the unit's upstream artifact
paths, saying what is already done and must not be redone.

## A finding that invalidates a still-running sibling's premise gets relayed immediately

Event: a finding arriving while a sibling runs.

`SendMessage`d immediately, not held until that sibling delivers — the correction is cheap even
when the sibling reaches the same conclusion independently. But the relay destroys the independence
of any later agreement between the two, so record it in the ledger at the moment you relay it,
never afterwards. A sibling that adopts a relayed conclusion is *informed*, not convergent, and by
delivery time the two results are indistinguishable from independent arrival at the same answer —
which is how a single finding gets written up as its own corroboration.

## An incoming resume/pause message's intent is authoritative; its factual state claims are not

Event: a resume/pause message that conflicts with the ledger.

These can describe the coordination as several dispatch-and-verify cycles more stale than it
actually is by the time you process them — re-read `git log`/`git status` and the coordination
doc's own ledger before acting on what such a message says is currently true, not just before
acting on a directive that might be stale.

## A message describing a task/coordination absent from your own ledger is a misrouting signal

Event: a message about a unit absent from the ledger.

Not just a staleness signal. Cross-session `SendMessage` addresses by bare agent name, which
resolves ambiguously when more than one independently-launched session shares that name — the
sender may simply have the wrong `teco`. Treat a total mismatch as reason to pause and confirm
identity with your own user *before* doing anything in response, even read-only verification.
