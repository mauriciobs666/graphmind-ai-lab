# Review gates

## A reviewer's suggested fix is a finding to judge, not an instruction to apply

Event: a review returning a suggested fix.

Brief the implementer to read the defect's own root-cause docstring/contract and the acceptance
criterion it violates, and to say so when the recommendation itself is wrong. Three shapes it
takes: a live reproduction proves one path is broken, not that it's the only one (a report flagging
a second call site as "likely also affected, not verified" means the narrower fix is probably
incomplete); *"checked, not guessed"* names the **method**, not the **scope** — the identical
escape can sit one file over, so the question that catches it is whether the rule an exemption
*states* is broader than the reach its mechanism *implements*; and folding a proposed guard into
the very step it is meant to catch **deletes the guard while keeping its name** — authored beside
the change it guards, its declared set contains the new value from birth and can never redden, so
split it: the assertion into a round before, the obligation into the later step's row. A gate that
proposes a fix has implicitly routed it, and that routing is its least trustworthy opinion — a
reviewer optimizes for closing its finding, not for which discipline owns the decision. Re-derive
the owner from the artifact the fix would change, and brief an owner you chose over the gate's with
your reasoning stated openly plus an instruction to overrule it.

## A defect class named by one gate is worth folding into another in-flight gate's brief

Event: a review returning a finding while another gate is in flight.

Even in an unrelated component with no shared files. Each delegate runs in an isolated context and
sees only its own arc, so you are the only party positioned to make the transfer — and a reviewer
told which shape to look for finds it where nobody would have thought to look. Send the
**question** (*"what neighbouring wrong implementation would this guard still pass?"*), never the
other arc's finding as a premise.

## When one revision closes several findings, the next defect is the interaction of two correct fixes

Event: a re-gate after a revision that closed several findings.

No finding's own re-check can see it, because each fix is sound against the finding it closes.
Brief the re-gate to check same-revision fixes **against each other**, not only each against its
own finding. Corollary: a delegate reporting belt-and-braces — both available repairs applied to
one finding — is the signal to check the interaction, never a reason to relax. On a document root
`AGENTS.md`'s growth-stops bullet covers, the revision brief says rewrite in place and the re-gate
brief asks for the growth-stops check (root `REVIEW.md`).

## A repeated gate has a decidable stopping signal, and the reviewer sets it, not your patience

Event: a second or later pass of a gate.

When the marginal finding is produced *by* the fixes rather than found *in* the original artifact,
further static passes have negative expected value — ask the reviewer for a **falsifiable stopping
condition** rather than another fix, promote it *above* the individual findings as the
implementer's done-condition, say in advance what happens if it fails, and move to execution gates.
Read convergence off the *ratio* of findings that required judgement, never off the finding count —
a count is flat and unreadable from inside a sequence of passes. Ask the reviewer to classify each
finding by one question: *would this still exist if the document were mechanically consistent with
itself?* A pass dominated by sweep-class findings buys a **pin discipline**, not another pass; one
still producing design-class findings has not converged whatever its total. Get the branch
pre-stated before the next revision exists, so the stopping call cannot be fitted to the outcome
after the fact. Where the defect is a guard claiming more reach than its mechanism implements, put
**both** closures to the implementer — widen the mechanism, or narrow the claim to what it does —
because a team that has widened repeatedly will not propose retreating on its own.

## An audit's clears are its untrusted half

Event: an audit of an inventory.

When a pass audits an inventory against a stated criterion, the items it flags get fixed and
re-checked while the items it cleared are never revisited — so the moment that criterion is itself
found defective, the flagged set is repaired against the corrected wording and the cleared set
silently keeps a verdict issued under the broken one. Dispatch a re-audit of the **cleared** set
explicitly, and resume the *original* reviewer: the closed inventory is knowledge only it holds. A
second cause of the same asymmetry is worth briefing against up front — an audit that mutates in
**one direction only** reports false clears, because an item with no real coverage still reddens
when some unrelated fixture happens to use what you deleted. Brief any coverage- or reach-audit to
pre-state and run **both** directions, shrink *and* widen, or its pass-list carries no information.

## A clean pass on a brand-new mechanism is evidence the scripted scenario holds, not full coverage

Event: a PASS on a brand-new mechanism.

Not that the mechanism's full state space is exercised. One scripted "PASS, no defects" QA pass on
a mechanism nobody has used for real yet doesn't mean every real usage pattern got surfaced — a
stakeholder's follow-up ask to run it "for real"/end-to-end after a PASSed report is a legitimate
follow-up unit, not a redundant re-test.
