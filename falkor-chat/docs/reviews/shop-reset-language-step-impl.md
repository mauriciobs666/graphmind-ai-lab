# Review: Continue after a visitor's own reset

> **Status:** archived · **Owner:** `analyst` · **Tracks:** `GAL-I01-D0008`

## Scope & verdict

Reviewed 2026-12-24 against `33539f29`: `salesperson/src/routes.tsx`, new `salesperson/src/routes.test.tsx`, the `falkor-chat/docs/HISTORY.md` entry. Tests, mutants and probes ran on a copy outside the tree. No browser, running server or e2e test was used.

**Verdict: approve with suggestions** (0 blockers, 0 majors, 5 minors, 1 nit). The defect is fixed: the name is kept, the chosen language is sent, the new chat, cart and order are empty, and no reload is needed.

CPG: considered, not relevant — no loaded graph covers `salesperson/`; the change is one component, read in full with its hooks.

## The four questions

1. **Extra participant record: the premise is true, and the choice is acceptable.** `join` always creates a new participant, and no route changes the language of an existing one (`set_participant_record` can, but only `join`'s replay branch calls it). A new language therefore needs a join or a new route.
   - One cheaper route exists: when the language is *unchanged*, close the step and keep the old session. I ran it: no join call, empty chat, no old message. It does not cover a changed language, loses the greeting and adds a second path. I do not recommend it.
   - The leftover record is harmless: the reset has emptied it, and "Reset everyone" deletes it. `docs/plans/salesperson-ui.md` §5.3 C4 already accepts such rows after a lost join. `docs/plans/cyber-storefront.md` §3.4 later removes this step.
2. **Silent failure, double alert, old data.** One alert appeared for 401, 403, 404, 409, 422, 500, 502, 503, 504, a rejected fetch and a non-JSON 200; never two. The one realistic silent case is m-1. An empty-bodied 200 also shows none, but this server's join never sends one. Old data cannot appear after Continue: every cache key carries the participant id.
3. **Tests.** They drive the real router, hooks and session; only `fetch` is stubbed. On the old code 8 of 9 fail for the right reasons; the ninth guards the ordinary join. Of 13 mutants, 11 turn a test red; the survivors are m-2 and m-3.
4. **Timeout not related.** At the default 5 s limit the same single test fails with the change (251 of 252 pass) and without it (242 of 243): `ChatView.test.tsx`, "renders every sent line and its reply, in order". That file does not import `routes.tsx`. With a 60 s limit: 252 of 252. Typecheck is clean.

## Findings

**m-1 (minor, verified, already there before): offline, "Continue" shows no message.** `useJoin` (`salesperson/src/api/hooks.ts`) uses the default network mode, so when the browser reports it is offline the join is paused. The button stays on "Joining…", disabled, with no alert, until the connection returns.
*Improve:* record it as a follow-up, or accept it. `networkMode: 'always'`, as the two resets use, should produce the alert here (inferred, not run). It also reaches the ordinary form, which would then fail silently (m-4), so fix both together.

**m-2 (minor, verified): the HISTORY sentence "breaking each part of the fix turns a test red" is not true.** Removing the `isLanguageStep &&` guard from `otherLanguageStepFailure` leaves all 9 tests green. That guard keeps the ordinary form unchanged; without it, a 422 on the name would show two messages there.
*Improve:* add an ordinary-join test with a 422 on `displayName` that expects "Please enter a name." and no alert, or correct the sentence.

**m-3 (minor, verified): the test header claims more than the test checks.** It says a chat using the old cache would show old data. With one messages cache shared by all participants, all 9 tests pass, because the refetch replaces the old rows before the check. The product code is correct.
*Improve:* hold the new participant's first `/messages` and `/state` answers, check that no old text shows, then release them. Or drop "or its cache" from the header.

**m-4 (minor, verified, already there before): two neighbouring faults in the same screen.** Neither has a backlog item that I found.
- The ordinary join form shows nothing on a 500 (run), and by the same code on a rejected fetch or a 422 on language. A visitor moved there by "Reset everyone" can meet this.
- If the health call failed, the menu shows English while Continue sends the previous language (run: shown `en`, sent `pt-BR`).

*Improve:* add a backlog item. Both are outside this defect.

**m-5 (minor, verified): the HISTORY entry leaves out two facts.**
- "Accepted cost" does not say the choice departs from `docs/plans/salesperson-ui.md` §4.8 (i) and §5.3 C7 (keep the credential). Only the coordination file says so. Add one clause citing them.
- "One test also failed before the change" does not say it is the same test. It is; say so.

The entry's other statements that I could check are true. I did not check when `dist` was last built from this source.

**n-1 (nit, verified): the old alert stays up while a retry runs**, so a second identical failure looks like nothing happened. `ResetControl.tsx` hides its message while pending.

## What's solid

The change is small and stays in one component. Falling back to the ordinary form when the session ends is right, and tested through the real `401` path.

## Open questions

None.
