# Shop reset, language step: coordination

> **Status:** archived · **Owner:** `teco` · **Tracks:** `GAL-I01-D0008` · **Reviews:** `falkor-chat/docs/reviews/shop-reset-language-step-impl.md`

Goal: after a visitor's own reset, "Continue" on the language step works with the chosen language, keeps the name, and shows a message when joining fails. Evidence: finding M-1 in `docs/reviews/cyber-storefront.md`. Baseline sha: `33539f29`. Separate from `GAL-F0081`.

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| U1 Fix with reproduction test | `tdd-engineer` | `a6e32f49ed54a8f0c` | accepted | `salesperson/src/routes.tsx`, new `salesperson/src/routes.test.tsx`, `falkor-chat/docs/HISTORY.md` entry | `analyst` `a0e040a4b3577520d` → approve with suggestions (Pass 1); m-2, m-3, m-5 closed in tests and record only, checked by `teco`, no second pass; m-1, m-4 are `GAL-I01-D0011`; n-1 left | 173k / 32 |

## Decisions

- The step joins again with the stored name through the existing `POST /shop/api/session`. No server route changes a participant's language, and adding one is a contract change outside this defect. Cost: the earlier participant record stays in the presenter's list until "Reset everyone", which departs from `docs/plans/salesperson-ui.md` §4.8 (i).
- `ccg` refused its store credential (`store-auth`) and no code graph covers `salesperson/`; the change is one screen, so work proceeds from the source.
