# Cyber storefront: demonstration of the spending warnings

> **Status:** active · **Owner:** `qa-engineer` · **Tracks:** GAL-F0081 · **Item:** `GAL-F0081`

**Verdict: the warnings work in all three places.** At every US$5 the server's terminal, the presenter page and the dashboard's Summary showed the warning with the right total. The one exception is D1, a small gap in the terminal. No paid call was made.

Run on 2026-12-26 on commit `2bf15e1e`, for FR-19 and AC-20 (`docs/requirements/cyber-storefront.md`). The shop's server, the built page, the database and the dashboard were real, and the visitors used the shop's API. Only the model was a stand-in: a scripted program on this machine, counted in a test spending record at an invented price (US$113.70 and US$391.30 per million tokens in and out). The coordinator's brief served as the test plan.
CPG: considered, not relevant — the whole chain was tested from outside.

## Steps

Times are from the moment the step was passed. The terminal is checked once a minute, the dashboard within 60 s, both by design.

| # | Step | Expected | Seen | Result |
|---|---|---|---|---|
| 1 | Total passes US$5 | one warning in each place | page 2 s, terminal 12 s, dashboard 17 s; one line, "passed US$5. Total so far: US$6.30" | pass |
| 2 | Total passes US$10 | the same | page 1 s, terminal 33 s, dashboard 19 s; one line, US$10.78 | pass |
| 3 | Dismiss 5, 10 and 15 on the presenter page | gone on both pages | page at once, dashboard within 26 s | pass |
| 4 | Reload, then restart the server | 5, 10 and 15 stay away | none came back | pass |
| 5 | Restart with the 15 notice open | neither lost nor repeated | start line "Still open notices: US$15", page shows it, no second warning line | pass |
| 6 | Pass US$20, stop the server at once | not lost | warned during the stop, listed at the next start | pass |
| 7 | Two steps close together (35, 40) | two warnings | two in each place | pass |
| 8 | Model answers with error 500 (2 calls) | unknown, not zero | "2 of the shop's paid calls have an unknown cost" in all three; total unchanged | pass |
| 9 | Model answers without token counts (2 calls) | unknown | the count rose to 4 in all three | pass |
| 10 | Record cannot be written | the page says so | page and terminal: "not being counted"; once writable, the 4 waiting calls were added and US$25 was announced | pass |
| 11 | Record cannot be read | the pages say so | page: "can't be read", then "not being counted"; dashboard: "Cannot read shop-spend" | pass |
| 12 | Invented paid provider with a test record | refused, nothing sent | start line "paid models are blocked"; the turn failed with `PaidCallBlockedError`; no connection to its address, no row | pass |
| 13 | The dismiss command shown on the dashboard | clears both pages | cleared within 30 s | pass |
| 14 | US$30 dismissed 22 s after it was passed | still one terminal line | no line at all | **fail**, D1 |

**Totals.** At the end the record held 120 calls: 116 with a known cost and 4 unknown. Its own sum, my calculation from its token counts, and my calculation from the stand-in's log all gave US$40.5754244; the pages showed US$40.57 (cents are rounded down). The three also agreed at each of the earlier comparisons.

## Defects

- **D1, minor: a warning dismissed before the minute's check never reaches the terminal.** Pass a step, dismiss it within the same minute on the page or with `shop_spend.sh`, wait for the next check: no line. The owner has seen the notice by then, but the terminal is not a complete history (plan §3.9 says "once per notice"). Cause: `SpendCounter.check` reads only open notices.
- **D2, minor: the terminal line is soon out of sight.** One open presenter page writes about 60 request lines a minute into the same terminal, and the warning is printed once. Suggestion: leave these polling requests out of the terminal, or repeat open notices.

## What this proves for a real provider

**The same code runs** from the recorded call onwards: writing the row, cost calculation, US$5 steps, notices, all three places, dismissal and restart. The 295 committed spending tests also pass here; they cover the paid route with a fake provider and a redirected address.

**What differs in a real run** (read in `spend.py` and `modelconfig.py`):

- *Record:* the default is `spend.sqlite3`, for the shop and the dashboard. If one path is changed, the other must be too.
- *What counts:* paid addresses instead of local ones. The call also goes through the ordinary connection, which follows proxies and redirects; the test route does not.
- *Price:* Haiku's price is a constant in `spend.py` (US$0.10 and US$0.50 per million tokens), unless the model overlay sets one. Here it came from the overlay.

**Not proven:**

- That the constant matches the invoice, or that the real provider reports its tokens as expected. TP-207 of `docs/test-plans/cyber-storefront.md` compares the record with the provider's console.
- AC-20's timeout and model without a price. Only the committed tests cover them.
- The dashboard with the owner's own settings; mine was a separate copy.

## Limits to know

- **At Haiku's price US$5 is far away.** A call at the plan's upper size (8,000 tokens in, 1,500 out) costs about US$0.0016, so the first warning comes after some 3,200 calls. No warning in a short paid run is normal; `falkor-chat/scripts/shop_spend.sh` shows the total at any time.
- **The dashboard shows 8 rows per area.** Spending rows come after the owner's open questions, so with 8 urgent ones they are folded under "N more (… urgent)" (seen with 8 invented rows). This is the plan's choice.
- **The dashboard does not say that counting has stopped** while the record can still be read (step 10). The plan says so too.
